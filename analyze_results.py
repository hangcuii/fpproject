import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from config import Config

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
RESULT_DIR = os.path.join(Config.RESULT_SAVE_DIR, "matrices")


def load_data():
    """加载所有被试的矩阵和智力分数"""
    n = Config.NUM_MODELS
    rest_mats = []
    task_mats = []

    # 检查文件是否存在
    if not os.path.exists(os.path.join(RESULT_DIR, "subj_0_rest.npy")):
        raise FileNotFoundError("没有找到矩阵文件，请先运行 extract_fingerprint.py")

    print(f"Loading data for {n} subjects...")
    for i in range(n):
        rest_mats.append(np.load(os.path.join(RESULT_DIR, f"subj_{i}_rest.npy")))
        task_mats.append(np.load(os.path.join(RESULT_DIR, f"subj_{i}_task.npy")))

    gF_scores = np.load(os.path.join(Config.RESULT_SAVE_DIR, "gF_scores.npy"))
    return np.array(rest_mats), np.array(task_mats), gF_scores


def flatten_matrices(matrices):
    """辅助函数：只取上三角矩阵并拉平为向量"""
    # 197个节点 -> 19306条边
    indices = np.triu_indices(197, k=1)
    flattened = np.array([m[indices] for m in matrices])
    return flattened


# --- 实验 1: 身份识别 (Identification) [Figure 1] ---
def identification_experiment(database, target, db_name="Rest", tgt_name="Task"):
    print(f"\n--- Running Identification: Database({db_name}) -> Target({tgt_name}) ---")

    num_sub = database.shape[0]

    # 1. 数据准备
    db_vecs = flatten_matrices(database)  # (N, Edges)
    tgt_vecs = flatten_matrices(target)  # (N, Edges)

    # 2. 计算相似度矩阵 (Correlation Matrix)
    # 使用 z-score 标准化后的点积 = Pearson 相关系数
    # 这一步代替了双重循环，极快
    db_norm = (db_vecs - db_vecs.mean(axis=1, keepdims=True)) / db_vecs.std(axis=1, keepdims=True)
    tgt_norm = (tgt_vecs - tgt_vecs.mean(axis=1, keepdims=True)) / tgt_vecs.std(axis=1, keepdims=True)

    # Similarity Matrix (N_target x N_database)
    sim_matrix = np.dot(tgt_norm, db_norm.T) / db_vecs.shape[1]

    # 3. 计算识别率
    count_correct = 0
    for i in range(num_sub):
        pred_id = np.argmax(sim_matrix[i])  # 找到这一行最大的那一列
        if pred_id == i:
            count_correct += 1

    accuracy = count_correct / num_sub
    print(f"Identification Accuracy: {accuracy * 100:.2f}% ({count_correct}/{num_sub})")

    # 4. 绘图 (Heatmap) - 复刻论文图 1b
    plt.figure(figsize=(8, 6))
    sns.heatmap(sim_matrix, cmap="viridis", cbar=True)
    plt.xlabel(f"Database Subject ID ({db_name})")
    plt.ylabel(f"Target Subject ID ({tgt_name})")
    plt.title(f"Identification Matrix (Acc: {accuracy:.0%})")

    # 理想情况下，对角线应该最亮
    save_path = os.path.join(Config.RESULT_SAVE_DIR, "identification_heatmap.png")
    plt.savefig(save_path)
    print(f"Heatmap saved to {save_path}")

    return accuracy


# --- 实验 2: CPM 智力预测 (Prediction) [Figure 5] ---
def cpm_experiment(matrices, scores, p_thresh=0.01):
    """
    Connectome-based Predictive Modeling (CPM)
    完全复刻 Finn et al., 2015 的 LOOCV 流程
    """
    print(f"\n--- Running CPM Prediction (LOOCV) ---")

    num_sub = len(scores)
    features = flatten_matrices(matrices)  # (N, Edges)
    num_edges = features.shape[1]

    predictions = []

    # 论文使用 P < 0.01 作为阈值 [cite: 497]
    # 我们需要根据样本量计算对应的 r 阈值 (为了速度)
    # df = N - 2. 查找 P=0.01 对应的临界 r 值。
    # 这里为了严谨，我们在循环内动态计算 r_threshold

    print(f"Features dimension: {features.shape} (Subjects x Edges)")

    # LOOCV 循环
    for i in range(num_sub):
        # 1. 留一法划分
        train_feats = np.delete(features, i, axis=0)  # (N-1, Edges)
        train_scores = np.delete(scores, i)  # (N-1,)
        test_feat = features[i]  # (Edges,)

        # 2. 特征选择 (Feature Selection)
        # 我们需要计算每一条边 (2万条) 与 train_scores 的相关性
        # 使用向量化计算 Pearson R

        # 居中化
        X = train_feats - train_feats.mean(axis=0)
        y = train_scores - train_scores.mean()

        # 相关系数公式 r = sum(x*y) / sqrt(sum(x^2)*sum(y^2))
        # 注意：这里是按列(Edge)计算
        numerator = np.dot(y, X)  # (Edges,)
        denominator = np.sqrt(np.sum(y ** 2) * np.sum(X ** 2, axis=0))
        r_values = numerator / (denominator + 1e-10)  # 避免除0

        # 3. 阈值筛选 (Masking)
        # 根据 N-1 个样本计算临界值 (简单起见，这里设置 r 绝对值阈值，或者保留 top K)
        # 严格复刻论文需要算 p-value。
        # 当 N 较小时，P<0.01 对应的 r 比较大。
        # 比如 N=20, P=0.05 -> r~0.44, P=0.01 -> r~0.56
        # 如果你的样本量很小(e.g. 2个)，这个逻辑跑不通。假设你有 >10 个模型。

        # 这里为了演示，我们选取相关性最强的 前 1% 的边
        # 或者设定硬阈值 r > 0.3
        limit = int(num_edges * 0.01)
        # 找出正相关最强的边 (Positive Network)
        pos_mask = r_values > np.percentile(r_values, 99)
        # 找出负相关最强的边 (Negative Network) - 论文中负相关也能预测
        neg_mask = r_values < np.percentile(r_values, 1)

        # 4. 计算网络强度 (Network Strength)
        # Summing values of all edges in each feature set
        # 训练集特征
        train_pos_strength = train_feats[:, pos_mask].sum(axis=1).reshape(-1, 1)
        # train_neg_strength = train_feats[:, neg_mask].sum(axis=1).reshape(-1, 1) # 也可以用

        # 测试集特征 (使用同样的 mask)
        test_pos_strength = test_feat[pos_mask].sum().reshape(1, -1)

        # 5. 线性模型拟合 (Model Building) [cite: 812]
        reg = LinearRegression()
        reg.fit(train_pos_strength, train_scores)

        # 6. 预测 (Prediction)
        pred = reg.predict(test_pos_strength)
        predictions.append(pred[0])

    # 结果评估
    predictions = np.array(predictions)
    r_perf, p_perf = pearsonr(scores, predictions)

    print(f"Observed vs Predicted Correlation: r = {r_perf:.4f}, p = {p_perf:.4f}")

    # 绘图 [Figure 5a]
    plt.figure(figsize=(6, 6))
    plt.scatter(scores, predictions, alpha=0.7, edgecolors='b')

    # 画回归线
    m, b = np.polyfit(scores, predictions, 1)
    plt.plot(scores, m * scores + b, color='red', linestyle='--')

    plt.xlabel("Observed gF (Test Accuracy)")
    plt.ylabel("Predicted gF")
    plt.title(f"CPM Prediction: r={r_perf:.2f}")

    save_path = os.path.join(Config.RESULT_SAVE_DIR, "prediction_gF.png")
    plt.savefig(save_path)
    print(f"Prediction plot saved to {save_path}")


if __name__ == "__main__":
    try:
        rest_data, task_data, gF = load_data()

        # 确保有足够的数据做统计
        if len(gF) < 5:
            print("\n[WARNING] 模型数量太少 (<5)，无法进行有效的相关性分析和 LOOCV。")
            print("建议将 config.py 中的 NUM_MODELS 增加到 20 以上。")
            # 依然强行跑一下展示流程

        # 运行实验 1
        identification_experiment(rest_data, task_data)

        # 运行实验 2 (CPM)
        cpm_experiment(rest_data, gF)

    except Exception as e:
        print(f"Error: {e}")