# extract_fingerprint.py
import torch
import numpy as np
import os
from config import Config
from models import get_model, FeatureExtractor
from dataset import get_cifar_loaders, get_noise_loader


def compute_fc_matrix(model, loader):
    model.eval()
    all_activations = []

    with torch.no_grad():
        for batch in loader:
            # 兼容 TensorDataset (噪声) 和 CIFAR Dataset
            if isinstance(batch, list):
                imgs = batch[0]
            else:
                imgs = batch  # TensorDataset返回的是list[tensor]

            imgs = imgs.to(Config.DEVICE)

            # 1. 获取特征: (Batch, N_tokens, Dim)
            features = model(imgs)

            # 2. 预处理: 在 Dim 维度求平均 (简化为一个标量信号)
            # 结果: (Batch, N_tokens)
            mean_acts = features.mean(dim=-1)
            all_activations.append(mean_acts.cpu())

    # 拼接所有 Batch -> (Total_Samples, N_tokens)
    # Total_Samples 类比 fMRI 的 Time Points
    time_series = torch.cat(all_activations, dim=0).numpy()

    # 3. 计算 Pearson 相关系数
    # np.corrcoef 期望每一行是一个变量(Node)，每一列是观测(Time)
    # 所以我们需要转置输入: (N_tokens, Total_Samples)
    fc_matrix = np.corrcoef(time_series.T)

    # 结果应该是 (197, 197)
    return fc_matrix


if __name__ == "__main__":
    # 加载数据加载器
    noise_loader = get_noise_loader(num_samples=500)  # 静息态
    _, task_loader = get_cifar_loaders()  # 任务态 (使用测试集，但只取前500张做指纹即可)

    # 限制任务态样本数以匹配静息态 (可选)
    # ... (代码省略，实际运行可以取 subset)

    save_dir = os.path.join(Config.RESULT_SAVE_DIR, "matrices")
    os.makedirs(save_dir, exist_ok=True)

    for i in range(Config.NUM_MODELS):
        print(f"Extracting FC for Subject {i}...")

        # 加载模型
        base_model = get_model()
        base_model.load_state_dict(torch.load(os.path.join(Config.MODEL_SAVE_DIR, f"model_{i}.pth")))
        extractor = FeatureExtractor(base_model).to(Config.DEVICE)

        # 提取静息态 (Rest)
        rest_fc = compute_fc_matrix(extractor, noise_loader)
        np.save(os.path.join(save_dir, f"subj_{i}_rest.npy"), rest_fc)

        # 提取任务态 (Task) - 也可以再跑一次不同种子的噪声作为 Rest2
        task_fc = compute_fc_matrix(extractor, task_loader)
        np.save(os.path.join(save_dir, f"subj_{i}_task.npy"), task_fc)