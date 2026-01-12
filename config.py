# config.py
import torch


class Config:
    DEBUG_MODE = True  # <--- 开启这个！
    DEBUG_SUBSET_SIZE = 2500  # 只用 128 张图训练（4个Batch）

    # 硬件配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 数据集配置
    DATASET = "cifar100"
    NUM_CLASSES = 100

    # ViT 架构配置 (方案 B: 针对 CIFAR 优化)
    IMG_SIZE = 56  # 上采样到 56x56
    PATCH_SIZE = 4  # Patch Size 设为 4
    # 56 / 4 = 14, 14*14 = 196 patches + 1 CLS = 197 Nodes

    EMBED_DIM = 384  # ViT-Small 规格
    DEPTH = 12
    NUM_HEADS = 6

    # 种群训练配置
    NUM_MODELS = 20  # 训练模型的数量 (被试数量)
    EPOCHS = 15  # 根据收敛情况调整，CIFAR上ViT收敛较快
    BATCH_SIZE = 64

    # 实验路径
    MODEL_SAVE_DIR = "./saved_models"
    RESULT_SAVE_DIR = "./results"