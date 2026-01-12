# models.py
import torch
import torch.nn as nn
import timm
from config import Config


def get_model(seed=None):
    if seed is not None:
        torch.manual_seed(seed)

    # 使用 timm 创建 ViT，但在初始化时修改 img_size 和 patch_size
    model = timm.create_model(
        'vit_small_patch16_224',  # 基础架构
        pretrained=False,
        img_size=Config.IMG_SIZE,
        patch_size=Config.PATCH_SIZE,
        embed_dim=Config.EMBED_DIM,
        depth=Config.DEPTH,
        num_heads=Config.NUM_HEADS,
        num_classes=Config.NUM_CLASSES
    )
    return model


class FeatureExtractor(nn.Module):
    """
    包装器：用于提取最后一层的 Token 序列，而不是 Logits
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # timm 的 forward_features 返回 (Batch, Tokens, Dim)
        # 注意：不同版本 timm 返回可能不同，通常是 (B, N, C)
        features = self.model.forward_features(x)
        return features