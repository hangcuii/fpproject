# dataset.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset,Subset
from config import Config


def get_cifar_loaders():
    # 训练集转换 (可以加一些增强)
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    # 测试集转换 (纯净)
    test_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    train_ds = datasets.CIFAR100(root='./data', train=True, download=True, transform=train_transform)
    test_ds = datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)

    # === 新增：调试模式切分逻辑 ===
    if Config.DEBUG_MODE:
        print(f"\n[WARNING] DEBUG MODE ON: Using only {Config.DEBUG_SUBSET_SIZE} images!")
        # 创建索引 [0, 1, 2, ... 127]
        indices = list(range(Config.DEBUG_SUBSET_SIZE))

        # 强制切分数据集
        train_ds = Subset(train_ds, indices)
        # 测试集也切分一下，方便快速测 gF
        test_ds = Subset(test_ds, indices)
    # ============================



    # 注意：这里我们严谨一点，可以从 train_ds 里切分 validation
    # 但为了简化，这里只返回 train 和 test (后者用于测 gF)
        # Windows/过热保护：强制单进程
    train_loader = DataLoader(
            train_ds,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )

    test_loader = DataLoader(
            test_ds,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

    return train_loader, test_loader


def get_noise_loader(num_samples=500):
    """
    生成高斯噪声数据 (静息态)
    """
    # 均值0，方差1的标准正态分布
    noise_data = torch.randn(num_samples, 3, Config.IMG_SIZE, Config.IMG_SIZE)
    ds = TensorDataset(noise_data)
    # 不 shuffle，保证每次取的序列顺序一致（虽然全是噪声）
    loader = DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False)
    return loader