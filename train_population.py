# train_population.py
import os
import torch
import time
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Current Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from config import Config
from models import get_model
from dataset import get_cifar_loaders


def train_one_model(model_id):
    print(f"--- Training Subject (Model) {model_id}/{Config.NUM_MODELS} ---")

    # 设置不同的随机种子，制造“个体差异”
    seed = 42 + model_id
    torch.manual_seed(seed)

    train_loader, test_loader = get_cifar_loaders()
    model = get_model(seed).to(Config.DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.EPOCHS)

    for epoch in range(Config.EPOCHS):
        model.train()

        pbar = tqdm(train_loader, desc=f"Subj {model_id} Epoch {epoch + 1}/{Config.EPOCHS}", leave=False)

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(Config.DEVICE), labels.to(Config.DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})


        scheduler.step()

    # 训练结束后，评估“流体智力” (gF) = 测试集准确率
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(Config.DEVICE), labels.to(Config.DEVICE)
            outputs = model(imgs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Model {model_id} finished. Test Accuracy (gF): {acc:.2f}%")

    # 保存模型和成绩
    os.makedirs(Config.MODEL_SAVE_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(Config.MODEL_SAVE_DIR, f"model_{model_id}.pth"))
    return acc


if __name__ == "__main__":
    accuracies = []
    # 如果显存够大，可以并行，这里写的是串行
    for i in range(Config.NUM_MODELS):
        acc = train_one_model(i)
        accuracies.append(acc)

    # 保存所有“被试”的智力分数
    os.makedirs(Config.RESULT_SAVE_DIR, exist_ok=True)
    np.save(os.path.join(Config.RESULT_SAVE_DIR, "gF_scores.npy"), np.array(accuracies))