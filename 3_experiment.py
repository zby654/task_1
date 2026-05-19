import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 只用CPU

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# ===================== 固定配置 =====================
device = torch.device("cpu")
batch_size = 8

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.229, 0.225])
])

train_dataset = datasets.Flowers102(root="./data", split="train", transform=transform)
test_dataset = datasets.Flowers102(root="./data", split="test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

lrs = [0.01, 0.005,0.001]
epochs_list = [2, 4, 6, 8, 10]

# 保存结果：key = lr, value = [acc2, acc4, acc6, acc8, acc10]
results = {lr: [] for lr in lrs}

# ===================== 训练 + 测试函数 =====================
def run_one_train(lr, epochs):
    # 每次新建模型（保证实验公平）
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 102)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    # 训练
    model.train()
    for epoch in range(epochs):
        pbar = tqdm(train_loader, desc=f"LR={lr} Epoch {epoch+1}/{epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # 测试
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            pred = torch.max(outputs, 1)[1]
            correct += (pred == labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    return acc

# ===================== 跑所有实验 =====================
print("\n===== 开始超参数对比实验 =====")
for lr in lrs:
    print(f"\n------------------------")
    print(f"当前学习率: {lr}")
    print(f"------------------------")
    for e in epochs_list:
        acc = run_one_train(lr, e)
        results[lr].append(acc)
        print(f"轮数 {e} → 测试准确率: {acc:.2f}%")

# ===================== 输出表格 =====================
print("\n\n" + "="*60)
print("           🔥 超参数实验结果汇总表 🔥")
print("="*60)
print(f"{'学习率':<8} {'轮数2':<10} {'轮数4':<10} {'轮数6':<10} {'轮数8':<10} {'轮数10':<10}")
print("-"*60)
for lr in lrs:
    accs = results[lr]
    print(f"{lr:<8} {accs[0]:<10.2f} {accs[1]:<10.2f} {accs[2]:<10.2f} {accs[3]:<10.2f} {accs[4]:<10.2f}")
print("="*60)

# ===================== 画图 =====================
plt.figure(figsize=(10, 5))
for lr in lrs:
    plt.plot(epochs_list, results[lr], marker='o', linewidth=2, label=f"LR={lr}")

plt.title("Learning Rate vs Epochs - Test Accuracy", fontsize=12)
plt.xlabel("Epochs", fontsize=12)
plt.ylabel("Test Accuracy (%)", fontsize=12)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_plot.png")
plt.show()