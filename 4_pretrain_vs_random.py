# 预训练 vs 随机初始化 对比实验
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# 固定配置
device = torch.device("cpu")
batch_size = 8
epochs = 10
lr = 0.001

# 数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.229, 0.225])
])

# 加载本地数据集
train_dataset = datasets.Flowers102(root="./data", split="train", transform=transform)
test_dataset = datasets.Flowers102(root="./data", split="test", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

def train_and_evaluate(model, name):
    print(f"\n===== 训练 {name} 模型 =====")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    # 训练
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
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
    print(f"{name} 模型测试准确率: {acc:.2f}%")
    return acc

# 1. 预训练模型（你的Baseline）
model_pretrain = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model_pretrain.fc = nn.Linear(model_pretrain.fc.in_features, 102)
acc_pretrain = train_and_evaluate(model_pretrain, "预训练")

# 2. 随机初始化模型（从零开始）
model_random = models.resnet18(weights=None)  # 关键：不加载预训练权重，参数随机
model_random.fc = nn.Linear(model_random.fc.in_features, 102)
acc_random = train_and_evaluate(model_random, "随机初始化")

# 输出对比结果
print("\n===== 最终对比结果 =====")
print(f"预训练模型准确率: {acc_pretrain:.2f}%")
print(f"随机初始化模型准确率: {acc_random:.2f}%")
print(f"预训练带来的提升: {acc_pretrain - acc_random:.2f}%")