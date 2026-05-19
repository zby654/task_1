from torchvision import datasets, transforms, models
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# 强制禁用 GPU，避免报错
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# ====================== 数据增强 ======================
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),  # 随机翻转
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.229, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.229, 0.225])
])

# ====================== 加载数据集 ======================
train_dataset = datasets.Flowers102(root="./data", split="train", download=True, transform=transform_train)
test_dataset = datasets.Flowers102(root="./data", split="test", download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# ====================== 模型 ======================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 102)
device = torch.device("cpu")
model = model.to(device)

# ====================== 优化 ======================
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

# ====================== 训练 10 轮 ======================
print("开始训练...")
for epoch in range(10):
    model.train()
    correct = 0
    total = 0
    pbar = tqdm(train_loader)

    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        pbar.set_description(f"Epoch {epoch+1} Loss: {loss:.3f}")

    train_acc = 100 * correct / total
    print(f"Epoch {epoch+1} 训练准确率: {train_acc:.2f}%")

# ====================== 测试 ======================
print("\n开始测试...")
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_acc = 100 * correct / total
print(f"\n🎉 最终测试准确率: {test_acc:.2f}%")