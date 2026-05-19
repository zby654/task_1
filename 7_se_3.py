# 完全使用 SGD 对比：Baseline ResNet18 和 SE-ResNet18
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# ===================== 固定使用 SGD 的超参数 =====================
EPOCHS = 10
LR = 0.01
MOMENTUM = 0.9
BATCH_SIZE = 8
DEVICE = torch.device("cpu")

# ===================== 数据预处理 =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.229, 0.225])
])

train_dataset = datasets.Flowers102(root="./data", split="train", transform=transform)
test_dataset = datasets.Flowers102(root="./data", split="test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ===================== SE 注意力模块 =====================
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# ===================== 搭建 SE-ResNet18 =====================
def make_se_resnet18(pretrained=True):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

    def new_forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)

    for layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for block in layer:
            block.se = SEBlock(block.conv2.out_channels)
            block.forward = new_forward.__get__(block, block.__class__)

    model.fc = nn.Linear(model.fc.in_features, 102)
    return model

# ===================== 训练 + 测试（全部使用 SGD） =====================
def run(model, name):
    print(f"\n===== 训练：{name} =====")
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # ✅ 全部使用 SGD
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    for epoch in range(EPOCHS):
        model.train()
        for img, lab in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            img, lab = img.to(DEVICE), lab.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(img), lab)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for img, lab in test_loader:
            img, lab = img.to(DEVICE), lab.to(DEVICE)
            correct += (model(img).argmax(1) == lab).sum().item()
            total += lab.size(0)
    acc = 100 * correct / total
    print(f"【{name}】测试准确率：{acc:.2f}%")
    return acc

# ===================== 运行对比 =====================
if __name__ == "__main__":
    # 1. Baseline 无注意力
    model_baseline = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model_baseline.fc = nn.Linear(model_baseline.fc.in_features, 102)
    acc_baseline = run(model_baseline, "Baseline 无SE")

    # 2. SE 有注意力
    model_se = make_se_resnet18(pretrained=True)
    acc_se = run(model_se, "SE-ResNet18 有SE")

    # 输出表格
    print("\n" + "="*50)
    print("           SGD 训练对比结果")
    print("="*50)
    print(f"{'模型':<18} {'准确率':<10}")
    print(f"{'Baseline':<18} {acc_baseline:<10.2f}%")
    print(f"{'SE-ResNet18':<18} {acc_se:<10.2f}%")
    print(f"{'提升':<18} {acc_se - acc_baseline:<10.2f}%")
    print("="*50)