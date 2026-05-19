# 带 SE 注意力模块的 ResNet18 花卉分类
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm


# ===================== 1. 定义 SE 模块 =====================
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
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


# ===================== 2. 改造 ResNet18，插入 SE 模块 =====================
def se_resnet18(num_classes=102, pretrained=True):
    # 加载预训练的 ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

    # 给每个 BasicBlock 后面插入 SE 模块
    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        layer = getattr(model, layer_name)
        for block in layer:
            block.se = SEBlock(block.conv2.out_channels)

            # 修改 block 的 forward 函数，加入 SE
            def se_forward(self, x):
                identity = x
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.conv2(out)
                out = self.bn2(out)
                out = self.se(out)  # 加入 SE 注意力
                if self.downsample is not None:
                    identity = self.downsample(x)
                out += identity
                out = self.relu(out)
                return out

            bound_method = se_forward.__get__(block, block.__class__)
            setattr(block, 'forward', bound_method)

    # 修改输出层
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ===================== 3. 训练与测试配置 =====================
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
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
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


# ===================== 4. 对比 Baseline 和 SE-ResNet18 =====================
if __name__ == "__main__":
    # Baseline 模型（原始 ResNet18）
    baseline_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    baseline_model.fc = nn.Linear(baseline_model.fc.in_features, 102)
    baseline_acc = train_and_evaluate(baseline_model, "Baseline ResNet18")

    # SE 注意力模型
    se_model = se_resnet18(num_classes=102, pretrained=True)
    se_acc = train_and_evaluate(se_model, "SE-ResNet18")

    # 输出对比结果
    print("\n===== 最终对比结果 =====")
    print(f"Baseline ResNet18 准确率: {baseline_acc:.2f}%")
    print(f"SE-ResNet18 准确率: {se_acc:.2f}%")
    print(f"注意力机制带来的提升: {se_acc - baseline_acc:.2f}%")