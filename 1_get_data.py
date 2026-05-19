# 测试：加载花卉数据集 + ResNet18 模型
from torchvision import datasets, transforms, models
import torch

# ====================== 1. 定义图像预处理 ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.229, 0.225])
])

# ====================== 2. 加载花卉数据集（自动下载） ======================
print("正在加载/下载花卉数据集...")

# 训练集
train_dataset = datasets.Flowers102(
    root="./data",
    split="train",
    download=True,
    transform=transform
)

# 测试集
test_dataset = datasets.Flowers102(
    root="./data",
    split="test",
    download=True,
    transform=transform
)

print(f"训练集数量：{len(train_dataset)}")
print(f"测试集数量：{len(test_dataset)}")
print("✅ 数据集加载成功！")

# ====================== 3. 加载 ResNet18 预训练模型 ======================
print("\n正在加载 ResNet18 预训练模型...")
model = models.resnet18(pretrained=True)

# 查看原始输出（1000类）
print("原始模型输出类别：", model.fc.out_features)

# ====================== 4. 把输出改成 102 类 ======================
model.fc = torch.nn.Linear(model.fc.in_features, 102)
print("✅ 修改后输出类别：", model.fc.out_features)

# ====================== 5. 检查 GPU ======================
if torch.cuda.is_available():
    model = model.cuda()
    print("\n✅ GPU 可用，模型已移到 GPU")
else:
    print("\n⚠️  使用 CPU")

print("\n🎉 全部加载成功！可以开始训练了！")