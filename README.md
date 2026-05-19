# 迁移学习与注意力机制实验

基于 ResNet18 和 Oxford Flowers102 数据集的深度学习实验项目，探索**迁移学习**和**挤压激励（Squeeze-and-Excitation）注意力机制**在图像分类中的效果。

## 项目结构

```
task_1/
├── main.py                    # 一键运行所有实验
├── requirements.txt           # 项目依赖
├── 1_get_data.py              # 数据加载与模型准备
├── 2_train.py                 # 基础训练（ResNet18 + SGD）
├── 3_experiment.py            # 超参数对比实验（学习率 × 训练轮数）
├── 4_pretrain_vs_random.py    # 预训练 vs 随机初始化对比
├── 5_se.py                    # SE-ResNet18（SGD, lr=0.001, 10 epoch）
├── 6_se_2.py                  # SE-ResNet18（Adam, lr=0.0005, 15 epoch）
├── 7_se_3.py                  # SE-ResNet18（SGD, lr=0.01, 10 epoch）
└── README.md
```

## 实验流程

| 步骤 | 脚本 | 内容 |
|------|------|------|
| 1 | `1_get_data.py` | 下载 Flowers102 数据集，加载 ImageNet 预训练的 ResNet18，替换全连接层为 102 分类输出 |
| 2 | `2_train.py` | 使用 SGD 训练 ResNet18 10 个 epoch，建立分类基准 |
| 3 | `3_experiment.py` | 网格搜索最佳超参数组合（学习率 × epoch 数），生成 `accuracy_plot.png` |
| 4 | `4_pretrain_vs_random.py` | 消融实验：量化 ImageNet 预训练权重相比随机初始化的提升 |
| 5 | `5_se.py` | 在 ResNet18 的 BasicBlock 中注入 SE 注意力模块，对比基线效果 |
| 6 | `6_se_2.py` | SE 实验变体，改用 Adam 优化器、更小的学习率和更多的 epoch |
| 7 | `7_se_3.py` | SE 实验变体，改用 SGD + lr=0.01 + 10 epoch，与步骤 2 基线进行公平对比 |

## 环境要求

- Python 3.8+
- PyTorch
- Torchvision
- tqdm
- Matplotlib

## 快速开始

```bash
# 安装依赖并运行所有实验
python main.py

# 或手动安装后逐步运行
pip install -r requirements.txt
python 1_get_data.py
python 2_train.py
# ...
```

首次运行时，Torchvision 会自动下载 Flowers102 数据集（保存在 `./data/` 目录）以及 ResNet18 预训练权重。所有实验均使用 **CPU** 执行。

## 关键技术点

- **骨干网络**：ResNet18（Torchvision 实现）
- **数据集**：Oxford Flowers102（102 类花卉，训练集约 1020 张，测试集约 6149 张）
- **注意力模块**：Squeeze-and-Excitation Block —— 通过全局平均池化 → FC → ReLU → FC → Sigmoid 产生通道级权重，重新校准特征图
- **猴子补丁注入**：SE 模块通过运行时替换 `BasicBlock.forward` 方法注入，无需修改 Torchvision 源码

## 预期结果

- 迁移学习（ImageNet 预训练）相比随机初始化有显著提升
- SE 注意力模块在相同训练配置下可进一步提升分类准确率
- 超参数（学习率、epoch 数、优化器选择）对最终结果有明显影响
