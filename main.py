import subprocess
import sys
import os

# 切换到 main.py 所在目录，保证相对路径正确
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. 安装依赖
print("=" * 60)
print("📦 正在安装依赖...")
print("=" * 60)
subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "torch", "torchvision", "tqdm", "matplotlib"
])

# 2. 按顺序运行所有 Python 文件
scripts = [
    "1_get_data.py",
    "2_train.py",
    "3_experiment.py",
    "4_pretrain_vs_random.py",
    "5_se.py",
    "6_se_2.py",
    "7_se_3.py",
]

for script in scripts:
    print("\n" + "=" * 60)
    print(f"🚀 正在运行: {script}")
    print("=" * 60)
    subprocess.check_call([sys.executable, script])

print("\n" + "=" * 60)
print("✅ 全部任务运行完成！")
print("=" * 60)
