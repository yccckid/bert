#!/bin/bash
# YOLO11 Construction Segmentation Setup Script
# 施工场景建筑结构元素分割项目安装脚本

set -e  # 遇到错误时退出

echo "🚀 开始设置YOLO11施工场景分割项目..."

# 检查Python版本
echo "📋 检查Python版本..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python版本: $python_version"

if ! python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"; then
    echo "❌ 错误: 需要Python 3.8或更高版本"
    exit 1
fi

# 检查是否在虚拟环境中
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "✅ 检测到虚拟环境: $VIRTUAL_ENV"
else
    echo "⚠️  警告: 未检测到虚拟环境，建议使用虚拟环境"
    read -p "是否继续? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "设置已取消"
        exit 1
    fi
fi

# 升级pip
echo "📦 升级pip..."
python3 -m pip install --upgrade pip

# 检查CUDA可用性
echo "🔍 检查CUDA可用性..."
if command -v nvidia-smi &> /dev/null; then
    echo "✅ 检测到NVIDIA GPU"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    
    # 检测CUDA版本
    cuda_version=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+")
    echo "CUDA版本: $cuda_version"
    
    # 根据CUDA版本安装PyTorch
    if [[ "$cuda_version" == "11.8" ]]; then
        echo "🔧 安装CUDA 11.8版本的PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    elif [[ "$cuda_version" == "12."* ]]; then
        echo "🔧 安装CUDA 12.1版本的PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
        echo "⚠️  未识别的CUDA版本，安装CPU版本的PyTorch"
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
else
    echo "ℹ️  未检测到NVIDIA GPU，安装CPU版本的PyTorch"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# 安装项目依赖
echo "📦 安装项目依赖..."
pip install -r requirements.txt

# 验证关键包安装
echo "✅ 验证关键包安装..."
python3 -c "
import torch
import torchvision
import ultralytics
import cv2
import numpy as np
import yaml
print('✅ 所有关键包安装成功!')
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU设备数量: {torch.cuda.device_count()}')
    print(f'当前GPU: {torch.cuda.get_device_name(0)}')
"

# 创建必要的目录结构
echo "📁 创建项目目录结构..."
mkdir -p datasets/construction_elements/{images,labels}/{train,val,test}
mkdir -p runs/{segment,predict,val}
mkdir -p logs
mkdir -p weights

# 下载预训练权重（可选）
echo "⬇️  下载YOLO11预训练权重..."
if [ ! -f "weights/yolo11n-seg.pt" ]; then
    echo "下载YOLO11n分割模型权重..."
    wget -O weights/yolo11n-seg.pt https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo11n-seg.pt
fi

if [ ! -f "weights/yolo11s-seg.pt" ]; then
    echo "下载YOLO11s分割模型权重..."
    wget -O weights/yolo11s-seg.pt https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo11s-seg.pt
fi

# 设置权限
echo "🔐 设置脚本权限..."
chmod +x scripts/*.sh

# 创建示例配置
echo "📝 创建示例数据集..."
python3 -c "
import os
import yaml

# 创建示例图像和标签（用于测试）
os.makedirs('datasets/construction_elements/images/train', exist_ok=True)
os.makedirs('datasets/construction_elements/labels/train', exist_ok=True)

print('✅ 示例数据集结构创建完成')
print('请将您的图像放入 datasets/construction_elements/images/train/')
print('请将对应的标签放入 datasets/construction_elements/labels/train/')
"

# 运行快速测试
echo "🧪 运行快速测试..."
python3 -c "
from ultralytics import YOLO
import torch

print('测试YOLO11模型加载...')
try:
    model = YOLO('yolo11n-seg.pt')
    print('✅ YOLO11模型加载成功')
except Exception as e:
    print(f'❌ 模型加载失败: {e}')

print('测试数据处理工具...')
try:
    import sys
    sys.path.append('.')
    from data_utils import ConstructionDatasetProcessor
    processor = ConstructionDatasetProcessor('./datasets/construction_elements')
    print('✅ 数据处理工具测试成功')
except Exception as e:
    print(f'❌ 数据处理工具测试失败: {e}')
"

echo ""
echo "🎉 YOLO11施工场景分割项目设置完成!"
echo ""
echo "📋 下一步操作:"
echo "1. 将您的数据集放入 datasets/construction_elements/ 目录"
echo "2. 运行数据验证: python data_utils.py --action validate --dataset-path ./datasets/construction_elements"
echo "3. 开始训练: python train.py --config config/dataset.yaml --model-size n"
echo ""
echo "📖 更多信息请查看 README.md"
echo "🚀 祝您训练愉快!"