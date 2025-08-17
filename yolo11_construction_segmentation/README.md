# YOLO11 施工场景建筑结构元素分割

这是一个基于YOLO11的施工场景建筑结构元素分割项目，专门用于识别和分割施工现场中的各种建筑结构元素。

## 🚀 项目特点

- **先进的分割模型**: 基于最新的YOLO11分割架构
- **专业的施工场景**: 专门针对建筑施工场景优化
- **完整的训练流程**: 包含数据预处理、训练、验证和推理的完整流程
- **丰富的类别支持**: 支持12种常见建筑结构元素的分割
- **灵活的配置**: 支持多种模型尺寸和训练参数配置

## 📋 支持的建筑结构元素类别

1. **混凝土柱** (concrete_column)
2. **钢梁** (steel_beam) 
3. **混凝土板** (concrete_slab)
4. **砖墙** (brick_wall)
5. **钢架** (steel_frame)
6. **混凝土梁** (concrete_beam)
7. **钢筋** (reinforcement_bar)
8. **模板** (formwork)
9. **脚手架** (scaffolding)
10. **起重机** (crane)
11. **挖掘机** (excavator)
12. **施工车辆** (construction_vehicle)

## 🛠️ 安装和环境配置

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd yolo11_construction_segmentation
```

### 2. 创建虚拟环境

```bash
# 使用conda
conda create -n yolo11_construction python=3.9
conda activate yolo11_construction

# 或使用venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. GPU支持（可选但推荐）

如果你有NVIDIA GPU，请根据你的CUDA版本安装对应的PyTorch：

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 📁 项目结构

```
yolo11_construction_segmentation/
├── config/
│   └── dataset.yaml          # 数据集配置文件
├── datasets/                 # 数据集目录
│   └── construction_elements/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── labels/
│           ├── train/
│           ├── val/
│           └── test/
├── runs/                     # 训练和推理结果
├── train.py                  # 训练脚本
├── inference.py              # 推理脚本
├── data_utils.py            # 数据处理工具
├── requirements.txt          # 依赖文件
└── README.md                # 项目说明
```

## 📊 数据准备

### 1. 数据集格式

项目使用YOLO格式的分割标注：

- **图像**: 支持 `.jpg`, `.jpeg`, `.png`, `.bmp` 格式
- **标签**: 每张图像对应一个 `.txt` 文件，格式为：
  ```
  class_id x1 y1 x2 y2 x3 y3 ... xn yn
  ```
  其中坐标值为归一化坐标 (0-1)

### 2. 创建数据集结构

```bash
python data_utils.py --action create_structure --dataset-path ./datasets/construction_elements
```

### 3. 数据集分割

如果你的数据都在一个目录中，可以自动分割：

```bash
python data_utils.py --action split --dataset-path ./datasets/construction_elements --split-ratios 0.7 0.2 0.1
```

### 4. 数据验证和分析

```bash
# 验证标签格式
python data_utils.py --action validate --dataset-path ./datasets/construction_elements --config-path ./config/dataset.yaml

# 分析数据集统计信息
python data_utils.py --action analyze --dataset-path ./datasets/construction_elements --config-path ./config/dataset.yaml

# 可视化数据样本
python data_utils.py --action visualize --dataset-path ./datasets/construction_elements --config-path ./config/dataset.yaml
```

## 🏃 训练模型

### 1. 基础训练

```bash
python train.py --config config/dataset.yaml --model-size n --epochs 300
```

### 2. 高级训练选项

```bash
python train.py \
    --config config/dataset.yaml \
    --model-size s \
    --epochs 300 \
    --batch-size 16 \
    --img-size 640 \
    --lr0 0.01 \
    --device 0 \
    --workers 8 \
    --wandb
```

### 3. 模型尺寸选择

- `n`: Nano (最快，最小)
- `s`: Small
- `m`: Medium  
- `l`: Large
- `x`: Extra Large (最准确，最大)

### 4. 训练参数说明

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `--epochs` | 300 | 训练轮数 |
| `--batch-size` | 16 | 批次大小 |
| `--img-size` | 640 | 输入图像尺寸 |
| `--lr0` | 0.01 | 初始学习率 |
| `--device` | auto | 训练设备 |
| `--workers` | 8 | 数据加载器进程数 |
| `--wandb` | False | 启用W&B日志记录 |

## 🔍 推理和评估

### 1. 单张图像推理

```bash
python inference.py --model runs/segment/construction_yolo11n/weights/best.pt --source path/to/image.jpg --save-vis
```

### 2. 批量图像推理

```bash
python inference.py --model runs/segment/construction_yolo11n/weights/best.pt --source path/to/images/ --batch-size 4
```

### 3. 模型评估

```bash
python inference.py --model runs/segment/construction_yolo11n/weights/best.pt --config config/dataset.yaml --source ./datasets/construction_elements --eval --eval-split val
```

### 4. 推理参数说明

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `--conf` | 0.25 | 置信度阈值 |
| `--iou` | 0.45 | IoU阈值 |
| `--batch-size` | 1 | 批次大小 |
| `--save-vis` | False | 保存可视化结果 |

## 📈 训练监控

### 1. TensorBoard

```bash
tensorboard --logdir runs/segment
```

### 2. Weights & Biases

训练时添加 `--wandb` 参数启用W&B日志记录。

## 🎯 性能优化建议

### 1. 硬件建议

- **GPU**: NVIDIA RTX 3080或更高
- **内存**: 至少16GB RAM
- **存储**: SSD存储用于数据集

### 2. 训练优化

- 使用混合精度训练 (AMP) 加速训练
- 根据GPU内存调整批次大小
- 使用多GPU训练处理大数据集

### 3. 数据增强

项目已包含以下数据增强：
- Mosaic拼接
- MixUp混合
- HSV颜色空间变换
- 几何变换（旋转、缩放、翻转）

## 🐛 常见问题

### Q1: 训练时显存不足怎么办？

**A**: 
- 减小批次大小 (`--batch-size`)
- 减小输入图像尺寸 (`--img-size`)
- 使用更小的模型 (`--model-size n`)

### Q2: 训练速度太慢？

**A**:
- 启用混合精度训练 (默认启用)
- 增加数据加载器进程数 (`--workers`)
- 使用更快的存储设备 (SSD)

### Q3: 模型精度不够高？

**A**:
- 使用更大的模型 (`--model-size l` 或 `x`)
- 增加训练轮数 (`--epochs`)
- 检查数据质量和标注准确性
- 调整学习率和其他超参数

### Q4: 标签格式错误？

**A**:
```bash
# 使用验证工具检查
python data_utils.py --action validate --dataset-path ./datasets/construction_elements
```

## 📝 引用

如果这个项目对你的研究有帮助，请考虑引用：

```bibtex
@software{yolo11_construction_segmentation,
  title={YOLO11 Construction Elements Segmentation},
  author={Your Name},
  year={2024},
  url={https://github.com/your-username/yolo11-construction-segmentation}
}
```

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🤝 贡献

欢迎提交 Pull Request 和 Issue！

## 📞 联系方式

如有问题，请通过以下方式联系：
- 邮箱: your.email@example.com
- GitHub: [@your-username](https://github.com/your-username)

---

**Happy Training! 🚀**