#!/usr/bin/env python3
"""
YOLO11 Construction Elements Segmentation Training Script
施工场景建筑结构元素分割模型训练脚本
"""

import os
import sys
import argparse
import yaml
from pathlib import Path
import torch
import torch.nn as nn
from ultralytics import YOLO
import logging
from datetime import datetime
import wandb
import numpy as np
from typing import Dict, Any, Optional

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class ConstructionSegmentationTrainer:
    """施工场景分割模型训练器"""
    
    def __init__(self, config_path: str, model_size: str = 'n'):
        """
        初始化训练器
        
        Args:
            config_path: 数据集配置文件路径
            model_size: 模型大小 ('n', 's', 'm', 'l', 'x')
        """
        self.config_path = config_path
        self.model_size = model_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 设置输出目录
        self.output_dir = Path(f'runs/segment/construction_yolo11{model_size}_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"初始化训练器 - 设备: {self.device}, 模型大小: {model_size}")
        logger.info(f"输出目录: {self.output_dir}")
    
    def setup_model(self, pretrained: bool = True) -> YOLO:
        """
        设置YOLO11分割模型
        
        Args:
            pretrained: 是否使用预训练权重
        
        Returns:
            YOLO模型实例
        """
        # YOLO11分割模型配置
        model_configs = {
            'n': 'yolo11n-seg.pt',
            's': 'yolo11s-seg.pt', 
            'm': 'yolo11m-seg.pt',
            'l': 'yolo11l-seg.pt',
            'x': 'yolo11x-seg.pt'
        }
        
        model_path = model_configs.get(self.model_size, 'yolo11n-seg.pt')
        
        if pretrained:
            logger.info(f"加载预训练模型: {model_path}")
            model = YOLO(model_path)
        else:
            # 从头开始训练
            yaml_configs = {
                'n': 'yolo11n-seg.yaml',
                's': 'yolo11s-seg.yaml',
                'm': 'yolo11m-seg.yaml', 
                'l': 'yolo11l-seg.yaml',
                'x': 'yolo11x-seg.yaml'
            }
            config_path = yaml_configs.get(self.model_size, 'yolo11n-seg.yaml')
            logger.info(f"从配置文件创建模型: {config_path}")
            model = YOLO(config_path)
        
        return model
    
    def validate_dataset(self) -> bool:
        """
        验证数据集结构和完整性
        
        Returns:
            bool: 数据集是否有效
        """
        dataset_path = Path(self.config['path'])
        
        # 检查必要的目录结构
        required_dirs = [
            dataset_path / 'images' / 'train',
            dataset_path / 'images' / 'val',
            dataset_path / 'labels' / 'train',
            dataset_path / 'labels' / 'val'
        ]
        
        for dir_path in required_dirs:
            if not dir_path.exists():
                logger.error(f"缺少必要目录: {dir_path}")
                return False
            
            # 检查目录是否为空
            if not any(dir_path.iterdir()):
                logger.warning(f"目录为空: {dir_path}")
        
        # 检查图像和标签文件数量是否匹配
        train_images = list((dataset_path / 'images' / 'train').glob('*'))
        train_labels = list((dataset_path / 'labels' / 'train').glob('*.txt'))
        val_images = list((dataset_path / 'images' / 'val').glob('*'))
        val_labels = list((dataset_path / 'labels' / 'val').glob('*.txt'))
        
        logger.info(f"训练集: {len(train_images)} 图像, {len(train_labels)} 标签")
        logger.info(f"验证集: {len(val_images)} 图像, {len(val_labels)} 标签")
        
        if len(train_images) == 0 or len(val_images) == 0:
            logger.error("训练集或验证集为空")
            return False
        
        return True
    
    def setup_training_params(self) -> Dict[str, Any]:
        """
        设置训练参数
        
        Returns:
            Dict: 训练参数字典
        """
        params = {
            # 基础参数
            'data': self.config_path,
            'epochs': 300,
            'patience': 50,
            'batch': 16,
            'imgsz': 640,
            'save': True,
            'save_period': 10,
            'cache': False,
            'device': self.device,
            'workers': 8,
            'project': 'runs/segment',
            'name': f'construction_yolo11{self.model_size}',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'AdamW',
            'verbose': True,
            'seed': 42,
            'deterministic': True,
            'single_cls': False,
            'rect': False,
            'cos_lr': True,
            'close_mosaic': 10,
            'resume': False,
            'amp': True,  # 自动混合精度
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            
            # 学习率相关
            'lr0': 0.01,  # 初始学习率
            'lrf': 0.01,  # 最终学习率因子
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            
            # 数据增强参数
            'hsv_h': 0.015,
            'hsv_s': 0.7, 
            'hsv_v': 0.4,
            'degrees': 0.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.0,
            'copy_paste': 0.0,
            
            # 分割特定参数
            'overlap_mask': True,
            'mask_ratio': 4,
            
            # 损失函数权重
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'pose': 12.0,
            'kobj': 2.0,
            'label_smoothing': 0.0,
            
            # NMS参数
            'nms': True,
            'agnostic_nms': False,
            'multi_label': False,
            'max_det': 300,
            
            # 验证参数
            'val': True,
            'split': 'val',
            'save_json': False,
            'save_hybrid': False,
            'conf': 0.001,
            'iou': 0.6,
            'plots': True
        }
        
        return params
    
    def train(self, **kwargs) -> None:
        """
        开始训练模型
        
        Args:
            **kwargs: 额外的训练参数
        """
        logger.info("开始训练YOLO11分割模型...")
        
        # 验证数据集
        if not self.validate_dataset():
            logger.error("数据集验证失败，停止训练")
            return
        
        # 设置模型
        model = self.setup_model(pretrained=True)
        
        # 获取训练参数
        train_params = self.setup_training_params()
        train_params.update(kwargs)  # 更新额外参数
        
        # 保存训练配置
        config_save_path = self.output_dir / 'train_config.yaml'
        with open(config_save_path, 'w', encoding='utf-8') as f:
            yaml.dump(train_params, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"训练配置已保存到: {config_save_path}")
        logger.info(f"主要训练参数:")
        logger.info(f"  - 批次大小: {train_params['batch']}")
        logger.info(f"  - 图像尺寸: {train_params['imgsz']}")
        logger.info(f"  - 训练轮数: {train_params['epochs']}")
        logger.info(f"  - 初始学习率: {train_params['lr0']}")
        logger.info(f"  - 优化器: {train_params['optimizer']}")
        
        try:
            # 开始训练
            results = model.train(**train_params)
            
            logger.info("训练完成!")
            logger.info(f"最佳模型保存路径: {model.trainer.best}")
            logger.info(f"最后模型保存路径: {model.trainer.last}")
            
            # 保存训练结果摘要
            self.save_training_summary(results)
            
        except Exception as e:
            logger.error(f"训练过程中出现错误: {str(e)}")
            raise
    
    def save_training_summary(self, results) -> None:
        """
        保存训练结果摘要
        
        Args:
            results: 训练结果
        """
        summary = {
            'model_size': self.model_size,
            'device': str(self.device),
            'dataset_config': self.config_path,
            'output_directory': str(self.output_dir),
            'training_completed': datetime.now().isoformat(),
            'results': str(results) if results else "Training completed"
        }
        
        summary_path = self.output_dir / 'training_summary.yaml'
        with open(summary_path, 'w', encoding='utf-8') as f:
            yaml.dump(summary, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"训练摘要已保存到: {summary_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLO11 Construction Elements Segmentation Training')
    parser.add_argument('--config', type=str, default='config/dataset.yaml',
                       help='数据集配置文件路径')
    parser.add_argument('--model-size', type=str, default='n', 
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='模型大小')
    parser.add_argument('--epochs', type=int, default=300,
                       help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='批次大小')
    parser.add_argument('--img-size', type=int, default=640,
                       help='图像尺寸')
    parser.add_argument('--lr0', type=float, default=0.01,
                       help='初始学习率')
    parser.add_argument('--device', type=str, default='',
                       help='训练设备 (空字符串表示自动选择)')
    parser.add_argument('--workers', type=int, default=8,
                       help='数据加载器工作进程数')
    parser.add_argument('--wandb', action='store_true',
                       help='使用Weights & Biases记录训练过程')
    
    args = parser.parse_args()
    
    # 检查配置文件是否存在
    if not os.path.exists(args.config):
        logger.error(f"配置文件不存在: {args.config}")
        sys.exit(1)
    
    # 初始化训练器
    trainer = ConstructionSegmentationTrainer(
        config_path=args.config,
        model_size=args.model_size
    )
    
    # 准备训练参数
    train_kwargs = {
        'epochs': args.epochs,
        'batch': args.batch_size,
        'imgsz': args.img_size,
        'lr0': args.lr0,
        'workers': args.workers
    }
    
    if args.device:
        train_kwargs['device'] = args.device
    
    # 设置W&B
    if args.wandb:
        train_kwargs['wandb'] = True
        logger.info("启用Weights & Biases日志记录")
    
    # 开始训练
    try:
        trainer.train(**train_kwargs)
    except KeyboardInterrupt:
        logger.info("训练被用户中断")
    except Exception as e:
        logger.error(f"训练失败: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()