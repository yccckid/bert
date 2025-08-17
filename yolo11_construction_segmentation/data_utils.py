#!/usr/bin/env python3
"""
数据预处理和验证工具
Data preprocessing and validation utilities for YOLO11 construction segmentation
"""

import os
import cv2
import json
import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import logging
from PIL import Image, ImageDraw
import argparse
from tqdm import tqdm
import shutil

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConstructionDatasetProcessor:
    """施工场景数据集处理器"""
    
    def __init__(self, dataset_path: str, config_path: str = None):
        """
        初始化数据集处理器
        
        Args:
            dataset_path: 数据集根目录路径
            config_path: 配置文件路径
        """
        self.dataset_path = Path(dataset_path)
        self.config_path = config_path
        
        # 加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
                self.class_names = self.config['names']
                self.num_classes = self.config['nc']
        else:
            # 默认类别配置
            self.class_names = {
                0: 'concrete_column', 1: 'steel_beam', 2: 'concrete_slab',
                3: 'brick_wall', 4: 'steel_frame', 5: 'concrete_beam',
                6: 'reinforcement_bar', 7: 'formwork', 8: 'scaffolding',
                9: 'crane', 10: 'excavator', 11: 'construction_vehicle'
            }
            self.num_classes = len(self.class_names)
        
        logger.info(f"数据集路径: {self.dataset_path}")
        logger.info(f"类别数量: {self.num_classes}")
    
    def validate_dataset_structure(self) -> bool:
        """
        验证数据集目录结构
        
        Returns:
            bool: 结构是否正确
        """
        logger.info("验证数据集结构...")
        
        # 必需的目录结构
        required_dirs = [
            'images/train', 'images/val', 'images/test',
            'labels/train', 'labels/val', 'labels/test'
        ]
        
        missing_dirs = []
        for dir_name in required_dirs:
            dir_path = self.dataset_path / dir_name
            if not dir_path.exists():
                missing_dirs.append(dir_name)
        
        if missing_dirs:
            logger.warning(f"缺少以下目录: {missing_dirs}")
            return False
        
        logger.info("数据集结构验证通过")
        return True
    
    def create_dataset_structure(self) -> None:
        """创建标准的数据集目录结构"""
        logger.info("创建数据集目录结构...")
        
        dirs_to_create = [
            'images/train', 'images/val', 'images/test',
            'labels/train', 'labels/val', 'labels/test'
        ]
        
        for dir_name in dirs_to_create:
            dir_path = self.dataset_path / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"创建目录: {dir_path}")
    
    def analyze_dataset_statistics(self) -> Dict[str, Any]:
        """
        分析数据集统计信息
        
        Returns:
            Dict: 统计信息字典
        """
        logger.info("分析数据集统计信息...")
        
        stats = {
            'splits': {},
            'class_distribution': defaultdict(int),
            'image_sizes': [],
            'annotation_counts': [],
            'total_images': 0,
            'total_annotations': 0
        }
        
        splits = ['train', 'val', 'test']
        
        for split in splits:
            images_dir = self.dataset_path / 'images' / split
            labels_dir = self.dataset_path / 'labels' / split
            
            if not images_dir.exists() or not labels_dir.exists():
                continue
            
            # 统计图像文件
            image_files = list(images_dir.glob('*'))
            image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
            
            # 统计标签文件
            label_files = list(labels_dir.glob('*.txt'))
            
            stats['splits'][split] = {
                'images': len(image_files),
                'labels': len(label_files),
                'class_counts': defaultdict(int)
            }
            
            # 分析每个标签文件
            for label_file in tqdm(label_files, desc=f"分析{split}集标签"):
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    annotation_count = len(lines)
                    stats['annotation_counts'].append(annotation_count)
                    stats['total_annotations'] += annotation_count
                    
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:  # 至少包含类别和4个坐标点
                            class_id = int(parts[0])
                            stats['class_distribution'][class_id] += 1
                            stats['splits'][split]['class_counts'][class_id] += 1
                
                except Exception as e:
                    logger.warning(f"读取标签文件失败 {label_file}: {e}")
            
            # 分析图像尺寸
            sample_images = image_files[:100]  # 采样前100张图像
            for img_file in tqdm(sample_images, desc=f"分析{split}集图像尺寸"):
                try:
                    img = Image.open(img_file)
                    stats['image_sizes'].append(img.size)
                except Exception as e:
                    logger.warning(f"读取图像失败 {img_file}: {e}")
            
            stats['total_images'] += len(image_files)
        
        # 计算统计摘要
        if stats['image_sizes']:
            widths, heights = zip(*stats['image_sizes'])
            stats['image_size_stats'] = {
                'mean_width': np.mean(widths),
                'mean_height': np.mean(heights),
                'min_width': np.min(widths),
                'max_width': np.max(widths),
                'min_height': np.min(heights),
                'max_height': np.max(heights)
            }
        
        if stats['annotation_counts']:
            stats['annotation_stats'] = {
                'mean_annotations_per_image': np.mean(stats['annotation_counts']),
                'median_annotations_per_image': np.median(stats['annotation_counts']),
                'min_annotations_per_image': np.min(stats['annotation_counts']),
                'max_annotations_per_image': np.max(stats['annotation_counts'])
            }
        
        return stats
    
    def visualize_dataset_statistics(self, stats: Dict[str, Any], save_path: str = None) -> None:
        """
        可视化数据集统计信息
        
        Args:
            stats: 统计信息字典
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Construction Dataset Statistics', fontsize=16)
        
        # 1. 类别分布
        if stats['class_distribution']:
            class_ids = list(stats['class_distribution'].keys())
            class_counts = list(stats['class_distribution'].values())
            class_labels = [self.class_names.get(i, f'Class_{i}') for i in class_ids]
            
            axes[0, 0].bar(range(len(class_ids)), class_counts)
            axes[0, 0].set_xlabel('Classes')
            axes[0, 0].set_ylabel('Count')
            axes[0, 0].set_title('Class Distribution')
            axes[0, 0].set_xticks(range(len(class_ids)))
            axes[0, 0].set_xticklabels(class_labels, rotation=45, ha='right')
        
        # 2. 数据集分割统计
        splits_data = []
        split_names = []
        for split, data in stats['splits'].items():
            splits_data.append(data['images'])
            split_names.append(split)
        
        if splits_data:
            axes[0, 1].pie(splits_data, labels=split_names, autopct='%1.1f%%')
            axes[0, 1].set_title('Dataset Split Distribution')
        
        # 3. 每张图像的标注数量分布
        if stats['annotation_counts']:
            axes[1, 0].hist(stats['annotation_counts'], bins=30, alpha=0.7)
            axes[1, 0].set_xlabel('Annotations per Image')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Annotations per Image Distribution')
        
        # 4. 图像尺寸分布
        if stats['image_sizes']:
            widths, heights = zip(*stats['image_sizes'])
            axes[1, 1].scatter(widths, heights, alpha=0.5)
            axes[1, 1].set_xlabel('Width')
            axes[1, 1].set_ylabel('Height')
            axes[1, 1].set_title('Image Size Distribution')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"统计图表已保存到: {save_path}")
        
        plt.show()
    
    def check_label_format(self, label_file: Path) -> bool:
        """
        检查标签文件格式是否正确
        
        Args:
            label_file: 标签文件路径
        
        Returns:
            bool: 格式是否正确
        """
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            for line_num, line in enumerate(lines, 1):
                parts = line.strip().split()
                
                if len(parts) < 5:
                    logger.warning(f"{label_file}:{line_num} - 格式错误: 字段数量不足")
                    return False
                
                # 检查类别ID
                try:
                    class_id = int(parts[0])
                    if class_id < 0 or class_id >= self.num_classes:
                        logger.warning(f"{label_file}:{line_num} - 类别ID超出范围: {class_id}")
                        return False
                except ValueError:
                    logger.warning(f"{label_file}:{line_num} - 类别ID格式错误: {parts[0]}")
                    return False
                
                # 检查坐标格式（分割任务的多边形坐标）
                coords = parts[1:]
                if len(coords) % 2 != 0:
                    logger.warning(f"{label_file}:{line_num} - 坐标数量必须为偶数")
                    return False
                
                for i, coord in enumerate(coords):
                    try:
                        coord_val = float(coord)
                        if coord_val < 0.0 or coord_val > 1.0:
                            logger.warning(f"{label_file}:{line_num} - 坐标值超出[0,1]范围: {coord_val}")
                            return False
                    except ValueError:
                        logger.warning(f"{label_file}:{line_num} - 坐标格式错误: {coord}")
                        return False
            
            return True
        
        except Exception as e:
            logger.error(f"读取标签文件失败 {label_file}: {e}")
            return False
    
    def validate_labels(self) -> Dict[str, List[str]]:
        """
        验证所有标签文件
        
        Returns:
            Dict: 验证结果，包含有效和无效文件列表
        """
        logger.info("验证标签文件格式...")
        
        results = {
            'valid_files': [],
            'invalid_files': []
        }
        
        splits = ['train', 'val', 'test']
        
        for split in splits:
            labels_dir = self.dataset_path / 'labels' / split
            if not labels_dir.exists():
                continue
            
            label_files = list(labels_dir.glob('*.txt'))
            
            for label_file in tqdm(label_files, desc=f"验证{split}集标签"):
                if self.check_label_format(label_file):
                    results['valid_files'].append(str(label_file))
                else:
                    results['invalid_files'].append(str(label_file))
        
        logger.info(f"验证完成 - 有效: {len(results['valid_files'])}, 无效: {len(results['invalid_files'])}")
        
        if results['invalid_files']:
            logger.warning("发现无效标签文件:")
            for invalid_file in results['invalid_files'][:10]:  # 只显示前10个
                logger.warning(f"  - {invalid_file}")
        
        return results
    
    def split_dataset(self, train_ratio: float = 0.7, val_ratio: float = 0.2, 
                     test_ratio: float = 0.1, seed: int = 42) -> None:
        """
        分割数据集
        
        Args:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            seed: 随机种子
        """
        np.random.seed(seed)
        
        # 检查比例总和
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"比例总和必须为1.0，当前为: {total_ratio}")
        
        logger.info(f"分割数据集 - 训练:{train_ratio}, 验证:{val_ratio}, 测试:{test_ratio}")
        
        # 假设所有图像都在一个目录中
        all_images_dir = self.dataset_path / 'images' / 'all'
        all_labels_dir = self.dataset_path / 'labels' / 'all'
        
        if not all_images_dir.exists() or not all_labels_dir.exists():
            logger.error("未找到'all'目录，请确保图像和标签都在'images/all'和'labels/all'目录中")
            return
        
        # 获取所有图像文件
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend(all_images_dir.glob(f'*{ext}'))
            image_files.extend(all_images_dir.glob(f'*{ext.upper()}'))
        
        # 随机打乱
        image_files = list(image_files)
        np.random.shuffle(image_files)
        
        # 计算分割点
        n_total = len(image_files)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val
        
        splits = {
            'train': image_files[:n_train],
            'val': image_files[n_train:n_train + n_val],
            'test': image_files[n_train + n_val:]
        }
        
        logger.info(f"分割结果 - 训练:{n_train}, 验证:{n_val}, 测试:{n_test}")
        
        # 创建目标目录
        self.create_dataset_structure()
        
        # 移动文件
        for split, files in splits.items():
            images_dest = self.dataset_path / 'images' / split
            labels_dest = self.dataset_path / 'labels' / split
            
            for img_file in tqdm(files, desc=f"移动{split}集文件"):
                # 移动图像文件
                img_dest = images_dest / img_file.name
                shutil.copy2(img_file, img_dest)
                
                # 查找对应的标签文件
                label_name = img_file.stem + '.txt'
                label_file = all_labels_dir / label_name
                
                if label_file.exists():
                    label_dest = labels_dest / label_name
                    shutil.copy2(label_file, label_dest)
                else:
                    logger.warning(f"未找到对应的标签文件: {label_file}")
        
        logger.info("数据集分割完成")
    
    def visualize_samples(self, split: str = 'train', num_samples: int = 4, 
                         save_path: str = None) -> None:
        """
        可视化数据集样本
        
        Args:
            split: 数据集分割 ('train', 'val', 'test')
            num_samples: 样本数量
            save_path: 保存路径
        """
        images_dir = self.dataset_path / 'images' / split
        labels_dir = self.dataset_path / 'labels' / split
        
        if not images_dir.exists() or not labels_dir.exists():
            logger.error(f"目录不存在: {images_dir} 或 {labels_dir}")
            return
        
        # 获取图像文件
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend(images_dir.glob(f'*{ext}'))
            image_files.extend(images_dir.glob(f'*{ext.upper()}'))
        
        if len(image_files) < num_samples:
            num_samples = len(image_files)
        
        # 随机选择样本
        selected_files = np.random.choice(image_files, num_samples, replace=False)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, img_file in enumerate(selected_files):
            if i >= len(axes):
                break
            
            # 读取图像
            img = cv2.imread(str(img_file))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 读取标签
            label_file = labels_dir / (img_file.stem + '.txt')
            
            if label_file.exists():
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                # 绘制分割掩码
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        coords = [float(x) for x in parts[1:]]
                        
                        # 转换归一化坐标到像素坐标
                        h, w = img.shape[:2]
                        pixel_coords = []
                        for j in range(0, len(coords), 2):
                            x = int(coords[j] * w)
                            y = int(coords[j + 1] * h)
                            pixel_coords.append((x, y))
                        
                        # 绘制多边形
                        if len(pixel_coords) >= 3:
                            pts = np.array(pixel_coords, np.int32)
                            cv2.polylines(img, [pts], True, (255, 0, 0), 2)
                            
                            # 添加类别标签
                            class_name = self.class_names.get(class_id, f'Class_{class_id}')
                            cv2.putText(img, class_name, pixel_coords[0], 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            axes[i].imshow(img)
            axes[i].set_title(f'Sample {i+1}: {img_file.name}')
            axes[i].axis('off')
        
        # 隐藏多余的子图
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"样本可视化已保存到: {save_path}")
        
        plt.show()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Construction Dataset Processing Tools')
    parser.add_argument('--dataset-path', type=str, required=True,
                       help='数据集根目录路径')
    parser.add_argument('--config-path', type=str,
                       help='配置文件路径')
    parser.add_argument('--action', type=str, 
                       choices=['analyze', 'validate', 'split', 'visualize', 'create_structure'],
                       default='analyze',
                       help='执行的操作')
    parser.add_argument('--split-ratios', type=float, nargs=3, 
                       default=[0.7, 0.2, 0.1],
                       help='数据集分割比例 [train, val, test]')
    parser.add_argument('--output-dir', type=str, default='./analysis_output',
                       help='输出目录')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化处理器
    processor = ConstructionDatasetProcessor(
        dataset_path=args.dataset_path,
        config_path=args.config_path
    )
    
    if args.action == 'create_structure':
        processor.create_dataset_structure()
    
    elif args.action == 'analyze':
        stats = processor.analyze_dataset_statistics()
        
        # 保存统计信息
        stats_file = output_dir / 'dataset_statistics.yaml'
        with open(stats_file, 'w', encoding='utf-8') as f:
            yaml.dump(stats, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"统计信息已保存到: {stats_file}")
        
        # 可视化统计信息
        vis_file = output_dir / 'dataset_statistics.png'
        processor.visualize_dataset_statistics(stats, str(vis_file))
    
    elif args.action == 'validate':
        results = processor.validate_labels()
        
        # 保存验证结果
        results_file = output_dir / 'validation_results.yaml'
        with open(results_file, 'w', encoding='utf-8') as f:
            yaml.dump(results, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"验证结果已保存到: {results_file}")
    
    elif args.action == 'split':
        train_ratio, val_ratio, test_ratio = args.split_ratios
        processor.split_dataset(train_ratio, val_ratio, test_ratio)
    
    elif args.action == 'visualize':
        vis_file = output_dir / 'sample_visualization.png'
        processor.visualize_samples(save_path=str(vis_file))


if __name__ == '__main__':
    main()