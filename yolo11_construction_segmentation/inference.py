#!/usr/bin/env python3
"""
YOLO11 Construction Segmentation Inference and Evaluation Script
YOLO11施工场景分割推理和评估脚本
"""

import os
import cv2
import numpy as np
import yaml
import torch
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
from ultralytics import YOLO
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import json
from tqdm import tqdm
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConstructionSegmentationInference:
    """施工场景分割推理器"""
    
    def __init__(self, model_path: str, config_path: str = None):
        """
        初始化推理器
        
        Args:
            model_path: 模型权重文件路径
            config_path: 配置文件路径
        """
        self.model_path = model_path
        self.config_path = config_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载模型
        logger.info(f"加载模型: {model_path}")
        self.model = YOLO(model_path)
        
        # 加载类别配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                self.class_names = config['names']
                self.num_classes = config['nc']
        else:
            # 使用模型内置的类别信息
            self.class_names = self.model.names
            self.num_classes = len(self.class_names)
        
        logger.info(f"模型加载完成 - 设备: {self.device}")
        logger.info(f"类别数量: {self.num_classes}")
    
    def predict_single_image(self, image_path: str, conf_threshold: float = 0.25,
                           iou_threshold: float = 0.45, save_results: bool = True,
                           output_dir: str = None) -> Dict[str, Any]:
        """
        对单张图像进行预测
        
        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            save_results: 是否保存结果
            output_dir: 输出目录
        
        Returns:
            Dict: 预测结果
        """
        logger.info(f"预测图像: {image_path}")
        
        # 执行预测
        results = self.model(
            image_path,
            conf=conf_threshold,
            iou=iou_threshold,
            save=save_results,
            save_txt=True,
            save_conf=True,
            project=output_dir or 'runs/predict',
            name='construction_seg'
        )
        
        result = results[0]
        
        # 解析预测结果
        prediction_data = {
            'image_path': image_path,
            'image_shape': result.orig_shape,
            'detections': [],
            'masks': [],
            'confidence_scores': [],
            'class_ids': []
        }
        
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
            confidences = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
            class_ids = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else []
            
            for i, (mask, box, conf, cls_id) in enumerate(zip(masks, boxes, confidences, class_ids)):
                detection = {
                    'id': i,
                    'class_id': int(cls_id),
                    'class_name': self.class_names.get(cls_id, f'Class_{cls_id}'),
                    'confidence': float(conf),
                    'bbox': box.tolist(),
                    'mask_shape': mask.shape
                }
                
                prediction_data['detections'].append(detection)
                prediction_data['masks'].append(mask)
                prediction_data['confidence_scores'].append(float(conf))
                prediction_data['class_ids'].append(int(cls_id))
        
        return prediction_data
    
    def predict_batch_images(self, image_dir: str, output_dir: str = None,
                           conf_threshold: float = 0.25, iou_threshold: float = 0.45,
                           batch_size: int = 1) -> List[Dict[str, Any]]:
        """
        批量预测图像
        
        Args:
            image_dir: 图像目录
            output_dir: 输出目录
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            batch_size: 批次大小
        
        Returns:
            List[Dict]: 批量预测结果
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir) if output_dir else Path('runs/predict/batch')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取所有图像文件
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend(image_dir.glob(f'*{ext}'))
            image_files.extend(image_dir.glob(f'*{ext.upper()}'))
        
        logger.info(f"找到 {len(image_files)} 张图像")
        
        all_results = []
        
        # 批量处理
        for i in tqdm(range(0, len(image_files), batch_size), desc="批量预测"):
            batch_files = image_files[i:i + batch_size]
            batch_paths = [str(f) for f in batch_files]
            
            # 执行批量预测
            results = self.model(
                batch_paths,
                conf=conf_threshold,
                iou=iou_threshold,
                save=True,
                save_txt=True,
                save_conf=True,
                project=str(output_dir),
                name='batch_predict'
            )
            
            # 处理每个结果
            for result, img_path in zip(results, batch_paths):
                prediction_data = self._parse_prediction_result(result, img_path)
                all_results.append(prediction_data)
        
        # 保存批量结果摘要
        summary_path = output_dir / 'batch_results_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"批量预测完成，结果保存到: {output_dir}")
        return all_results
    
    def _parse_prediction_result(self, result, image_path: str) -> Dict[str, Any]:
        """
        解析单个预测结果
        
        Args:
            result: YOLO预测结果
            image_path: 图像路径
        
        Returns:
            Dict: 解析后的结果
        """
        prediction_data = {
            'image_path': image_path,
            'image_shape': result.orig_shape,
            'detections': [],
            'total_detections': 0,
            'class_distribution': {}
        }
        
        if result.masks is not None and result.boxes is not None:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            prediction_data['total_detections'] = len(masks)
            
            for i, (mask, box, conf, cls_id) in enumerate(zip(masks, boxes, confidences, class_ids)):
                class_name = self.class_names.get(cls_id, f'Class_{cls_id}')
                
                detection = {
                    'id': i,
                    'class_id': int(cls_id),
                    'class_name': class_name,
                    'confidence': float(conf),
                    'bbox': box.tolist(),
                    'mask_area': float(np.sum(mask))
                }
                
                prediction_data['detections'].append(detection)
                
                # 统计类别分布
                if class_name not in prediction_data['class_distribution']:
                    prediction_data['class_distribution'][class_name] = 0
                prediction_data['class_distribution'][class_name] += 1
        
        return prediction_data
    
    def visualize_prediction(self, image_path: str, prediction_data: Dict[str, Any],
                           save_path: str = None, show_confidence: bool = True,
                           show_masks: bool = True, show_boxes: bool = True) -> np.ndarray:
        """
        可视化预测结果
        
        Args:
            image_path: 原始图像路径
            prediction_data: 预测数据
            save_path: 保存路径
            show_confidence: 是否显示置信度
            show_masks: 是否显示掩码
            show_boxes: 是否显示边界框
        
        Returns:
            np.ndarray: 可视化结果图像
        """
        # 读取原始图像
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # 创建可视化图像
        vis_image = image.copy()
        
        # 定义颜色映射
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
            (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128)
        ]
        
        # 绘制检测结果
        for i, detection in enumerate(prediction_data['detections']):
            class_id = detection['class_id']
            class_name = detection['class_name']
            confidence = detection['confidence']
            bbox = detection['bbox']
            
            # 选择颜色
            color = colors[class_id % len(colors)]
            
            # 绘制边界框
            if show_boxes:
                x1, y1, x2, y2 = [int(x) for x in bbox]
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label = f"{class_name}"
            if show_confidence:
                label += f" {confidence:.2f}"
            
            # 计算文本位置
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = int(bbox[0])
            text_y = int(bbox[1]) - 10 if bbox[1] > 30 else int(bbox[1]) + 30
            
            # 绘制文本背景
            cv2.rectangle(vis_image, 
                         (text_x, text_y - text_size[1] - 5),
                         (text_x + text_size[0], text_y + 5),
                         color, -1)
            
            # 绘制文本
            cv2.putText(vis_image, label, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 绘制掩码（如果有的话）
        if show_masks and 'masks' in prediction_data and prediction_data['masks']:
            for i, mask in enumerate(prediction_data['masks']):
                class_id = prediction_data['detections'][i]['class_id']
                color = colors[class_id % len(colors)]
                
                # 调整掩码大小到图像尺寸
                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.uint8), (w, h))
                
                # 创建彩色掩码
                colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
                colored_mask[mask > 0.5] = color
                
                # 叠加掩码
                vis_image = cv2.addWeighted(vis_image, 0.7, colored_mask, 0.3, 0)
        
        # 保存结果
        if save_path:
            vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, vis_image_bgr)
            logger.info(f"可视化结果已保存到: {save_path}")
        
        return vis_image
    
    def evaluate_on_dataset(self, dataset_path: str, split: str = 'val',
                          conf_threshold: float = 0.25, iou_threshold: float = 0.45,
                          output_dir: str = None) -> Dict[str, Any]:
        """
        在数据集上进行评估
        
        Args:
            dataset_path: 数据集路径
            split: 数据集分割 ('train', 'val', 'test')
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            output_dir: 输出目录
        
        Returns:
            Dict: 评估结果
        """
        logger.info(f"在{split}集上进行评估...")
        
        # 使用YOLO内置的验证功能
        results = self.model.val(
            data=self.config_path if self.config_path else None,
            split=split,
            conf=conf_threshold,
            iou=iou_threshold,
            project=output_dir or 'runs/val',
            name='construction_eval'
        )
        
        # 解析评估结果
        eval_results = {
            'dataset_path': dataset_path,
            'split': split,
            'conf_threshold': conf_threshold,
            'iou_threshold': iou_threshold,
            'evaluation_time': datetime.now().isoformat(),
            'metrics': {}
        }
        
        if hasattr(results, 'box'):
            eval_results['metrics']['box'] = {
                'map50': float(results.box.map50),
                'map75': float(results.box.map75),
                'map50_95': float(results.box.map),
                'precision': float(results.box.mp),
                'recall': float(results.box.mr)
            }
        
        if hasattr(results, 'seg'):
            eval_results['metrics']['segmentation'] = {
                'map50': float(results.seg.map50),
                'map75': float(results.seg.map75), 
                'map50_95': float(results.seg.map),
                'precision': float(results.seg.mp),
                'recall': float(results.seg.mr)
            }
        
        # 保存评估结果
        if output_dir:
            output_path = Path(output_dir) / 'evaluation_results.json'
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(eval_results, f, indent=2, ensure_ascii=False)
            logger.info(f"评估结果已保存到: {output_path}")
        
        return eval_results
    
    def create_evaluation_report(self, eval_results: Dict[str, Any], 
                               save_path: str = None) -> str:
        """
        创建评估报告
        
        Args:
            eval_results: 评估结果
            save_path: 保存路径
        
        Returns:
            str: 报告内容
        """
        report_lines = [
            "# YOLO11 Construction Segmentation Evaluation Report",
            f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Model Information",
            f"- Model Path: {self.model_path}",
            f"- Dataset: {eval_results.get('dataset_path', 'N/A')}",
            f"- Split: {eval_results.get('split', 'N/A')}",
            f"- Number of Classes: {self.num_classes}",
            "",
            "## Evaluation Parameters",
            f"- Confidence Threshold: {eval_results.get('conf_threshold', 'N/A')}",
            f"- IoU Threshold: {eval_results.get('iou_threshold', 'N/A')}",
            "",
            "## Performance Metrics"
        ]
        
        metrics = eval_results.get('metrics', {})
        
        if 'box' in metrics:
            box_metrics = metrics['box']
            report_lines.extend([
                "",
                "### Detection Metrics",
                f"- mAP@0.5: {box_metrics.get('map50', 'N/A'):.4f}",
                f"- mAP@0.75: {box_metrics.get('map75', 'N/A'):.4f}",
                f"- mAP@0.5:0.95: {box_metrics.get('map50_95', 'N/A'):.4f}",
                f"- Precision: {box_metrics.get('precision', 'N/A'):.4f}",
                f"- Recall: {box_metrics.get('recall', 'N/A'):.4f}"
            ])
        
        if 'segmentation' in metrics:
            seg_metrics = metrics['segmentation']
            report_lines.extend([
                "",
                "### Segmentation Metrics",
                f"- mAP@0.5: {seg_metrics.get('map50', 'N/A'):.4f}",
                f"- mAP@0.75: {seg_metrics.get('map75', 'N/A'):.4f}",
                f"- mAP@0.5:0.95: {seg_metrics.get('map50_95', 'N/A'):.4f}",
                f"- Precision: {seg_metrics.get('precision', 'N/A'):.4f}",
                f"- Recall: {seg_metrics.get('recall', 'N/A'):.4f}"
            ])
        
        report_lines.extend([
            "",
            "## Class Information",
            "Classes:"
        ])
        
        for class_id, class_name in self.class_names.items():
            report_lines.append(f"- {class_id}: {class_name}")
        
        report_content = "\n".join(report_lines)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            logger.info(f"评估报告已保存到: {save_path}")
        
        return report_content


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLO11 Construction Segmentation Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='模型权重文件路径')
    parser.add_argument('--config', type=str,
                       help='数据集配置文件路径')
    parser.add_argument('--source', type=str, required=True,
                       help='输入源 (图像文件或目录)')
    parser.add_argument('--output', type=str, default='runs/predict',
                       help='输出目录')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU阈值')
    parser.add_argument('--batch-size', type=int, default=1,
                       help='批次大小')
    parser.add_argument('--save-vis', action='store_true',
                       help='保存可视化结果')
    parser.add_argument('--eval', action='store_true',
                       help='在验证集上进行评估')
    parser.add_argument('--eval-split', type=str, default='val',
                       choices=['train', 'val', 'test'],
                       help='评估使用的数据集分割')
    
    args = parser.parse_args()
    
    # 检查模型文件
    if not os.path.exists(args.model):
        logger.error(f"模型文件不存在: {args.model}")
        return
    
    # 初始化推理器
    inferencer = ConstructionSegmentationInference(
        model_path=args.model,
        config_path=args.config
    )
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 执行评估
    if args.eval:
        if not args.config:
            logger.error("评估模式需要提供配置文件")
            return
        
        eval_results = inferencer.evaluate_on_dataset(
            dataset_path=args.source,
            split=args.eval_split,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            output_dir=str(output_dir)
        )
        
        # 生成评估报告
        report_path = output_dir / 'evaluation_report.md'
        inferencer.create_evaluation_report(eval_results, str(report_path))
        
        logger.info("评估完成")
        return
    
    # 执行推理
    source_path = Path(args.source)
    
    if source_path.is_file():
        # 单张图像预测
        logger.info("单张图像预测模式")
        prediction_data = inferencer.predict_single_image(
            image_path=str(source_path),
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            save_results=True,
            output_dir=str(output_dir)
        )
        
        # 可视化结果
        if args.save_vis:
            vis_path = output_dir / f'vis_{source_path.stem}.jpg'
            inferencer.visualize_prediction(
                image_path=str(source_path),
                prediction_data=prediction_data,
                save_path=str(vis_path)
            )
        
        logger.info(f"预测完成，发现 {len(prediction_data['detections'])} 个对象")
    
    elif source_path.is_dir():
        # 批量图像预测
        logger.info("批量图像预测模式")
        all_results = inferencer.predict_batch_images(
            image_dir=str(source_path),
            output_dir=str(output_dir),
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            batch_size=args.batch_size
        )
        
        logger.info(f"批量预测完成，处理了 {len(all_results)} 张图像")
    
    else:
        logger.error(f"输入源不存在: {args.source}")


if __name__ == '__main__':
    main()