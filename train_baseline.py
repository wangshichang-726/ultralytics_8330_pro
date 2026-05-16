#!/usr/bin/env python3
"""
YOLOv11n Baseline Training Script
===================================
- 模型: YOLOv11n (from scratch, 无预训练权重)
- 数据集: VOC_YOLO (风力发电机叶片缺陷检测)
- 所有参数使用 ultralytics 8.3.30 默认值

用途: 作为后续改进实验的基线对比

运行方式:
    conda activate yolov11
    cd /home/wsc/Git_project/ultralytics_8330_pro
    python VOC_YOLO/train_baseline.py
"""

import os
import sys

# 自动定位项目根目录 (本脚本所在目录)
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from ultralytics import YOLO


def main():
    # ──────────────────────────────────────────────
    # 基本配置 (自动定位，不挑路径)
    # ──────────────────────────────────────────────
    data_yaml = os.path.join(ROOT_DIR, "VOC_YOLO", "data.yaml")
    project_dir = os.path.join(ROOT_DIR, "VOC_YOLO", "runs")

    # ──────────────────────────────────────────────
    # 训练参数 (全部为 8.3.30 默认值)
    # ──────────────────────────────────────────────
    train_args = {
        # --- 模型与数据 ---
        "model": "yolo11n.yaml",        # 从 YAML 构建，不使用预训练权重
        "data": data_yaml,               # 数据集配置
        "pretrained": False,             # 关键: 不加载预训练权重

        # --- 训练基础 ---
        "epochs": 100,                   # 默认 100 轮
        "batch": 8,                      # batch size (降低避免OOM)
        "imgsz": 640,                    # 默认输入尺寸
        "device": 0,                     # GPU 0; 设为 'cpu' 则用 CPU

        # --- 优化器 ---
        "optimizer": "auto",             # 自动选择 (SGD for small datasets)
        "lr0": 0.01,                     # 初始学习率
        "lrf": 0.01,                     # 最终学习率因子 (final_lr = lr0 * lrf)
        "momentum": 0.937,               # SGD momentum
        "weight_decay": 0.0005,          # 权重衰减
        "warmup_epochs": 3.0,            # warmup 轮数
        "warmup_momentum": 0.8,          # warmup 初始 momentum
        "warmup_bias_lr": 0.1,           # warmup 阶段 bias 学习率
        "cos_lr": False,                 # 不使用余弦退火

        # --- 损失权重 ---
        "box": 7.5,                      # box loss gain
        "cls": 0.5,                      # cls loss gain
        "dfl": 1.5,                      # DFL loss gain

        # --- 数据增强 (默认值) ---
        "hsv_h": 0.015,                  # HSV-Hue 增强
        "hsv_s": 0.7,                    # HSV-Saturation 增强
        "hsv_v": 0.4,                    # HSV-Value 增强
        "degrees": 0.0,                  # 旋转角度
        "translate": 0.1,                # 平移
        "scale": 0.5,                    # 缩放
        "shear": 0.0,                    # 剪切
        "perspective": 0.0,              # 透视变换
        "flipud": 0.0,                   # 垂直翻转概率
        "fliplr": 0.5,                   # 水平翻转概率
        "mosaic": 1.0,                   # Mosaic 概率
        "mixup": 0.0,                    # MixUp 概率
        "cutmix": 0.0,                   # CutMix 概率
        "close_mosaic": 10,              # 最后 10 轮关闭 Mosaic

        # --- 其他 ---
        "seed": 0,                       # 随机种子
        "deterministic": True,           # 确定性模式
        "amp": True,                     # 自动混合精度
        "workers": 4,                    # dataloader 线程数 (降低避免OOM)
        "patience": 100,                 # 早停 (等于 epochs 即不早停)
        "save": True,                    # 保存 checkpoint
        "plots": True,                   # 保存训练曲线图
        "verbose": True,                 # 详细日志
        "project": project_dir,          # 结果保存目录
        "name": "baseline_yolo11n",      # 实验名称
        "exist_ok": True,                # 覆盖同名实验
    }

    # ──────────────────────────────────────────────
    # 开始训练
    # ──────────────────────────────────────────────
    print("=" * 60)
    print("YOLOv11n Baseline Training")
    print("=" * 60)
    print(f"Model:      yolo11n.yaml (from scratch, no pretrain)")
    print(f"Data:       {data_yaml}")
    print(f"Epochs:     {train_args['epochs']}")
    print(f"Batch:      {train_args['batch']}")
    print(f"Image size: {train_args['imgsz']}")
    print(f"Device:     {train_args['device']}")
    print(f"Output:     {project_dir}/baseline_yolo11n")
    print("=" * 60)

    model = YOLO("yolo11n.yaml")
    results = model.train(**train_args)

    print("\n训练完成!")
    print(f"结果保存在: {project_dir}/baseline_yolo11n")

    return results


if __name__ == "__main__":
    main()
