#!/usr/bin/env python3
"""
YOLOv11n + NWD Loss (Normalized Wasserstein Distance)
======================================================
- 模型: YOLOv11n (from scratch, 无预训练权重)
- 改进: 边界框回归损失从 CIoU → CIoU + NWD 混合损失
  - nwd_ratio=0.5: 50% CIoU + 50% NWD
  - 提升小目标检测精度，缓解 IoU 对微小偏移过度敏感的问题
- 数据集: VOC_YOLO (风力发电机叶片缺陷检测)

原理:
  NWD 将边界框建模为 2D 高斯分布，计算 Wasserstein 距离衡量相似度。
  相比 IoU，NWD 对小型目标的位置偏移更平滑，即使无重叠也能提供有效梯度。

运行方式:
    conda activate yolov11
    cd /home/wsc/Git_project/ultralytics_8330_pro
    python train_nwd.py

对比实验:
    python train_baseline.py      # 基线 (纯 CIoU, nwd_ratio=0)
    python train_nwd.py           # NWD 混合损失 (nwd_ratio=0.5)

论文: A Normalized Gaussian Wasserstein Distance for Tiny Object Detection
代码: https://github.com/jwwangchn/NWD
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from ultralytics import YOLO


def main():
    data_yaml = os.path.join(ROOT_DIR, "VOC_YOLO", "data.yaml")
    project_dir = os.path.join(ROOT_DIR, "VOC_YOLO", "runs")

    # ── 训练参数 (与 baseline 一致，仅添加 nwd_ratio) ──
    train_args = {
        # --- 模型与数据 ---
        "model": "yolo11n.yaml",
        "data": data_yaml,
        "pretrained": False,

        # --- 训练基础 ---
        "epochs": 100,
        "batch": 8,
        "imgsz": 640,
        "device": 0,

        # --- 优化器 ---
        "optimizer": "auto",
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "cos_lr": False,

        # --- 损失权重 ---
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "nwd_ratio": 0.5,          # ⬅ NWD 混合比例: 0.0=纯CIoU, 1.0=纯NWD

        # --- 数据增强 ---
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "close_mosaic": 10,

        # --- 其他 ---
        "seed": 0,
        "deterministic": True,
        "amp": True,
        "workers": 4,
        "patience": 100,
        "save": True,
        "plots": True,
        "verbose": True,
        "project": project_dir,
        "name": "nwd_exp",
        "exist_ok": True,
    }

    # ──────────────────────────────────────────────
    # 开始训练
    # ──────────────────────────────────────────────
    print("=" * 60)
    print("YOLOv11n + NWD Loss Training")
    print("=" * 60)
    print(f"Improvement: CIoU + NWD Hybrid Loss")
    print(f"  nwd_ratio  = {train_args['nwd_ratio']} (50% CIoU + 50% NWD)")
    print(f"  nwd paper  = A Normalized Gaussian Wasserstein Distance")
    print(f"Model:      yolo11n.yaml (from scratch)")
    print(f"Data:       {data_yaml}")
    print(f"Epochs:     {train_args['epochs']}")
    print(f"Batch:      {train_args['batch']}")
    print(f"Image size: {train_args['imgsz']}")
    print(f"Output:     {project_dir}/nwd_exp")
    print("=" * 60)

    model = YOLO("yolo11n.yaml")
    results = model.train(**train_args)

    print("\n训练完成!")
    print(f"结果保存在: {project_dir}/nwd_exp")
    print()
    print("对比实验建议:")
    print(f"  Baseline (CIoU):  {project_dir}/baseline_yolo11n")
    print(f"  NWD (CIoU+NWD):   {project_dir}/nwd_exp")
    print(f"  比较 mAP@50 和 mAP@50-95，关注小目标类别的 AP_small")

    return results


if __name__ == "__main__":
    main()
