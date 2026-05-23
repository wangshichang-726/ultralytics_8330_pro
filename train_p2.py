#!/usr/bin/env python3
"""
YOLOv11n-P2: 加 P2 小目标检测层
================================
- 模型: YOLOv11n-P2 (from scratch, 无预训练权重)
- 改进: 在 Neck 增加 P2/4 检测层 (4个检测头: P2, P3, P4, P5)
- 目的: 提升 Dent(88%面积<1%) 和 Crack 等中小目标的检测能力

运行方式:
    conda activate yolov11
    cd /home/wsc/Git_project/ultralytics_8330_pro
    python train_p2.py
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from ultralytics import YOLO


def main():
    data_yaml = os.path.join(ROOT_DIR, "VOC_YOLO", "data.yaml")
    project_dir = os.path.join(ROOT_DIR, "VOC_YOLO", "runs")

    train_args = {
        "model": "yolo11-p2.yaml",       # P2 版本模型
        "data": data_yaml,
        "pretrained": False,
        "epochs": 100,
        "batch": 8,
        "imgsz": 640,
        "device": 0,
        "optimizer": "auto",
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "cos_lr": False,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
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
        "seed": 0,
        "deterministic": True,
        "amp": True,
        "workers": 4,
        "patience": 100,
        "save": True,
        "plots": True,
        "verbose": True,
        "project": project_dir,
        "name": "p2_small_object",
        "exist_ok": True,
    }

    print("=" * 60)
    print("YOLOv11n-P2 (Small Object Detection) Training")
    print("=" * 60)
    print(f"Model:      yolo11-p2.yaml (4 heads: P2, P3, P4, P5)")
    print(f"Data:       {data_yaml}")
    print(f"Epochs:     {train_args['epochs']}")
    print(f"Batch:      {train_args['batch']}")
    print(f"Image size: {train_args['imgsz']}")
    print(f"Output:     {project_dir}/p2_small_object")
    print("=" * 60)

    model = YOLO("yolo11-p2.yaml")
    results = model.train(**train_args)

    print("\n训练完成!")
    print(f"结果保存在: {project_dir}/p2_small_object")


if __name__ == "__main__":
    main()
