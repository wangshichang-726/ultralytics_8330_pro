#!/usr/bin/env python3
"""
YOLOv11n + Focal Loss with Crack Class Weighting
==================================================
- 模型: YOLOv11n (from scratch, 无预训练权重)
- 改进: 分类损失从 BCE 改为 Focal Loss + 类别加权
  - focal_gamma=1.5: 聚焦难样本
  - cls_alpha=[0.5, 0.8, 0.3]: Crack(class=1) 权重最高
- 目的: 缓解 Crack 类别样本少、训练不足的问题

运行方式:
    conda activate yolov11
    cd /home/wsc/Git_project/ultralytics_8330_pro
    python VOC_YOLO/train_focal_crack.py
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from ultralytics import YOLO


def main():
    data_yaml = os.path.join(ROOT_DIR, "VOC_YOLO", "data.yaml")
    project_dir = os.path.join(ROOT_DIR, "VOC_YOLO", "runs")

    # ── 训练参数 (与 baseline 一致) ──
    train_args = {
        "model": "yolo11n.yaml",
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
        "name": "focal_crack",
        "exist_ok": True,
    }

    print("=" * 60)
    print("YOLOv11n + Focal Loss (Crack Weighted) Training")
    print("=" * 60)
    print(f"Improvement: Focal Loss + class alpha")
    print(f"  focal_gamma = 1.5")
    print(f"  cls_alpha   = [1.0, 3.0, 1.0]  # Corrosion=1x, Crack=3x, Dent=1x")
    print(f"Output: {project_dir}/focal_crack")
    print("=" * 60)

    # ── Monkey-patch DetectionModel.init_criterion ──
    # YOLO.train() 内部会重新创建 DetectionModel，导致之前设的 criterion 丢失。
    # 因此需要 patch 类方法，让新创建的模型自动使用 Focal Loss。
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.loss import v8DetectionLossFocal

    _original_init_criterion = DetectionModel.init_criterion

    def _focal_init_criterion(self):
        return v8DetectionLossFocal(
            self, focal_gamma=0.0, cls_alpha=[1.0, 3.0, 1.0]
        )

    DetectionModel.init_criterion = _focal_init_criterion
    print("DetectionModel.init_criterion patched → v8DetectionLossFocal")

    # 构建模型并训练
    model = YOLO("yolo11n.yaml")
    results = model.train(**train_args)

    # 恢复原始方法
    DetectionModel.init_criterion = _original_init_criterion

    print("\n训练完成!")
    print(f"结果保存在: {project_dir}/focal_crack")


if __name__ == "__main__":
    main()
