# Deep Learning-Based Assistive System for Visually Impaired

A real-time, fully offline object detection system built to assist visually impaired individuals in indoor environments. The system detects common indoor objects and delivers spoken feedback through wireless earphones, running entirely on edge hardware with no internet dependency.

Developed as part of a research internship at **IIIT Kalyani**, under the guidance of **Dr. Oishila Bandyopadhyay** (Assistant Professor, CSE, IIIT Kalyani) and **Mr. Souvik Das** (Ph.D. Scholar, IIIT Kalyani).

---

## Overview

Most modern object detection pipelines rely on pretrained architectures (YOLO, SSD, EfficientDet, etc.) fine-tuned on custom data. This project takes a different approach — the detection model was **designed and trained entirely from scratch**, without any pretrained backbone or transfer learning, per project constraints. The final model was optimized and deployed on a **Xilinx Kria KV260** board for real-time, on-device inference.

## Key Features

- 🎯 Custom grid-based object detector (YOLOv1-style) built from scratch in TensorFlow/Keras — no pretrained weights
- 🗂️ Custom dataset of ~6,000 real-world indoor images across 12 object classes
- 📊 ~93% validation accuracy
- ⚡ Optimized with TensorFlow Lite for efficient edge inference
- 🔌 Fully offline deployment on Xilinx Kria KV260 (AMD/Xilinx AI edge board)
- 🎥 Real-time detection via USB camera
- 🔊 Audio feedback via USB Bluetooth adapter, streamed to wireless earphones
- 📍 Near/far zone logic with per-class exponential smoothing for stable, less jittery announcements

## Model Architecture

- Custom CNN backbone — 5 Conv-BN-ReLU-MaxPool blocks
- YOLOv1-style detection head and grid-based localization
- Custom multi-part detection loss (localization + confidence + classification)
- ~3.94M parameters
- Trained on a 4,139 / 1,184 / 592 (train/val/test) split across 12 indoor object classes

**Full pipeline** — Input (224×224×3) → 5-block CNN backbone → detection head → output activations split into confidence, box offsets, and class probabilities (final output: 7×7×17 grid):

![Model Architecture](assets/model_architecture.png)

**Conv block detail** — Blocks 1–3 use no dropout; Blocks 4–5 add SpatialDropout2D (rate=0.1) for regularization in the deeper layers:

![Conv Block Detail](assets/conv_block_detail.png)

## Results

| Metric | Value |
|---|---|
| Epoch | 100 |
| Validation Accuracy | ~93% |
| Parameters | 3.94M |
| Classes | 12 |
| Dataset Size | ~6,000 images |
| Deployment | Xilinx Kria KV260 |

## Tech Stack

`TensorFlow` · `TensorFlow Lite` · `Python` · `OpenCV` · `Xilinx Kria KV260` · `Bluetooth Audio`

## Acknowledgments

Special thanks to **Dr. Oishila Bandyopadhyay** and **Mr. Souvik Das** for their mentorship throughout this project, and to **Saptarshi Bose** for collaboration on dataset collection and annotation.

## License

This project is for academic and research purposes.
