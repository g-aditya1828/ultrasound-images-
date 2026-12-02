# MuscleVision — Executive Summary

**Project Title:** MuscleVision: An Automated Deep Learning System for Muscle Architecture Extraction from Ultrasound Images  
**Domain:** Biomedical Computer Vision & Deep Learning  
**Core Codebase:** [`main_code_file.ipynb`](../main_code_file.ipynb)

---

## 1. Problem Statement
Skeletal muscle architecture—specifically **Pennation Angle (PA)**, **Fascicle Length (FL)**, and **Muscle Thickness (MT)**—is a primary indicator of muscle health, force-generation capacity, athletic conditioning, and rehabilitation progress. In clinical and sports-science settings, these parameters are measured from B-mode ultrasound scans manually, which is:
1. **Time-consuming:** Annotating fascicles and aponeuroses frame-by-frame takes minutes per image.
2. **Observer-dependent:** Manual tracing introduces inter-observer variability.
3. **Hard to scale:** Large longitudinal or multi-frame studies cannot be processed manually.

---

## 2. Proposed Solution
**MuscleVision** automates muscle architecture estimation through a **two-stage deep-learning segmentation + classical geometry** pipeline:

1. **Dual Specialized Segmentation Models (ResNet34 Attention U-Net):**
   - **Fascicle Model:** Segments thin diagonal muscle fibre bundles (1–3 px wide).
   - **Aponeurosis Model:** Segments the thick superficial and deep connective-tissue sheets.
2. **Thin-Line Preservation Engineering:**
   - Adaptive aspect-preserving **letterbox canvas** (up to `1024 px` long side) instead of destructive fixed shrinking.
   - **Area-averaged mask downscaling** (`cv2.INTER_AREA`, threshold `0.15`) + **2 px morphological dilation** during training.
   - **Full-resolution skip stream** (`self.hr`) concatenated directly into the segmentation head.
   - **80% foreground-centred 384×384 random crops** to overcome extreme foreground sparsity (<1% fascicle pixels).
   - **ComboLoss:** Weighted BCE + recall-biased Focal-Tversky (`α=0.3, β=0.7, γ=0.75`) + topology-preserving **clDice** (fascicle model).
3. **Post-Processing & Clinical Geometry Engine:**
   - **Hysteresis thresholding** (`hi = THR`, `lo = 0.6 × THR`) repairs fragmented fascicle predictions.
   - **Aponeurosis fitting** (`fit_aponeuroses`) fits linear regressions (`y = ax + b`) to per-column medians of the two largest horizontally spanning sheets.
   - **Trigonometric extraction** computes **MT** (perpendicular gap), **PA** (length-weighted median angle vs. deep aponeurosis, filtered to `3°–60°`), and **FL** (intersection distance between aponeuroses, with `MT / sin(PA)` fallback).

---

## 3. Technical Stack

| Layer | Technology |
|---|---|
| **Language & Compute** | Python 3.9+, PyTorch (AMP mixed precision), Google Colab (GPU) |
| **Model Backbone** | ImageNet-pretrained `ResNet34` (converted to 1-channel grayscale) + Attention U-Net decoder |
| **Image Processing** | OpenCV (`cv2`), Pillow (`PIL`), NumPy, Pandas |
| **Training Strategy** | AdamW (differential LR: `0.3×` encoder, `1×` decoder), `OneCycleLR`, Early Stopping |
| **Evaluation Metrics** | Dice, IoU, Boundary-Tolerant F1 (`±3 px`), Clinical Geometry (`PA`, `FL`, `MT`) |

---

## 4. Key Takeaways for Evaluators
- **Why two models?** Fascicles (1–3 px diagonal lines) and aponeuroses (thick horizontal bands) have opposite spatial statistics; separating them avoids compromise.
- **Why geometry after segmentation?** Directly regressing `PA`, `FL`, `MT` from raw pixels is a black box; segmenting anatomical structures first makes every measurement **visually auditable** (green fascicles, pink aponeuroses, cyan fitted lines).
- **Primary Remaining Risk:** Pixel-to-millimetre calibration (`CFG.PX_PER_MM = 8.0`) must match the ultrasound probe depth/scale bar of the target dataset for absolute `FL` and `MT` accuracy.
