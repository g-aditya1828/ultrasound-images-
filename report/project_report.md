# MuscleVision: Automated Muscle Architecture Analysis

**Project Report**  
*submitted in partial fulfillment of the requirements for the award of degree of*  
**Bachelor of Engineering**

**Submitted By:**  
Aditya Gupta (1024160001)  
Akanskha Thakur (1024160019)  

**Department of Computer Science and Engineering**  
Thapar Institute of Engineering & Technology  
PATIALA – 147004  
November, 2026  

---

## Abstract
This project presents the development of **MuscleVision**, an automated deep learning and computer vision pipeline for extracting skeletal muscle architecture parameters from B-mode ultrasound images. Specifically, the system estimates **Pennation Angle (PA)**, **Fascicle Length (FL)**, and **Muscle Thickness (MT)** without manual clinician tracing. It combines two specialized **ResNet34 Attention U-Net** segmentation models (for fascicles and aponeuroses), thin-line preservation engineering (adaptive letterboxing, area-averaged mask downscaling, 2 px dilation, foreground-centred cropping, and a full-resolution skip stream), a topology-preserving **ComboLoss** (Weighted BCE + Focal-Tversky + `clDice`), hysteresis post-processing, and an interpretable trigonometric geometry engine.

---

## 1. Introduction
Skeletal muscle architecture—defined by Pennation Angle (PA, in degrees), Fascicle Length (FL, in millimetres), and Muscle Thickness (MT, in millimetres)—plays a central role in biomechanics, sports science, and clinical rehabilitation. While B-mode ultrasound provides a safe, non-invasive way to observe muscle structure *in vivo*, conventional manual tracing is slow, tedious across multi-frame sweeps, and prone to inter-observer variability.

Automating this task poses two major challenges:
1. **Thin-line fragility:** Muscle fascicles are only 1–3 pixels wide at native resolution (<1% foreground area), so naive fixed-size downscaling and pixel-only losses erase or fragment them.
2. **Ultrasound speckle noise:** Acoustic shadows and speckle patterns mislead classical edge detectors and Hough-transform baselines.

MuscleVision decouples **anatomical segmentation** from **geometric measurement**. Two dedicated neural networks segment fascicles and aponeuroses at high resolution, and a deterministic geometry engine derives PA, FL, and MT with colour-coded visual overlays for clinical auditability.

```mermaid
flowchart LR
    A["Ultrasound Image\n(Grayscale)"] --> B["Letterbox Resize\n(Aspect <=1024px)"]
    B --> C["Fascicle Model\n(ResNet34 + clDice)"]
    B --> D["Aponeurosis Model\n(ResNet34 + Tversky)"]
    C --> E["Hysteresis\n(hi=THR, lo=0.6*THR)"]
    D --> F["Thresholding\n(Val-tuned THR)"]
    E --> G["Geometry Engine\nPA (deg) · FL (mm) · MT (mm)"]
    F --> G
```
**Figure 1:** End-to-end architecture and workflow of MuscleVision showing preprocessing, dual segmentation models, post-processing, and geometric extraction.

---

## 2. Tech Stack
- **Core Language & Deep Learning:** Python 3.9+ with **PyTorch** (`torch`, `torchvision`), Automatic Mixed Precision (AMP), and `channels_last` memory format on Google Colab GPU.
- **Segmentation Architecture:** ImageNet-pretrained **ResNet34** encoder (1-channel grayscale adapted by RGB weight summation), **Attention U-Net** decoder, and native-resolution skip stream (`self.hr`).
- **Loss & Optimisation:** Custom **ComboLoss** (Weighted BCE + Focal-Tversky + soft-skeleton `clDice`), **AdamW** with differential learning rates (`0.3×` encoder, `1.0×` decoder), and `OneCycleLR` with early stopping.
- **Image Processing & Geometry:** OpenCV (`cv2`), Pillow (`PIL`), NumPy, Pandas, and Matplotlib.

---

## 3. Project Structure
```text
ultrasound-images-/
├── main_code_file.ipynb                  # Complete 11-section Colab ML & geometry pipeline
├── README.md                             # Project overview, CFG table, and dataset layout
├── journal/                              # Two-person division of work & integration logs
│   ├── person_a_model_and_training.md
│   ├── person_b_data_pipeline_and_geometry.md
│   └── shared_integration_log.md
├── diagrams/                             # Standalone HTML dashboard & Mermaid diagrams
├── analogies/                            # Plain-language analogies, alternatives & papers
└── report/                               # Formal academic report (HTML, Markdown, LaTeX)
```
**Figure 2:** Project directory structure showing modular separation of code, journals, diagrams, analogies, and reports.

---

## 4. Model Architecture & Loss Function
Two separate `ResNetUNet` models avoid representation compromise between 1–3 px diagonal fascicles and thick horizontal aponeurosis sheets.

```python
class ResNetUNet(nn.Module):
    def __init__(self, pretrained=True, attention=True, num_classes=1):
        super().__init__()
        r = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        conv1.weight.data = r.conv1.weight.data.sum(1, keepdim=True)  # RGB -> grayscale
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.d4 = DecBlock(512, 256, 256, attention)
        self.d3 = DecBlock(256, 128, 128, attention)
        self.d2 = DecBlock(128, 64, 64, attention)
        self.d1 = DecBlock(64, 64, 64, attention)
        self.hr = ConvBlock(1, 16)  # full-resolution stream keeps thin-line detail
        self.head = nn.Sequential(ConvBlock(64 + 16, 32), nn.Conv2d(32, num_classes, 1))
```
**Code Snippet 1:** `ResNetUNet` definition from `main_code_file.ipynb` (Section 6), combining a 1-channel pretrained encoder, attention-gated decoder, and native-resolution skip stream.

---

## 5. Data Pipeline, Thin-Line Engineering & Training Workflow
To prevent thin fascicles from disappearing during preprocessing and to avoid frame-level data leakage:
- `binarize_mask()` handles both `0/1` and `0/255` mask encodings.
- `create_subject_splits()` groups consecutive frames by subject/sweep (70/15/15 split).
- `prep_mask()` downscales masks using `cv2.INTER_AREA` with a `0.15` threshold and `2 px` fascicle dilation.
- `sample_window()` centres 80% of `384×384` training crops near foreground pixels, paired with flip, affine, gamma, speckle noise, and Gaussian blur augmentations.

| Model / Stage | Tuned Thr | Val Dice | Test Dice | Test IoU | Test tolF1 (±3px) |
|---|---:|---:|---:|---:|---:|
| Baseline U-Net (512×640, Fascicle) | 0.50 | 0.1800 | — | 0.1100 | 0.3100 |
| ResNet34 Attn U-Net + HR + clDice (Fascicle) | 0.45 | 0.5234 | 0.5071 | 0.3398 | 0.6744 |
| ResNet34 Attn U-Net (Aponeurosis) | 0.55 | 0.8102 | 0.7988 | 0.6651 | 0.8903 |

**Table 1:** Segmentation progression and hold-out test metrics documented in the project journal logs.

---

## 6. Clinical Geometry Engine, Inference & Execution
At inference, `segment_full_res()` applies horizontal-flip TTA and resizes probability maps back to original resolution. Hysteresis thresholding (`hi=THR`, `lo=0.6×THR`) bridges broken fascicles before `calculate_clinical_parameters()` extracts PA, FL, and MT:

```python
def calculate_clinical_parameters(fasc_mask, apo_mask, px_per_mm):
    out = dict(pa_deg=np.nan, fl_mm=np.nan, mt_mm=np.nan)
    sheets = fit_aponeuroses(apo_mask)
    if sheets is None:
        return out
    sup, deep = sheets
    out['mt_mm'] = muscle_thickness_px(sup, deep) / px_per_mm
    fs = fascicle_stats(fasc_mask, sup, deep)
    if fs is not None:
        pa, fl_px = fs
        out['pa_deg'] = pa
        out['fl_mm'] = (fl_px / px_per_mm) if np.isfinite(fl_px) else out['mt_mm'] / math.sin(math.radians(pa))
    return out
```
**Code Snippet 2:** Clinical parameter extraction from Section 9 of `main_code_file.ipynb`.

---

## 7. Conclusion
MuscleVision provides an end-to-end, visually auditable pipeline for automated skeletal muscle ultrasound analysis. By combining dual ResNet34 Attention U-Net models, thin-line preservation, topology-aware `clDice` loss, hysteresis post-processing, and classical musculoskeletal geometry, it produces interpretable **PA**, **FL**, and **MT** estimates. Future work includes automated scale-bar OCR for `PX_PER_MM` calibration, multi-frame temporal smoothing, and ensemble uncertainty estimation.
