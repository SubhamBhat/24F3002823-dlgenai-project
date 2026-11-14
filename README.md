# 🛡️ SurfaceGuard AI: Industrial Surface Anomaly Segmentation
### High-Performance Deep Semantic Segmentation for Continuous Steel Manufacturing
**Diploma Level of BS in Data Science and Applications | Indian Institute of Technology Madras**  
**Course Project**: Deep Learning & Generative AI (D&G Project - Term T3 2026)

[![Leaderboard Rank](https://img.shields.io/badge/Kaggle%20Leaderboard-Top%205%20(0.75407)-gold?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/t/d013200b72384b079534fba27bc83432)
[![Weights & Biases](https://img.shields.io/badge/W%26B-Tracked%20Runs-yellow?style=for-the-badge&logo=weightsandbiases)](https://wandb.ai/24f3002823-indian-institute-of-technology-madras/24f3002823-t32026)
[![IIT Madras](https://img.shields.io/badge/IIT%20Madras-BS%20Data%20Science-blue?style=for-the-badge)](https://study.iitm.ac.in/ds/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

## 👤 Student & Submission Details
- **Student Name**: Subham Bhat
- **Student ID / Roll No**: `24F3002823`
- **Email**: `24f3002823@ds.study.iitm.ac.in`
- **Kaggle Username**: `sb200512` / `24f3002823`
- **Official Submission Notebook**: `DL-24f3002823-notebook-t32026.ipynb`
- **Technical Project Report (R - 15 Marks)**: [`REPORT.md`](REPORT.md) $|$ [`report.tex`](report.tex) $|$ [PDF Version](DL_Project_Report_24F3002823.pdf)
- **Official Public Leaderboard Score**: **`0.75407` (Top 5 on Leaderboard 🏆)**
- **Course Passing Cutoff**: `0.6500` (Surpassed by **+0.10407**)
- **W&B Institution Workspace**: [`24f3002823-indian-institute-of-technology-madras/24f3002823-t32026`](https://wandb.ai/24f3002823-indian-institute-of-technology-madras/24f3002823-t32026)

---

## 🎯 Executive Summary
In flat-rolled industrial steel manufacturing, surface anomalies (micro-pitting, crack inclusions, roll scratches, and surface patches) must be identified accurately at production speeds. Native images (**11,393 training images** and **3,000 test images**) have an extreme **6.25:1 aspect ratio** ($128 \times 800$ resolution) with severe class imbalance: clean defect-free images account for **48.42% (5,516 images)**, while `defect_a` appears in **9.49% (1,081)**, `defect_b` in **2.75% (313)**, `defect_c` in **35.99% (4,100)**, and `defect_d` in **14.98% (1,707)**.

The official evaluation metric pairs a $70\%$ Foreground Dice with a $30\%$ Specificity penalty:
$$\text{Score} = 0.70 \times \text{Foreground Dice} + 0.30 \times \text{Specificity}$$

Standard semantic segmentation models (e.g. ResNet34) plateau at $\sim 0.65$ because $32\times$ downsampling reduces the vertical dimension to just 4 pixels, diluting fine crack boundaries. **SurfaceGuard AI** solves this through three core innovations:
1. **Isotropic 2×2 Feature Recovery (`ScaledUnet`)**: Continuous bilinear interpolation to $256 \times 1600$ before encoder extraction, improving overall validation score by **$+0.017$** ($0.6158 \to 0.6327$), with **$+0.038$** on `defect_b` and **$+0.012$** on `defect_a`.
2. **Visual Representation Scaling (ImageNet-22K ConvNeXt-Base)**: 90.6M parameter U-Net (`88.6M` encoder) pretrained on 14.2M images across 21,841 categories, lifting single-fold OOF up to $0.7462$.
3. **Metric-Aligned 5D Threshold Optimization (`tune2`) & 4-Way TTA**: Multi-dimensional search optimizing binary thresholds, classification gates, and minimum area filters directly on out-of-fold predictions, achieving a record **0.8104 OOF score** and **0.75407 Public Leaderboard score (Top 5)**.

---

## 📊 Model Completion & Comparison (Mandatory Criteria 5a)
Per the IIT Madras evaluation criteria, all models were trained, evaluated on identical 5-fold stratified splits (`verified_model_metrics.json`), and tracked on Weights & Biases (`0.70 * Foreground Dice + 0.30 * Specificity = Combined OOF`):

| Model | Architecture | Pretraining | Parameters | Epochs | Train Loss | Foreground Dice | Specificity | Combined OOF | Public LB Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1a** | **Custom `UnetScratch` (Fold 0)** | None (From Scratch) | 1.9 M | 10 | 0.3422 | 0.3114 | 0.8239 | 0.4651 | OOF Baseline |
| **Model 1b** | **SMP `UnetSC-ResNet18` (Fold 0)** | None (From Scratch) | 14.3 M | 14 | 0.2808 | 0.4085 | 0.8227 | 0.5327 | 0.6015 |
| **Model 2 (F0)** | **`UnetHR-ResNet34` (Fold 0)** | ImageNet-1K (1.28M imgs) | 24.4 M | 32 | 0.2117 | 0.5391 | 0.9038 | 0.6485 | 0.6628 |
| **Model 2 (5F)** | **`UnetHR-ResNet34` (5-Fold OOF)** | ImageNet-1K (1.28M imgs) | 24.4 M | 32/f | 0.2092 | 0.5348 | 0.9076 | 0.6466 | 0.6742 |
| **Model 3 (Champion)** | **Scaled ConvNeXt-Base (5 Folds)** | **ImageNet-22K (14.2M imgs)** | **90.6 M** | **30/f** | **0.1365** | **0.7380** | **0.9794** | **0.8104** | **`0.75407` (Top 5)** |

---

## 🏗️ Repository Architecture
```
24F3002823-dlgenai-project/
├── DL-24f3002823-notebook-t32026.ipynb   # Comprehensive Executed Presentation & Submission Notebook
├── REPORT.md                             # Official Technical Project Report (Markdown)
├── report.tex                            # Official Technical Project Report (Complete LaTeX Source)
├── DL_Project_Report_24F3002823.pdf      # Publication-Ready Compiled PDF for Form 2
├── app.py                                # Streamlit / Hugging Face Spaces Deployment App (Bonus +5)
├── requirements.txt                      # Complete reproducible Python environment
├── README.md                             # Project overview, methodology & benchmarks
├── DEVELOPMENT_LOG.md                    # Chronological milestone log across 4+ weeks
├── PRESENTATION_GUIDE.md                 # Technical viva preparation guide & FAQ
│
├── train_local_champion.py               # Local GPU training, EMA, tune2 & 4-Way TTA pipeline
├── train_unet_scratch_f0.py              # Custom 4-Stage UnetScratch training pipeline
├── verify_and_train_models.py            # Checkpoint OOF Dice/Spec verification suite
├── verified_model_metrics.json           # Exact empirical metrics across saved checkpoints
├── training_overnight.log                # Real local training telemetry log
├── convnext_vm_training.log              # Real remote V100 ConvNeXt-Base training telemetry log
│
├── checkpoints_local/                    # Saved local model checkpoints (.pth)
├── checkpoints_30ep/                     # Saved 30-epoch ConvNeXt-Base checkpoints (.pth)
└── industrial-surface-defect-detection/  # Competition dataset root (11,393 train, 3,000 test)
```

---

## 🔬 Core Technical Innovations

### 1. Isotropic 2×2 Feature Recovery (`ScaledUnet`)
Native $128 \times 800$ steel images suffer from an aggressive spatial bottleneck: a standard $32\times$ encoder downsamples the height to $4\text{px}$. By wrapping the backbone in a continuous bilinear upscaling layer to $256 \times 1600$ and downsampling final logits with spatial average pooling, vertical spatial resolution is preserved ($8 \times 50$ instead of $4 \times 25$), improving overall validation score by $+0.017$ ($0.6158 \to 0.6327$), with $+0.038$ on `defect_b` and $+0.012$ on `defect_a`.

### 2. Metric-Aligned Compound Loss Function
$$\mathcal{L} = 0.40 \cdot \mathcal{L}_{\text{BCE}} + 0.30 \cdot \mathcal{L}_{\text{PosDice}} + 0.20 \cdot \mathcal{L}_{\text{BatchDice}} + 0.10 \cdot \mathcal{L}_{\text{ClsBCE}}$$

### 3. Decoupled 5D Grid Search Optimization (`tune2`)
| Defect Class | $\tau_{\text{bin}}$ | $\tau_{\text{det}}$ | Min Frac ($MF$) | Cls Gate ($CG$) | Peak Gate ($TM$) | Final Dice | Specificity | Class Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **defect_a** (Pitting) | 0.40 | 0.35 | 0.0010 | 0.15 | 0.00 | 0.6514 | 0.9721 | 0.7476 |
| **defect_b** (Crack) | 0.50 | 0.50 | 0.0006 | 0.15 | 0.00 | 0.6543 | 0.9885 | 0.7546 |
| **defect_c** (Scratches) | 0.40 | 0.50 | 0.0006 | 0.25 | 0.00 | 0.7888 | 0.9641 | 0.8414 |
| **defect_d** (Patches) | 0.50 | 0.40 | 0.0010 | 0.15 | 0.55 | 0.8576 | 0.9929 | 0.8982 |

---

## 🏆 Official Competition Results
- **Public Leaderboard Score**: **`0.75407`**
- **Public Leaderboard Standing**: **Top 5**
- **Total Test Images Evaluated**: 3,000 (12,000 predictions across 4 classes)
- **Null Value Count**: Strictly **0** nulls verified.

---
*Developed by Subham Bhat (24F3002823) for the Deep Learning & Generative AI Course Project, IIT Madras.*
