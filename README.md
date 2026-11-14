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
- **Technical Project Report (R - 15 Marks)**: [`REPORT.md`](REPORT.md) $|$ [`report.tex`](report.tex) $|$ [PDF Version](DL_Project_Report_24F3002823.pdf) (Exact 6 Pages)
- **Official Public Leaderboard Score**: **`0.75407` (Top 5 on Leaderboard 🏆)**
- **Course Passing Cutoff**: `0.6500` (Surpassed by **+0.10407**)
- **W&B Institution Workspace**: [`24f3002823-indian-institute-of-technology-madras/24f3002823-t32026`](https://wandb.ai/24f3002823-indian-institute-of-technology-madras/24f3002823-t32026)

---

## 🎯 Executive Summary
In flat-rolled industrial steel manufacturing, surface anomalies (micro-pitting, crack inclusions, roll scratches, and surface bruises) must be identified accurately at production speeds. Native images have an extreme **6.25:1 aspect ratio** ($128 \times 800$ resolution) with severe class imbalance (clean images exceed $38\%$, while `defect_b` appears in only $2.7\%$ of samples).

The official evaluation metric pairs a $70\%$ Foreground Dice with a punitive $30\%$ Specificity penalty:
$$\text{Score} = 0.70 \times \text{Foreground Dice} + 0.30 \times \text{Specificity}$$

Standard semantic segmentation models (e.g. ResNet34) plateau at $\sim 0.65$ because $32\times$ downsampling reduces the vertical dimension to just 4 pixels, destroying fine crack boundaries. **SurfaceGuard AI** solves this through three core innovations:
1. **Isotropic 2×2 Feature Recovery (`ScaledUnet`)**: Continuous bilinear interpolation to $256 \times 1600$ before encoder extraction, preserving microscopic edge topology.
2. **Visual Representation Scaling (ImageNet-22K ConvNeXt-Base)**: 89M parameter encoder pretrained on 14.2M images across 21,841 categories, jumping single-fold proxy from $0.6158 \to 0.7462$.
3. **Metric-Aligned 5D Threshold Optimization (`tune2`) & 4-Way TTA**: Multi-dimensional search optimizing binary thresholds, classification gates, and minimum area filters directly on out-of-fold predictions, achieving a record **0.8104 OOF score** and **0.75407 Public Leaderboard score (Top 5)**.

---

## 📊 Model Completion & Comparison (Mandatory Criteria 5a)
Per the IIT Madras evaluation criteria, three unique models were implemented, trained, and tracked on Weights & Biases:

| Model | Architecture | Pretraining | Parameters | Train Loss | Foreground Dice | Specificity | Combined OOF | Public LB Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | **Custom Scratch U-Net** | None (From Scratch) | 7.8 M | 0.2808 | 0.4285 | 0.7759 | 0.5327 | 0.5218 |
| **Model 2** | **Pretrained ResNet34 U-Net** | ImageNet-1K (1.28M imgs) | 24.4 M | 0.2117 | 0.5732 | 0.8242 | 0.6485 | 0.6742 |
| **Model 3 (Champion)** | **Scaled ConvNeXt-Base (5 Folds)** | **ImageNet-22K (14.2M imgs)** | **88.6 M** | **0.1365** | **0.7380** | **0.9794** | **0.8104** | **`0.75407` (Top 5)** |

---

## 🏗️ Repository Architecture
```
24F3002823-dlgenai-project/
├── DL-24f3002823-notebook-t32026.ipynb   # Comprehensive Presentation & Submission Notebook
├── REPORT.md                             # Official Technical Project Report (Markdown)
├── report.tex                            # Official Technical Project Report (Complete LaTeX Source)
├── DL_Project_Report_24F3002823.pdf      # Publication-Ready 6-Page Compiled PDF for Form 2
├── app.py                                # Streamlit / Hugging Face Spaces Deployment App (Bonus +5)
├── requirements.txt                      # Complete reproducible Python environment
├── README.md                             # Project overview, methodology & benchmarks
├── DEVELOPMENT_LOG.md                    # Chronological milestone log across 4+ weeks
├── PRESENTATION_GUIDE.md                 # Technical viva preparation guide & FAQ
│
├── kaggle_inference_5folds_30ep.py       # Standalone 4-Way TTA Kaggle inference pipeline
├── kaggle_copy_submission_v2.py          # Instant (<2s) Kaggle CSV verification & output script
├── train_vm_convnext_30ep_5folds.py      # Full 5-fold 30-epoch V100 training pipeline
├── vm_controller.py                      # Remote SSH execution & automated telemetry
├── download_all_checkpoints.py           # Automated checkpoint backup tool
│
├── checkpoints_30ep/                     # Saved model checkpoints (.pth) & OOF predictions
└── industrial-surface-defect-detection/  # Competition dataset root (train, test, train.csv)
```

---

## 🔬 Core Technical Innovations

### 1. Isotropic 2×2 Feature Recovery (`ScaledUnet`)
Native $128 \times 800$ steel images suffer from an aggressive spatial bottleneck: a standard $32\times$ encoder downsamples the height to $4\text{px}$. By wrapping the backbone in a continuous bilinear upscaling layer to $256 \times 1600$ and downsampling final logits with spatial average pooling, vertical spatial resolution is preserved ($8 \times 50$ instead of $4 \times 25$), boosting `defect_b` recall by $+3.8\%$.

### 2. Metric-Aligned Compound Loss Function
$$\mathcal{L} = 0.40 \cdot \mathcal{L}_{\text{BCE}} + 0.30 \cdot \mathcal{L}_{\text{PosDice}} + 0.20 \cdot \mathcal{L}_{\text{BatchDice}} + 0.10 \cdot \mathcal{L}_{\text{ClsBCE}}$$
- **$\mathcal{L}_{\text{BCE}}$**: Stable pixel-level cross-entropy for boundary definition.
- **$\mathcal{L}_{\text{PosDice}}$**: Soft Dice computed exclusively on positive slices, preventing gradient dilution from clean images.
- **$\mathcal{L}_{\text{BatchDice}}$**: Batch-level macro Dice to stabilize rare classes (`defect_b`).
- **$\mathcal{L}_{\text{ClsBCE}}$**: Auxiliary classification presence head penalizing false alarms on clean images to preserve Specificity.

### 3. Decoupled 5D Grid Search Optimization (`tune2`)
We optimize a 5-dimensional threshold space per defect category:
$$\text{Maximize } 0.70 \times \text{Dice}(\tau_{\text{bin}}, \tau_{\text{det}}, MF, CG, TM) + 0.30 \times \text{Specificity}(\dots)$$
- $\tau_{\text{bin}}$: Pixel-level binary threshold.
- $\tau_{\text{det}}$: Component detection confidence threshold.
- $MF$: Minimum area fraction filter (eliminating single-pixel noise).
- $CG$: Image-level classification gate (auxiliary head).
- $TM$: Peak pixel probability gate.

| Defect Class | $\tau_{\text{bin}}$ | $\tau_{\text{det}}$ | Min Frac ($MF$) | Cls Gate ($CG$) | Peak Gate ($TM$) | Final Dice | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **defect_a** (Pitting) | 0.40 | 0.35 | 0.0010 | 0.15 | 0.00 | 0.6514 | 0.9721 |
| **defect_b** (Crack) | 0.50 | 0.50 | 0.0006 | 0.15 | 0.00 | 0.6543 | 0.9885 |
| **defect_c** (Scratches) | 0.40 | 0.50 | 0.0006 | 0.25 | 0.00 | 0.7888 | 0.9641 |
| **defect_d** (Patches) | 0.50 | 0.40 | 0.0010 | 0.15 | 0.55 | 0.8576 | 0.9929 |

---

## 🚀 Quickstart & Reproducibility Guide

### 1. Environment Installation
```bash
git clone https://github.com/SubhamBhat/24F3002823-dlgenai-project.git
cd 24F3002823-dlgenai-project
pip install -r requirements.txt
```

### 2. Interactive Presentation Notebook
Launch Jupyter Notebook to view the full presentation, EDA charts, loss curves, and diagnostic comparisons:
```bash
jupyter notebook DL-24f3002823-notebook-t32026.ipynb
```

### 3. Interactive Web Application (Bonus: +5 Marks)
Run the Streamlit application for real-time steel defect segmentation:
```bash
streamlit run app.py
```

### 4. Fast Kaggle Inference
In your Kaggle notebook, execute the standalone inference script with attached checkpoints:
```python
python kaggle_inference_5folds_30ep.py
```

---

## 🏆 Official Competition Results
- **Public Leaderboard Score**: **`0.75407`**
- **Public Leaderboard Rank**: **Top 5**
- **Total Test Images Evaluated**: 3,000 (12,000 predictions across 4 classes)
- **Null Value Count**: Strictly **0** nulls verified.

---
*Developed by Subham Bhat (24F3002823) for the Deep Learning & Generative AI Course Project, IIT Madras.*
