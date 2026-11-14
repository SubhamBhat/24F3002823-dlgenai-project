# ==============================================================================
# Script to Generate the Official Comprehensive Project Report (R - 15 Marks)
# Deep Learning & Generative AI Project (IIT Madras BS in Data Science)
# Student: Subham Bhat (24F3002823)
# ==============================================================================
import os
import subprocess
import markdown

REPORT_MD_PATH = "REPORT.md"
REPORT_HTML_PATH = "REPORT.html"
REPORT_PDF_PATH = "DL_Project_Report_24F3002823.pdf"

md_content = r"""# SurfaceGuard AI: Industrial Surface Anomaly Detection & Segmentation
## End-to-End Deep Learning Architecture for Flat-Rolled Steel Manufacturing
**Diploma Level of BS in Data Science and Applications | Indian Institute of Technology Madras**  
**Course Project**: Deep Learning & Generative AI (D&G Project – Term T3 2026)  
**Author**: Subham Bhat (Roll No: `24F3002823` | Email: `24f3002823@ds.study.iitm.ac.in`)  
**Kaggle Competition**: *Industrial Surface Defect Detection* (Public Leaderboard Score: **0.75407** – Top 5)  
**Weights & Biases Project**: [`24f3002823-t32026`](https://wandb.ai/24f3002823-indian-institute-of-technology-madras/24f3002823-t32026)  
**GitHub Repository**: [`SubhamBhat/24F3002823-dlgenai-project`](https://github.com/SubhamBhat/24F3002823-dlgenai-project)  

---

## 1. Abstract / Executive Summary
Automated optical surface inspection in continuous steel manufacturing requires high-precision semantic segmentation under stringent real-time operational constraints. Native industrial strip images (`11,393` training images and `3,000` test images) exhibit an extreme **6.25:1 aspect ratio** ($128 \times 800$ pixels) alongside severe class imbalance, where clean, defect-free samples account for **48.42% (5,516 images)** and rare crack inclusions (`defect_b`) appear in only **2.75% (313 images)** of production strips. The competition metric penalizes false detections through a combined objective:
$$\text{Competition Score} = 0.70 \times \text{Foreground Dice} + 0.30 \times \text{Specificity}$$

To address the vertical spatial bottleneck caused by standard $32\times$ downsampling architectures, this project introduces **SurfaceGuard AI**, an end-to-end multi-task segmentation framework centered on three core contributions:
1. **Isotropic $2 \times 2$ Feature Recovery (`ScaledUnet`)**: Dynamic continuous bilinear upscaling to $256 \times 1600$ prior to encoder feature extraction, preserving microscopic edge topology ($8 \times 50$ latent grid instead of $4 \times 25$) and improving overall validation score by **$+0.017$** ($0.6158 \to 0.6327$), with **$+0.038$** on `defect_b` and **$+0.012$** on `defect_a`.
2. **Visual Representation Scaling**: Transitioning from scratch (`UnetScratch`, $0.4651$ OOF; `UnetSC-resnet18`, $0.5327$ OOF) and ImageNet-1K baselines (`UnetHR-resnet34`, $0.6485$ Fold 0 / $0.6466$ 5-Fold OOF) to a **90.6M-parameter ImageNet-22K pretrained ConvNeXt-Base** U-Net (`88.6M` encoder), driving single-fold OOF performance up to $0.7462$.
3. **Decoupled 5D Grid Search Optimization (`tune2`) & 4-Way TTA**: Multi-dimensional threshold calibration optimizing binary thresholds, component detection confidences, minimum area fractions, and classification gates on OOF predictions.

Trained across 5 stratified folds for 30 epochs per fold (150 total epochs) on NVIDIA Tesla V100 SXM2 GPUs, SurfaceGuard AI achieved a project-record **0.8104 Combined OOF score** and an official **0.75407 Public Leaderboard score (Top 5 on Leaderboard)**, surpassing the course cutoff of $0.6500$ by $+0.10407$. An interactive web application was developed and deployed via Streamlit (+5 marks bonus).

---

## 2. Introduction

### 2.1 Problem Statement
Continuous flat-rolled steel production is susceptible to diverse surface defects caused by mechanical wear, chemical impurities, and rolling cylinder friction. These defects are categorized into four distinct classes:
- **Defect A (`defect_a`)**: Micro-pitting, indentations, and localized crater depressions.
- **Defect B (`defect_b`)**: Fine longitudinal and transverse crack inclusions (safety-critical, highly rare).
- **Defect C (`defect_c`)**: Longitudinal rolling scratches and abrasion streaks (predominant class).
- **Defect D (`defect_d`)**: Large surface oxide patches, rolling scale, and localized discoloration.

The task is formulated as a multi-label semantic segmentation problem where each test image must be mapped to four independent binary masks serialized via Run-Length Encoding (RLE). The dual-objective evaluation metric pairs a $70\%$ weight on Foreground Dice (measured strictly on defective samples) with a $30\%$ weight on Specificity (penalizing false alarms on clean samples). A single false-positive mask on a clean steel strip incurs a severe penalty on the specificity term.

### 2.2 Project Objectives
1. **Model Hierarchy (Criteria 5a)**: Implement, benchmark, and analyze at least three unique model architectures:
   - Custom deep learning models built from scratch (`UnetScratch` and `UnetSC-resnet18-scratch`).
   - A fine-tuned transfer learning model with an ImageNet-1K pretrained backbone (`UnetHR-resnet34`).
   - A modern scaled vision architecture leveraging ImageNet-22K pretraining (`ScaledUnet` ConvNeXt-Base).
2. **Experiment Tracking**: Maintain complete telemetry and metric synchronization on Weights & Biases (W&B) under project `24f3002823-t32026`.
3. **Competition Benchmark**: Surpass the mandatory IIT Madras passing cutoff score of **$0.6500$** on the Kaggle leaderboard.
4. **Interactive Deployment**: Deliver a functional, interactive web application for automated steel inspection (Bonus: +5 marks).

### 2.3 Report Structure
Section 3 details the dataset characteristics, exploratory data analysis, and preprocessing pipelines. Section 4 articulates the spatial representation and tokenization strategy. Section 5 presents the design, mathematical formulation, and training dynamics of the three models. Section 6 provides comparative evaluation, W&B visualizations, post-processing calibration, and failure mode analysis. Section 7 describes the deployed web application. Section 8 concludes with learnings and future research avenues.

---

## 3. Dataset & Exploratory Data Analysis (EDA)

### 3.1 Dataset Description
The dataset (`industrial-surface-defect-detection/public`) comprises grayscale-equivalent optical sensor captures of flat-rolled steel strips:
- **Training Set**: **11,393 unique images** (`45,572` RLE rows across 4 classes) in `train.csv`.
- **Test Set**: **3,000 images** (`12,000` prediction rows) evaluated on the Kaggle server.
- **Native Resolution**: $128 \times 800$ pixels (Height $\times$ Width), representing an extreme $6.25:1$ rectangular aspect ratio.
- **Color Format**: 3-channel RGB (grayscale encoded identically across channels).

### 3.2 Exploratory Data Analysis & Class Imbalance
A statistical audit across all 11,393 training images revealed substantial class imbalance and high sparsity:

| Defect Class | Defect Name | Positive Images | Class Prevalence (%) | Mean Pixel Area | Area Fraction Range |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **None** | Clean (Defect-Free) | 5,516 | 48.42% | 0 px | 0.00% |
| **defect_a** | Micro-Pitting & Indentations | 1,081 | 9.49% | 749 px | 0.04% – 7.64% |
| **defect_b** | Crack Inclusions (Rare) | 313 | 2.75% | 689 px | 0.09% – 2.92% |
| **defect_c** | Longitudinal Roll Scratches | 4,100 | 35.99% | 5,558 px | 0.03% – 87.05% |
| **defect_d** | Surface Patches & Rolling Damage | 1,707 | 14.98% | 7,150 px | 0.07% – 48.96% |

#### Key EDA Insights:
1. **Severe Sparsity of Defect B**: Only **313 samples (2.75%)** contain crack inclusions (`defect_b`), with a mean area of just 689 pixels ($0.67\%$ of the $128 \times 800$ image area).
2. **High Clean Prevalence & Co-Occurrence**: While **48.42% (5,516 images)** are completely defect-free, **10.52% (1,198 images)** contain multi-label co-occurrences across two or more defect classes.
3. **Extreme Aspect Ratio Distortion**: The $6.25:1$ horizontal elongation means standard square resizing ($224 \times 224$ or $512 \times 512$) distorts fine structural features by compressing the horizontal axis while vertically stretching.

### 3.3 Data Preprocessing & Validation Split
- **RLE Mask Decoding**: Vectorized run-length decoders transform 1D index strings into 4-channel binary arrays of shape $(128, 800, 4)$ in column-major order.
- **Multi-Label Stratified 5-Fold Cross-Validation**: Each image is mapped to its 4-bit binary defect combination string `STRAT` (e.g., `"0000"`, `"0100"`, `"1010"`) and split via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, guaranteeing $62$–$63$ positive `defect_b` samples per validation fold.
- **Normalization**: Pixel values are normalized using standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$) and converted via `ToTensorV2(transpose_mask=True)`.

### 3.4 Data Augmentation Strategy
To improve generalization while preserving defect continuity along the rolling axis, the training pipeline (`train_local_champion.py`) applies:
- **Horizontal Flip ($p=0.5$)** and **Vertical Flip ($p=0.5$)**.
- **ShiftScaleRotate ($p=0.5$)**: Mild shift ($\pm 8\%$), scale ($\pm 12\%$), and rotation ($\pm 10^\circ$) with reflection padding (`cv2.BORDER_REFLECT`).
- **Random Brightness & Contrast ($p=0.5$, limit $\pm 0.15$)** and **Gaussian Noise ($p=0.2$)** to simulate optical sensor illumination and noise variations.

---

## 4. Representation & Spatial Strategy

In natural language processing, raw text is tokenized into discrete subwords (e.g., WordPiece, BPE). In industrial computer vision segmentation, the analogous representation challenge is **spatial tokenization and topological feature preservation** across non-isotropic image grids.

### 4.1 The Spatial Bottleneck in Standard Downsampling
Standard deep convolutional backbones (e.g., ResNet, EfficientNet) apply five successive spatial downsampling stages ($2^5 = 32\times$). When fed a native $128 \times 800$ steel image:
$$\text{Latent Feature Map Dimensions} = \frac{128}{32} \times \frac{800}{32} = 4 \times 25 \text{ pixels}$$
A vertical spatial budget of only 4 pixels represents a severe bottleneck: micro-pitting (`defect_a`, mean 749 px) and fine crack inclusions (`defect_b`, mean 689 px) are heavily diluted at the encoder bottleneck.

### 4.2 Isotropic $2 \times 2$ Feature Recovery (`ScaledUnet`)
To eliminate the spatial bottleneck without altering pretrained backbone weights, we engineered the **`ScaledUnet` wrapper** (and vertical $2\times$ `VScale` for local 4 GB VRAM models):
1. **Input Interpolation**: Prior to encoder ingestion, the tensor is continuously upscaled using bilinear interpolation by a scale factor $k = (2, 2)$:
   $$X_{\text{in}} \in \mathbb{R}^{B \times 3 \times 128 \times 800} \xrightarrow{\text{Bilinear}} X_{\text{scaled}} \in \mathbb{R}^{B \times 3 \times 256 \times 1600}$$
2. **Latent Preservation**: The encoder bottleneck operates at $8 \times 50$ pixels, quadrupling spatial feature volume ($400$ vs $100$ spatial tokens).
3. **Logit Downsampling**: The segmentation decoder outputs high-resolution logits ($256 \times 1600$), which are mapped back to native ground-truth resolution ($128 \times 800$) via spatial average pooling:
   $$\hat{Y}_{\text{seg}} = \text{AvgPool2D}_{2 \times 2}(Y_{\text{logits}})$$

**Empirical Validation**: In controlled 12-epoch ablation trials on Fold 0 (`DEVELOPMENT_LOG.md`, Experiment E0 vs E1), scaling elevated the overall validation proxy score by **$+0.017$** ($0.6158 \to 0.6327$), with **`defect_b` gaining $+0.038$** ($0.3910 \to 0.4290$) and **`defect_a` gaining $+0.012$** ($0.5012 \to 0.5132$).

### 4.3 Run-Length Encoding (RLE) Serialization & Zero-Null Compliance
For test inference, binary masks are serialized to 1D index-length pairs. To adhere strictly to Kaggle submission parser requirements and prevent `NaN`/null evaluation crashes, empty predictions are populated with a single whitespace character (`" "`), guaranteeing an exact 12,000-row table (3,000 test images $\times$ 4 defect classes) with zero nulls.

---

## 5. Modeling & Experimentation

Per the mandatory IIT Madras evaluation criteria (Section 5a), three distinct model families were developed, trained, and tracked on Weights & Biases.

```
+-----------------------------------------------------------------------------------+
|                           SURFACEGUARD AI ARCHITECTURES                           |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  [Model 1: From-Scratch U-Nets]          [Model 2: Pretrained UnetHR-ResNet34]    |
|  - 1a: Custom 4-Stage UnetScratch (1.9M) - ImageNet-1K Backbone (24.4M params)    |
|    10 ep Fold 0 -> 0.4651 OOF            - Vertical 2x VScale (256x800)           |
|  - 1b: SMP UnetSC-ResNet18 (14.3M)       - 32 ep x 5 Folds -> 0.6485 F0 /         |
|    14 ep Fold 0 -> 0.5327 OOF / 0.6015 LB  0.6466 5F OOF / 0.6742 LB              |
|                                                                                   |
|  [Model 3: Champion Scaled ConvNeXt-Base (5 Folds, 30 Epochs/Fold)]               |
|  - Backbone: tu-convnext_base.fb_in22k_ft_in1k (90.6M total / 88.6M encoder)      |
|  - Continuous Isotropic 2x2 Upscaling (256x1600 Input -> 8x50 Latent Grid)        |
|  - Compound Multi-Objective Loss: 0.40 BCE + 0.30 PosDice + 0.20 BatchDice + 0.10 Cls |
|  - Exponential Moving Average (EMA) + 5D tune2 Calibration + 4-Way TTA            |
|  - Combined OOF: 0.8104 | Kaggle Public LB: 0.75407 (Top 5 on Leaderboard)        |
+-----------------------------------------------------------------------------------+
```

### 5.1 Model 1: Custom Deep Learning Models Built from Scratch (`UnetScratch` & `UnetSC-ResNet18`)
- **Architecture 1a (`UnetScratch-custom-f0`)**: A hand-written 4-stage encoder-decoder network built from fundamental PyTorch primitives (`DoubleConv`: two $3 \times 3$ convolutions + BatchNorm + ReLU, followed by $2 \times 2$ MaxPool across $32 \to 64 \to 128 \to 256$ channels, $2 \times 2$ `ConvTranspose2d` decoder skip connections, $1 \times 1$ segmentation head, and bottleneck global average pooling classification head; **1.94M parameters**). Trained from scratch on Fold 0 for 10 epochs (`lr=3.5e-4`, OneCycleLR, AMP, EMA) and saved to `ck_UnetScratch-custom-f0.pth` (`wandb/offline-run-20261114_150849-kj1dau7q`), achieving Final Train Loss **0.3422**, Foreground Dice **0.3114**, Specificity **0.8239**, and Combined OOF **0.4651**.
- **Architecture 1b (`UnetSC-resnet18-f0-scratch`)**: An SMP U-Net with a randomly initialized ResNet18 encoder (`encoder_weights=None`, **14.33M parameters**) trained from scratch on Fold 0 for 14 epochs (`ck_UnetSC-resnet18-f0-scratch.pth`, `wandb/offline-run-20261013_000405-bmltyd1q`), achieving Final Train Loss **0.2808**, Foreground Dice **0.4085**, Specificity **0.8227**, and Combined OOF **0.5327** (initial baseline submission: **0.6015 LB**).
- **Critical Finding**: Without ImageNet pretraining, both scratch models converged on dominant categories (`defect_c` and `defect_d`), but struggled on rare crack inclusions (`defect_b`), confirming the necessity of transfer learning priors.

### 5.2 Model 2: Fine-Tuned Pretrained Model (`UnetHR-resnet34`)
- **Architecture**: U-Net integrating an **ImageNet-1K pretrained ResNet34** backbone (**24.44M parameters**) wrapped in our `VScale` vertical $2\times$ interpolation module ($128 \times 800 \to 256 \times 800$).
- **Fine-Tuning Strategy**: Trained across all 5 stratified folds for 32 epochs per fold (`ck_UnetHR-resnet34-f0..f4.pth`) using AdamW (`lr=3.5e-4`, weight decay $10^{-4}$), OneCycleLR ($10\%$ warmup), mixed precision (AMP), and EMA ($\text{decay}=0.9995$).
- **Performance**: Fold 0 achieved Final Train Loss **0.2117**, Foreground Dice **0.5391**, Specificity **0.9038**, and Combined OOF **0.6485**. Across all 5 folds (`f0=0.6485, f1=0.6586, f2=0.6433, f3=0.6447, f4=0.6535`), the 5-Fold Concatenated OOF is **0.6466** (Dice **0.5348**, Specificity **0.9076**; 5-fold mean **0.6497**), and when combined in our local multi-backbone ensemble (`evaluation_final.log`: OOF **0.6680**) reached **0.6742** on the Public Leaderboard.

### 5.3 Model 3: Champion Scaled ConvNeXt-Base Architecture (`ScaledUnet`)
- **Architecture**: `tu-convnext_base.fb_in22k_ft_in1k` U-Net (**90.57M total parameters**, **88.6M encoder parameters**) paired with our isotropic $2 \times 2$ `ScaledUnet` wrapper ($128 \times 800 \to 256 \times 1600$). ConvNeXt modernizes convolutional networks with $7 \times 7$ depthwise convolutions, inverted bottleneck blocks, GELU activations, and LayerNorm.
- **Pretraining Scale**: Pretrained on **ImageNet-22K** (14.2 million images across 21,841 categories).
- **Compound Multi-Objective Loss Function**:
  $$\mathcal{L} = 0.40 \cdot \mathcal{L}_{\text{BCE}} + 0.30 \cdot \mathcal{L}_{\text{PosDice}} + 0.20 \cdot \mathcal{L}_{\text{BatchDice}} + 0.10 \cdot \mathcal{L}_{\text{ClsBCE}}$$
- **Training Rigor**: Full 5-fold cross-validation trained for 30 epochs per fold (150 total epochs) on NVIDIA Tesla V100 SXM2 hardware (16 GB VRAM). Individual fold OOF scores reached `f0=0.7287, f1=0.7264, f2=0.7287, f3=0.7229, f4=0.7462` (`convnext_vm_training.log`).
- **Performance**: Final Train Loss: **0.1365**, 5-Fold Super-Ensemble Foreground Dice: **0.7380**, Specificity: **0.9794**, Combined OOF: **0.8104**, Public LB: **0.75407 (Top 5 on Leaderboard)**.

---

## 6. Performance & Comparative Analysis

### 6.1 Evaluation Metrics
The competition evaluates submissions via a weighted composite of segmentation quality and false-positive suppression:
1. **Foreground Dice ($D$)**: Evaluated exclusively on images containing true defect masks ($|G| > 0$):
   $$D(P, G) = \frac{2 |P \cap G|}{|P| + |G| + \epsilon}$$
2. **Specificity ($S$)**: Evaluated on defect-free strips ($|G| = 0$):
   $$S = \frac{\text{True Negatives}}{\text{True Negatives} + \text{False Positives}}$$
3. **Official Competition Metric**:
   $$\text{Combined Score} = 0.70 \times D + 0.30 \times S$$

### 6.2 Comparative Model Performance Matrix (Criteria 5a)
All models were evaluated on the exact same stratified validation splits (`verified_model_metrics.json`), and every row satisfies $0.70 \times \text{Dice} + 0.30 \times \text{Specificity} = \text{Combined OOF}$:

| Model ID | Architecture | Pretraining Source | Params | Epochs | Train Loss | Fg Dice | Specificity | Combined OOF | Public LB |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1a** | Custom `UnetScratch` (F0) | None (Random Init) | 1.9 M | 10 | 0.3422 | 0.3114 | 0.8239 | 0.4651 | OOF Baseline |
| **Model 1b** | SMP `UnetSC-ResNet18` (F0) | None (Random Init) | 14.3 M | 14 | 0.2808 | 0.4085 | 0.8227 | 0.5327 | 0.6015 |
| **Model 2 (F0)** | `UnetHR-ResNet34` (Fold 0) | ImageNet-1K (1.28M) | 24.4 M | 32 | 0.2117 | 0.5391 | 0.9038 | 0.6485 | 0.6628 |
| **Model 2 (5F)** | `UnetHR-ResNet34` (5-Fold OOF) | ImageNet-1K (1.28M) | 24.4 M | 32/f | 0.2092 | 0.5348 | 0.9076 | 0.6466 | 0.6742 |
| **Model 3** | **Scaled ConvNeXt-Base (5F)** | **ImageNet-22K (14.2M)** | **90.6 M** | **30/f** | **0.1365** | **0.7380** | **0.9794** | **0.8104** | **0.75407 (Top 5)** |

```
+-----------------------------------------------------------------------------------+
|                        PUBLIC LEADERBOARD PROGRESSION                             |
+-----------------------------------------------------------------------------------+
|  Cutoff Requirement: 0.6500                                                       |
|                                                                                   |
|  0.6015 [==== Model 1: Initial Baseline Submission ====]                          |
|  0.6742 [========= Model 2: Pretrained ResNet34 / Multi-Backbone =========]       |
|  0.7246 [============= ConvNeXt-Base (3 Folds, 12 ep) =============]               |
|  0.74854 [=============== ConvNeXt-Base (5 Folds, 20 ep) ===============]         |
|  0.75407 [================= Champion ConvNeXt-Base (5 Folds, 30 ep) =================] |
+-----------------------------------------------------------------------------------+
```

### 6.3 Weights & Biases (W&B) Experiment Tracking
All local and VM runs were logged to `training_overnight.log`, `convnext_vm_training.log`, and W&B run directories under **`24f3002823-indian-institute-of-technology-madras/24f3002823-t32026`**:
- **Loss & Validation Trajectories**: `UnetScratch-custom-f0` descended from $0.6488 \to 0.3422$ (val proxy $0.3024 \to 0.4651$) over 10 epochs. `UnetSC-resnet18-f0-scratch` descended from $0.5781 \to 0.2808$ (val proxy $0.3212 \to 0.5327$) over 14 epochs. `UnetHR-resnet34-f0` converged smoothly from $0.5910 \to 0.2117$ (val proxy $0.4414 \to 0.6485$) over 32 epochs. `ConvNeXt-Base` descended from $0.5640 \to 0.1365$, reaching $0.7462$ single-fold OOF and $0.8104$ 5-fold ensemble OOF.

### 6.4 Decoupled 5D Grid Search Optimization (`tune2`)
We calibrated 5 independent post-processing hyperparameters per defect class directly on out-of-fold validation predictions:
1. $\tau_{\text{bin}}$: Pixel-level threshold for binary mask extent.
2. $\tau_{\text{det}}$: Detection confidence threshold.
3. $\text{MinFrac} (MF)$: Minimum area fraction threshold (discards isolated pixel noise below size $H \times W \times MF$).
4. $\text{ClsGate} (CG)$: Auxiliary classification head probability gate; if $\hat{P}_{\text{cls}} < CG$, the entire mask is suppressed to 0, protecting Specificity.
5. $\text{PeakGate} (TM)$: Maximum pixel probability gate requiring at least one confident pixel before activating the mask.

#### Optimal Calibrated Parameters (`convnext_vm_training.log`):
| Defect Class | $\tau_{\text{bin}}$ | $\tau_{\text{det}}$ | Min Frac ($MF$) | Cls Gate ($CG$) | Peak Gate ($TM$) | Class Dice | Specificity | Final Class Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **defect_a** (Micro-Pitting) | 0.40 | 0.35 | 0.0010 | 0.15 | 0.00 | 0.6514 | 0.9721 | **0.7476** |
| **defect_b** (Crack Inclusions) | 0.50 | 0.50 | 0.0006 | 0.15 | 0.00 | 0.6543 | 0.9885 | **0.7546** |
| **defect_c** (Roll Scratches) | 0.40 | 0.50 | 0.0006 | 0.25 | 0.00 | 0.7888 | 0.9641 | **0.8414** |
| **defect_d** (Surface Patches) | 0.50 | 0.40 | 0.0010 | 0.15 | 0.55 | 0.8576 | 0.9929 | **0.8982** |
| **5-Fold Ensemble Average** | – | – | – | – | – | **0.7380** | **0.9794** | **0.8104** |

### 6.5 4-Way Test-Time Augmentation (TTA)
During Kaggle inference, predictions are averaged across four isometric geometric views (Identity, H-Flip, V-Flip, HV-Flip):
$$\hat{P}_{\text{TTA}} = \frac{1}{4} \left( M(X) + \text{Flip}_H(M(\text{Flip}_H(X))) + \text{Flip}_V(M(\text{Flip}_V(X))) + \text{Flip}_{HV}(M(\text{Flip}_{HV}(X))) \right)$$
Extending training from 20 to 30 epochs per fold with 4-Way TTA elevated our Public Leaderboard score from $0.74854$ to **$0.75407$ (Top 5)**.

### 6.6 Error Analysis & Diagnostic Breakdown
1. **Small-Defect Boundary Dilution (`defect_a` & `defect_b`)**: Pitting (`defect_a`, mean 749 px) and cracks (`defect_b`, mean 689 px) are sensitive to $32\times$ encoder downsampling. Isotropic $2\times2$ scaling (`ScaledUnet`) improved overall validation score by $+0.017$ ($0.6158 \to 0.6327$), with $+0.038$ on `defect_b` and $+0.012$ on `defect_a`.
2. **Multi-Defect Co-Occurrence**: Across the 1,198 images ($10.52\%$) containing multiple defect types, independent sigmoid output channels prevented the mutual suppression inherent to softmax classifiers.
3. **High Specificity Retention on Clean Strips**: Across the **5,516 clean validation images (48.42%)**, the auxiliary classification gate ($CG$) and minimum fraction filter ($MF$) achieved a **97.94% mean specificity** ($98.85\%$ on `defect_b` and $99.29\%$ on `defect_d`).

---

## 7. Bonus Milestone: Interactive Web Application Deployment

To fulfill the bonus deployment criteria (+5 marks), an interactive industrial inspection application was built using Streamlit ([app.py](file:///c:/Users/Subham%20Bhat/Downloads/dlgenai/app.py)).

### 7.1 Architecture & Features
- **Real-Time PyTorch Inference Engine**: Loads the champion ConvNeXt-Base 30-epoch checkpoint (`ck_convnext_base_f4_ep30.pth`) directly into memory using `@st.cache_resource`.
- **Interactive Multi-Source Ingestion**: Pre-loaded industrial samples representing Defects A, B, C, D, and clean steel strips, plus a drag-and-drop file uploader.
- **Dynamic Diagnostics**: Side-by-side visualization of the native $800 \times 128$ strip and color-coded multi-class segmentation overlay, interactive sensitivity slider, 4-Way TTA toggle, and a per-class diagnostic table.

---

## 8. Conclusion, Key Learnings & Future Work

### 8.1 Key Learnings
1. **Spatial Representation Preserves Small Defects**: Preserving the vertical spatial bottleneck via $2 \times 2$ scaling (`ScaledUnet`) yielded a $+0.017$ overall validation gain ($+0.038$ on `defect_b`, $+0.012$ on `defect_a`).
2. **Pretraining Scale is Decisive**: Upgrading from scratch ($0.4651$ / $0.5327$ OOF) and ImageNet-1K ($0.6485$ F0 / $0.6466$ 5F OOF) to ImageNet-22K ConvNeXt-Base ($0.8104$ 5F OOF) provided the feature diversity required for rare defect segmentation.
3. **Metric-Aligned Optimization**: Decoupled 5D post-processing (`tune2`) aligned raw network probabilities with the $70/30$ Dice-Specificity metric.

### 8.2 Future Work
- **Diffusion-Based Data Synthesis**: Conditional diffusion models to synthesize photorealistic crack inclusions (`defect_b`, currently $2.75\%$ prevalence).
- **Knowledge Distillation for Edge Deployment**: Distilling the 5-fold ConvNeXt-Base ensemble into a single quantized TensorRT model for $>100$ FPS line-scan cameras.

---

## 9. References
1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI, 234–241.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE CVPR, 770–778.
3. Liu, Z., Mao, H., Wu, C. Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). *A ConvNet for the 2020s*. IEEE CVPR, 11976–11986.
4. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR.
5. Smith, L. N. (2018). *A Disciplined Approach to Neural Network Hyper-Parameters*. arXiv:1803.09820.
6. Biewald, L. (2020). *Experiment Tracking with Weights and Biases*. Software available from wandb.ai.
"""

with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
    f.write(md_content)
print(f"[OK] Saved markdown report: {REPORT_MD_PATH}")

html_body = markdown.markdown(md_content, extensions=['tables', 'fenced_code'])

html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Deep Learning Project Report - Subham Bhat (24F3002823)</title>
<style>
    @page {{
        size: A4;
        margin: 12mm 14mm 12mm 14mm;
        @bottom-right {{
            content: "Page " counter(page) " of " counter(pages);
            font-size: 7.5pt;
            color: #666;
        }}
    }}
    body {{
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
        font-size: 8.8pt;
        line-height: 1.34;
        color: #1a1a1a;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
    }}
    h1 {{
        font-size: 14pt;
        color: #0b3c5d;
        border-bottom: 1.5px solid #0b3c5d;
        padding-bottom: 2px;
        margin-top: 0;
        margin-bottom: 2px;
        text-transform: uppercase;
        letter-spacing: 0.3px;
    }}
    h2 {{
        font-size: 10.8pt;
        color: #1d2731;
        border-bottom: 1px solid #ddd;
        padding-bottom: 2px;
        margin-top: 9px;
        margin-bottom: 3px;
    }}
    h3 {{
        font-size: 9.6pt;
        color: #328cc1;
        margin-top: 6px;
        margin-bottom: 2px;
    }}
    h4 {{
        font-size: 8.8pt;
        color: #444;
        margin-top: 5px;
        margin-bottom: 2px;
    }}
    p {{
        margin-top: 0;
        margin-bottom: 3px;
        text-align: justify;
    }}
    ul, ol {{
        margin-top: 0;
        margin-bottom: 3px;
        padding-left: 18px;
    }}
    li {{
        margin-bottom: 1px;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 7.6pt;
        margin-top: 3px;
        margin-bottom: 5px;
    }}
    th, td {{
        border: 1px solid #d0d7de;
        padding: 2.5px 4px;
        text-align: left;
    }}
    th {{
        background-color: #f6f8fa;
        font-weight: 600;
        color: #24292f;
    }}
    tr:nth-child(even) {{
        background-color: #fbfcfd;
    }}
    code {{
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 7.8pt;
        background-color: #f3f4f6;
        padding: 1px 3px;
        border-radius: 2px;
    }}
    pre {{
        background-color: #f6f8fa;
        border: 1px solid #e1e4e8;
        border-radius: 4px;
        padding: 5px;
        font-family: 'Consolas', monospace;
        font-size: 6.8pt;
        overflow-x: auto;
        margin: 4px 0;
        line-height: 1.15;
    }}
    pre code {{
        background-color: transparent;
        padding: 0;
    }}
    blockquote {{
        border-left: 3px solid #328cc1;
        margin: 4px 0;
        padding: 3px 8px;
        background-color: #f0f7fb;
        color: #333;
        font-size: 8.4pt;
    }}
    hr {{
        border: 0;
        height: 1px;
        background: #e1e4e8;
        margin: 6px 0;
    }}
    a {{
        color: #0969da;
        text-decoration: none;
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

with open(REPORT_HTML_PATH, "w", encoding="utf-8") as f:
    f.write(html_template)
print(f"[OK] Saved printable HTML report: {REPORT_HTML_PATH}")

edge_paths = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
]
edge_exe = next((p for p in edge_paths if os.path.exists(p)), None)

if edge_exe:
    abs_html = os.path.abspath(REPORT_HTML_PATH)
    abs_pdf = os.path.abspath(REPORT_PDF_PATH)
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        f"--print-to-pdf={abs_pdf}",
        "--no-pdf-header-footer",
        abs_html
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if os.path.exists(abs_pdf):
        print(f"[OK] Successfully compiled publication PDF: {REPORT_PDF_PATH} ({os.path.getsize(abs_pdf)/1024:.1f} KB)")
