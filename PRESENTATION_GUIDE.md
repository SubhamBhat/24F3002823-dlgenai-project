# SurfaceGuard AI – Project Presentation & Methodology Guide
**Author**: Subham Bhat (Roll: 24F3002823)  
**Topic**: High-Performance Industrial Surface Defect Segmentation

---

## 🎯 Executive Summary (The 30-Second Elevator Pitch)
> "Sir, industrial surface defect detection involves extremely thin, high-aspect-ratio images ($128 \times 800$) where defects are rare, irregular, and often span only a few pixels.  
> Standard architectures like ResNet34 hit an early ceiling around ~0.66.  
> We solved this through a three-pillared methodology:
> 1. **Geometric Resolution Scaling (2×2 isotropic upsampling)** to eliminate the feature bottleneck.
> 2. **Scaling Pretraining Representations (ImageNet-22K ConvNeXt & ConvNeXt-V2)** to resolve fine micro-defects.
> 3. **Metric-Aligned Optimization & Heterogeneous Ensembling**, achieving a verified **0.7246+ Public Leaderboard score** and targeting **0.74+** with multi-architecture blending."

---

## 🏗️ 1. Problem Formulation & Unique Challenges
Explain the physical realities of the problem to demonstrate deep problem understanding:
- **Extreme Aspect Ratio**: Native images are $128 \times 800$ pixels (6.25:1 aspect ratio). Standard convolutional networks downsample by 32×, reducing the vertical dimension to just 4 pixels ($4 \times 25$ bottleneck), completely destroying fine defect boundaries.
- **Severe Class Imbalance**: Most images have zero defects. Among defective images, `defect_a` and `defect_b` are extremely rare (<8%), leading naive models to suffer catastrophic false-positive spikes.
- **Competition Metric Nuance**:
  $$\text{Score} = 0.7 \times \text{Foreground Dice} + 0.3 \times \text{Specificity}$$
  Standard cross-entropy ignores the 30% Specificity penalty. A single false positive mask on a negative image zeroes out the specificity term for that sample.

---

## 🔬 2. Key Engineering Innovations (Your Contribution)

### Innovation A: Isotropic 2×2 Feature Recovery (`VScale`)
- **What you did**: Rather than training on native $128 \times 800$, we wrapped the architecture in a continuous interpolation layer that upscales inputs to $256 \times 1600$ and downsamples logits via spatial average pooling.
- **Why it matters**: Preserves vertical spatial resolution in the deepest encoder stages ($8 \times 50$ instead of $4 \times 25$), recovering micro-defects (`defect_b` score jumped by +0.038).

### Innovation B: Backbone Pretraining Paradigm (The 22K Breakthrough)
- **The Experiment**: ResNet34 and ResNeXt50 pretrained on ImageNet-1K (1.2M images, 1,000 classes) plateaued at single-fold OOF scores of ~0.61–0.64.
- **The Leap**: Upgraded to **ConvNeXt-Base** and **ConvNeXt-V2** pretrained on **ImageNet-22K** (14.2M images, 21,841 classes).
- **The Result**: Single-fold proxy jumped from **0.6158 $\to$ 0.7277 (+0.112 overall improvement)**. The massive visual vocabulary of 22K pretraining allows the network to distinguish minute metallic scratches from background surface grain.

### Innovation C: Heterogeneous Multi-Paradigm Ensembling
- **Why not just one model?** We combined two fundamentally different pretraining paradigms:
  1. **ConvNeXt-Base**: Supervised classification pretraining on ImageNet-22K (strong on structural textures).
  2. **ConvNeXt-V2**: Self-supervised Masked Autoencoder (FCMAE) with Global Response Normalization (strong on sharp edge transitions).
- When averaged, their uncorrelated errors cancel out, directly maximizing the **30% Specificity** penalty.

### Innovation D: Compound Loss & Decoupled Threshold Tuning (`tune2`)
- **Loss**:
  $$\mathcal{L} = 0.40 \mathcal{L}_{\text{BCE}} + 0.30 \mathcal{L}_{\text{PosDice}} + 0.20 \mathcal{L}_{\text{BatchDice}} + 0.10 \mathcal{L}_{\text{ClsBCE}}$$
- **Threshold Decoupling**: Rather than a single binary threshold, we optimize a 5-dimensional grid per defect class:
  1. Binary threshold $\tau_{\text{bin}}$
  2. Extent threshold $\tau_{\text{det}}$
  3. Minimum area fraction filter $MF$
  4. Global image-level classification gate $CG$
  5. Peak probability gate $TM$

---

## 📊 3. Quantitative Milestones (Show This Table)

| Phase / Architecture | Pretraining | Folds / Schedule | Validation Proxy | Public LB Score |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet34 Baseline** | ImageNet-1K | Fold 0 (12 ep) | 0.6158 | ~0.648 |
| **ResNet34 + 2×2 Scaling** | ImageNet-1K | Fold 0 (12 ep) | 0.6327 | ~0.662 |
| **10-Model ResNet/ResNeXt Ensemble** | ImageNet-1K | 5 Folds (32 ep) | 0.6680 | 0.6742 |
| **ConvNeXt-Base (Breakthrough)** | ImageNet-22K | 3 Folds (15 ep) | 0.7525 (OOF Ens) | **0.72463** |
| **Dual Heterogeneous Ensemble** | ImageNet-22K (Supervised + FCMAE) | 4 Models (20 ep) | **0.727+ (Single Folds)** | **Target: 0.740+** |

---

## 💬 4. Answers to Anticipated Professor Questions

**Q1: "Why did you choose U-Net over Mask R-CNN or YOLO?"**
> *"Sir, industrial surface defects (micro-cracks, oil smudges, pitting) are non-rigid and lack well-defined bounding boxes. Two-stage instance segmentation introduces bounding box proposal errors, whereas fully convolutional semantic segmentation (U-Net with modern ConvNeXt encoder) preserves precise pixel-level boundaries without spatial discretization."*

**Q2: "Why does ensembling ConvNeXt-V1 and ConvNeXt-V2 help if both are ConvNeXts?"**
> *"Sir, their pretraining objectives are orthogonal. ConvNeXt-V1 was trained via supervised cross-entropy, learning class-discriminative global semantics. ConvNeXt-V2 was trained using self-supervised Masked Autoencoding (FCMAE), reconstructing missing image patches. Because their error distributions are distinct, blending their soft probability maps suppresses false positives, which directly optimizes the 30% Specificity metric."*

**Q3: "Did you use Test-Time Augmentation (TTA)?"**
> *"Yes, sir. We evaluate each test image across three views: original, horizontal flip, and vertical flip, and average the inverted probability masks. This removes orientation-dependent artifacts and stabilizes edge predictions."*

**Q4: "Is your pipeline reproducible and logged?"**
> *"Every training run is tracked live on Weights & Biases under our IIT Madras institution workspace (`24f3002823-indian-institute-of-technology-madras/24f3002823-t32026`), logging epoch losses, learning rate curves, and validation metrics. All code and logs are versioned on GitHub."*
