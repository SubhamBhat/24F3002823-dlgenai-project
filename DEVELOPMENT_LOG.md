# SurfaceGuard AI – Development Log & Research Trail

> **Project**: Industrial Surface Defect Detection (DL & GenAI Course Project)  
> **Student**: Subham Bhat (Roll: 24F3002823)  
> **Timeline**: 2026-10-04 to 2026-10-17 (Recorded working sessions, Asia/Kolkata)

---

## 📅 Chronological Development Matrix

| Date | File / Artifact | What It Did | Result / Metric |
| :--- | :--- | :--- | :--- |
| **2026-10-04 – 10-07** | `surfaceguard.py`, `surfaceguard_kaggle.ipynb`, `surfaceguard_final.*`, `surfaceguard_v2*`, `surfaceguard_v3_single_cell.py` | Base pipeline: ResNeXt50 / EfficientNet-B3 U-Net / U-Net++, 5-fold CV, EMA, 4-way flip TTA, per-class threshold tuning | LB 0.65596 $\rightarrow$ 0.66777 $\rightarrow$ 0.66974 $\rightarrow$ **0.67297** |
| **2026-10-07** | `surfaceguard_v4_stage2_cell.py` | Second-stage refinement experiments | No gain recorded |
| **2026-10-07** | `surfaceguard_local_res_test.py` | Local fold-0 test at 256×800 resolution | Resolution probe |
| **2026-10-10** | `surfaceguard_v5_hires_cell.py` | 2× vertical-scale wrapper (`VScale`), `UnetHR` architecture | Single-model gain +0.005 to +0.015 |
| **2026-10-10** | `surfaceguard_v6_pseudolabel_cell.py` | Group ensembling, pseudo-label training on test images | Base + 4 HR folds: **LB 0.6742** (Peak Base) |
| **2026-10-11** | `surfaceguard_v7_diagnose_cell.py` | Decoupled thresholds + max-prob gate (`tune2`); error diagnostics | LB 0.6672 (base-only) |
| **2026-10-11** | `surfaceguard_v8_cell.py` | Learned per-image mask extent (`post2`); light augmentation test | +0.003 OOF |
| **2026-10-11** | `surfaceguard_v9_cell.py` | 3× vertical scale + light aug pilot; RAM-leak diagnosis | +0.0044 on fold 0 only |
| **2026-10-11** | `surfaceguard_v10_cell.py` | Duplicate search and mask-shape post-processing | LB 0.67118 (base-only); post-processing gives $\le$ +0.0003 |
| **2026-10-11** | `surfaceguard_v11_cell.py` | FPN + Lovász folds, from-scratch requirement baseline, W&B logging, BN-adapted submission | Modular baseline framework |
| **2026-10-12** | `surfaceguard_v12_cell.py` | `FPNHRLV`, Lovász loss, balanced sampling, enhanced `post2+`, dual calibrated submission | Experimental pipeline |
| **2026-10-12** | `surfaceguard_v13_cell.py` | Standalone zero-checkpoint pipeline (trains from scratch, single-results mode) | Architecture probe |
| **2026-10-12** | `surfaceguard_v14_cell.py` | 5-fold full CV champion pipeline (fixes v13 post2 in-sample overfit, clean sampling for defect_b) | 5-fold ensemble design |
| **2026-10-12 – 10-15** | `train_local_champion.py` | Full multi-architecture 10-fold local training run (ResNet34 f0-f4 + ResNeXt50 f0-f4, 30-32 epochs, OneCycleLR, EMA, auto-resume) | Trained 10 champion checkpoints (single-fold scores 0.643–0.670) |
| **2026-10-15** | `generate_final_submission.py` | Master 10-model leak-free 5-fold OOF tuning + 40-pass flip TTA inference | Master OOF Proxy: **0.6680**; LB: **0.66277** |
| **2026-10-15** | `diagnose_fold0.py` | Per-defect error decomposition by GT-size quartile, detection recall, mask bloat, oracle threshold bounds | Pinpointed small defect bottleneck: defect_a recall 0.736, defect_b bloat 1.41× |
| **2026-10-16 – 10-17** | `kaggle_experiments_fold0.py` | Controlled 12-epoch variant benchmarks (E0 Base, E1 2×2 upscale, E2 UnetPlusPlus, E3 Lovász) on V100 GPU | E0: 0.6158, **E1 (2×2): 0.6327 (+0.017)**, E2: 0.6252, E3: 0.5334 |
| **2026-10-19 – 10-20** | `convnext_experiment.py`, `train_convnext_5folds.py`, `generate_convnext_submission.py` | ImageNet-22K Pretrained Backbone Upgrade: ConvNeXt-Base (`tu-convnext_base.fb_in22k_ft_in1k`) + 2×2 isotropic scaling + EMA + compound loss | F0: 0.6957, F1: 0.7034, F2: 0.7209. **3-Fold OOF: 0.7525**. **Public LB: 0.72463** (Record High) |
| **2026-10-20** | `train_074_pipeline.py`, `vm_setup.sh` | Dual-backbone heterogeneous ensemble (ConvNeXt-Base + Swin-Base Transformer IN-22K), 20-epoch schedule with early stopping, BS=16 on 32GB V100 | Fold 0 ConvNeXt reached **0.7217** single-fold peak; pipeline targets **0.740+** |

---

## 🔬 Key Engineering Insights & Methodological Findings

1. **Resolution Scaling**:
   - Native images are $128 \times 800$. Standard 32× downsampling creates an aggressive $4 \times 25$ feature map bottleneck.
   - Initial 2× vertical scaling (`VScale`) improved vertical defect capture (+0.005 to +0.015).
   - Full 2×2 isotropic scaling ($256 \times 1600$) tested in E1 gave a distinct +0.017 gain over control at 12 epochs, particularly recovering defect_b (+0.038) and defect_a (+0.012).

2. **Metric & Threshold Decoupling**:
   - The competition metric is $0.7 \times \text{FgDice} + 0.3 \times \text{Specificity}$.
   - Decoupled detection vs. extent thresholds (`tune2`) correctly optimize this trade-off without risking false positive explosions.
   - Overly aggressive precision gating (hard-capping defect_b) leads to severe false-negative penalties; natural OOF-tuned thresholds without artificial clamping yield the highest sustained score.

3. **Loss Dynamics**:
   - Lovász loss alone (`E3`) converged too slowly on short schedules (score 0.5334 vs 0.6158).
   - Compound loss ($0.40 \text{ BCE} + 0.30 \text{ PosDice} + 0.20 \text{ BatchDice} + 0.10 \text{ ClsBCE}$) with exponential moving average (EMA) produced the most consistent training stability across all folds.

4. **Backbone Pretraining Scale (ImageNet-1K vs ImageNet-22K)**:
   - Upgrading from IN-1K backbones (ResNet34/ResNeXt50) to ImageNet-22K pretrained representations (`convnext_base.fb_in22k_ft_in1k`) produced the single largest leap of the project: +0.080 on single-fold proxy (0.6158 -> 0.6957 -> 0.7217) and **0.72463 on Public LB**.
   - 21,841-class pretraining enables the model to accurately segment rare defect boundaries (`defect_a` and `defect_b`) without false positive noise.

5. **Submission Verification & Formatting**:
   - Kaggle's evaluation pipeline requires an `ID` index matching `sample_submission.csv`.
   - Empty mask entries must contain a whitespace character `' '` to avoid being parsed as `NaN` / `NULL`.
