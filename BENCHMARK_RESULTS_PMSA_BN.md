# PMSA-BN Unified Multi-Domain Benchmark Results Log

## 1. Dermatology Domain (DERM)
**Backbone**: `mobilenet_v2` U-Net (320x320)  
**Source**: `ISIC2018` (Auto-trained: Val Dice 0.9067)  
**Targets**: `HAM10000`, `Derm7pt`, `PH2`

| Target | Metric | Source Only | AdaBN | TENT | $\alpha$-BN (Best) | **PMSA-BN (Ours)** | Sig vs AdaBN ($p$-value) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HAM10000** ($n=500$) | Dice | 0.8816 ± 0.138 | 0.7943 ± 0.240 | 0.7937 ± 0.242 | 0.8816 ± 0.140 | **0.8827 ± 0.140 ★** | $p = 7.23 \times 10^{-20}$ ($t=9.52$) |
| | Jaccard | 0.8088 ± 0.169 | 0.7112 ± 0.266 | 0.7113 ± 0.269 | 0.8094 ± 0.171 | **0.8111 ± 0.170 ★** | |
| **Derm7pt** ($n=500$) | Dice | 0.4506 ± 0.370 | 0.4421 ± 0.338 | 0.4458 ± 0.342 | 0.4645 ± 0.355 | **0.4761 ± 0.339 ★** | $p = 5.40 \times 10^{-3}$ ($t=2.79$) |
| | Jaccard | 0.3688 ± 0.330 | 0.3485 ± 0.302 | 0.3536 ± 0.308 | 0.3750 ± 0.318 | **0.3825 ± 0.304 ★** | |
| **PH2** ($n=200$) | Dice | 0.9129 ± 0.090 | 0.8689 ± 0.148 | 0.8743 ± 0.148 | 0.9135 ± 0.088 | **0.9165 ± 0.089 ★** | $p = 2.41 \times 10^{-6}$ ($t=4.86$) |
| | Jaccard | 0.8501 ± 0.126 | 0.7923 ± 0.186 | 0.8010 ± 0.187 | 0.8508 ± 0.125 | **0.8529 ± 0.125 ★** | |

### Reverse Transfer: `PH2` $\to$ `ISIC2018`
- **PMSA-BN (Ours)**: **Dice 0.8456 ± 0.185 ★** | **Jaccard 0.7669 ± 0.218 ★**
- **AdaBN**: Dice 0.6986 ± 0.261 | Jaccard 0.5927 ± 0.283
- **Significance**: $t = 14.60$, $p = 1.60 \times 10^{-41}$

---

## 2. Ophthalmology Domain (OPHTH)
**Backbone**: `mobilenet_v2` U-Net (384x384)  
**Source**: `REFUGE`  
**Targets**: `ORIGA`, `G1020`

| Target | Metric | Source Only | AdaBN | TENT | $\alpha$-BN (Best) | **PMSA-BN (Ours)** | Sig vs AdaBN ($p$-value) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ORIGA** ($n=325$) | **Cup Dice** | 0.7368 ± 0.149 | 0.7661 ± 0.129 | 0.7695 ± 0.125 | 0.7808 ± 0.130 | **0.7809 ± 0.134 ★** | $p = 6.10 \times 10^{-12}$ ($t=7.14$) |
| | **Disc Dice** | 0.8607 ± 0.099 | 0.8914 ± 0.051 | 0.8974 ± 0.050 | 0.8959 ± 0.050 | **0.8963 ± 0.047** | $p(W) = 2.58 \times 10^{-24}$ |
| **G1020** ($n=200$) | **Disc Dice** | 0.6308 ± 0.287 | 0.7946 ± 0.154 | 0.8091 ± 0.155 | 0.7951 ± 0.171 | **0.8112 ± 0.164 ★** | $p = 8.65 \times 10^{-4}$ ($t=3.38$) |
| | **Cup Dice** | 0.4456 ± 0.310 | 0.5133 ± 0.307 | 0.5304 ± 0.307 | 0.5296 ± 0.322 | **0.5432 ± 0.313 ★** | $p(W) = 7.52 \times 10^{-13}$ |

### Batch Size Sweep Robustness (ORIGA, $B=1$ Single-Sample Inference):
- **PMSA-BN (Ours)**: **0.8978 ★** (Highest across all configurations)
- **AdaBN**: 0.8952
- **$\alpha$-BN**: 0.8932
- **Source Only**: 0.8732
