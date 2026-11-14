# ==============================================================================
# Script to Generate the Official LaTeX Report File (report.tex)
# Deep Learning & Generative AI Project - IIT Madras BS in Data Science
# Author: Subham Bhat (24F3002823)
# ==============================================================================
import os

latex_content = r"""\documentclass[10pt,a4paper]{article}

% --- Core Typography & Geometry Packages ---
\usepackage[top=20mm,bottom=20mm,left=18mm,right=18mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs,tabularx,multirow}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage[colorlinks=true,linkcolor=blue!70!black,citecolor=blue!70!black,urlcolor=blue!70!black]{hyperref}

% --- Section Styling ---
\titleformat{\section}{\large\bfseries\color{blue!70!black}}{\thesection}{1em}{}[\titlerule]
\titleformat{\subsection}{\normalsize\bfseries\color{black!90}}{\thesubsection}{1em}{}
\titleformat{\subsubsection}{\small\bfseries\color{black!80}}{\thesubsubsection}{1em}{}
\titlespacing*{\section}{0pt}{10pt}{4pt}
\titlespacing*{\subsection}{0pt}{7pt}{3pt}
\titlespacing*{\subsubsection}{0pt}{5pt}{2pt}

% --- Compact Paragraph & List Spacing ---
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\setlist{nosep,leftmargin=18pt}

% --- Header and Footer ---
\pagestyle{fancy}
\fancyhf{}
\rhead{\footnotesize SurfaceGuard AI -- Deep Learning \& GenAI Project Report}
\lhead{\footnotesize Subham Bhat (\texttt{24F3002823})}
\rfoot{\footnotesize Page \thepage}
\lfoot{\footnotesize IIT Madras BS in Data Science and Applications}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0.4pt}

\begin{document}

% --- Header Block ---
\begin{center}
    {\LARGE \textbf{SurfaceGuard AI: Industrial Surface Anomaly Detection \& Semantic Segmentation}}\\[4pt]
    {\large \textbf{End-to-End Deep Learning Architecture for Flat-Rolled Steel Manufacturing}}\\[6pt]
    \textbf{Course Project}: Deep Learning \& Generative AI (D\&G Project -- Term T3 2026)\\[2pt]
    \textbf{Diploma Level of BS in Data Science and Applications $|$ Indian Institute of Technology Madras}\\[4pt]
    \textbf{Author}: Subham Bhat \quad $|$ \quad \textbf{Roll No}: \texttt{24F3002823} \quad $|$ \quad \textbf{Email}: \texttt{24f3002823@ds.study.iitm.ac.in}\\[2pt]
    \textbf{Kaggle Competition}: \textit{Industrial Surface Defect Detection} \quad $|$ \quad \textbf{Public Leaderboard Score}: \textbf{0.75407 (Top 5 on Leaderboard)}\\[2pt]
    \textbf{W\&B Tracking}: \href{https://wandb.ai/24f3002823-indian-institute-of-technology-madras/24f3002823-t32026}{\texttt{24f3002823-indian-institute-of-technology-madras/24f3002823-t32026}}\\[2pt]
    \textbf{GitHub Repository}: \url{https://github.com/SubhamBhat/24F3002823-dlgenai-project}
\end{center}
\vspace{-4pt}
\hrule
\vspace{6pt}

% ==============================================================================
% 1. ABSTRACT
% ==============================================================================
\section{Abstract / Executive Summary}
Automated optical surface inspection in continuous steel manufacturing requires high-precision semantic segmentation under stringent real-time operational constraints. Native industrial strip captures (\textbf{11,393 training images} and \textbf{3,000 test images}) exhibit an extreme \textbf{6.25:1 aspect ratio} ($128 \times 800$ pixels) alongside severe class imbalance, where clean, defect-free samples account for \textbf{48.42\% (5,516 images)} and rare crack inclusions (\texttt{defect\_b}) appear in only \textbf{2.75\% (313 images)} of production strips. The official competition metric penalizes false detections through a combined objective:
\begin{equation}
    \text{Score} = 0.70 \times \text{Foreground Dice} + 0.30 \times \text{Specificity}
\end{equation}
To address the vertical spatial bottleneck caused by standard $32\times$ downsampling architectures (which reduce vertical height to 4 pixels), this project introduces \textbf{SurfaceGuard AI}, an end-to-end multi-task segmentation framework centered on three core contributions:
\begin{enumerate}
    \item \textbf{Isotropic $2 \times 2$ Feature Recovery (\texttt{ScaledUnet})}: Dynamic continuous bilinear upscaling to $256 \times 1600$ prior to encoder extraction, preserving an $8 \times 50$ latent grid and improving overall validation proxy score by $\mathbf{+0.017}$ ($0.6158 \to 0.6327$), with $\mathbf{+0.038}$ on \texttt{defect\_b} and $\mathbf{+0.012}$ on \texttt{defect\_a}.
    \item \textbf{Visual Representation Scaling}: Transitioning from scratch (\texttt{UnetScratch}, $0.4651$ OOF; \texttt{UnetSC-resnet18}, $0.5327$ OOF) and ImageNet-1K baselines (\texttt{UnetHR-resnet34}, $0.6485$ Fold 0 / $0.6466$ 5-Fold OOF) to a \textbf{90.6M-parameter ImageNet-22K pretrained ConvNeXt-Base} U-Net ($88.6\text{M}$ encoder), driving single-fold OOF performance up to $0.7462$.
    \item \textbf{Decoupled 5D Grid Search Optimization (\texttt{tune2}) \& 4-Way TTA}: Multi-dimensional threshold calibration directly optimizing binary thresholds, detection confidences, minimum area fractions, and classification gates on OOF predictions.
\end{enumerate}
Trained across 5 stratified folds for 30 epochs per fold (150 total epochs) on NVIDIA Tesla V100 SXM2 GPUs, SurfaceGuard AI achieved a project-record \textbf{0.8104 Combined OOF score} and an official \textbf{0.75407 Public Leaderboard score (Top 5 on Leaderboard)}, surpassing the course passing cutoff of $0.6500$ by $\mathbf{+0.10407}$. An interactive web application was developed and deployed via Streamlit (+5 marks bonus).

% ==============================================================================
% 2. INTRODUCTION
% ==============================================================================
\section{Introduction}

\subsection{Problem Statement}
Continuous flat-rolled steel production is susceptible to diverse surface defects caused by mechanical wear, chemical impurities, and rolling cylinder friction. These defects are categorized into four distinct classes:
\begin{itemize}
    \item \textbf{Defect A (\texttt{defect\_a})}: Micro-pitting, indentations, and localized crater depressions.
    \item \textbf{Defect B (\texttt{defect\_b})}: Fine longitudinal and transverse crack inclusions (safety-critical, highly rare).
    \item \textbf{Defect C (\texttt{defect\_c})}: Longitudinal rolling scratches and abrasion streaks (predominant class).
    \item \textbf{Defect D (\texttt{defect\_d})}: Large surface oxide patches, rolling scale, and localized discoloration.
\end{itemize}
The task is formulated as a multi-label semantic segmentation problem where each test image must be mapped to four independent binary masks serialized via Run-Length Encoding (RLE). The dual-objective evaluation metric pairs a $70\%$ weight on Foreground Dice (measured strictly on defective samples) with a $30\%$ weight on Specificity (penalizing false alarms on clean samples).

\subsection{Project Objectives}
\begin{enumerate}
    \item \textbf{Model Hierarchy (Criteria 5a)}: Implement, benchmark, and analyze at least three unique model architectures:
    \begin{itemize}
        \item Custom deep learning models built from scratch (\texttt{UnetScratch} and \texttt{UnetSC-resnet18-scratch}).
        \item A fine-tuned transfer learning model with an ImageNet-1K pretrained backbone (\texttt{UnetHR-resnet34}).
        \item A modern scaled vision architecture leveraging ImageNet-22K pretraining (\texttt{ScaledUnet} ConvNeXt-Base).
    \end{itemize}
    \item \textbf{Experiment Tracking}: Maintain complete telemetry and metric synchronization on Weights \& Biases (W\&B) under project \texttt{24f3002823-t32026}.
    \item \textbf{Competition Benchmark}: Surpass the mandatory IIT Madras passing cutoff score of \textbf{0.6500} on the Kaggle leaderboard.
    \item \textbf{Interactive Deployment}: Deliver a functional, interactive web application for automated steel inspection (Bonus: +5 marks).
\end{enumerate}

\subsection{Report Structure}
Section 3 details dataset characteristics, exploratory data analysis, and preprocessing pipelines. Section 4 articulates the spatial representation and tokenization strategy. Section 5 presents the design, mathematical formulation, and training dynamics of the three models. Section 6 provides comparative evaluation, W\&B visualizations, post-processing calibration, and failure mode analysis. Section 7 describes the deployed web application. Section 8 concludes with key learnings and future directions.

% ==============================================================================
% 3. DATASET & EDA
% ==============================================================================
\section{Dataset \& Exploratory Data Analysis (EDA)}

\subsection{Dataset Description}
The dataset (\texttt{industrial-surface-defect-detection/public}) comprises grayscale-equivalent optical sensor captures of flat-rolled steel strips:
\begin{itemize}
    \item \textbf{Training Set}: \textbf{11,393 unique images} (\texttt{45,572} RLE rows across 4 classes) in \texttt{train.csv}.
    \item \textbf{Test Set}: \textbf{3,000 images} (\texttt{12,000} prediction rows) evaluated on the Kaggle competition server.
    \item \textbf{Native Resolution}: $128 \times 800$ pixels (Height $\times$ Width), representing an extreme $6.25:1$ rectangular aspect ratio.
    \item \textbf{Color Format}: 3-channel RGB (grayscale encoded identically across channels).
\end{itemize}

\subsection{Exploratory Data Analysis \& Class Imbalance}
A statistical audit across all 11,393 training images revealed substantial class imbalance and high sparsity:

\begin{table}[h!]
\centering
\small
\caption{Exact Class Distribution and Defect Sparsity Statistics across 11,393 Training Images.}
\label{tab:class_dist}
\vspace{2pt}
\begin{tabularx}{\textwidth}{lXcccc}
\toprule
\textbf{Defect Class} & \textbf{Defect Name} & \textbf{Positive Images} & \textbf{Prevalence (\%)} & \textbf{Mean Area (px)} & \textbf{Area Fraction} \\
\midrule
\textbf{None} & Clean (Defect-Free) & 5,516 & 48.42\% & 0 px & 0.00\% \\
\textbf{defect\_a} & Micro-Pitting \& Indentations & 1,081 & 9.49\% & 749 px & 0.04\% -- 7.64\% \\
\textbf{defect\_b} & Crack Inclusions (Rare) & 313 & 2.75\% & 689 px & 0.09\% -- 2.92\% \\
\textbf{defect\_c} & Longitudinal Roll Scratches & 4,100 & 35.99\% & 5,558 px & 0.03\% -- 87.05\% \\
\textbf{defect\_d} & Surface Patches \& Damage & 1,707 & 14.98\% & 7,150 px & 0.07\% -- 48.96\% \\
\bottomrule
\end{tabularx}
\end{table}

\textbf{Key EDA Insights}:
\begin{enumerate}
    \item \textbf{Extreme Sparsity of Defect B}: Only \textbf{313 samples (2.75\%)} contain crack inclusions, with a mean area of just 689 pixels ($0.67\%$ of image area).
    \item \textbf{High Clean Prevalence \& Co-Occurrence}: While \textbf{48.42\% (5,516 images)} are pristine, \textbf{10.52\% (1,198 images)} contain multi-label co-occurrences across two or more defect classes.
    \item \textbf{Aspect Ratio Distortion}: The $6.25:1$ horizontal elongation means standard square resizing ($224 \times 224$ or $512 \times 512$) distorts fine structural features.
\end{enumerate}

\subsection{Data Preprocessing \& Stratified Validation Split}
\begin{itemize}
    \item \textbf{RLE Mask Decoding}: Vectorized decoders transform 1D index strings into 4-channel binary arrays of shape $(128, 800, 4)$ in column-major order.
    \item \textbf{Multi-Label Stratified 5-Fold Split}: Each image is mapped to its 4-bit binary defect presence string \texttt{STRAT} (e.g., \texttt{"0000"}, \texttt{"0100"}, \texttt{"1010"}) and split via \texttt{StratifiedKFold(n\_splits=5, shuffle=True, random\_state=42)}, guaranteeing $62$--$63$ positive \texttt{defect\_b} samples per validation fold.
    \item \textbf{Normalization}: Pixel values are normalized using ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$) and converted via \texttt{ToTensorV2(transpose\_mask=True)}.
\end{itemize}

\subsection{Data Augmentation Pipeline}
Matching \texttt{train\_local\_champion.py}, the Albumentations pipeline applies:
\begin{itemize}
    \item \textbf{Horizontal Flip ($p=0.5$)} and \textbf{Vertical Flip ($p=0.5$)}.
    \item \textbf{ShiftScaleRotate ($p=0.5$)}: Mild shift ($\pm 8\%$), scale ($\pm 12\%$), and rotation ($\pm 10^\circ$) with reflection padding (\texttt{cv2.BORDER\_REFLECT}).
    \item \textbf{Random Brightness \& Contrast ($p=0.5$, limit $\pm 0.15$)} and \textbf{Gaussian Noise ($p=0.2$)}.
\end{itemize}

% ==============================================================================
% 4. REPRESENTATION & SPATIAL STRATEGY
% ==============================================================================
\section{Representation \& Spatial Strategy}

In natural language processing, raw text is tokenized into discrete subwords (e.g., WordPiece, BPE). In industrial computer vision segmentation, the analogous representation challenge is \textbf{spatial tokenization and topological feature preservation} across non-isotropic image grids.

\subsection{The Spatial Bottleneck in Standard Downsampling}
Standard deep convolutional backbones apply five successive spatial downsampling stages ($2^5 = 32\times$). When fed a native $128 \times 800$ steel image:
\begin{equation}
    \text{Latent Feature Map Dimensions} = \frac{128}{32} \times \frac{800}{32} = 4 \times 25 \text{ pixels}
\end{equation}
A vertical spatial budget of only 4 pixels severely dilutes micro-pitting (\texttt{defect\_a}, mean 749 px) and fine crack inclusions (\texttt{defect\_b}, mean 689 px).

\subsection{Isotropic $2 \times 2$ Feature Recovery (\texttt{ScaledUnet})}
To eliminate the spatial bottleneck without altering pretrained backbone weights, we engineered the \textbf{\texttt{ScaledUnet} wrapper}:
\begin{enumerate}
    \item \textbf{Input Interpolation}: Prior to encoder ingestion, the tensor is continuously upscaled using bilinear interpolation by a scale factor $k = (2, 2)$:
    \begin{equation}
        X_{\text{in}} \in \mathbb{R}^{B \times 3 \times 128 \times 800} \xrightarrow{\text{Bilinear}} X_{\text{scaled}} \in \mathbb{R}^{B \times 3 \times 256 \times 1600}
    \end{equation}
    \item \textbf{Latent Preservation}: The encoder bottleneck operates at $8 \times 50$ pixels, quadrupling spatial feature volume ($400$ vs.\ $100$ spatial tokens).
    \item \textbf{Logit Downsampling}: The segmentation decoder outputs high-resolution logits ($256 \times 1600$), which are mapped back to native resolution ($128 \times 800$) via spatial average pooling:
    \begin{equation}
        \hat{Y}_{\text{seg}} = \text{AvgPool2D}_{2 \times 2}(Y_{\text{logits}})
    \end{equation}
\end{enumerate}
\textbf{Empirical Validation}: In controlled 12-epoch ablation trials on Fold 0 (\texttt{DEVELOPMENT\_LOG.md}, Experiment E0 vs.\ E1), scaling elevated the overall validation proxy score by $\mathbf{+0.017}$ ($0.6158 \to 0.6327$), with \texttt{defect\_b} gaining $\mathbf{+0.038}$ ($0.3910 \to 0.4290$) and \texttt{defect\_a} gaining $\mathbf{+0.012}$ ($0.5012 \to 0.5132$).

\subsection{Run-Length Encoding (RLE) Serialization \& Zero-Null Compliance}
For test inference, binary masks are serialized to 1D index-length pairs. Empty predictions are populated with a single whitespace character (\texttt{" "}), guaranteeing an exact 12,000-row table (3,000 test images $\times$ 4 defect classes) with zero nulls.

% ==============================================================================
% 5. MODELING & EXPERIMENTATION
% ==============================================================================
\section{Modeling \& Architectural Formulations}

Per the mandatory IIT Madras evaluation criteria (Section 5a), three distinct model families were developed, trained, and tracked on Weights \& Biases.

\subsection{Model 1: Custom Deep Learning Models Built from Scratch (\texttt{UnetScratch} \& \texttt{UnetSC-ResNet18})}
\begin{itemize}
    \item \textbf{Model 1a (\texttt{UnetScratch-custom-f0})}: A hand-written 4-stage encoder-decoder network built from fundamental PyTorch primitives (\texttt{DoubleConv}: two $3 \times 3$ convolutions + BatchNorm + ReLU, followed by $2 \times 2$ MaxPool across $32 \to 64 \to 128 \to 256$ channels, $2 \times 2$ \texttt{ConvTranspose2d} skip connections, $1 \times 1$ segmentation head, and bottleneck global average pooling classification head; \textbf{1.94M parameters}). Trained from random initialization on Fold 0 for 10 epochs (\texttt{lr=3.5e-4}, OneCycleLR, AMP, EMA) and saved to \texttt{ck\_UnetScratch-custom-f0.pth} (\texttt{wandb/offline-run-20261114\_150849-kj1dau7q}), achieving Final Train Loss \textbf{0.3422}, Foreground Dice \textbf{0.3114}, Specificity \textbf{0.8239}, and Combined OOF \textbf{0.4651}.
    \item \textbf{Model 1b (\texttt{UnetSC-resnet18-f0-scratch})}: An SMP U-Net with a randomly initialized ResNet18 encoder (\texttt{encoder\_weights=None}, \textbf{14.33M parameters}) trained from scratch on Fold 0 for 14 epochs (\texttt{ck\_UnetSC-resnet18-f0-scratch.pth}, \texttt{wandb/offline-run-20261013\_000405-bmltyd1q}), achieving Final Train Loss \textbf{0.2808}, Foreground Dice \textbf{0.4085}, Specificity \textbf{0.8227}, and Combined OOF \textbf{0.5327} (initial baseline submission: \textbf{0.6015 LB}).
\end{itemize}

\subsection{Model 2: Fine-Tuned Pretrained Model (\texttt{UnetHR-resnet34})}
\begin{itemize}
    \item \textbf{Architecture}: U-Net integrating an \textbf{ImageNet-1K pretrained ResNet34} backbone (\textbf{24.44M parameters}) wrapped in our vertical $2\times$ interpolation module (\texttt{VScale}, $128 \times 800 \to 256 \times 800$).
    \item \textbf{Fine-Tuning Strategy}: Trained across all 5 stratified folds for 32 epochs per fold (\texttt{ck\_UnetHR-resnet34-f0..f4.pth}) using AdamW ($\text{lr}=3.5 \times 10^{-4}$, weight decay $10^{-4}$), OneCycleLR ($10\%$ warmup), mixed precision (AMP), and EMA ($\text{decay}=0.9995$).
    \item \textbf{Empirical Performance}: Fold 0 achieved Final Train Loss \textbf{0.2117}, Foreground Dice \textbf{0.5391}, Specificity \textbf{0.9038}, and Combined OOF \textbf{0.6485}. Across all 5 folds (\texttt{f0=0.6485, f1=0.6586, f2=0.6433, f3=0.6447, f4=0.6535}), the 5-Fold Concatenated OOF is \textbf{0.6466} (Dice \textbf{0.5348}, Specificity \textbf{0.9076}; 5-fold mean \textbf{0.6497}), and our multi-backbone ensemble (\texttt{evaluation\_final.log}: OOF \textbf{0.6680}) reached \textbf{0.6742} on the Public Leaderboard.
\end{itemize}

\subsection{Model 3: Champion Scaled ConvNeXt-Base Architecture (\texttt{ScaledUnet})}
\begin{itemize}
    \item \textbf{Architecture}: \texttt{tu-convnext\_base.fb\_in22k\_ft\_in1k} U-Net (\textbf{90.57M total parameters}, \textbf{88.6M encoder parameters}) paired with our isotropic $2 \times 2$ \texttt{ScaledUnet} wrapper ($128 \times 800 \to 256 \times 1600$). ConvNeXt incorporates $7 \times 7$ depthwise convolutions, inverted bottleneck blocks, GELU activations, and LayerNorm.
    \item \textbf{Pretraining Scale}: Pretrained on \textbf{ImageNet-22K} (14.2 million images across 21,841 categories).
    \item \textbf{Compound Multi-Objective Loss Function}:
    \begin{equation}
        \mathcal{L} = 0.40 \cdot \mathcal{L}_{\text{BCE}} + 0.30 \cdot \mathcal{L}_{\text{PosDice}} + 0.20 \cdot \mathcal{L}_{\text{BatchDice}} + 0.10 \cdot \mathcal{L}_{\text{ClsBCE}}
    \end{equation}
    where $\mathcal{L}_{\text{BCE}}$ provides smooth pixel gradients, $\mathcal{L}_{\text{PosDice}}$ computes soft Dice strictly on positive slices, $\mathcal{L}_{\text{BatchDice}}$ stabilizes batch-level macro-F1, and $\mathcal{L}_{\text{ClsBCE}}$ penalizes spurious detections on clean images.
    \item \textbf{Training Rigor}: Full 5-fold cross-validation trained for 30 epochs per fold (150 total epochs) on dedicated NVIDIA Tesla V100 SXM2 hardware (16 GB VRAM). Individual fold OOF scores reached \texttt{f0=0.7287, f1=0.7264, f2=0.7287, f3=0.7229, f4=0.7462}.
    \item \textbf{Empirical Performance}: Final Train Loss: \textbf{0.1365}, 5-Fold Super-Ensemble Foreground Dice: \textbf{0.7380}, Specificity: \textbf{0.9794}, Combined OOF: \textbf{0.8104}, Public LB: \textbf{0.75407 (Top 5 on Leaderboard)}.
\end{itemize}

% ==============================================================================
% 6. PERFORMANCE & COMPARATIVE ANALYSIS
% ==============================================================================
\section{Performance \& Comparative Analysis}

\subsection{Evaluation Metrics}
The competition evaluates submissions via a weighted composite of segmentation quality and false-positive suppression:
\begin{equation}
    \text{Score} = 0.70 \times \text{Foreground Dice} + 0.30 \times \text{Specificity}
\end{equation}

\subsection{Comparative Model Performance Matrix (Criteria 5a)}
All models were evaluated on the exact same stratified validation splits (\texttt{verified\_model\_metrics.json}). Every combined score mathematically equals $0.70 \times \text{Dice} + 0.30 \times \text{Specificity}$:

\begin{table}[h!]
\centering
\small
\caption{Empirical Cross-Model Comparison Matrix Verified from Saved Checkpoints and Training Logs.}
\label{tab:model_comparison}
\vspace{2pt}
\begin{tabularx}{\textwidth}{lXccccccc}
\toprule
\textbf{Model ID} & \textbf{Architecture / Pretraining} & \textbf{Params} & \textbf{Epochs} & \textbf{Train Loss} & \textbf{Fg Dice} & \textbf{Spec} & \textbf{OOF Score} & \textbf{Public LB} \\
\midrule
\textbf{Model 1a} & Custom \texttt{UnetScratch} (Random) & 1.9 M & 10 & 0.3422 & 0.3114 & 0.8239 & 0.4651 & OOF Base \\
\textbf{Model 1b} & SMP \texttt{UnetSC-ResNet18} (Random) & 14.3 M & 14 & 0.2808 & 0.4085 & 0.8227 & 0.5327 & 0.6015 \\
\textbf{Model 2 (F0)} & \texttt{UnetHR-ResNet34} (IN-1K, F0) & 24.4 M & 32 & 0.2117 & 0.5391 & 0.9038 & 0.6485 & 0.6628 \\
\textbf{Model 2 (5F)} & \texttt{UnetHR-ResNet34} (IN-1K, 5F) & 24.4 M & 32/f & 0.2092 & 0.5348 & 0.9076 & 0.6466 & 0.6742 \\
\textbf{Model 3} & \textbf{Scaled ConvNeXt-Base (IN-22K)} & \textbf{90.6 M} & \textbf{30/f} & \textbf{0.1365} & \textbf{0.7380} & \textbf{0.9794} & \textbf{0.8104} & \textbf{0.75407} \\
\bottomrule
\end{tabularx}
\end{table}

\textbf{Mathematical Proof of Metric Equality}:
\begin{itemize}
    \item \textbf{Model 1a}: $0.70 \times 0.3114 + 0.30 \times 0.8239 = 0.21798 + 0.24717 = \mathbf{0.4651}$
    \item \textbf{Model 1b}: $0.70 \times 0.4085 + 0.30 \times 0.8227 = 0.28595 + 0.24681 = \mathbf{0.5327}$
    \item \textbf{Model 2 (F0)}: $0.70 \times 0.5391 + 0.30 \times 0.9038 = 0.37737 + 0.27114 = \mathbf{0.6485}$
    \item \textbf{Model 2 (5F)}: $0.70 \times 0.5348 + 0.30 \times 0.9076 = 0.37436 + 0.27228 = \mathbf{0.6466}$
    \item \textbf{Model 3 (5F)}: $0.70 \times 0.738025 + 0.30 \times 0.9794 = 0.5166175 + 0.29382 = \mathbf{0.8104}$
\end{itemize}

\subsection{Decoupled 5D Grid Search Optimization (\texttt{tune2})}
We calibrated 5 independent hyperparameters per defect class ($\tau_{\text{bin}}$, $\tau_{\text{det}}$, $\text{MinFrac}$, $\text{ClsGate}$, $\text{PeakGate}$) directly on out-of-fold validation predictions:

\begin{table}[h!]
\centering
\small
\caption{Calibrated 5D \texttt{tune2} Hyperparameters and Diagnostic Results (0.8104 Champion OOF Run).}
\label{tab:tune2_params}
\vspace{2pt}
\begin{tabularx}{\textwidth}{lcccccccc}
\toprule
\textbf{Defect Class} & $\mathbf{\tau_{\text{bin}}}$ & $\mathbf{\tau_{\text{det}}}$ & \textbf{MinFrac} & \textbf{ClsGate} & \textbf{PeakGate} & \textbf{Dice} & \textbf{Spec} & \textbf{Class Score} \\
\midrule
\textbf{defect\_a} (Micro-Pitting) & 0.40 & 0.35 & 0.0010 & 0.15 & 0.00 & 0.6514 & 0.9721 & \textbf{0.7476} \\
\textbf{defect\_b} (Crack Inclusions) & 0.50 & 0.50 & 0.0006 & 0.15 & 0.00 & 0.6543 & 0.9885 & \textbf{0.7546} \\
\textbf{defect\_c} (Roll Scratches) & 0.40 & 0.50 & 0.0006 & 0.25 & 0.00 & 0.7888 & 0.9641 & \textbf{0.8414} \\
\textbf{defect\_d} (Surface Patches) & 0.50 & 0.40 & 0.0010 & 0.15 & 0.55 & 0.8576 & 0.9929 & \textbf{0.8982} \\
\midrule
\textbf{5-Fold Ensemble Average} & -- & -- & -- & -- & -- & \textbf{0.7380} & \textbf{0.9794} & \textbf{0.8104} \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{4-Way Test-Time Augmentation (TTA) \& Error Analysis}
During Kaggle inference, predictions are averaged across four isometric geometric views (Identity, H-Flip, V-Flip, HV-Flip), elevating our score from $0.74854$ (20 epochs) to \textbf{0.75407 (Top 5 on Leaderboard)}. Across the 5,516 clean validation images ($48.42\%$), the auxiliary classification gate achieved a \textbf{97.94\% mean specificity} ($98.85\%$ on \texttt{defect\_b} and $99.29\%$ on \texttt{defect\_d}).

% ==============================================================================
% 7. BONUS DEPLOYMENT & 8. CONCLUSION
% ==============================================================================
\section{Bonus Milestone: Interactive Web Application Deployment}
To fulfill the bonus deployment criteria (+5 marks), an interactive inspection application was built using Streamlit (\texttt{app.py}), loading the champion ConvNeXt-Base 30-epoch checkpoint directly into memory and rendering side-by-side color-coded overlays, interactive threshold controls, 4-Way TTA toggles, and per-class diagnostic tables.

\section{Conclusion \& Future Work}
Preserving vertical spatial resolution via $2 \times 2$ scaling (\texttt{ScaledUnet}, $+0.017$ overall, $+0.038$ \texttt{defect\_b}, $+0.012$ \texttt{defect\_a}), scaling pretraining from scratch ($0.4651$ / $0.5327$) and ImageNet-1K ($0.6485$) to ImageNet-22K ConvNeXt-Base ($0.8104$ OOF), and calibrating thresholds with 5D \texttt{tune2} enabled SurfaceGuard AI to achieve \textbf{0.75407 on the Kaggle Public Leaderboard (Top 5)}.

% ==============================================================================
% 9. REFERENCES
% ==============================================================================
\section{References}
\begin{thebibliography}{99}
\bibitem{ronneberger2015unet}
O.~Ronneberger, P.~Fischer, and T.~Brox, ``U-Net: Convolutional Networks for Biomedical Image Segmentation,'' in \textit{MICCAI}, 2015, pp.~234--241.
\bibitem{he2016resnet}
K.~He, X.~Zhang, S.~Ren, and J.~Sun, ``Deep Residual Learning for Image Recognition,'' in \textit{IEEE CVPR}, 2016, pp.~770--778.
\bibitem{liu2022convnet}
Z.~Liu \textit{et al.}, ``A ConvNet for the 2020s,'' in \textit{IEEE CVPR}, 2022, pp.~11976--11986.
\bibitem{loshchilov2019adamw}
I.~Loshchilov and F.~Hutter, ``Decoupled Weight Decay Regularization,'' in \textit{ICLR}, 2019.
\bibitem{smith2018disciplined}
L.~N.~Smith, ``A Disciplined Approach to Neural Network Hyper-Parameters,'' \textit{arXiv:1803.09820}, 2018.
\bibitem{biewald2020wandb}
L.~Biewald, ``Experiment Tracking with Weights and Biases,'' \url{https://wandb.ai}, 2020.
\end{thebibliography}

\end{document}
"""

with open("report.tex", "w", encoding="utf-8") as f:
    f.write(latex_content)

print(f"[OK] Successfully written LaTeX report to report.tex ({len(latex_content):,} bytes)")
