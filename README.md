# A Random Forest Kernel-Weighted Outer-Product-of-Gradient Method and its Application for Imbalanced Classification

## Project Structure

```
code/
├── FOPG_main_auto.R              # Main experiment: DR + classification on 11 datasets
├── SDR_B_Estimation_Experiment.R # Simulation: SDR direction B estimation accuracy
├── ntree_analysis.R              # Sensitivity analysis of ntree in KeRF kernel
├── R/
│   ├── OPG_RBF.R                 # OPG with RBF (Gaussian) kernel
│   ├── OPG_KeRF.R                # OPG with Kernel Random Forest (KeRF)
│   ├── OPG_KeRF_CIL1.R           # OPG_KeRF + CIL weights (f^{hyp} membership)
│   ├── OPG_KeRF_CIL2.R           # OPG_KeRF + CIL weights (f^{cen} membership)
│   ├── drMARS.fit.R              # Dimension Reduction via MARS (wrapper)
│   └── data_read.R               # Load and preprocess 11 benchmark datasets
├── lib/
│   ├── MARS.gradient.R           # Gradient computation for MARS basis functions
│   ├── drMARS.R                  # drMARS core function
│   ├── drMARS.CV.R               # Cross-validation for SDR dimension selection
│   ├── drMARS.iter.R             # Iterative refinement for drMARS
│   └── VarTF.R                   # Variable transform to control kurtosis
├── data/                         # Dataset directory (not included; see below)
```

## Methods

### Sufficient Dimension Reduction (SDR)

| Method | File | Description |
|--------|------|-------------|
| OPG_RBF | `R/OPG_RBF.R` | Outer-Product of Gradients with RBF (Gaussian) kernel |
| OPG_KeRF | `R/OPG_KeRF.R` | OPG with Kernel Random Forest (KeRF) weights |
| OPG_KeRF_CIL1 | `R/OPG_KeRF_CIL1.R` | OPG_KeRF + CIL weights using f^{hyp} (hyperplane-distance membership) |
| OPG_KeRF_CIL2 | `R/OPG_KeRF_CIL2.R` | OPG_KeRF + CIL weights using f^{cen} (class-center distance membership) |
| SIR | R package `dr` | Sliced Inverse Regression |
| drMARS | `R/drMARS.fit.R` + `lib/` | Dimension Reduction via MARS (Liu, Li & Xia, 2023) |

### Classifiers

- **SVM**: Support Vector Machine (R package `e1071`)
- **XGBoost**: Extreme Gradient Boosting (R package `xgboost`)
- **C-RF**: Cost-sensitive Random Forest (R package `randomForest`)

## Datasets

11 benchmark datasets with varying imbalance ratios (IR):

| ID | Name | n | p | IR |
|----|------|---|---|----|
| dt1 | Sports_article | 1000 | 59 | 1.74 |
| dt2 | Vehicle1 | 846 | 18 | 2.90 |
| dt3 | Vehicle3 | 846 | 18 | 2.99 |
| dt4 | Wpbc | 194 | 34 | 3.21 |
| dt5 | NASA CM1 | 344 | 37 | 7.19 |
| dt6 | yeast24 | 514 | 8 | 9.08 |
| dt7 | Mushroom | 1100 | 117 | 10.00 |
| dt8 | Accent_ES | 329 | 12 | 10.34 |
| dt9 | Loan | 517 | 14 | 12.00 |
| dt10 | Water Potability | 1280 | 10 | 15.00 |
| dt11 | Stroke | 3426 | 12 | 18.03 |

Datasets should be placed in the `data/` directory. See `R/data_read.R` for expected file paths and formats.

## Experiments

### 1. Main Experiment (FOPG_main_auto.R)

Four comparison pathways across 11 datasets (50 replications each):

 Path 1: Direct classification (no DR, no sampling)
 Path 2: SMOTE sampling + classification
 Path 3: DR + classification (OPG_RBF, OPG_KeRF, OPG_KeRF_CIL, SIR, drMARS)
 Path 4: SMOTE + DR + classification

Evaluation metrics: AUC, PR-AUC, G-Mean, F1, Kappa, Recall.

```r
source("./R/data_read.R")
# ... then run FOPG_main_auto.R
```

### 2. SDR Direction Estimation (SDR_B_Estimation_Experiment.R)

Simulation study measuring the accuracy of estimated SDR direction matrix B using the distance metric:

$$D(\hat{B}, B) = \|(I_p - B(B'B)^{-1}B')\hat{B}\|_F / \sqrt{d}$$

Models M-A through M-G (Liu et al., 2023), with p ∈ {50, 100}, n ∈ {200, 500}, 50 replications.

### 3. ntree Sensitivity Analysis (ntree_analysis.R)

Evaluates the sensitivity of KeRF kernel to the `ntree` parameter (100–2000) on the Accent_ES dataset (dt8). Outputs PR-AUC vs ntree plot.

## R Package Dependencies

```
caret, dplyr, e1071, earth, foreign, FNN, grf, mda, MASS, moments,
proxy, randomForest, xgboost, yardstick
```

For SIR: R package `dr`; for drMARS: R packages `earth`, `mda`, `e1071`, `moments`.

