# HouseValue-ML: Predicting California Real Estate Prices and Analyzing Housing Market Trends

## Team

| Member | Department | University | Email |
| :--- | :--- | :--- | :--- |
| **Corentin Lepeltier** | Computer Science | Hanyang University (ECE Paris Exchange) | `corentin.lepeltier@edu.ece.fr` |
| **Gabin Flotat** | Computer Science | Hanyang University (ECE Paris Exchange) | `gabin.flotat@edu.ece.fr` |
| **Roméo Poncelet** | Computer Science | Hanyang University (ECE Paris Exchange) | `romeo.poncelet@edu.ece.fr` |

---

## Table of Contents

| Section | Topic | Visuals & Tables |
| :---: | :--- | :--- |
| **I** | [**Introduction**](#i-introduction) | Project overview table & research question |
| **II** | [**Datasets & EDA**](#ii-datasets--eda) | Stats table, California map, target cap, K-Means & PCA |
| **III** | [**Methodology**](#iii-methodology) | End-to-end pipeline diagram, 26 features & 10-model design |
| **IV** | [**Evaluation & Analysis**](#iv-evaluation--analysis) | 10-model benchmark, MLP/LASSO, residuals, TreeSHAP & ablations |
| **V** | [**Related Work & References**](#v-related-work--references) | Key papers & libraries |
| **VI** | [**Conclusion**](#vi-conclusion) | Summary, limitations & future directions |

> **Presentation Video (Under 10 Minutes):** `[Insert YouTube / Video Walkthrough Link Here]`

---

## I. Introduction

| Dimension | Project Specification |
| :--- | :--- |
| **Goal** | Predict median district house prices (`MedHouseVal`) across California and explain key market drivers. |
| **Dataset** | `20,640` California census block groups (`8` raw features -> **`26` engineered features**). |
| **Core Question** | Do tree-based ensembles outperform a regularized Deep Learning MLP on medium-sized tabular data? *(Grinsztajn et al., 2022)* |
| **Best Result** | **`XGBoost (HPO Tuned)`** — **Test RMSE = 40,248 USD** · **Test MAE = 25,847 USD** · **Test R² = 0.8788** (**-46.0% RMSE** vs. initial linear baseline). |

---

## II. Datasets & EDA

### Dataset Profile (`n = 20,640` · `0` Missing Values · `992` Districts Capped at `500,000 USD` = `4.81%`)

| Variable | Unit | Mean | Median | Max | Skewness | Target Corr. (`r`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `MedInc` | 10,000 USD | 3.8707 | 3.5348 | 15.0001 | 1.65 | **+0.6881** |
| `HouseAge` | Years | 28.6395 | 29.0000 | 52.0000 | 0.06 | +0.1056 |
| `AveRooms` | Rooms / household | 5.4290 | 5.2291 | 141.9091 | **20.70** | +0.1519 |
| `AveBedrms` | Bedrooms / household | 1.0967 | 1.0488 | 34.0667 | **31.32** | -0.0467 |
| `Population` | Residents | 1,425.48 | 1,166.00 | 35,682.00 | 4.94 | -0.0246 |
| `AveOccup` | Persons / household | 3.0707 | 2.8181 | 1,243.3333 | **97.64** | -0.0237 |
| `Latitude` | Degrees North | 35.6319 | 34.2600 | 41.9500 | 0.47 | -0.1442 |
| `Longitude` | Degrees West | -119.5697 | -118.4900 | -114.3100 | -0.30 | -0.0460 |
| **`MedHouseVal`** | **Target (100k USD)** | **2.0686** | **1.7970** | **5.0000** | **0.98** | **1.0000** |

### Spatial Distribution, Target Censoring & Correlations

![Spatial Distribution of California Median House Values and K-Means Centroids](assets/figures/01_california_housing_map.png)
*Figure 1: Each dot is one of the 20,640 California districts (color = median price, size = population), overlaid with the 10 K-Means geographic cluster centers fitted on the training set. High-value markets cluster tightly along the Pacific coast (Bay Area, Los Angeles, San Diego), while the inland Central Valley remains much more affordable.*

![Target Distribution and Enriched Correlation Matrix](assets/figures/02_target_distribution_and_correlations.png)
*Figure 2: (a) Distribution of median house values revealing an artificial census ceiling at 500,000 USD affecting 992 districts (4.81%). (b) Correlation matrix showing that income (`MedInc`, +0.69) and engineered coastal distance (`Dist_Coast`) drive linear signal, whereas raw `Latitude` and `Longitude` alone show near-zero linear correlation.*

### Unsupervised Structure: K-Means & PCA

![Unsupervised EDA: K-Means Elbow and PCA](assets/figures/03_unsupervised_eda_pca_kmeans.png)
*Figure 3: (a) K-Means elbow curve on geographic coordinates showing why `k = 10` clusters offers the best compact regional split. (b) 2D PCA projection separating Northern and Southern California (48.4% of variance), while (c) confirms that 6 components retain 97.1% of total feature variance.*

---

## III. Methodology

### End-to-End Leak-Free Pipeline

![End-to-End Leak-Free Machine Learning Pipeline](assets/figures/00_pipeline_architecture.png)
*Figure 4: Overview of our 5-stage leak-free workflow from stratified 80/20 splitting and train-only feature engineering (8 -> 26 features) to 10-model benchmarking, strict 5-Fold CV champion selection, and live inference.*

### Feature Engineering (`8` Raw -> `26` Features)

| Group | Created Features | Purpose |
| :--- | :--- | :--- |
| **Housing Ratios (2)** | `BedroomsRatio`, `RoomsPerPerson` | Break `AveRooms`/`AveBedrms` collinearity (`r = 0.85`) & measure space per resident |
| **Haversine Distances (6)** | `Dist_SF`, `Dist_SJ`, `Dist_LA`, `Dist_SD`, `MinHubDist`, `Dist_Coast` | Exact kilometer distances to major hubs and Pacific coastline |
| **K-Means Proximity (10)** | `GeoClusterSim_0` .. `GeoClusterSim_9` | Gaussian RBF similarity to `k = 10` train-fitted geographic centroids |
| **Linear & MLP Cleaning** | `HeavyTailCleaner` (`0.5%–99.5%` clip + `log1p`) + `StandardScaler` | Stabilize linear hyperplanes and neural gradients against extreme outliers |

### Candidate Models Benchmarked (`10` Models)

| Family | Models & Key Configuration |
| :--- | :--- |
| **Linear & Regularized** | `LinearRegression` (OLS), `RidgeCV` (L2), `LassoCV` (L1), `ElasticNetCV` (L1 + L2) |
| **Deep Learning** | Custom `PyTorchMLPRegressor` (`128 -> 64 -> 32 -> 1`, ReLU, He init, BatchNorm, Dropout `15%`, Adam + L2, Early Stopping) |
| **Tree Ensembles** | `RandomForestRegressor` (`max_depth=18`), `HistGradientBoosting` (L2 vs. L1 loss), `XGBoost` Baseline & HPO (`RandomizedSearchCV`, 18 iters) |

---

## IV. Evaluation & Analysis

### 10-Model Quantitative Benchmark

| Model | Train R² | 5-Fold CV RMSE | 5-Fold CV R² | Spatial CV RMSE | Test MAE (USD) | Test RMSE (USD) | Test R² | Overfit Gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (HPO Tuned)** | 0.9675 | **0.4249 ± 0.0093** | **0.8642** | **0.6925** | **25,847** | **40,248** | **0.8788** | 0.1034 |
| **XGBoost (Baseline)** | 0.9646 | 0.4295 ± 0.0120 | 0.8611 | 0.7519 | 26,236 | 40,851 | 0.8751 | 0.1035 |
| **HistGradientBoosting (L2)** | 0.9408 | 0.4412 ± 0.0115 | 0.8534 | 0.7333 | 27,012 | 41,409 | 0.8717 | 0.0874 |
| **HistGradientBoosting (L1)** | 0.8843 | 0.4512 ± 0.0088 | 0.8468 | 0.7077 | 27,069 | 43,953 | 0.8555 | 0.0374 |
| **Random Forest (Reg.)** | 0.9525 | 0.4556 ± 0.0110 | 0.8438 | 0.6994 | 28,061 | 44,038 | 0.8549 | 0.1088 |
| **PyTorch MLP (Deep Learning)** | 0.8616 | 0.4776 ± 0.0076 | 0.8284 | 0.7301 | 30,538 | 46,193 | 0.8403 | **0.0332** |
| **Linear Regression (OLS)** | 0.7073 | 0.6251 ± 0.0091 | 0.7060 | 0.7264 | 45,195 | 61,464 | 0.7173 | 0.0014 |
| **Ridge Regression (L2)** | 0.7073 | 0.6251 ± 0.0091 | 0.7060 | 0.7277 | 45,196 | 61,464 | 0.7173 | 0.0014 |
| **ElasticNet (L1+L2)** | 0.7060 | 0.6265 ± 0.0099 | 0.7047 | 0.7038 | 45,473 | 61,678 | 0.7154 | 0.0013 |
| **LASSO Regression (L1)** | 0.7045 | 0.6282 ± 0.0101 | 0.7031 | 0.6949 | 45,722 | 61,903 | 0.7133 | 0.0015 |

![Full 10-Model Benchmark and Overfitting Check](assets/figures/04_model_comparison.png)
*Figure 5: (a) Test RMSE across all 10 models (shorter bars = lower error): HPO-tuned XGBoost leads at 40,248 USD, with all tree ensembles outperforming the PyTorch MLP (46,193 USD) and linear baselines (~61,500 USD). (b) Train R² vs. 5-Fold CV R² compares fitting strength against generalization, highlighting the MLP's tightest non-linear gap (0.0332) and XGBoost's highest CV R² (0.8642).*

### Deep Learning Curve & LASSO Feature Selection

![PyTorch MLP Learning Curve and LASSO L1 Sparsity](assets/figures/05_mlp_learning_curve_and_lasso.png)
*Figure 6: (a) PyTorch MLP training vs. validation MSE converging smoothly to its Early Stopping optimum at epoch 77 (validation sits slightly below training because 15% Dropout is active only during training). (b) Standardized LASSO (L1) weights showing automatic feature selection that zeroes 3 redundant features out of 26.*

### Residual Diagnostics & Spatial Error Map

![Predicted vs Actual, Residuals, and Spatial Error Map](assets/figures/06_predicted_vs_actual_and_residuals.png)
*Figure 7: (a) Predicted vs. actual prices for HPO XGBoost (`Test R² = 0.8788`), showing tight alignment until the vertical 5.0 census cap. (b) Residuals stay centered around zero except for the sharp diagonal censoring line (`5.0 - Predicted`), and (c) maps the largest absolute errors directly onto luxury coastal corridors.*

### Explainability: Exact TreeSHAP & Permutation Importance

![Exact TreeSHAP Summary and Permutation Importance](assets/figures/07_shap_and_permutation_importance.png)
*Figure 8: (a) Exact TreeSHAP beeswarm plot showing how much each feature pushes predictions up or down in 100k USD (3 of the top 4 drivers are our engineered features: `Dist_Coast`, `RoomsPerPerson`, `MinHubDist`). (b) Raw permutation importance confirms that shuffling `Latitude` or `Longitude` drops R² by over 0.63 each.*

### Scientific Ablation Studies

![Feature Engineering and Censoring Ablation Studies](assets/figures/08_ablation_studies.png)
*Figure 9: (a) Feature Engineering ablation quantifying the Test RMSE drop from 8 raw to 26 engineered features (-26.9% MLP, -15.8% Linear, -5.4% XGBoost). (b) Census censoring ablation proving error nearly doubles on the 4.81% capped districts (69,780 USD vs. 38,130 USD on uncapped districts).*

| Ablation Study | Comparison | Measured Impact |
| :--- | :--- | :--- |
| **Feature Engineering** | `8` Raw vs. `26` Engineered Features | RMSE drops **-26.93%** (MLP), **-15.80%** (Linear), **-5.36%** (XGBoost) |
| **500k USD Censoring** | Uncapped (`< 500k`) vs. Capped (`>= 500k`) | RMSE **38,130 USD** (uncapped) vs. **69,780 USD** (capped — nearly 2×) |
| **RF Overfitting** | `max_depth=None` vs. `max_depth=16, min_leaf=4` | Train − CV R² gap reduced from **`0.1334`** down to **`0.0963`** |

### Live Single-Sample Inference (`predict_house_value`)

| District Profile | Key Inputs | Predicted Median Value |
| :--- | :--- | ---: |
| **Coastal Bay Area** | `MedInc = 7.80`, San Francisco (`37.75, -122.42`) | **403,419.40 USD** |
| **Inland Central Valley** | `MedInc = 3.10`, Fresno (`36.75, -119.77`) | **79,185.19 USD** |

---

## V. Related Work & References

1. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022.
2. **Pace, R. K., & Barry, R. (1997).** *Sparse Spatial Autoregressions.* Statistics & Probability Letters, 33(3), 291–297.
3. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017.
4. **Géron, A. (2022).** *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.), Chapter 2.
5. **Stack:** `scikit-learn` · `XGBoost` (exact TreeSHAP) · `PyTorch` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn`.

---

## VI. Conclusion

| Key Takeaway | Detail |
| :--- | :--- |
| **Best Model** | **`XGBoost (HPO Tuned)`** achieves **40,248 USD** Test RMSE (**25,847 USD** MAE, **0.8788** R²). |
| **Trees vs. Deep Learning** | All tree ensembles outperform the regularized **PyTorch MLP** (`46,193 USD`), confirming *Grinsztajn et al. (2022)*. |
| **Main Bottleneck** | The `4.81%` census cap at `500,000 USD` accounts for the largest residual errors (`69,780 USD` RMSE). |
| **Future Work** | Tobit censored regression loss, contemporary neighborhood amenities, and XGBoost + MLP stacking. |

---

## Repository Structure & Setup

```text
HouseValue-ML/
├── README.md                  # Visual Tech Blog & Presentation Support
├── requirements.txt           # Python dependencies
├── train.py                   # Reproducible training, HPO, ablations & plotting
├── housing_prediction.ipynb   # Interactive Jupyter notebook
├── src/                       # features.py · models.py · evaluation.py · plots.py
├── assets/figures/            # Figures 00 to 08 (PNG, 200+ DPI)
├── results/metrics.json       # Exact benchmark & ablation metrics
└── models/best_model.joblib   # Persisted XGBoost HPO champion pipeline
```

```bash
git clone https://github.com/Gab1-Flt/HouseValue-ML.git
cd HouseValue-ML
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 train.py
```
