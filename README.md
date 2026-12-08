# HouseValue-ML: Predicting California Real Estate Prices and Analyzing Housing Market Trends

## Team

| Member | Department | University | Email |
| :--- | :--- | :--- | :--- |
| **Corentin Lepeltier** | Computer Science | Hanyang University (ECE Paris Exchange) | `corentin.lepeltier@edu.ece.fr` |
| **Gabin Flotat** | Computer Science | Hanyang University (ECE Paris Exchange) | `gabin.flotat@edu.ece.fr` |
| **Roméo Poncelet** | Computer Science | Hanyang University (ECE Paris Exchange) | `romeo.poncelet@edu.ece.fr` |

---

## Table of Contents

| Section | Topic | Key Oral Defense Highlights |
| :---: | :--- | :--- |
| **I** | [**Introduction & Executive Summary**](#i-introduction--executive-summary) | Problem formulation (Task, Data, Metric), Grinsztajn et al. (2022) thesis & headline numbers |
| **II** | [**Datasets & Unsupervised EDA**](#ii-datasets--unsupervised-eda) | 3 critical data traps (500k cap, heavy tails, spatial non-linearity) + K-Means & PCA |
| **III** | [**Methodology**](#iii-methodology) | 4 leak-free guarantees, 8 -> 26 features, L1/L2, PyTorch MLP & HPO |
| **IV** | [**Evaluation, Ablations & Interpretability**](#iv-evaluation-ablations--interpretability) | 10-model benchmark, spatial CV, residual diagnostics, exact TreeSHAP & 3 ablation studies |
| **V** | [**Related Work & ITE 351 Course Mapping**](#v-related-work--ite-351-course-mapping) | Strict alignment with Modules 3, 4-1, 4-2, 5 & academic references |
| **VI** | [**Conclusion, Limitations & Future Work**](#vi-conclusion-limitations--future-work) | Final takeaways, honest limitations & concrete next research directions |
| **—** | [**Repository Structure & Setup**](#repository-structure--setup) | Modular `src/` architecture & local reproduction |

> **Presentation Video (Task 2 — Under 10 Minutes):** `[Insert YouTube / Video Walkthrough Link Here]`

---

## I. Introduction & Executive Summary

### Project Overview at a Glance

| Dimension | Summary |
| :--- | :--- |
| **Task (Module 3)** | Continuous supervised regression: predict median house value (`MedHouseVal`) across California census block groups. |
| **Data** | `20,640` block groups from the 1990 U.S. Census (`8` raw socioeconomic & geographic attributes -> **`26` engineered features**). |
| **Core Research Question** | Empirically test **Grinsztajn et al. (2022)** (*ITE 351 Module 3, Slide 30*): *Do tree-based ensembles still outperform a well-regularized Deep Learning MLP on medium-sized tabular data?* |
| **Champion Result** | **`XGBoost (HPO Tuned)`** — selected strictly on 5-Fold CV RMSE — reaches **Test RMSE = 40,248 USD**, **Test MAE = 25,847 USD**, and **Test R² = 0.8788** (**-46.0% RMSE** vs. Stage A linear baseline). |

### Motivation
Real estate valuation sits at the intersection of economics, urban geography, and applied machine learning. Unlike uniform financial assets, residential properties are heterogeneous goods whose value depends jointly on **neighborhood affluence**, **dwelling characteristics** (size, building age, household density), and **non-linear spatial location** (proximity to the Pacific coastline and major metropolitan employment hubs). Manual appraisals are slow, subjective, and difficult to scale consistently across tens of thousands of neighborhoods.

### Expected Outcomes
1. **Exploratory & Unsupervised Insights:** Expose the 3 structural traps of the dataset (census censoring, extreme heavy tails, spatial non-linearity) and uncover regional structure via **K-Means** and **PCA**.
2. **Leak-Free Feature Engineering Pipeline:** Transform `8` raw attributes into `26` domain and geospatial features strictly fitted inside `scikit-learn` `Pipeline` objects.
3. **10-Model Academic Benchmark:** Fairly compare Ordinary Least Squares (`OLS`), regularized linear models (`Ridge` L2, `LASSO` L1, `ElasticNet`), a custom **PyTorch Tabular MLP** (ReLU, He initialization, BatchNorm, Dropout, L2 weight decay, Early Stopping), `RandomForest`, `HistGradientBoosting` (L2 vs. L1 loss), and **HPO-tuned `XGBoost`** across 5-Fold CV, Spatial `GroupKFold`, and a locked hold-out test set.
4. **Scientific Ablations, Residual Analysis & TreeSHAP:** Quantify the exact impact of Feature Engineering, `500,000 USD` censoring, and tree regularization, while explaining predictions with **exact TreeSHAP** and **Permutation Importance**.

---

## II. Datasets & Unsupervised EDA

> **Three Critical Data Challenges Discovered Before Modeling:** (1) **Non-linear coastal geography** (high prices cluster along SF, LA, and San Diego while Central Valley stays affordable); (2) **Artificial right-censoring at 500,000 USD** (`992` blocks = `4.81%`, an irreducible *measurement error* — Module 3, Slide 32); (3) **Extreme heavy tails & collinearity** (`AveOccup` skewness = `97.64`, `AveRooms` skewness = `20.70`, `AveRooms`/`AveBedrms` correlation `r = 0.85`).

### Dataset Overview & Descriptive Statistics
We use the **California Housing Dataset**, originally compiled by Pace and Barry (1997) from the **1990 U.S. Census** (`sklearn.datasets.fetch_california_housing`):
- **Total Observations:** `20,640` census block groups (`16,512` train / `4,128` test via stratified 5-quantile `MedInc` split).
- **Missing Values:** `0` across all columns.
- **Target (`MedHouseVal`):** Median house value in units of `100,000 USD` (mean `2.0686`, median `1.7970`, std `1.1540`, range `0.1500` to `5.0000`).

| Variable | Description (Unit) | Mean | Std Dev | Median | Max | Skewness | Corr. with Target (`r`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MedInc` | Median household income (10,000 USD) | 3.8707 | 1.8998 | 3.5348 | 15.0001 | 1.65 | **+0.6881** |
| `HouseAge` | Median house age (years) | 28.6395 | 12.5856 | 29.0000 | 52.0000 | 0.06 | +0.1056 |
| `AveRooms` | Average rooms per household | 5.4290 | 2.4742 | 5.2291 | 141.9091 | **20.70** | +0.1519 |
| `AveBedrms` | Average bedrooms per household | 1.0967 | 0.4739 | 1.0488 | 34.0667 | **31.32** | -0.0467 |
| `Population` | Total block group population | 1,425.48 | 1,132.46 | 1,166.00 | 35,682.00 | 4.94 | -0.0246 |
| `AveOccup` | Average household occupancy | 3.0707 | 10.3860 | 2.8181 | 1,243.3333 | **97.64** | -0.0237 |
| `Latitude` | Geographic latitude (degrees North) | 35.6319 | 2.1360 | 34.2600 | 41.9500 | 0.47 | -0.1442 |
| `Longitude` | Geographic longitude (degrees West) | -119.5697 | 2.0035 | -118.4900 | -114.3100 | -0.30 | -0.0460 |
| **`MedHouseVal`** | **Target: Median house value (100k USD)** | **2.0686** | **1.1540** | **1.7970** | **5.0000** | **0.98** | **1.0000** |

### Spatial Distribution, Target Capping & Enriched Correlations

![Spatial Distribution of California Median House Values and K-Means Centroids](assets/figures/01_california_housing_map.png)
*Figure 1: Spatial map of California census block groups (`n = 20,640`) colored by median house value and sized by population, overlaid with `k = 10` K-Means geographic centroids learned exclusively on `X_train`.*

![Target Distribution and Enriched Correlation Matrix](assets/figures/02_target_distribution_and_correlations.png)
*Figure 2: (a) Target distribution highlighting the artificial `500,000 USD` census ceiling (`992` blocks, `4.81%`); (b) Pearson correlation matrix showing why raw `Latitude`/`Longitude` have weak linear correlation while engineered `Dist_Coast` strongly correlates negatively with price.*

### Unsupervised Learning EDA: K-Means & PCA (Module 3)

![Unsupervised EDA: K-Means Elbow and PCA](assets/figures/03_unsupervised_eda_pca_kmeans.png)
*Figure 3: (a) K-Means elbow curve minimizing intra-cluster variance `V` on geographic coordinates (`k = 10` selected); (b) 2D PCA projection of zero-centered, standardized features; (c) PCA cumulative variance spectrum (`5` components retain `89.6%`, `6` components retain `97.1%`).*

- **K-Means Geographic Clustering (Module 3, Slides 41–43):** Fitted exclusively on `X_train` coordinates to minimize intra-cluster variance `V`. Selecting `k = 10` via the elbow curve serves two roles: generating 10 Gaussian RBF proximity features (`GeoClusterSim_0..9`) and defining **Spatial `GroupKFold`** folds to test geographic extrapolation.
- **PCA & Data Preprocessing (Extra Reading, pp. 1–3):** After **mean subtraction (zero-centering)** and **standardization**, SVD decomposition of the covariance matrix shows PC1 (`26.3%`) and PC2 (`22.1%`) cleanly separate Northern and Southern California urban corridors, while `6` components preserve `97.1%` of total variance.

---

## III. Methodology

### Four Leak-Free Methodology Guarantees

| Guarantee | Concrete Implementation | Pitfall Prevented |
| :--- | :--- | :--- |
| **1. Stratified Partitioning** | `80% / 20%` train/test split (`16,512` / `4,128`, `random_state=42`) stratified on 5 quantiles of `MedInc`. | Prevents income distribution drift between train and test splits. |
| **2. Train-Only Fitting** | `CaliforniaFeatureEngineer` (K-Means), `HeavyTailCleaner` (0.5%–99.5% clipping), and `StandardScaler` are wrapped inside `scikit-learn` `Pipeline` objects. | Zero data leakage across 5-fold cross-validation and hold-out testing. |
| **3. Locked Test Set** | Champion model selection and `RandomizedSearchCV` HPO rely **exclusively on lowest 5-Fold CV RMSE** — never on test scores. | Eliminates *Test Set Selection Bias*. |
| **4. Overfitting & Spatial Audits** | Track `Train R²` vs. `5-Fold CV R²` alongside `Spatial GroupKFold` (holding out entire K-Means regions). | Diagnoses variance/overfitting and measures true geographic generalization. |

### Domain & Unsupervised Feature Engineering (`src/features.py`: 8 Raw -> 26 Features)

| Feature Family | Created Variables | Domain & Mathematical Rationale |
| :--- | :--- | :--- |
| **Structural Ratios (2)** | `BedroomsRatio` (`AveBedrms / AveRooms`), `RoomsPerPerson` (`AveRooms / AveOccup`) | Breaks the `r = 0.85` collinearity between rooms and bedrooms and captures living space per resident. |
| **Haversine Distances (6)** | `Dist_SF`, `Dist_SJ`, `Dist_LA`, `Dist_SD`, `MinHubDist`, `Dist_Coast` | Converts non-linear 2D coordinates into exact great-circle kilometer distances to California's economic hubs and Pacific coastline. |
| **Unsupervised K-Means RBF (10)** | `GeoClusterSim_0` .. `GeoClusterSim_9` | Gaussian RBF proximity to `k = 10` geographic centroids learned inside `.fit(X_train)` only. |
| **Heavy-Tail Cleaning (Linear & MLP)** | `HeavyTailCleaner` + `StandardScaler` | Train-fitted `0.5%–99.5%` quantile clipping + `log1p` + zero-centering/scaling stabilizes linear hyperplanes and neural network gradients against `AveOccup = 1,243`. |

### Candidate Models & Course Alignment (`src/models.py`)

| Model Family | Configuration & Key Design Choices | ITE 351 Course Concepts |
| :--- | :--- | :--- |
| **Linear Baseline** | `LinearRegression` (OLS) | Supervised regression, MSE objective function |
| **Regularized Linear** | `RidgeCV` (L2), `LassoCV` (L1), `ElasticNetCV` (L1+L2) | Regularized loss `MSE + lambda * R(w)`: **L1 sparsity / automatic feature selection** vs. **L2 diffuse weight decay** (Module 4-2, Slides 9–10 & 28–31) |
| **Deep Learning (PyTorch MLP)** | `PyTorchMLPRegressor`: `128 -> 64 -> 32 -> 1`, **ReLU**, **He initialization** (`sqrt(2/n)`), `BatchNorm1d`, **Dropout (`15%`)**, **Adam + L2 weight decay (`1e-4`)**, **Early Stopping** (`patience=10`, best epoch `77`) | Feedforward, Backpropagation, ReLU solving **Vanishing Gradient** of Sigmoid, **Symmetry Breaking** via He init, Dropout, Early Stopping (Modules 4-1 & 4-2) |
| **Bagging Ensemble** | `RandomForestRegressor` (`n_estimators=200`, `max_depth=18`, `min_samples_leaf=3`) | Decision trees, variance reduction, depth regularization against overfitting |
| **Gradient Boosting (L2 vs. L1)** | `HistGradientBoostingRegressor` comparing `squared_error` (L2) vs. `absolute_error` (L1) | **L2 squared norm** (gradient proportional to error -> sensitive to outliers) vs. **L1 norm** (constant-sign gradient -> outlier-robust) (*Extra Reading*, p. 8) |
| **HPO Gradient Boosting** | `XGBRegressor` tuned via `RandomizedSearchCV` (`18` iters, 5-fold CV, `58.2s`) | **Parameters vs. Hyperparameters** & **HPO** (Module 5); empirical test of **Grinsztajn et al. (2022)** (Module 3) |

*Optimal HPO XGBoost hyperparameters found on 5-Fold CV:* `n_estimators=700`, `learning_rate=0.02`, `max_depth=8`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_lambda=0.5`, `reg_alpha=0.5`, `min_child_weight=1`.

---

## IV. Evaluation, Ablations & Interpretability

> **Key Takeaway:** **`XGBoost (HPO Tuned)`** achieves **Test RMSE = 40,248 USD** (`Test R² = 0.8788`, `Test MAE = 25,847 USD`) — cutting RMSE by **46.0%** vs. the Stage A linear baseline (`74,558 USD`). All three tree-based families outperform our regularized **PyTorch MLP** (`46,193 USD`), directly confirming **Grinsztajn et al. (2022)** on tabular census data.

### Complete 10-Model Benchmark (Train vs. 5-Fold CV vs. Spatial CV vs. Locked Test Set)

| Model | Train R² | 5-Fold CV RMSE (Mean ± Std) | 5-Fold CV R² | Spatial GroupKFold RMSE | Test MAE (USD) | Test RMSE (USD) | Test R² | Overfit Gap (Train − CV R²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (HPO Tuned) — Champion** | 0.9675 | **0.4249 ± 0.0093** | **0.8642** | **0.6925** | **25,847 USD** | **40,248 USD** | **0.8788** | 0.1034 |
| **XGBoost (Baseline)** | 0.9646 | 0.4295 ± 0.0120 | 0.8611 | 0.7519 | 26,236 USD | 40,851 USD | 0.8751 | 0.1035 |
| **HistGradientBoosting (L2 Loss)** | 0.9408 | 0.4412 ± 0.0115 | 0.8534 | 0.7333 | 27,012 USD | 41,409 USD | 0.8717 | 0.0874 |
| **HistGradientBoosting (L1 Loss)** | 0.8843 | 0.4512 ± 0.0088 | 0.8468 | 0.7077 | 27,069 USD | 43,953 USD | 0.8555 | 0.0374 |
| **Random Forest (Regularized)** | 0.9525 | 0.4556 ± 0.0110 | 0.8438 | 0.6994 | 28,061 USD | 44,038 USD | 0.8549 | 0.1088 |
| **PyTorch MLP (Deep Learning)** | 0.8616 | 0.4776 ± 0.0076 | 0.8284 | 0.7301 | 30,538 USD | 46,193 USD | 0.8403 | **0.0332** |
| **Linear Regression (OLS)** | 0.7073 | 0.6251 ± 0.0091 | 0.7060 | 0.7264 | 45,195 USD | 61,464 USD | 0.7173 | 0.0014 |
| **Ridge Regression (L2)** | 0.7073 | 0.6251 ± 0.0091 | 0.7060 | 0.7277 | 45,196 USD | 61,464 USD | 0.7173 | 0.0014 |
| **ElasticNet (L1+L2)** | 0.7060 | 0.6265 ± 0.0099 | 0.7047 | 0.7038 | 45,473 USD | 61,678 USD | 0.7154 | 0.0013 |
| **LASSO Regression (L1)** | 0.7045 | 0.6282 ± 0.0101 | 0.7031 | 0.6949 | 45,722 USD | 61,903 USD | 0.7133 | 0.0015 |

![Full 10-Model Benchmark and Overfitting Check](assets/figures/04_model_comparison.png)
*Figure 4: (a) Test RMSE across all 10 models; (b) Train R² vs. 5-Fold CV R² illustrating the bias-variance trade-off.*

Four analytical insights from the benchmark:
1. **Empirical Confirmation of Grinsztajn et al. (2022):** Tree-based ensembles partition irregular geographic and tabular boundaries more accurately than smooth neural decision surfaces (`40,248 USD` vs. `46,193 USD`). Yet our PyTorch MLP jumps `+12.3` R² points over linear models and achieves the **smallest non-linear overfitting gap (`0.0332`)** thanks to Dropout, L2 weight decay, and Early Stopping.
2. **L2 vs. L1 Loss Trade-Off (`HistGradientBoosting`):** Switching from L2 (`squared_error`) to L1 (`absolute_error`) cuts the Train-to-CV overfitting gap by **more than half** (`0.0874 -> 0.0374`) while keeping Test MAE virtually identical (`27,012` vs. `27,069 USD`).
3. **Spatial Extrapolation (`GroupKFold`):** Holding out entire K-Means geographic regions increases RMSE from `0.4249` to `0.6925`, quantifying spatial autocorrelation. **`XGBoost (HPO Tuned)` (`0.6925`)** and **`LASSO (L1)` (`0.6949`)** generalize best to completely unseen regions.
4. **L1 vs. L2 Regularization:** `Ridge (L2)` edges out `LASSO (L1)` on standard test RMSE (`61,464` vs. `61,903 USD`), whereas `LASSO (L1)` performs automatic feature selection and extrapolates better spatially (`0.6949` vs. `0.7277`).

### Deep Learning Diagnostics (Early Stopping) & LASSO (L1) Feature Selection

![PyTorch MLP Learning Curve and LASSO L1 Sparsity](assets/figures/05_mlp_learning_curve_and_lasso.png)
*Figure 5: (a) PyTorch MLP training vs. validation MSE with Early Stopping (best epoch `77`, best val MSE `0.2040`); (b) LASSO (`alpha = 0.001`) automatically zeroes `3` redundant features (`Dist_LA`, `Dist_SD`, `GeoClusterSim_8`) while prioritizing `BedroomsRatio`, `RoomsPerPerson`, `MedInc`, and `Dist_Coast`.*

> **Why Is Validation Loss Slightly Below Training Loss on the PyTorch MLP?** During training (`model.train()`), `15%` Dropout randomly disables neurons, making the task harder and increasing training MSE. During validation (`model.eval()`), all neurons are active and averaged — a textbook indicator of healthy regularization without overfitting.

### Residual Diagnostics & Spatial Error Map

![Predicted vs Actual, Residuals, and Spatial Error Map](assets/figures/06_predicted_vs_actual_and_residuals.png)
*Figure 6: (a) Predicted vs. actual values for HPO XGBoost (`Test R² = 0.8788`); (b) Residuals vs. predicted values exposing the sharp diagonal censoring line (`Residual = 5.0 - Predicted`); (c) Spatial map of test absolute errors showing errors concentrate along luxury coastal corridors (Bay Area, Santa Barbara, Malibu, San Diego).*

### Explainability: Exact TreeSHAP & Permutation Importance

![Exact TreeSHAP Summary and Permutation Importance](assets/figures/07_shap_and_permutation_importance.png)
*Figure 7: (a) Exact TreeSHAP beeswarm summary (top 12 engineered features) showing both magnitude and direction; (b) Raw 8-feature permutation importance on `X_test` (`10` repeats).*

| TreeSHAP Rank | Feature | Mean \|SHAP\| (`100k USD`) | Economic Direction & Interpretation |
| :---: | :--- | ---: | :--- |
| **1** | `MedInc` | **0.3055** | Higher local household income strongly drives prices up (~30.6k USD average impact). |
| **2** | **`Dist_Coast`** *(engineered)* | **0.2352** | Shorter distance to the Pacific Ocean (blue points) sharply increases property value. |
| **3** | **`RoomsPerPerson`** *(engineered)* | **0.1465** | More rooms per resident indicates spacious single-family homes -> higher valuation. |
| **4** | **`MinHubDist`** *(engineered)* | **0.1074** | Proximity to major California economic hubs boosts demand and land value. |
| **5** | `AveOccup` | 0.0922 | Lower household density correlates with higher-value residential blocks. |
| **6** | `Longitude` & `Latitude` | 0.0755 / 0.0748 | Fine-grained local neighborhood coordinates (top drivers in raw permutation importance: `0.634` and `0.632` R² drop when permuted). |

> **Validation of Feature Engineering:** **3 of the top 4 TreeSHAP drivers** (`Dist_Coast`, `RoomsPerPerson`, `MinHubDist`) are variables we engineered — proving they carry genuine domain signal rather than noise.

### Three Scientific Ablation Studies

![Feature Engineering and Censoring Ablation Studies](assets/figures/08_ablation_studies.png)
*Figure 8: (a) Feature Engineering ablation across Linear, PyTorch MLP, and XGBoost; (b) `500,000 USD` census censoring ablation.*

#### 1. Feature Engineering Ablation (Raw 8 Features vs. Engineered 26 Features)

| Model Family | Raw 8 Features Test RMSE | Engineered 26 Features Test RMSE | RMSE Reduction | Test R² Gain |
| :--- | ---: | ---: | ---: | ---: |
| **PyTorch MLP** | 0.6275 (62,750 USD) | **0.4585 (45,850 USD)** | **-26.93%** | `0.7054 -> 0.8427` (+13.7 pts) |
| **Linear Regression** | 0.7300 (73,000 USD) | **0.6146 (61,464 USD)** | **-15.80%** | `0.6013 -> 0.7173` (+11.6 pts) |
| **XGBoost (Baseline)** | 0.4317 (43,170 USD) | **0.4085 (40,851 USD)** | **-5.36%** | `0.8606 -> 0.8751` (+1.5 pts, then `0.8788` with HPO) |

#### 2. Census Censoring Ablation (`500,000 USD` Cap)

| Evaluation Subset | Test RMSE | Test MAE | Test R² | Diagnostic Conclusion |
| :--- | ---: | ---: | ---: | :--- |
| **Full Test Set (All 4,128 Districts)** | 0.4025 (40,248 USD) | 0.2585 (25,847 USD) | 0.8788 | Strong overall generalization. |
| **Uncapped Districts (`< 500k USD`)** | **0.3813 (38,130 USD)** | **0.2494 (24,940 USD)** | 0.8459 | Low, well-behaved symmetric residuals. |
| **Capped Districts (`>= 500k USD`, 4.81%)** | **0.6978 (69,780 USD)** | **0.4364 (43,640 USD)** | — | **Nearly 2× higher error** due to artificial census truncation. |
| **Retrained Exclusively on Uncapped** | 0.3787 (37,870 USD) | — | 0.8479 | Confirms censoring is irreducible measurement noise. |

#### 3. Random Forest Overfitting Ablation (Bias-Variance Regularization)
Constraining `RandomForest` from unconstrained trees (`max_depth=None, min_samples_leaf=1`: `Train R² = 0.9790`, `CV R² = 0.8456`, **gap = `0.1334`**) to regularized trees (`max_depth=16, min_samples_leaf=4`: `Train R² = 0.9382`, `CV R² = 0.8419`, **gap = `0.0963`**) cleanly reduces variance without harming generalization.

### Single-Sample Live Inference Demonstration (`predict_house_value`)
Using the persisted champion `XGBoost (HPO Tuned)` pipeline (`models/best_model.joblib`):
- **Coastal Bay Area District** (`MedInc = 7.80`, `Latitude = 37.75`, `Longitude = -122.42`): **403,419.40 USD**
- **Inland Central Valley District** (`MedInc = 3.10`, `Latitude = 36.75`, `Longitude = -119.77`): **79,185.19 USD**

---

## V. Related Work & ITE 351 Course Mapping

### Strict Mapping to ITE 351 Course Modules

| ITE 351 Course Module | Exact Course Concepts | How HouseValue-ML Implements It |
| :--- | :--- | :--- |
| **Module 3 (Learning)** | Supervised vs. Unsupervised Learning, *Task / Data / Metric*, K-Means (intra-cluster variance `V`), PCA, Decision Trees, **Grinsztajn et al. (2022)** | Full regression formulation, K-Means elbow (`k = 10`) + RBF features, PCA variance spectrum, empirical Trees vs. PyTorch MLP benchmark. |
| **Modules 4-1 & 4-2 (Neural Networks)** | Perceptron, MLP, Backpropagation, ReLU vs. *Vanishing Gradient*, Dropout, Early Stopping, **L1 (LASSO feature selection)** vs. **L2 (Ridge weight decay)** | Custom `PyTorchMLPRegressor` (`128 -> 64 -> 32`, ReLU, Dropout `15%`, Adam + L2, Early Stopping epoch `77`) + `LassoCV` zeroing 3 redundant features. |
| **Extra Reading (`nn-tech`)** | Zero-centering, Normalization, PCA/SVD, **Symmetry Breaking & He Initialization**, **L2 squared vs. L1 regression loss** | `StandardScaler`, He init (`kaiming_normal_`) in PyTorch MLP, direct L2 vs. L1 loss comparison on `HistGradientBoosting`. |
| **Module 5 (ML Process & AWS)** | **Parameters vs. Hyperparameters**, **HPO**, Train / Validation / Test generalization | `RandomizedSearchCV` HPO on XGBoost (`18` iterations, 5-fold CV), locked test set, persisted `joblib` inference API. |

### Academic References & Libraries
1. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022 Datasets and Benchmarks Track. *(ITE 351 Module 3, Slide 30).*
2. **Pace, R. K., & Barry, R. (1997).** *Sparse Spatial Autoregressions.* Statistics & Probability Letters, 33(3), 291–297.
3. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017.
4. **Géron, A. (2022).** *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media — Chapter 2.
5. **Core Libraries:** `scikit-learn`, `XGBoost` (exact TreeSHAP via `pred_contribs`), `PyTorch`, `NumPy`, `pandas`, `Matplotlib`, `Seaborn`.

---

## VI. Conclusion, Limitations & Future Work

### Final Summary
This Stage B pipeline transforms our initial baseline into a rigorous, reproducible academic benchmark. By combining unsupervised geographic clustering (`K-Means`), domain feature engineering (`8 -> 26` features), regularized linear models (`L1`, `L2`, `ElasticNet`), a custom **PyTorch MLP**, and **HPO-tuned `XGBoost`**, we reduced Test RMSE from **74,558 USD** (Stage A linear baseline) down to **40,248 USD** (`Test R² = 0.8788`, `Test MAE = 25,847 USD`) — while empirically confirming **Grinsztajn et al. (2022)** and proving via **TreeSHAP** that our engineered geographic and housing ratios drive the model's predictions.

### Honest Limitations & Concrete Future Work
1. **Artificial Census Censoring (`500,000 USD`):** Our ablation proved error nearly doubles on the `4.81%` capped districts (`69,780` vs. `38,130 USD`). *Next step:* train with a **Tobit censored regression loss** to model upper truncation explicitly.
2. **1990 Historical Census & Missing Amenities:** Block-level 1990 data lacks modern neighborhood drivers (transit access, school ratings, crime rates). *Next step:* enrich with contemporary parcel and amenity datasets.
3. **Spatial Extrapolation Gap (`GroupKFold`):** While HPO XGBoost and LASSO L1 extrapolate best to unseen regions (`0.6925` and `0.6949`), *next step:* evaluate a **Stacking ensemble** combining XGBoost (sharp local splits) with our low-variance PyTorch MLP (smooth global trends).

---

## Repository Structure & Setup

```text
HouseValue-ML/
├── README.md                            # Complete ITE 351 Stage B Tech Blog & Oral Support
├── Soutenance_Orale_HouseValue_ML.pdf   # Illustrated 12-page Oral Defense Guide
├── requirements.txt                     # Python dependencies (sklearn, xgboost, torch, etc.)
├── train.py                             # End-to-end training, HPO, ablations, TreeSHAP & plotting
├── housing_prediction.ipynb             # Interactive Jupyter notebook walkthrough
├── src/
│   ├── features.py                      # Leak-free CaliforniaFeatureEngineer & HeavyTailCleaner
│   ├── models.py                        # Regularized linear, PyTorchMLPRegressor & tree ensembles
│   ├── evaluation.py                    # Stratified split, CV, Spatial GroupKFold, HPO & TreeSHAP
│   └── plots.py                         # 8 publication-quality figures
├── assets/figures/                      # 01 to 08 PNG figures
├── results/metrics.json                 # Exact quantitative results and ablation tables
└── models/best_model.joblib             # Persisted champion XGBoost HPO pipeline
```

### Local Reproduction

```bash
git clone https://github.com/Gab1-Flt/HouseValue-ML.git
cd HouseValue-ML
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 train.py
```
