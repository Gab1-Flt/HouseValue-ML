# HouseValue-ML: Predicting California Real Estate Prices and Analyzing Housing Market Trends

## Team

| Member | Department | University | Email |
| :--- | :--- | :--- | :--- |
| **Corentin Lepeltier** | Computer Science | Hanyang University (ECE Paris Exchange) | `corentin.lepeltier@edu.ece.fr` |
| **Gabin Flotat** | Computer Science | Hanyang University (ECE Paris Exchange) | `gabin.flotat@edu.ece.fr` |
| **Roméo Poncelet** | Computer Science | Hanyang University (ECE Paris Exchange) | `romeo.poncelet@edu.ece.fr` |

---

## Table of Contents

| Section | Topic | Highlights |
| :---: | :--- | :--- |
| **I** | [**Introduction**](#i-introduction) | Motivation, research question (Grinsztajn et al., 2022) & expected outcomes |
| **II** | [**Datasets & Unsupervised EDA**](#ii-datasets--unsupervised-eda) | California Housing stats, skewness, K-Means clustering & PCA |
| **III** | [**Methodology**](#iii-methodology) | Leak-free 26-feature pipeline, L1/L2, PyTorch MLP, tree ensembles & HPO |
| **IV** | [**Evaluation, Ablations & Interpretability**](#iv-evaluation-ablations--interpretability) | 10-model benchmark, spatial CV, residual maps, TreeSHAP & ablation studies |
| **V** | [**Related Work & References**](#v-related-work--references) | Academic papers (Pace & Barry 1997, Grinsztajn et al. 2022) & libraries |
| **VI** | [**Conclusion & Discussion**](#vi-conclusion--discussion) | Key takeaways, limitations & future research directions |
| **—** | [**Repository Structure & Setup**](#repository-structure--setup) | Modular `src/` layout & local reproduction |

> **Presentation Video (Task 2 — Under 10 Minutes):** `[Insert YouTube / Video Walkthrough Link Here]`

---

## I. Introduction

### Motivation
Real estate valuation sits at the intersection of economics, urban geography, and applied machine learning. Unlike uniform financial assets, residential properties are heterogeneous goods whose value depends jointly on **neighborhood affluence**, **dwelling characteristics** (size, building age, household density), and **spatial location** (coastal proximity, access to major employment hubs). Manual appraisals are slow, subjective, and difficult to scale consistently across tens of thousands of neighborhoods.

Beyond building an accurate price estimator, this project investigates a central empirical question highlighted in **ITE 351 (Module 3)**: *Do tree-based ensembles still outperform Deep Learning (Multi-Layer Perceptrons) on medium-sized tabular data?* (Grinsztajn et al., 2022).

### Expected Outcomes
1. **Unsupervised & Exploratory Market Insights:** Quantify spatial price clustering via **K-Means**, feature variance structure via **PCA**, heavy-tailed outliers, and the `500,000 USD` census censoring cap.
2. **Leak-Free Feature Engineering & Preprocessing:** Engineer domain-specific structural ratios, Haversine coastal/hub distances, and train-fitted K-Means geographic similarities inside strict `scikit-learn` pipelines.
3. **Comprehensive 10-Model Academic Benchmark:** Compare Ordinary Least Squares (`OLS`), regularized linear models (`Ridge` L2, `LASSO` L1, `ElasticNet`), a custom **PyTorch Tabular MLP** (ReLU, He initialization, BatchNorm, Dropout, L2 weight decay, Early Stopping), `RandomForest`, `HistGradientBoosting` (L2 vs. L1 loss), and **HPO-tuned `XGBoost`**, using stratified 80/20 splitting, 5-fold CV, and **Spatial GroupKFold**.
4. **Scientific Ablations & Explainability:** Measure the exact gains of Feature Engineering, quantify the error caused by `500,000 USD` censoring, inspect spatial residual maps, and explain predictions with **exact TreeSHAP** and **Permutation Importance**.

---

## II. Datasets & Unsupervised EDA

> **In Plain English:** Before training a single model, we inspect what drives California housing prices and spot three hidden traps in the data: an artificial price ceiling at **500,000 USD** (`4.81%` of districts), extreme outliers in rooms/occupancy, and non-linear coastal geography.

### Dataset Overview
We use the **California Housing Dataset**, compiled by Pace and Barry (1997) from the **1990 U.S. Census** (`sklearn.datasets.fetch_california_housing`):
- **Total Observations:** `20,640` census block groups (`16,512` train / `4,128` test via stratified 5-quantile `MedInc` split).
- **Raw Features:** `8` continuous numerical attributes (`0` missing values).
- **Target (`MedHouseVal`):** Median house value in units of `100,000 USD` (mean `2.0686`, median `1.7970`, std `1.1540`).
- **Right-Censoring Artifact:** Exactly **`992` block groups (`4.81%`)** are capped at `5.0000` (`500,000 USD`).

### Descriptive Statistics, Skewness & Target Correlations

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

### Spatial Distribution, Target Capping & Correlations

![Spatial Distribution of California Median House Values and K-Means Centroids](assets/figures/01_california_housing_map.png)
*Figure 1: Spatial map of California census block groups (`n = 20,640`) colored by median house value, overlaid with `k = 10` K-Means geographic centroids learned exclusively on `X_train`.*

![Target Distribution and Enriched Correlation Matrix](assets/figures/02_target_distribution_and_correlations.png)
*Figure 2: (a) Target distribution showing the artificial `500,000 USD` census ceiling (`992` districts, `4.81%`); (b) Pearson correlation matrix including engineered `Dist_Coast` and `BedroomsRatio`.*

### Unsupervised Learning EDA: K-Means & PCA (Module 3)

![Unsupervised EDA: K-Means Elbow and PCA](assets/figures/03_unsupervised_eda_pca_kmeans.png)
*Figure 3: (a) K-Means intra-cluster variance (`V`) elbow curve on geographic coordinates (`k = 10` selected); (b) 2D PCA projection of zero-centered, standardized features; (c) PCA cumulative variance spectrum (`5` components retain `89.6%`, `6` components retain `97.1%`).*

Key EDA insights:
1. **Severe Heavy Tails:** `AveOccup` (skewness `97.64`), `AveBedrms` (`31.32`), and `AveRooms` (`20.70`) contain extreme outliers that destabilize linear hyperplanes and neural network gradients unless cleaned inside the pipeline.
2. **Non-Linear Coastal Premium:** `Latitude` and `Longitude` have weak individual linear correlations, whereas engineered `Dist_Coast` strongly correlates negatively with price.
3. **Bimodal Spatial Structure in PCA:** PC1 (`26.3%`) and PC2 (`22.1%`) cleanly separate Northern and Southern California urban corridors.

---

## III. Methodology

> **How Our Pipeline Works (3 Simple Steps):** (1) Lock away `20%` of the data as an untouched exam set using a stratified income split; (2) turn `8` raw census columns into `26` meaningful geographic & housing features learned *only* on the training data; (3) compare `10` models fairly via 5-fold cross-validation and pick the winner strictly on CV RMSE — zero data leakage.

### Leak-Free End-to-End Pipeline (`src/features.py`, `src/models.py`, `src/evaluation.py`)

Every data-dependent transformation is encapsulated inside a `scikit-learn` `Pipeline` fitted **exclusively on `X_train`** (and inside each cross-validation fold):
1. **Stratified Train/Test Partitioning:** `80% / 20%` split stratified on 5 quantile strata of `MedInc` (`random_state=42`) to ensure identical income distributions across splits.
2. **Domain & Unsupervised Feature Engineering (`CaliforniaFeatureEngineer` — 8 raw -> 26 features):**
   - **Structural Ratios:** `BedroomsRatio = AveBedrms / AveRooms` (breaks the `r = 0.85` collinearity) and `RoomsPerPerson = AveRooms / AveOccup`.
   - **Haversine Geographic Distances (km):** Exact great-circle distances to **San Francisco (`Dist_SF`)**, **San Jose (`Dist_SJ`)**, **Los Angeles (`Dist_LA`)**, **San Diego (`Dist_SD`)**, nearest major hub (`MinHubDist`), and nearest Pacific coastline point (`Dist_Coast`).
   - **Unsupervised K-Means RBF Similarities:** `10` Gaussian RBF proximity features (`GeoClusterSim_0..9`) to K-Means centroids fitted strictly on `X_train` coordinates.
3. **Heavy-Tail Cleaning & Zero-Center Normalization (`HeavyTailCleaner` + `StandardScaler`):** For linear models and the PyTorch MLP, train-fitted quantile clipping (`0.5%–99.5%`), `log1p` compression, mean subtraction (`X -= mean`), and unit-variance scaling (`X /= std`) prevent gradient instability.
4. **Strict Model Selection Rule:** The final champion model is selected **exclusively via lowest 5-fold CV RMSE** on `X_train` — eliminating any *Test Set Selection Bias*.

### Candidate Model Families & Course Alignment

| Model Family | Implementation | Key ITE 351 Concepts Demonstrated |
| :--- | :--- | :--- |
| **Linear Baseline** | `LinearRegression` (OLS) | Supervised regression, MSE objective function |
| **Regularized Linear** | `RidgeCV` (L2), `LassoCV` (L1), `ElasticNetCV` | Regularized loss `MSE + lambda * R(w)`, L1 sparsity / feature selection vs. L2 weight decay (Module 4-2) |
| **Deep Learning (MLP)** | Custom `PyTorchMLPRegressor` (`128 -> 64 -> 32 -> 1`) | Feedforward, Backpropagation, ReLU (avoiding Vanishing Gradient), He initialization (`sqrt(2/n)`), BatchNorm, Dropout (`0.15`), Adam with L2 weight decay, Early Stopping (`patience=10`) (Modules 4-1 & 4-2) |
| **Bagging Ensemble** | `RandomForestRegressor` (`max_depth=18, min_samples_leaf=3`) | Decision trees, variance reduction, bias-variance regularization |
| **Gradient Boosting (L2 vs. L1)** | `HistGradientBoostingRegressor` (`squared_error` vs. `absolute_error`) | Comparing L2 squared norm loss vs. outlier-robust L1 norm loss (`extra-reading-nn-tech`) |
| **HPO Gradient Boosting** | `XGBRegressor` tuned via `RandomizedSearchCV` (`18` iters, 5-fold CV) | Parameters vs. Hyperparameters, HPO (Module 5), tabular superiority over DL (Grinsztajn et al., 2022) |

---

## IV. Evaluation, Ablations & Interpretability

> **Key Takeaway:** Our HPO-tuned **XGBoost** model cuts prediction error (RMSE) from **74,558 USD** (Stage A linear baseline) down to **40,248 USD** (`R² = 0.8788`, average error **25,847 USD**). Every tree-based model outperforms our regularized **PyTorch MLP** (`46,193 USD`), directly confirming *Grinsztajn et al. (2022)* on tabular census data.

### Quantitative Benchmark Across All 10 Models

| Model | Train R² | 5-Fold CV RMSE (Mean ± Std) | 5-Fold CV R² | Spatial GroupKFold RMSE | Test MAE (USD) | Test RMSE (USD) | Test R² | Overfit Gap (Train − CV R²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (HPO Tuned)** | 0.9675 | **0.4249 ± 0.0093** | **0.8642** | **0.6925** | **25,847 USD** | **40,248 USD** | **0.8788** | 0.1034 |
| **XGBoost (Baseline)** | 0.9646 | 0.4295 ± 0.0120 | 0.8611 | 0.7519 | 26,236 USD | 40,851 USD | 0.8751 | 0.1035 |
| **HistGradientBoosting (L2 Loss)** | 0.9408 | 0.4412 ± 0.0115 | 0.8534 | 0.7333 | 27,012 USD | 41,409 USD | 0.8717 | 0.0874 |
| **HistGradientBoosting (L1 Loss)** | 0.8843 | 0.4512 ± 0.0088 | 0.8468 | 0.7077 | 27,069 USD | 43,953 USD | 0.8555 | 0.0374 |
| **Random Forest (Regularized)** | 0.9525 | 0.4556 ± 0.0110 | 0.8438 | 0.6994 | 28,061 USD | 44,038 USD | 0.8549 | 0.1088 |
| **PyTorch MLP (Deep Learning)** | 0.8616 | 0.4776 ± 0.0076 | 0.8284 | 0.7301 | 30,538 USD | 46,193 USD | 0.8403 | **0.0332** |
| **Linear Regression (OLS)** | 0.7073 | 0.6251 ± 0.0091 | 0.7060 | 0.7264 | 45,195 USD | 61,464 USD | 0.7173 | 0.0014 |
| **Ridge Regression (L2)** | 0.7073 | 0.6251 ± 0.0091 | 0.7060 | 0.7277 | 45,196 USD | 61,464 USD | 0.7173 | 0.0014 |
| **ElasticNet (L1+L2)** | 0.7060 | 0.6265 ± 0.0099 | 0.7047 | 0.7038 | 45,473 USD | 61,678 USD | 0.7154 | 0.0013 |
| **LASSO Regression (L1)** | 0.7045 | 0.6282 ± 0.0101 | 0.7031 | 0.6949 | 45,722 USD | 61,903 USD | 0.7133 | 0.0015 |

*Best HPO XGBoost parameters (`58.2s` search): `n_estimators=700`, `learning_rate=0.02`, `max_depth=8`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_lambda=0.5`, `reg_alpha=0.5`, `min_child_weight=1`.*

![Full 10-Model Benchmark and Overfitting Check](assets/figures/04_model_comparison.png)
*Figure 4: (a) Test RMSE across all 10 models; (b) Train R² vs. 5-Fold CV R² illustrating the bias-variance trade-off.*

### Deep Learning Diagnostics & LASSO (L1) Feature Selection

![PyTorch MLP Learning Curve and LASSO L1 Sparsity](assets/figures/05_mlp_learning_curve_and_lasso.png)
*Figure 5: (a) PyTorch MLP training vs. validation MSE with Early Stopping (best epoch `77`, best val MSE `0.2040`); (b) LASSO (`alpha=0.001`) automatically zeroes out `3` redundant features (`Dist_LA`, `Dist_SD`, `GeoClusterSim_8`).*

### Residual Diagnostics & Spatial Error Map

![Predicted vs Actual, Residuals, and Spatial Error Map](assets/figures/06_predicted_vs_actual_and_residuals.png)
*Figure 6: (a) Predicted vs. actual values for HPO XGBoost (`Test R² = 0.8788`); (b) Residuals vs. predicted values revealing the linear censoring diagonal `y - y_hat = 5.0 - y_hat`; (c) Spatial distribution of test absolute errors concentrated along luxury coastal corridors.*

### Explainability: Exact TreeSHAP & Permutation Importance

> **Why Does the Model Predict What It Predicts?** Rather than treating XGBoost as a black box, **TreeSHAP** decomposes every prediction into dollar contributions per feature. Remarkably, **3 of the top 4 price drivers** are features we engineered ourselves (`Dist_Coast`, `RoomsPerPerson`, and `MinHubDist`).

![Exact TreeSHAP Summary and Permutation Importance](assets/figures/07_shap_and_permutation_importance.png)
*Figure 7: (a) Exact TreeSHAP beeswarm summary (top 12 engineered features) showing both magnitude and direction; (b) Raw 8-feature permutation importance on `X_test`.*

Notably, **3 of the top 4 TreeSHAP drivers** are our engineered features: `MedInc` (`0.3055`), **`Dist_Coast` (`0.2352`)**, **`RoomsPerPerson` (`0.1465`)**, and **`MinHubDist` (`0.1074`)**.

### Scientific Ablation Studies

![Feature Engineering and Censoring Ablation Studies](assets/figures/08_ablation_studies.png)
*Figure 8: (a) Feature Engineering ablation showing RMSE drops across Linear (`-15.80%`), PyTorch MLP (`-26.93%`), and XGBoost (`-5.36%`); (b) Censoring ablation quantifying the impact of the `500,000 USD` cap.*

1. **Feature Engineering Ablation:** Adding our 18 engineered features reduces Test RMSE by **26.93%** on PyTorch MLP (`0.6275 -> 0.4585`), **15.80%** on Linear Regression (`0.7300 -> 0.6146`), and **5.36%** on XGBoost (`0.4317 -> 0.4085`, further improved to `0.4025` by HPO).
2. **500,000 USD Censoring Ablation:** On uncapped districts (`< 500k USD`), HPO XGBoost achieves **RMSE = 38,130 USD** and **MAE = 24,940 USD**. On the `4.81%` capped districts (`>= 500k USD`), RMSE jumps to **69,780 USD** — nearly double — proving that census truncation is the single largest source of irreducible residual error.
3. **Random Forest Overfitting Ablation:** Constraining `RandomForest` (`max_depth=16, min_samples_leaf=4`) reduces the Train-to-CV R² overfitting gap from **`0.1334`** (`Train R² = 0.9790`) down to **`0.0963`** (`Train R² = 0.9382`).
4. **Spatial Generalization (`GroupKFold`):** When evaluating on completely unseen geographic clusters, RMSE increases from `0.4249` to **`0.6925`**, highlighting spatial autocorrelation. Remarkably, **HPO XGBoost (`0.6925`)** and **LASSO L1 (`0.6949`)** generalize best to unseen regions.

### Single-Sample Inference Demonstration
Using `predict_house_value(best_model, features)` with the persisted HPO XGBoost pipeline:
- **Coastal Bay Area District** (`MedInc=7.80`, San Francisco): **403,419.40 USD**
- **Inland Central Valley District** (`MedInc=3.10`, Fresno): **79,185.19 USD**

---

## V. Related Work & References

1. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022 Datasets and Benchmarks Track. *(Directly studied in ITE 351 Module 3).*
2. **Pace, R. K., & Barry, R. (1997).** *Sparse Spatial Autoregressions.* Statistics & Probability Letters, 33(3), 291–297.
3. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017.
4. **Géron, A. (2022).** *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media — Chapter 2.
5. **Core Libraries:** `scikit-learn`, `XGBoost` (exact TreeSHAP via `pred_contribs`), `PyTorch`, `NumPy`, `pandas`, `Matplotlib`, `Seaborn`.

---

## VI. Conclusion & Discussion

This Stage B pipeline transforms our initial baseline into a rigorous, leak-free academic benchmark. By combining unsupervised geographic clustering (K-Means), domain feature engineering, regularized linear models, a custom PyTorch MLP, and HPO-tuned XGBoost, we reduced Test RMSE from **74,558 USD** (Stage A linear baseline) down to **40,248 USD** (`Test R² = 0.8788`, `Test MAE = 25,847 USD`).

Our results empirically validate **Grinsztajn et al. (2022)**: all three tree ensembles outperform the regularized PyTorch MLP (`Test RMSE = 46,193 USD`) on tabular census data, while the MLP exhibits the smallest overfitting gap among non-linear models thanks to Dropout, L2 weight decay, and Early Stopping. Remaining limitations include historical 1990 data, artificial censoring at `500,000 USD` (quantified via ablation), and reduced accuracy under strict spatial extrapolation (`GroupKFold`). Future work could explore Tobit censored regression losses and modern neighborhood amenities data.

---

## Repository Structure & Setup

```text
HouseValue-ML/
├── README.md                  # Full ITE 351 Stage B Tech Blog
├── requirements.txt           # Python dependencies (sklearn, xgboost, torch, etc.)
├── train.py                   # End-to-end training, HPO, ablations, TreeSHAP & plotting
├── housing_prediction.ipynb   # Interactive Jupyter notebook walkthrough
├── src/
│   ├── features.py            # Leak-free CaliforniaFeatureEngineer & HeavyTailCleaner
│   ├── models.py              # Regularized linear, PyTorchMLPRegressor & tree ensembles
│   ├── evaluation.py          # Stratified split, CV, Spatial GroupKFold, HPO & TreeSHAP
│   └── plots.py               # 8 publication-quality figures
├── assets/figures/            # 01 to 08 PNG figures
├── results/metrics.json       # Exact quantitative results and ablation tables
└── models/best_model.joblib   # Persisted champion XGBoost HPO pipeline
```

### Local Reproduction

```bash
git clone https://github.com/Gab1-Flt/HouseValue-ML.git
cd HouseValue-ML
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 train.py
```
