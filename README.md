# HouseValue-ML: Predicting California Real Estate Prices and Analyzing Housing Market Trends

## Team

| Member | Department | University | Email |
| :--- | :--- | :--- | :--- |
| Corentin Lepeltier | Computer Science | Hanyang University (ECE Paris Exchange) | `corentin.lepeltier@edu.ece.fr` |
| Gabin Flotat | Computer Science | Hanyang University (ECE Paris Exchange) | `gabin.flotat@edu.ece.fr` |
| Roméo Poncelet | Computer Science | Hanyang University (ECE Paris Exchange) | `romeo.poncelet@edu.ece.fr` |

---

## Table of Contents

| Section | Topic | Content |
| :---: | :--- | :--- |
| **I** | [Introduction](#i-introduction) | Problem setup, research question (Grinsztajn et al., 2022), and main result |
| **II** | [Datasets & EDA](#ii-datasets--eda) | Dataset profile, three data issues (Fig. 1 and 2), K-Means and PCA (Fig. 3) |
| **III** | [Methodology](#iii-methodology) | 5-stage pipeline (Fig. 4), 26 features, and 10 candidate models |
| **IV** | [Evaluation & Analysis](#iv-evaluation--analysis) | 10-model benchmark (Fig. 5), MLP and LASSO (Fig. 6), residuals and TreeSHAP (Fig. 7 and 8), ablations (Fig. 9) |
| **V** | [Conclusion](#v-conclusion) | Live inference, summary, limitations, and future work |
| **VI** | [Related Work & References](#vi-related-work--references) | Academic papers and Python libraries |
| **VII** | [End-to-End Verification & Champion Proof](#vii-end-to-end-verification--champion-proof) | Final metrics, 4 live predictions, and console verification log |

> **Presentation Video (Under 10 Minutes):** [Watch on YouTube](https://www.youtube.com/watch?v=2HIjsTLB-lU)

<div class="video-embed">
  <iframe src="https://www.youtube.com/embed/2HIjsTLB-lU" title="HouseValue-ML Presentation Video" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen loading="lazy"></iframe>
</div>

---

## I. Introduction

| Dimension | Project Specification |
| :--- | :--- |
| Task | Continuous supervised regression predicting median district house values (`MedHouseVal`) |
| Data | 20,640 California census block groups (8 raw attributes expanded to 26 features) |
| Research Question | Do tree-based ensembles still outperform a regularized neural network on medium-sized tabular data? (Grinsztajn et al., 2022) |
| Best Result | XGBoost (HPO Tuned): Test RMSE = 40,248 USD, Test MAE = 25,847 USD, Test R² = 0.8788 (46.0% lower RMSE than our initial linear baseline) |

Our project, HouseValue-ML, predicts California real estate prices as a continuous supervised regression task across 20,640 census block groups. Models are evaluated using RMSE, MAE, and R² on 5-fold cross-validation and a locked test set. We also designed this benchmark to test the finding of Grinsztajn et al. (2022): on medium-sized tabular data, do tree ensembles still beat a regularized deep learning MLP? Our best model reaches a Test RMSE of 40,248 USD and a Test R² of 0.8788, reducing error by 46.0% compared to our initial linear baseline.

---

## II. Datasets & EDA

### Part 1: Dataset Profile and Main Data Issues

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

![Spatial Distribution of California Median House Values and K-Means Centroids](assets/figures/01_california_housing_map.png)
*Figure 1: Spatial map of the 20,640 California districts (color = median price, size = population) with the 10 K-Means cluster centers fitted on the training set.*

![Target Distribution and Enriched Correlation Matrix](assets/figures/02_target_distribution_and_correlations.png)
*Figure 2: (a) Target distribution showing the 500,000 USD census cap on 992 districts (4.81%). (b) Correlation matrix comparing raw coordinates with our engineered `Dist_Coast` and `BedroomsRatio` features.*

Exploratory analysis highlighted three issues in the raw dataset:
- High prices cluster along the Pacific coast (San Francisco, Los Angeles, and San Diego), whereas the inland Central Valley is much cheaper (Fig. 1). Because expensive hubs sit at different latitudes, raw `Latitude` (-0.14) and `Longitude` (-0.05) have weak linear correlation, unlike our engineered `Dist_Coast` feature (Fig. 2b).
- Exactly 992 districts (4.81%) are capped at 5.0 (500,000 USD) in the 1990 Census (Fig. 2a), which adds irreducible noise at the upper end of the target.
- The dataset has 0 missing values and strong income correlation (`MedInc`, +0.69), but it contains extreme outliers (`AveOccup` skewness 97.6, `AveRooms` 20.7) and 0.85 collinearity between `AveRooms` and `AveBedrms`.

### Part 2: Unsupervised Structure (K-Means and PCA)

![Unsupervised EDA: K-Means Elbow and PCA](assets/figures/03_unsupervised_eda_pca_kmeans.png)
*Figure 3: (a) K-Means elbow curve on geographic coordinates (k = 10 selected). (b) 2D PCA projection (48.4% of variance). (c) Cumulative variance across all 8 components (6 components retain 97.1%).*

We ran K-Means and PCA strictly on the training split to inspect the structure of the data:
- In Fig. 3a, K-Means minimizes intra-cluster variance `V` on geographic coordinates. Using the elbow curve, we chose `k = 10` regional clusters (red crosses in Fig. 1) to create 10 RBF proximity features and to build a Spatial `GroupKFold` split.
- In Fig. 3b and 3c, after zero-centering and scaling, PCA shows that the first two components capture 48.4% of total variance and separate Northern and Southern California, while 6 components retain 97.1% of the variance.
- Specifically, `PC1` (26.3%) is the geographic axis (`Latitude` vs. `Longitude`) separating Northern and Southern California, `PC2` (22.1%) captures wealth and dwelling space (`AveRooms` and `MedInc`), while `PC7` (2.3%) and `PC8` (0.6%) carry almost no new variance due to strong redundancy between `AveRooms` and `AveBedrms` (0.85) and between `Latitude` and `Longitude` (-0.92).

---

## III. Methodology

### End-to-End Leak-Free Pipeline

![End-to-End Leak-Free Machine Learning Pipeline](assets/figures/00_pipeline_architecture.png)
*Figure 4: Overview of our 5-stage pipeline, from stratified 80/20 splitting and train-only feature engineering (8 to 26 features) to 10-model benchmarking, 5-fold CV selection, and live inference.*

Our pipeline enforces four rules to avoid data leakage:
- We split the data 80/20 (16,512 train, 4,128 test) stratified on 5 quantiles of `MedInc` so income distributions stay identical.
- The test set remains locked until final evaluation.
- Every data-dependent step (K-Means centroids, outlier clipping bounds, and `StandardScaler`) is wrapped inside a `scikit-learn` `Pipeline` fitted only on training folds.
- The final model is selected strictly by lowest 5-fold CV RMSE, never by looking at test scores.

### Feature Engineering (8 Raw to 26 Features)

| Group | Created Features | Purpose |
| :--- | :--- | :--- |
| Housing Ratios (2) | `BedroomsRatio`, `RoomsPerPerson` | Break `AveRooms`/`AveBedrms` collinearity (r = 0.85) and measure space per resident |
| Haversine Distances (6) | `Dist_SF`, `Dist_SJ`, `Dist_LA`, `Dist_SD`, `MinHubDist`, `Dist_Coast` | Exact kilometer distances to major hubs and the Pacific coastline |
| K-Means Proximity (10) | `GeoClusterSim_0` to `GeoClusterSim_9` | Gaussian RBF similarity to the 10 train-fitted geographic centroids |
| Linear & MLP Cleaning | `HeavyTailCleaner` (0.5% to 99.5% clip + `log1p`) and `StandardScaler` | Stabilize linear hyperplanes and neural gradients against extreme outliers |

### Candidate Models Benchmarked (10 Models)

| Family | Models & Key Configuration |
| :--- | :--- |
| Linear & Regularized | `LinearRegression` (OLS), `RidgeCV` (L2), `LassoCV` (L1), `ElasticNetCV` (L1 + L2) |
| Deep Learning | Custom `PyTorchMLPRegressor` (26 to 128 to 64 to 32 to 1, ReLU, He init, BatchNorm, 15% Dropout, Adam + L2, Early Stopping) |
| Tree Ensembles | `RandomForestRegressor` (max_depth=18), `HistGradientBoosting` (L2 vs. L1 loss), `XGBoost` Baseline and HPO (`RandomizedSearchCV`, 18 iters) |

Starting from 8 raw columns, feature engineering produces 26 features. We then benchmark 10 models covering linear baselines, L1 and L2 regularization, a custom PyTorch MLP, Random Forest, HistGradientBoosting (L2 and L1 loss), and XGBoost tuned with Hyperparameter Optimization (HPO).

---

## IV. Evaluation & Analysis

### Part 1: 10-Model Quantitative Benchmark *(Click any model name for a short summary)*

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
*Figure 5: (a) Test RMSE across all 10 models (shorter bars mean lower error). (b) Train R² compared to 5-Fold CV R² to inspect generalization and overfitting.*

- Selected strictly on 5-fold CV RMSE, HPO-tuned XGBoost reaches a Test RMSE of 40,248 USD, a Test MAE of 25,847 USD, and a Test R² of 0.8788.
- All three tree-based families (XGBoost, HistGradientBoosting, and Random Forest) outperform our PyTorch MLP (46,193 USD), confirming Grinsztajn et al. (2022). The MLP still reaches 0.8403 R² and has the smallest non-linear overfitting gap (0.0332 between Train and CV).
- Switching HistGradientBoosting from L2 to L1 loss cuts its overfitting gap in half (from 0.0874 to 0.0374) while keeping Test MAE almost identical. Under Spatial `GroupKFold`, where entire K-Means regions are held out, RMSE rises to 0.6925 due to spatial autocorrelation, with HPO XGBoost (0.6925) and LASSO L1 (0.6949) extrapolating best.

### Part 2: PyTorch MLP Early Stopping and LASSO (L1) Feature Selection

![PyTorch MLP Learning Curve and LASSO L1 Sparsity](assets/figures/05_mlp_learning_curve_and_lasso.png)
*Figure 6: (a) PyTorch MLP training vs. validation MSE with Early Stopping at epoch 77 (best validation MSE = 0.2040). (b) Standardized LASSO (L1) weights setting 3 redundant features out of 26 to zero.*

- In Fig. 6a, our PyTorch MLP (128, 64, and 32 hidden units) uses ReLU activations, He initialization, 15% Dropout, L2 weight decay in Adam, and Early Stopping. The best checkpoint is saved at epoch 77 with no overfitting. Validation loss sits slightly below training loss because Dropout is active during training and turned off during evaluation.
- In Fig. 6b, we see the standardized weights learned by LASSO (L1) on a common scale: green bars push prices up (such as `MedInc` and `RoomsPerPerson`), while red bars pull prices down (such as distance to the coast `Dist_Coast` and major cities). Thanks to the L1 penalty, LASSO automatically filters out redundancy and sets exactly 3 out of 26 features to zero (`Dist_LA`, `Dist_SD`, and `GeoClusterSim_8`).

### Part 3: Residual Diagnostics, Spatial Error Map, and Exact TreeSHAP

![Predicted vs Actual, Residuals, and Spatial Error Map](assets/figures/06_predicted_vs_actual_and_residuals.png)
*Figure 7: (a) Predicted vs. actual values for HPO XGBoost (R² = 0.8788). (b) Residuals vs. predicted values showing the slope -1 censoring line (`5.0 - Predicted`). (c) Spatial map of test absolute errors.*

![Exact TreeSHAP Summary and Permutation Importance](assets/figures/07_shap_and_permutation_importance.png)
*Figure 8: (a) Exact TreeSHAP beeswarm summary for the top 12 engineered features. (b) Raw 8-feature permutation importance on the test set (10 repeats).*

- In Fig. 7, residuals are centered around zero except along a straight slope -1 line in the upper right, which comes from the 500,000 USD cap (`Residual = 5.0 - Predicted`). The spatial error map confirms that the largest errors cluster along coastal luxury zones (Bay Area, Santa Barbara, Malibu, and San Diego).
- In Fig. 8, exact TreeSHAP shows that 3 of the top 4 price drivers are features we engineered (`Dist_Coast`, `RoomsPerPerson`, and `MinHubDist`), right after median income (`MedInc`). Raw permutation importance shows that shuffling `Latitude` or `Longitude` drops Test R² by over 0.63 each.

### Part 4: Three Controlled Ablation Studies

![Feature Engineering and Censoring Ablation Studies](assets/figures/08_ablation_studies.png)
*Figure 9: (a) Feature Engineering ablation comparing 8 raw vs. 26 engineered features. (b) 500,000 USD census censoring ablation.*

| Ablation Study | Comparison | Measured Impact |
| :--- | :--- | :--- |
| Feature Engineering | 8 Raw vs. 26 Engineered Features | Test RMSE drops 26.93% (MLP), 15.80% (Linear), and 5.36% (XGBoost) |
| 500k USD Censoring | Uncapped (< 500k) vs. Capped (>= 500k) | RMSE is 38,130 USD (uncapped) vs. 69,780 USD (capped, nearly 2x) |
| RF Overfitting | `max_depth=None` vs. `max_depth=16, min_leaf=4` | Train minus CV R² gap drops from 0.1334 to 0.0963 |

- Feature engineering reduces Test RMSE by 26.93% on the PyTorch MLP, 15.80% on Linear Regression, and 5.36% on XGBoost.
- The censoring ablation shows RMSE falls to 38,130 USD on uncapped districts compared to 69,780 USD on the 4.81% capped districts.
- Regularizing Random Forest depth lowers its Train minus CV R² gap from 0.1334 to 0.0963.

---

## V. Conclusion

| Key Takeaway | Detail |
| :--- | :--- |
| Champion Model | XGBoost (HPO Tuned): 40,248 USD Test RMSE, 25,847 USD MAE, 0.8788 Test R² |
| Live Inference Examples | Coastal Bay Area (San Francisco): 403,419 USD; Inland Central Valley (Fresno): 79,185 USD |
| Main Limitations | Historical 1990 census data, artificial 500,000 USD cap, and harder spatial extrapolation |
| Future Work | Tobit censored regression loss, modern neighborhood amenities, and XGBoost + PyTorch MLP stacking |

Our saved inference pipeline produces realistic real-time estimates (403,419 USD for a coastal San Francisco district versus 79,185 USD in the Central Valley). Overall, combining leak-free geospatial feature engineering with HPO-tuned XGBoost reduces prediction error by 46.0% compared to our initial linear baseline and confirms Grinsztajn et al. (2022). Main limitations include historical 1990 data, the 500,000 USD cap, and spatial extrapolation, pointing to future work on Tobit censored losses, contemporary amenities, and stacking XGBoost with our PyTorch MLP.

---

## VI. Related Work & References

1. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022.
2. **Pace, R. K., & Barry, R. (1997).** *Sparse Spatial Autoregressions.* Statistics & Probability Letters, 33(3), 291-297.
3. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017.
4. **Géron, A. (2022).** *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.), Chapter 2.
5. **Libraries:** `scikit-learn`, `XGBoost` (exact TreeSHAP), `PyTorch`, `pandas`, `NumPy`, `Matplotlib`, and `Seaborn`.

---

## VII. End-to-End Verification & Champion Proof

### Champion Scorecard: `XGBoost (HPO Tuned)`

| Metric | Value | Benchmark Gain |
| :--- | ---: | :--- |
| Test RMSE (Held-Out `n = 4,128`) | **40,248 USD** (`0.4025`) | -46.0% vs. Stage A Linear (74,558 USD), -9.7% vs. Stage A Best (44,571 USD) |
| Test MAE (Average Dollar Error) | **25,847 USD** (`0.2585`) | -51.5% vs. Stage A Linear (53,320 USD) |
| Test R² (Explained Variance) | **0.8788** (`87.88%`) | +30.3 pts vs. Stage A Linear (0.5758) |
| 5-Fold CV R² / Spatial GroupKFold RMSE | **0.8642 ± 0.0058** / **0.6925** | First on both standard CV and unseen-region spatial extrapolation |
| Batch Inference Speed (4,128 districts) | **41.4 ms** (`0.010 ms` / district) | Persisted pipeline (`models/best_model.joblib`) |

### Extended Live Predictions (`predict_house_value`)

| California District Profile | Key Input Features | Predicted Median Value | Latency |
| :--- | :--- | ---: | ---: |
| Coastal Southern CA (Santa Monica) | `MedInc = 6.50`, `HouseAge = 35`, `(34.02, -118.49)` | **486,035.68 USD** | `4.5 ms` |
| Coastal Bay Area (San Francisco) | `MedInc = 7.80`, `HouseAge = 32`, `(37.75, -122.42)` | **403,419.40 USD** | `5.1 ms` |
| Suburban Sacramento | `MedInc = 4.20`, `HouseAge = 18`, `(38.58, -121.49)` | **137,099.96 USD** | `3.6 ms` |
| Inland Central Valley (Fresno) | `MedInc = 3.10`, `HouseAge = 22`, `(36.75, -119.77)` | **79,185.19 USD** | `3.7 ms` |

### Verified Console Log (`models/best_model.joblib`)

```text
Loaded artifact : models/best_model.joblib (Pipeline)
Test set check  : n=4128 | RMSE=0.4025 (40,248 USD) | MAE=0.2585 (25,847 USD) | R2=0.8788
Batch inference : 41.4 ms for 4128 districts (0.010 ms/district)
  Coastal Bay Area (San Francisco)    : 403,419.40 USD (5.1 ms)
  Coastal Southern CA (Santa Monica)  : 486,035.68 USD (4.5 ms)
  Suburban Sacramento                 : 137,099.96 USD (3.6 ms)
  Inland Central Valley (Fresno)      :  79,185.19 USD (3.7 ms)
```

---

## Repository Structure & Setup

```text
HouseValue-ML/
├── README.md                              # Tech Blog & Presentation Support
├── HouseValue_ML_IEEE_Final_Report.pdf    # 6-page print-ready IEEE double-column report
├── requirements.txt                       # Python dependencies
├── train.py                               # Reproducible training, HPO, ablations & plotting
├── housing_prediction.ipynb               # Interactive Jupyter notebook
├── src/                                   # features.py, models.py, evaluation.py, plots.py
├── assets/figures/                        # Figures 00 to 08 (PNG, 200+ DPI)
├── results/metrics.json                   # Exact benchmark & ablation metrics
└── models/best_model.joblib               # Persisted XGBoost HPO champion pipeline
```

```bash
git clone https://github.com/Gab1-Flt/HouseValue-ML.git
cd HouseValue-ML
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 train.py
```
