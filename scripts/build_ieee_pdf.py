"""Generate a publication-grade IEEE Conference double-column PDF report (>= 4 pages)
ready for LMS submission and printing (HouseValue_ML_IEEE_Final_Report.pdf).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path("/Users/corentinlepeltier/Desktop/Projet IA/HouseValue-ML")
FIG = ROOT / "assets" / "figures"
HTML_PATH = Path("/tmp/housevalue_ml_ieee_report.html")
PDF_OUT_REPO = ROOT / "HouseValue_ML_IEEE_Final_Report.pdf"
PDF_OUT_WORKSPACE = Path("/Users/corentinlepeltier/Desktop/Projet IA/HouseValue_ML_IEEE_Final_Report.pdf")


def img_uri(filename: str) -> str:
    return (FIG / filename).resolve().as_uri()


HTML_CONTENT = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HouseValue-ML — IEEE Final Project Report</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 18mm 14mm 18mm 14mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 8.5pt;
      color: #333333;
    }}
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    color: #111111;
    font-size: 9.2pt;
    line-height: 1.32;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}

  /* IEEE Title & Authors Block (Full Width) */
  .ieee-header {{
    text-align: center;
    margin-bottom: 12px;
    padding-bottom: 10px;
    border-bottom: 1px solid #CCCCCC;
  }}
  .ieee-course {{
    font-size: 8.5pt;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: #444444;
    margin-bottom: 5px;
  }}
  .ieee-title {{
    font-size: 18.5pt;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 12px 0;
    color: #000000;
  }}
  .authors-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 8px;
  }}
  .author {{
    font-size: 8.6pt;
    line-height: 1.3;
  }}
  .author-name {{
    font-size: 9.8pt;
    font-weight: 700;
  }}
  .author-affil {{
    font-style: italic;
    color: #222222;
  }}
  .author-email {{
    font-family: "Courier New", Courier, monospace;
    font-size: 7.8pt;
    color: #333333;
  }}
  .links-bar {{
    font-size: 8.2pt;
    color: #222222;
    margin-top: 6px;
  }}
  .links-bar a {{
    color: #0B3D91;
    text-decoration: none;
  }}

  /* IEEE Two-Column Body */
  .two-col {{
    column-count: 2;
    column-gap: 6.2mm;
    text-align: justify;
    hyphens: auto;
  }}

  .abstract-box {{
    margin: 0 0 8px 0;
    font-size: 8.7pt;
    line-height: 1.3;
  }}
  .abstract-box strong.abs-label {{
    font-style: italic;
    font-weight: 700;
  }}
  .keywords {{
    margin: 0 0 10px 0;
    font-size: 8.5pt;
    line-height: 1.28;
  }}
  .keywords strong {{
    font-style: italic;
  }}

  h2 {{
    font-size: 9.8pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.4px;
    margin: 11px 0 5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.2pt;
    font-weight: 700;
    font-style: italic;
    margin: 8px 0 3px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6px 0;
    text-indent: 1.1em;
  }}
  p.no-indent {{
    text-indent: 0;
  }}
  ul, ol {{
    margin: 0 0 6px 0;
    padding-left: 15px;
  }}
  li {{
    margin-bottom: 2.5px;
  }}

  /* Full-width span elements (like LaTeX figure* and table*) */
  .span-all {{
    column-span: all;
    margin: 9px 0 10px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-single {{
    margin: 7px 0 8px 0;
    break-inside: avoid;
    page-break-inside: avoid;
    text-align: center;
  }}
  .fig-single img,
  .span-all img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 0.6px solid #D1D5DB;
  }}
  .caption {{
    font-size: 7.9pt;
    line-height: 1.26;
    color: #222222;
    text-align: left;
    margin-top: 3.5px;
  }}
  .caption strong {{
    font-weight: 700;
  }}

  /* IEEE Tables */
  .tbl-wrap {{
    margin: 7px 0 9px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .tbl-title {{
    font-size: 8.1pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: center;
    margin-bottom: 3px;
    letter-spacing: 0.3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.4pt;
    line-height: 1.22;
  }}
  thead th {{
    border-top: 1.4px solid #000000;
    border-bottom: 0.9px solid #000000;
    padding: 3.2px 4px;
    font-weight: 700;
    text-align: left;
    background: #F8FAFC;
  }}
  tbody td {{
    padding: 2.6px 4px;
    border-bottom: 0.4px solid #E2E8F0;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.4px solid #000000;
  }}
  tr.champ td {{
    background: #ECFDF5;
    font-weight: 700;
  }}
  .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}

  .code-proof {{
    font-family: "Courier New", Courier, monospace;
    font-size: 7.0pt;
    line-height: 1.28;
    background: #F8FAFC;
    border: 0.8px solid #CBD5E1;
    padding: 6px 8px;
    margin: 6px 0 8px 0;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
    page-break-inside: avoid;
  }}

  .refs {{
    font-size: 8.0pt;
    line-height: 1.28;
    padding-left: 16px;
  }}
  .refs li {{
    margin-bottom: 3.5px;
  }}
</style>
</head>
<body>

<div class="ieee-header">
  <div class="ieee-course">ITE 351: AI &amp; Applications — Final Group Project Report (Stage B)</div>
  <h1 class="ieee-title">HouseValue-ML: Predicting California Real Estate Prices and Benchmarking Tree Ensembles Against Deep Learning on Tabular Data</h1>
  <div class="authors-grid">
    <div class="author">
      <div class="author-name">Corentin Lepeltier</div>
      <div class="author-affil">Dept. of Computer Science<br>Hanyang University (ECE Paris)</div>
      <div class="author-email">corentin.lepeltier@edu.ece.fr</div>
    </div>
    <div class="author">
      <div class="author-name">Gabin Flotat</div>
      <div class="author-affil">Dept. of Computer Science<br>Hanyang University (ECE Paris)</div>
      <div class="author-email">gabin.flotat@edu.ece.fr</div>
    </div>
    <div class="author">
      <div class="author-name">Rom&eacute;o Poncelet</div>
      <div class="author-affil">Dept. of Computer Science<br>Hanyang University (ECE Paris)</div>
      <div class="author-email">romeo.poncelet@edu.ece.fr</div>
    </div>
  </div>
  <div class="links-bar">
    <strong>Tech Blog:</strong> <a href="https://gab1-flt.github.io/HouseValue-ML/">https://gab1-flt.github.io/HouseValue-ML/</a> &nbsp;|&nbsp;
    <strong>GitHub:</strong> <a href="https://github.com/Gab1-Flt/HouseValue-ML">https://github.com/Gab1-Flt/HouseValue-ML</a> &nbsp;|&nbsp;
    <strong>Presentation Video:</strong> <a href="https://www.youtube.com/watch?v=2HIjsTLB-lU">https://youtu.be/2HIjsTLB-lU</a>
  </div>
</div>

<div class="two-col">
  <div class="abstract-box">
    <strong class="abs-label">Abstract&mdash;</strong>Accurate residential property valuation requires jointly modeling household purchasing power, dwelling density, and non-linear geographic effects. In this work, we present <strong>HouseValue-ML</strong>, an end-to-end, leak-free Machine Learning benchmark on the California Housing dataset (20,640 census block groups). Starting from 8 raw attributes, we engineer 26 domain and geospatial features&mdash;including housing ratios, Haversine distances to the Pacific coastline and major economic hubs, and train-fitted K-Means radial basis similarities&mdash;inside strict <code>scikit-learn</code> pipelines. We benchmark 10 models spanning regularized linear regressions (OLS, Ridge L2, LASSO L1, ElasticNet), a custom PyTorch Tabular Multi-Layer Perceptron (ReLU, He initialization, BatchNorm, Dropout, L2 weight decay, Early Stopping), Random Forest, HistGradientBoosting (L2 vs. L1 loss), and HPO-tuned XGBoost. Selected strictly via 5-fold cross-validation RMSE on a stratified 80/20 split, <strong>XGBoost (HPO Tuned)</strong> achieves <strong>Test RMSE = 40,248 USD</strong>, <strong>Test MAE = 25,847 USD</strong>, and <strong>Test R&sup2; = 0.8788</strong> (-46.0% RMSE vs. our initial linear baseline), while also leading under Spatial GroupKFold extrapolation (0.6925). All tree ensembles outperform our regularized PyTorch MLP (46,193 USD), empirically validating Grinsztajn et al. (2022) on tabular data. Exact TreeSHAP and three ablation studies confirm that 3 of the top 4 drivers are our engineered features and that the 500,000 USD census cap nearly doubles error on the 4.81% censored districts.
  </div>

  <div class="keywords">
    <strong>Index Terms&mdash;</strong>California Housing, Tabular Machine Learning, Feature Engineering, XGBoost, PyTorch MLP, Regularization (L1/L2), K-Means, PCA, TreeSHAP, Spatial Cross-Validation.
  </div>

  <h2>I. Introduction</h2>
  <p>Residential properties are heterogeneous assets whose market value depends simultaneously on neighborhood affluence, dwelling structure, and complex spatial geography such as coastal proximity and access to metropolitan employment hubs. Manual appraisals are slow, subjective, and hard to scale consistently across tens of thousands of census districts.</p>
  <p>Formulated as a supervised regression problem, our objective is twofold: (1) build a transparent, reproducible, leak-free pipeline predicting median district house values across California, and (2) empirically test a central question in modern applied machine learning highlighted by Grinsztajn et al. [1]: <em>do tree-based ensembles still outperform well-regularized Deep Learning architectures (Multi-Layer Perceptrons) on medium-sized tabular datasets?</em></p>
  <p>Our final Stage B system delivers four contributions: unsupervised geographic and variance analysis (K-Means and PCA), leak-free domain feature engineering expanding 8 raw inputs to 26 features, a rigorous 10-model benchmark with automated Hyperparameter Optimization (HPO) and Spatial GroupKFold validation, and full explainability via exact TreeSHAP, residual maps, and three quantitative ablation studies.</p>

  <h2>II. Datasets and Exploratory Analysis</h2>
  <p>We use the California Housing dataset compiled by Pace and Barry [2] from the 1990 U.S. Census (<code>fetch_california_housing</code>). It contains <strong>20,640 census block groups</strong>, 8 continuous input features, <strong>0 missing values</strong>, and a continuous target (<code>MedHouseVal</code>) measured in units of 100,000 USD (mean 2.0686, median 1.7970, std 1.1540).</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Table I. Dataset Descriptive Statistics &amp; Target Correlations</div>
    <table>
      <thead>
        <tr>
          <th>Variable</th>
          <th class="num">Mean</th>
          <th class="num">Median</th>
          <th class="num">Max</th>
          <th class="num">Skew</th>
          <th class="num">Corr (r)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>MedInc</td><td class="num">3.87</td><td class="num">3.53</td><td class="num">15.00</td><td class="num">1.65</td><td class="num"><strong>+0.688</strong></td></tr>
        <tr><td>HouseAge</td><td class="num">28.64</td><td class="num">29.00</td><td class="num">52.00</td><td class="num">0.06</td><td class="num">+0.106</td></tr>
        <tr><td>AveRooms</td><td class="num">5.43</td><td class="num">5.23</td><td class="num">141.91</td><td class="num"><strong>20.70</strong></td><td class="num">+0.152</td></tr>
        <tr><td>AveBedrms</td><td class="num">1.10</td><td class="num">1.05</td><td class="num">34.07</td><td class="num"><strong>31.32</strong></td><td class="num">-0.047</td></tr>
        <tr><td>Population</td><td class="num">1425.5</td><td class="num">1166.0</td><td class="num">35682</td><td class="num">4.94</td><td class="num">-0.025</td></tr>
        <tr><td>AveOccup</td><td class="num">3.07</td><td class="num">2.82</td><td class="num">1243.3</td><td class="num"><strong>97.64</strong></td><td class="num">-0.024</td></tr>
        <tr><td>Latitude</td><td class="num">35.63</td><td class="num">34.26</td><td class="num">41.95</td><td class="num">0.47</td><td class="num">-0.144</td></tr>
        <tr><td>Longitude</td><td class="num">-119.57</td><td class="num">-118.49</td><td class="num">-114.31</td><td class="num">-0.30</td><td class="num">-0.046</td></tr>
        <tr><td><strong>MedHouseVal</strong></td><td class="num"><strong>2.07</strong></td><td class="num"><strong>1.80</strong></td><td class="num"><strong>5.00</strong></td><td class="num"><strong>0.98</strong></td><td class="num"><strong>1.000</strong></td></tr>
      </tbody>
    </table>
  </div>

  <p>Exploratory analysis reveals three structural challenges that directly shape our preprocessing and modeling decisions:</p>
  <ol>
    <li><strong>Non-Linear Coastal Premium (Fig. 1):</strong> Expensive districts cluster along the Pacific coast (San Francisco Bay Area, Los Angeles, San Diego), whereas the inland Central Valley stays affordable. Because high-price hubs occur at multiple latitudes, raw <code>Latitude</code> (-0.14) and <code>Longitude</code> (-0.05) show weak linear correlation, unlike our engineered <code>Dist_Coast</code> feature (Fig. 2b).</li>
    <li><strong>Artificial 500,000 USD Censoring (Fig. 2a):</strong> Exactly <strong>992 districts (4.81%)</strong> are right-censored at the maximum census cap of 5.0, introducing irreducible measurement noise at the upper end.</li>
    <li><strong>Heavy-Tailed Outliers &amp; Collinearity (Table I):</strong> Extreme block-group outliers drive skewness to 97.64 on <code>AveOccup</code> and 20.70 on <code>AveRooms</code>, while <code>AveRooms</code> and <code>AveBedrms</code> exhibit strong collinearity (r = 0.85).</li>
  </ol>

  <div class="fig-single">
    <img src="{img_uri('01_california_housing_map.png')}" alt="California Housing Map">
    <div class="caption"><strong>Fig. 1.</strong> Spatial distribution of California median house values (n = 20,640) overlaid with k = 10 K-Means centroids fitted strictly on the training set.</div>
  </div>

  <div class="span-all">
    <img src="{img_uri('02_target_distribution_and_correlations.png')}" alt="Target Distribution and Correlations" style="max-height: 205px; width: auto;">
    <div class="caption"><strong>Fig. 2.</strong> (a) Target distribution highlighting the artificial 500,000 USD census cap (992 blocks, 4.81%); (b) Pearson correlation matrix showing why engineered <code>Dist_Coast</code> and <code>BedroomsRatio</code> unlock linear signal hidden in raw coordinates.</div>
  </div>

  <h3>A. Unsupervised EDA: K-Means &amp; PCA</h3>
  <p>To uncover latent spatial and feature structure strictly on <code>X_train</code>, we applied K-Means clustering on geographic coordinates and Principal Component Analysis (PCA) on zero-centered, standardized attributes (Fig. 3). Minimizing intra-cluster variance V across k = 2..15 yields a clear elbow around <strong>k = 10</strong> regional clusters. In PCA, the first two components capture 48.4% of variance and cleanly separate Northern and Southern California urban corridors, while 6 components retain 97.1% of total variance.</p>

  <div class="span-all">
    <img src="{img_uri('03_unsupervised_eda_pca_kmeans.png')}" alt="K-Means Elbow and PCA" style="max-height: 178px; width: auto;">
    <div class="caption"><strong>Fig. 3.</strong> Unsupervised exploration on training data: (a) K-Means elbow curve (k = 10 selected); (b) 2D PCA projection colored by median house value; (c) PCA cumulative variance spectrum (6 components = 97.1%).</div>
  </div>

  <h2>III. Methodology</h2>
  <p>Fig. 4 illustrates our modular 5-stage pipeline (<code>src/features.py</code>, <code>src/models.py</code>, <code>src/evaluation.py</code>, <code>train.py</code>). To guarantee zero data leakage and eliminate test-set selection bias, we enforce four strict rules: (1) an 80/20 split (16,512 train / 4,128 test, <code>random_state=42</code>) stratified across 5 <code>MedInc</code> quantiles; (2) all data-dependent transformers (K-Means, clipping quantiles, <code>StandardScaler</code>) fitted exclusively inside training folds via <code>scikit-learn</code> <code>Pipeline</code> objects; (3) the test set locked until final evaluation; and (4) champion selection driven strictly by lowest 5-fold CV RMSE.</p>

  <div class="span-all">
    <img src="{img_uri('00_pipeline_architecture.png')}" alt="Pipeline Architecture" style="max-height: 170px; width: auto;">
    <div class="caption"><strong>Fig. 4.</strong> End-to-end leak-free Machine Learning pipeline from stratified splitting and 26-feature engineering to 10-model benchmarking, HPO, TreeSHAP, and live inference.</div>
  </div>

  <h3>A. Domain &amp; Unsupervised Feature Engineering (8 &rarr; 26)</h3>
  <p>Our custom <code>CaliforniaFeatureEngineer</code> expands the 8 raw columns into 26 features: (i) two structural ratios&mdash;<code>BedroomsRatio</code> (<code>AveBedrms / AveRooms</code>, breaking the r = 0.85 collinearity) and <code>RoomsPerPerson</code> (<code>AveRooms / AveOccup</code>); (ii) six exact Haversine kilometer distances to San Francisco, San Jose, Los Angeles, San Diego, the nearest hub (<code>MinHubDist</code>), and the Pacific coastline (<code>Dist_Coast</code>); and (iii) 10 Gaussian RBF proximity scores (<code>GeoClusterSim_0..9</code>) to train-fitted K-Means centroids. For linear models and our neural network, <code>HeavyTailCleaner</code> applies train-fitted 0.5%&ndash;99.5% quantile clipping and <code>log1p</code> compression followed by <code>StandardScaler</code>.</p>

  <h3>B. Candidate Model Families &amp; Hyperparameter Optimization</h3>
  <p>We benchmark 10 models spanning three algorithmic paradigms:</p>
  <ul>
    <li><strong>Linear &amp; Regularized Models:</strong> Ordinary Least Squares (OLS), Ridge (L2 weight decay), LASSO (L1 sparsity / automatic feature selection), and ElasticNet (combined L1 + L2), each with internal cross-validated regularization tuning.</li>
    <li><strong>Deep Learning (PyTorch Tabular MLP):</strong> Custom scikit-learn-compatible <code>PyTorchMLPRegressor</code> with architecture 26 &rarr; 128 &rarr; 64 &rarr; 32 &rarr; 1, ReLU activations (preventing sigmoid vanishing gradients), He initialization (<code>kaiming_normal_</code> for symmetry breaking), <code>BatchNorm1d</code>, 15% Dropout, Adam optimizer with L2 weight decay (1e-4), and Early Stopping (patience 10, optimal checkpoint at epoch 77).</li>
    <li><strong>Tree-Based Ensembles &amp; HPO:</strong> Regularized <code>RandomForestRegressor</code> (200 parallel trees, <code>max_depth=18</code>, <code>min_samples_leaf=3</code>), <code>HistGradientBoostingRegressor</code> comparing L2 (<code>squared_error</code>) vs. outlier-robust L1 (<code>absolute_error</code>) loss, and <code>XGBRegressor</code> evaluated at baseline settings and after 5-fold <code>RandomizedSearchCV</code> HPO (18 iterations, 58.2 s; optimal settings: <code>n_estimators=700</code>, <code>learning_rate=0.02</code>, <code>max_depth=8</code>, <code>subsample=0.8</code>, <code>colsample_bytree=0.6</code>, <code>reg_lambda=0.5</code>, <code>reg_alpha=0.5</code>).</li>
  </ul>

  <h2>IV. Evaluation and Analysis</h2>
  <p>Table II and Fig. 5 present the full 10-model benchmark across training fit, 5-fold cross-validation, Spatial GroupKFold (holding out entire K-Means geographic regions), and the locked test set.</p>

  <div class="span-all">
    <div class="tbl-title">Table II. Quantitative Benchmark Across All 10 Models (Sorted by 5-Fold CV RMSE)</div>
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th class="num">Train R&sup2;</th>
          <th class="num">5-Fold CV RMSE</th>
          <th class="num">5-Fold CV R&sup2;</th>
          <th class="num">Spatial CV RMSE</th>
          <th class="num">Test MAE (USD)</th>
          <th class="num">Test RMSE (USD)</th>
          <th class="num">Test R&sup2;</th>
          <th class="num">Overfit Gap</th>
        </tr>
      </thead>
      <tbody>
        <tr class="champ"><td>XGBoost (HPO Tuned)</td><td class="num">0.9675</td><td class="num">0.4249 &plusmn; 0.0093</td><td class="num">0.8642</td><td class="num">0.6925</td><td class="num">25,847</td><td class="num">40,248</td><td class="num">0.8788</td><td class="num">0.1034</td></tr>
        <tr><td>XGBoost (Baseline)</td><td class="num">0.9646</td><td class="num">0.4295 &plusmn; 0.0120</td><td class="num">0.8611</td><td class="num">0.7519</td><td class="num">26,236</td><td class="num">40,851</td><td class="num">0.8751</td><td class="num">0.1035</td></tr>
        <tr><td>HistGradientBoosting (L2)</td><td class="num">0.9408</td><td class="num">0.4412 &plusmn; 0.0115</td><td class="num">0.8534</td><td class="num">0.7333</td><td class="num">27,012</td><td class="num">41,409</td><td class="num">0.8717</td><td class="num">0.0874</td></tr>
        <tr><td>HistGradientBoosting (L1)</td><td class="num">0.8843</td><td class="num">0.4512 &plusmn; 0.0088</td><td class="num">0.8468</td><td class="num">0.7077</td><td class="num">27,069</td><td class="num">43,953</td><td class="num">0.8555</td><td class="num">0.0374</td></tr>
        <tr><td>Random Forest (Reg.)</td><td class="num">0.9525</td><td class="num">0.4556 &plusmn; 0.0110</td><td class="num">0.8438</td><td class="num">0.6994</td><td class="num">28,061</td><td class="num">44,038</td><td class="num">0.8549</td><td class="num">0.1088</td></tr>
        <tr><td>PyTorch MLP (Deep Learning)</td><td class="num">0.8616</td><td class="num">0.4776 &plusmn; 0.0076</td><td class="num">0.8284</td><td class="num">0.7301</td><td class="num">30,538</td><td class="num">46,193</td><td class="num">0.8403</td><td class="num"><strong>0.0332</strong></td></tr>
        <tr><td>Linear Regression (OLS)</td><td class="num">0.7073</td><td class="num">0.6251 &plusmn; 0.0091</td><td class="num">0.7060</td><td class="num">0.7264</td><td class="num">45,195</td><td class="num">61,464</td><td class="num">0.7173</td><td class="num">0.0014</td></tr>
        <tr><td>Ridge Regression (L2)</td><td class="num">0.7073</td><td class="num">0.6251 &plusmn; 0.0091</td><td class="num">0.7060</td><td class="num">0.7277</td><td class="num">45,196</td><td class="num">61,464</td><td class="num">0.7173</td><td class="num">0.0014</td></tr>
        <tr><td>ElasticNet (L1+L2)</td><td class="num">0.7060</td><td class="num">0.6265 &plusmn; 0.0099</td><td class="num">0.7047</td><td class="num">0.7038</td><td class="num">45,473</td><td class="num">61,678</td><td class="num">0.7154</td><td class="num">0.0013</td></tr>
        <tr><td>LASSO Regression (L1)</td><td class="num">0.7045</td><td class="num">0.6282 &plusmn; 0.0101</td><td class="num">0.7031</td><td class="num">0.6949</td><td class="num">45,722</td><td class="num">61,903</td><td class="num">0.7133</td><td class="num">0.0015</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-all">
    <img src="{img_uri('04_model_comparison.png')}" alt="Model Comparison" style="max-height: 200px; width: auto;">
    <div class="caption"><strong>Fig. 5.</strong> (a) Test RMSE across all 10 candidate models; (b) Train R&sup2; vs. 5-Fold CV R&sup2; showing generalization and bias-variance balance.</div>
  </div>

  <h3>A. Key Benchmark Findings</h3>
  <p><strong>1) Empirical Confirmation of Grinsztajn et al. [1]:</strong> All three tree-based families (XGBoost 40,248 USD, HistGradientBoosting 41,409 USD, Random Forest 44,038 USD) outperform our regularized PyTorch MLP (46,193 USD, R&sup2; = 0.8403). Orthogonal tree splits handle irregular geographic boundaries better than smooth neural manifolds, although the MLP achieves the smallest non-linear overfitting gap (0.0332).</p>
  <p><strong>2) L2 vs. L1 Loss &amp; Spatial Extrapolation:</strong> Switching HistGradientBoosting from L2 to L1 cuts its overfitting gap in half (0.0874 &rarr; 0.0374) while preserving Test MAE (27,069 USD). Under strict Spatial GroupKFold, RMSE rises to 0.6925 due to spatial autocorrelation, with HPO XGBoost (0.6925) and LASSO L1 (0.6949) extrapolating best to unseen regions.</p>

  <h3>B. Deep Learning Diagnostics &amp; LASSO (L1) Sparsity</h3>
  <p>Fig. 6a confirms healthy PyTorch MLP convergence to its Early Stopping optimum at epoch 77 (val MSE = 0.2040). Validation loss sits slightly below training loss because 15% Dropout is active during training but disabled during evaluation. Fig. 6b demonstrates L1 sparsity: LASSO (<code>alpha=0.001</code>) zeroes exactly 3 redundant features (<code>Dist_LA</code>, <code>Dist_SD</code>, <code>GeoClusterSim_8</code>) while prioritizing <code>BedroomsRatio</code>, <code>RoomsPerPerson</code>, <code>MedInc</code>, and <code>Dist_Coast</code>.</p>

  <div class="span-all">
    <img src="{img_uri('05_mlp_learning_curve_and_lasso.png')}" alt="MLP and LASSO" style="max-height: 188px; width: auto;">
    <div class="caption"><strong>Fig. 6.</strong> (a) PyTorch MLP training vs. validation MSE with Early Stopping at epoch 77; (b) Standardized LASSO (L1) weights showing automatic zeroing of 3 redundant features out of 26.</div>
  </div>

  <h3>C. Residual Diagnostics &amp; Exact TreeSHAP Explainability</h3>
  <p>In Fig. 7, HPO XGBoost residuals stay centered around zero everywhere except along the crisp slope -1 diagonal (<code>Residual = 5.0 - Predicted</code>) produced by right-censoring at 5.0. The spatial error map (Fig. 7c) confirms that large absolute errors concentrate along luxury coastal corridors (Bay Area, Santa Barbara, Malibu, San Diego) where census truncation masks true market prices.</p>
  <p>To interpret the champion model, Fig. 8a reports exact TreeSHAP values [3] computed via XGBoost <code>pred_contribs</code>. Remarkably, <strong>3 of the top 4 price drivers are our engineered features</strong>: right behind <code>MedInc</code> (mean |SHAP| = 0.3055), <code>Dist_Coast</code> (0.2352), <code>RoomsPerPerson</code> (0.1465), and <code>MinHubDist</code> (0.1074) dominate predictions in economically consistent directions. Raw permutation importance (Fig. 8b) confirms that shuffling <code>Latitude</code> or <code>Longitude</code> drops R&sup2; by over 0.63 each because it breaks all derived spatial features simultaneously.</p>

  <div class="span-all">
    <img src="{img_uri('06_predicted_vs_actual_and_residuals.png')}" alt="Residuals and Spatial Error Map" style="max-height: 176px; width: auto;">
    <div class="caption"><strong>Fig. 7.</strong> (a) Predicted vs. actual values for HPO XGBoost (R&sup2; = 0.8788); (b) Residuals vs. predicted exposing the slope -1 censoring diagonal; (c) Spatial map of test absolute errors concentrated on luxury coastal areas.</div>
  </div>

  <div class="span-all">
    <img src="{img_uri('07_shap_and_permutation_importance.png')}" alt="TreeSHAP and Permutation Importance" style="max-height: 192px; width: auto;">
    <div class="caption"><strong>Fig. 8.</strong> (a) Exact TreeSHAP beeswarm summary (top 12 engineered features); (b) Raw 8-feature permutation importance on the locked test set (10 repeats).</div>
  </div>

  <h3>D. Scientific Ablation Studies &amp; Live Verification</h3>
  <p>Three controlled ablation studies (Fig. 9 and Table III) quantify each modeling decision: (1) adding our 18 engineered features reduces Test RMSE by <strong>-26.93%</strong> on PyTorch MLP, <strong>-15.80%</strong> on Linear Regression, and <strong>-5.36%</strong> on XGBoost; (2) Test RMSE drops to <strong>38,130 USD</strong> on uncapped districts (&lt; 500k) vs. <strong>69,780 USD</strong> (nearly 2&times;) on the 4.81% capped districts; and (3) constraining Random Forest depth cuts its Train-to-CV R&sup2; gap from 0.1334 down to 0.0963.</p>

  <div class="span-all">
    <img src="{img_uri('08_ablation_studies.png')}" alt="Ablation Studies" style="max-height: 180px; width: auto;">
    <div class="caption"><strong>Fig. 9.</strong> (a) Feature Engineering ablation across Linear, PyTorch MLP, and XGBoost; (b) 500,000 USD census censoring ablation study.</div>
  </div>

  <div class="tbl-wrap">
    <div class="tbl-title">Table III. Summary of Controlled Ablation Studies</div>
    <table>
      <thead>
        <tr>
          <th>Ablation</th>
          <th>Comparison</th>
          <th>Measured Impact</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Feature Eng.</td><td>8 Raw vs. 26 Engineered</td><td>RMSE -26.9% (MLP), -15.8% (OLS), -5.4% (XGB)</td></tr>
        <tr><td>500k Cap</td><td>&lt; 500k vs. &ge; 500k Test</td><td>RMSE 38,130 USD vs. 69,780 USD (~2&times;)</td></tr>
        <tr><td>RF Depth</td><td>Unconstrained vs. Depth 16</td><td>Train&minus;CV R&sup2; gap 0.1334 &rarr; 0.0963</td></tr>
      </tbody>
    </table>
  </div>

  <p>Reloading the persisted champion artifact (<code>models/best_model.joblib</code>) verifies end-to-end reproducibility in 41.4 ms across all 4,128 test districts (0.010 ms/district) and produces realistic single-district predictions:</p>
  <div class="code-proof">Artifact : models/best_model.joblib (Pipeline)
Test Set : n=4128 | RMSE=0.4025 (40,248 USD)
           MAE=0.2585 (25,847 USD) | R2=0.8788
Latency  : 41.4 ms batch (0.010 ms/district)
Live Inference Examples:
  Santa Monica (Coastal SoCal) : 486,035.68 USD
  San Francisco (Bay Area)     : 403,419.40 USD
  Sacramento (Suburban)        : 137,099.96 USD
  Fresno (Central Valley)      :  79,185.19 USD</div>

  <h2>V. Related Work</h2>
  <p>Pace and Barry [2] introduced the California Housing census dataset to study sparse spatial autoregressions. G&eacute;ron [4] popularized it as an end-to-end tabular workflow benchmark. Grinsztajn et al. [1] systematically demonstrated across 45 datasets why gradient-boosted trees still outperform deep neural networks on medium-sized tabular data&mdash;a finding our benchmark directly confirms. Lundberg and Lee [3] unified game-theoretic feature attribution through TreeSHAP.</p>

  <h2>VI. Conclusion and Future Work</h2>
  <p>HouseValue-ML demonstrates that rigorous leak-free engineering, domain geospatial features, and automated HPO cut California housing prediction RMSE by <strong>46.0%</strong> (from 74,558 USD down to <strong>40,248 USD</strong>, Test R&sup2; = <strong>0.8788</strong>). Our results validate Grinsztajn et al. [1] while illustrating the strong regularization behavior of PyTorch MLPs and L1 LASSO.</p>
  <p>Remaining limitations include historical 1990 data, right-censoring at 500,000 USD, and harder spatial extrapolation under GroupKFold. Future work will explore Tobit censored regression losses, contemporary neighborhood amenities (transit, schools, crime), and a stacking ensemble uniting HPO XGBoost with our low-variance PyTorch MLP.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on tabular data?" in <em>Proc. NeurIPS Datasets and Benchmarks Track</em>, 2022.</li>
    <li>R. K. Pace and R. Barry, "Sparse spatial autoregressions," <em>Statistics &amp; Probability Letters</em>, vol. 33, no. 3, pp. 291&ndash;297, 1997.</li>
    <li>S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in <em>Proc. NeurIPS</em>, 2017, pp. 4765&ndash;4774.</li>
    <li>A. G&eacute;ron, <em>Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow</em>, 3rd ed. O'Reilly Media, 2022.</li>
    <li>F. Pedregosa et al., "Scikit-learn: Machine learning in Python," <em>J. Mach. Learn. Res.</em>, vol. 12, pp. 2825&ndash;2830, 2011.</li>
    <li>T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in <em>Proc. ACM SIGKDD</em>, 2016, pp. 785&ndash;794.</li>
  </ol>
</div>

</body>
</html>
"""

HTML_PATH.write_text(HTML_CONTENT, encoding="utf-8")

chrome_bin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
cmd = [
    chrome_bin,
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={PDF_OUT_REPO}",
    HTML_PATH.resolve().as_uri(),
]
subprocess.run(cmd, capture_output=True, text=True, check=True)
shutil.copy2(PDF_OUT_REPO, PDF_OUT_WORKSPACE)
print("IEEE Final Report PDF generated successfully:")
print(" -", PDF_OUT_REPO, f"({PDF_OUT_REPO.stat().st_size / 1024:.1f} KB)")
print(" -", PDF_OUT_WORKSPACE, f"({PDF_OUT_WORKSPACE.stat().st_size / 1024:.1f} KB)")
