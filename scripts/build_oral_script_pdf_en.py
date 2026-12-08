"""Generate the English word-for-word Oral Defense Script PDF synchronized with the visual blog."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path("/Users/corentinlepeltier/Desktop/Projet IA/HouseValue-ML")
HTML_PATH = Path("/tmp/oral_script_word_for_word_en.html")
PDF_OUT_REPO = ROOT / "Oral_Script_Word_For_Word_HouseValue_ML.pdf"
PDF_OUT_WORKSPACE = Path("/Users/corentinlepeltier/Desktop/Projet IA/Oral_Script_Word_For_Word_HouseValue_ML.pdf")

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Word-for-Word Oral Defense Script — HouseValue-ML</title>
<style>
  @page {
    size: A4 portrait;
    margin: 13mm 14mm 13mm 14mm;
  }
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #0F172A;
    font-size: 10.2pt;
    line-height: 1.52;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }
  .banner {
    background: linear-gradient(135deg, #07192d 0%, #083b66 65%, #2f9148 100%);
    color: #FFFFFF;
    padding: 20px 24px;
    border-radius: 12px;
    margin-bottom: 14px;
  }
  .banner .eyebrow {
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: #A7F3D0;
    margin-bottom: 5px;
  }
  .banner h1 {
    margin: 0 0 6px 0;
    font-size: 18pt;
    font-weight: 800;
    line-height: 1.2;
  }
  .banner p {
    margin: 0;
    font-size: 9.5pt;
    color: #E2E8F0;
  }
  .note-top {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 5px solid #D97706;
    border-radius: 8px;
    padding: 9px 13px;
    font-size: 9.2pt;
    margin-bottom: 14px;
  }
  .section-block {
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    margin-bottom: 13px;
    overflow: hidden;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .screen-bar {
    background: #07192d;
    color: #FFFFFF;
    padding: 8px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .screen-bar .title {
    font-weight: 800;
    font-size: 10pt;
  }
  .screen-bar .time {
    background: #3fae5a;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 8.4pt;
    padding: 2px 9px;
    border-radius: 999px;
    white-space: nowrap;
  }
  .gesture-bar {
    background: #EFF6FF;
    border-bottom: 1px solid #BFDBFE;
    padding: 6px 14px;
    font-size: 8.8pt;
    color: #1E3A8A;
  }
  .speech-body {
    padding: 11px 15px;
    background: #FFFFFF;
  }
  .speech-body p {
    margin: 0 0 8px 0;
    text-align: justify;
  }
  .speech-body p:last-child {
    margin-bottom: 0;
  }
  .kw {
    font-weight: 700;
    color: #065F46;
  }
  .page-break {
    page-break-before: always;
    break-before: page;
  }
  .qa-header {
    border-bottom: 2.5px solid #07192d;
    padding-bottom: 6px;
    margin: 0 0 12px 0;
    font-size: 13.5pt;
    font-weight: 800;
    color: #07192d;
  }
  .qa-card {
    border: 1px solid #CBD5E1;
    border-left: 4px solid #3fae5a;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 9px;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  .qa-q {
    font-weight: 800;
    color: #07192d;
    font-size: 9.6pt;
    margin-bottom: 4px;
  }
  .qa-a {
    margin: 0;
    font-size: 9.3pt;
    color: #1E293B;
    text-align: justify;
  }
</style>
</head>
<body>

<div class="banner">
  <div class="eyebrow">Oral Defense Script — Synchronized with the HouseValue-ML Blog</div>
  <h1>Word-for-Word Presentation Script (7 min 30) &amp; Q and A Cheat Sheet</h1>
  <p>The blog on screen stays clean and visual (diagrams, tables, figures). This PDF gives you the exact spoken script, including every connection to the ITE 351 course modules.</p>
</div>

<div class="note-top">
  <strong>How to use during your presentation:</strong> Scroll through the blog following the 8 blocks below. Phrases highlighted in <span class="kw">bold green</span> are the exact ITE 351 course terms to emphasize clearly in front of Professor Youngjoon Won.
</div>

<!-- BLOCK 1 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">1. Top of Blog &amp; Section I — Introduction</div>
    <div class="time">0:00 to 1:00 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Hero KPI bar (20,640 districts, 26 features, R2 0.8788, RMSE 40,248 USD) and Section I overview table.
  </div>
  <div class="speech-body">
    <p>"Good afternoon Professor. Today we are presenting HouseValue-ML, our machine learning project on predicting California real estate prices. Framing the problem with the three learning components from <span class="kw">Module 3 (Task, Data, and Measurement of improvement)</span>: our task is <span class="kw">continuous supervised regression</span> to predict median district house values; our data consists of 20,640 California census block groups; and we measure performance using RMSE, MAE, and R2 across cross-validation and a strictly locked test set."</p>
    <p>"Beyond building an accurate predictor, we designed this study to empirically test a key question raised in <span class="kw">Module 3 with the Grinsztajn et al. (2022) paper</span>: on medium-sized tabular data, do tree-based ensembles still outperform a well-regularized deep learning neural network? As shown at the top of our blog, our champion model reaches a <span class="kw">Test RMSE of 40,248 USD</span> and a <span class="kw">Test R2 of 0.8788</span> — cutting error by 46 percent compared to our initial linear baseline."</p>
  </div>
</div>

<!-- BLOCK 2 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">2. Section II — Dataset &amp; Figures 1 and 2 (Map, 500k Cap, Correlations)</div>
    <div class="time">1:00 to 2:00 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Descriptive statistics table, Figure 1 (California spatial map), and Figure 2 (target distribution + correlation matrix).
  </div>
  <div class="speech-body">
    <p>"Before training any model, exploratory data analysis revealed three critical data challenges that directly illustrate <span class="kw">noisy data, special cases, and measurement errors from Module 3</span>."</p>
    <p>"First, in Figure 1, high prices cluster tightly along the Pacific coastline — the San Francisco Bay Area, Los Angeles, and San Diego — while the inland Central Valley remains much cheaper. Because expensive hubs exist at multiple latitudes, raw Latitude and Longitude show near-zero linear correlation in Figure 2b, whereas our engineered Dist_Coast feature exhibits a strong negative correlation with price."</p>
    <p>"Second, Figure 2a shows a sharp artificial wall at 5.0: exactly <span class="kw">992 districts, or 4.81 percent of the dataset</span>, are right-censored at 500,000 USD by the 1990 Census. This creates irreducible measurement uncertainty at the top end. Third, the summary table exposes severe heavy-tailed outliers — skewness reaches 97.64 for AveOccup and 20.70 for AveRooms — alongside 0.85 collinearity between AveRooms and AveBedrms."</p>
  </div>
</div>

<!-- BLOCK 3 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">3. Section II — Figure 3 (K-Means &amp; PCA Unsupervised Learning)</div>
    <div class="time">2:00 to 2:45 (45 sec)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Figure 3 (K-Means elbow curve on the left, 2D PCA projection in the center, cumulative variance on the right).
  </div>
  <div class="speech-body">
    <p>"To leverage <span class="kw">unsupervised learning from Module 3</span>, we applied both K-Means clustering and PCA, fitted strictly on the training split."</p>
    <p>"On the left, <span class="kw">K-Means</span> minimizes <span class="kw">intra-cluster variance V</span> over geographic coordinates. Using the elbow curve, we selected k equal to 10 coherent regional clusters, shown as red crosses on Figure 1. These 10 centroids serve two purposes: generating 10 Gaussian RBF proximity features for our models, and defining a spatial GroupKFold validation scheme."</p>
    <p>"In the center and on the right, after <span class="kw">zero-centering (mean subtraction) and normalization</span> as covered in the extra reading on data preprocessing, <span class="kw">PCA via SVD of the covariance matrix</span> shows that the first two components capture 48.4 percent of variance and cleanly separate Northern and Southern California, while 6 components retain 97.1 percent of total information."</p>
  </div>
</div>

<!-- BLOCK 4 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">4. Section III — Figure 4 (Pipeline Diagram) &amp; Methodology Tables</div>
    <div class="time">2:45 to 3:45 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Figure 4 (5-stage blue and green pipeline diagram), 26-feature table, and 10-model family table.
  </div>
  <div class="speech-body">
    <p>"Figure 4 summarizes our leak-free architecture. Following <span class="kw">Module 5 on Train, Validation, and Test separation</span>, we enforce four strict guarantees: first, an 80 percent train and 20 percent test split <span class="kw">stratified across 5 median-income quantiles</span>; second, the test set remains completely locked until final evaluation; third, every data-dependent transformation — K-Means centroids, outlier clipping bounds, and StandardScaler — is encapsulated inside a <span class="kw">scikit-learn Pipeline</span> fitted only inside training folds; and fourth, the champion model is selected strictly by lowest 5-fold CV RMSE, never on test scores."</p>
    <p>"Through <span class="kw">Feature Engineering</span>, we expand from 8 raw columns to <span class="kw">26 features</span>: two structural housing ratios (BedroomsRatio and RoomsPerPerson), six exact Haversine distances to California hubs and the coastline, and ten K-Means RBF proximity scores. We then benchmark 10 models spanning the entire course: OLS, <span class="kw">Ridge L2, LASSO L1, ElasticNet</span>, a custom <span class="kw">PyTorch MLP</span>, Random Forest, HistGradientBoosting, and XGBoost tuned via <span class="kw">Hyperparameter Optimization (HPO)</span>."</p>
  </div>
</div>

<!-- BLOCK 5 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">5. Section IV — 10-Model Table &amp; Figure 5 (Benchmark &amp; Overfitting)</div>
    <div class="time">3:45 to 5:00 (1 min 15)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> 10-model quantitative table and Figure 5 (Test RMSE bars on the left, Train R2 vs. 5-Fold CV R2 on the right).
  </div>
  <div class="speech-body">
    <p>"Here are our quantitative results across all 10 models. Selected strictly on 5-fold CV RMSE, our champion is <span class="kw">HPO-tuned XGBoost</span>, achieving a <span class="kw">Test RMSE of 40,248 USD</span>, a <span class="kw">Test MAE of 25,847 USD</span>, and a <span class="kw">Test R2 of 0.8788</span>."</p>
    <p>"This ranking directly validates <span class="kw">Grinsztajn et al. (2022) from Module 3</span>: all three tree-based families — XGBoost, HistGradientBoosting, and Random Forest — outperform our PyTorch MLP. Even so, the PyTorch MLP achieves a strong 0.8403 R2 and exhibits the tightest generalization gap among non-linear models, only 0.0332 between Train and CV."</p>
    <p>"Two additional findings stand out. First, matching the <span class="kw">extra reading on L2 versus L1 regression loss</span>, switching HistGradientBoosting from L2 to L1 cuts its overfitting gap in half (from 0.0874 to 0.0374) due to outlier robustness while keeping Test MAE nearly identical. Second, under <span class="kw">Spatial GroupKFold</span> — where entire K-Means regions are held out — RMSE rises to 0.6925, proving spatial autocorrelation; HPO XGBoost and LASSO L1 extrapolate best to unseen regions."</p>
  </div>
</div>

<!-- BLOCK 6 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">6. Section IV — Figure 6 (PyTorch MLP Early Stopping &amp; LASSO L1)</div>
    <div class="time">5:00 to 5:40 (40 sec)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Figure 6 (PyTorch MLP Train vs. Validation loss curve on the left, LASSO L1 weights on the right).
  </div>
  <div class="speech-body">
    <p>"Figure 6 highlights two core concepts from <span class="kw">Modules 4-1 and 4-2</span>. On the left, our <span class="kw">PyTorch Multi-Layer Perceptron</span> (128, 64, and 32 hidden units) uses <span class="kw">ReLU</span> to avoid the <span class="kw">Vanishing Gradient</span> of Sigmoid, <span class="kw">He initialization</span> for symmetry breaking, <span class="kw">15 percent Dropout</span>, <span class="kw">L2 weight decay</span> in Adam, and <span class="kw">Early Stopping</span>. The best checkpoint is saved at epoch 77 with zero overfitting. Notice that validation loss sits slightly below training loss: that is healthy and expected because Dropout is active during training but turned off during validation."</p>
    <p>"On the right, illustrating <span class="kw">LASSO regression from Module 4-2</span>, the <span class="kw">L1 penalty</span> performs automatic feature selection by zeroing out exactly 3 redundant features out of 26 (Dist_LA, Dist_SD, and GeoClusterSim_8) while assigning the largest weights to BedroomsRatio, RoomsPerPerson, MedInc, and Dist_Coast."</p>
  </div>
</div>

<!-- BLOCK 7 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">7. Section IV — Figures 7 &amp; 8 (Residuals, Spatial Error Map &amp; TreeSHAP)</div>
    <div class="time">5:40 to 6:40 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Figure 7 (Predicted vs. Actual, residuals, spatial error map) and Figure 8 (TreeSHAP beeswarm + permutation importance).
  </div>
  <div class="speech-body">
    <p>"To go beyond aggregate metrics, Figure 7 diagnoses where errors happen. In the center residual plot, errors are centered around zero, except for a crisp diagonal boundary in the upper right: that line is literally the 500,000 USD cap where Residual equals 5.0 minus Predicted. The spatial error map on the right confirms that the largest absolute errors concentrate along luxury coastal zones — Bay Area, Santa Barbara, Malibu, and San Diego — precisely where the census truncates true market values."</p>
    <p>"Below that, Figure 8 opens the black box with exact <span class="kw">TreeSHAP</span> values. This is one of our favorite results: <span class="kw">3 of the top 4 price drivers are features we engineered ourselves</span>. Right after median income MedInc, we see Dist_Coast (being close to the ocean in blue pushes prices sharply upward), followed by RoomsPerPerson and MinHubDist. This confirms our feature engineering captures genuine economic signal."</p>
  </div>
</div>

<!-- BLOCK 8 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">8. Section IV — Figure 9 (Ablations), Live Demo &amp; Section VI (Conclusion)</div>
    <div class="time">6:40 to 7:30 (50 sec)</div>
  </div>
  <div class="gesture-bar">
    <strong>On screen:</strong> Figure 9, ablation summary table, live inference table, and Section VI conclusion table.
  </div>
  <div class="speech-body">
    <p>"Finally, Figure 9 and its table summarize our three ablation studies. First, our feature engineering cuts Test RMSE by <span class="kw">26.93 percent on the PyTorch MLP</span>, 15.80 percent on Linear Regression, and 5.36 percent on XGBoost. Second, the censoring ablation proves that RMSE drops to <span class="kw">38,130 USD</span> on uncapped districts versus <span class="kw">69,780 USD</span> — nearly double — on the 4.81 percent capped districts. Third, regularizing Random Forest depth cuts its Train-to-CV overfitting gap from 0.1334 down to 0.0963."</p>
    <p>"Our saved inference function demonstrates realistic pricing: 403,419 USD for a coastal San Francisco district versus 79,185 USD in the Central Valley. In conclusion, our main limitations are historical 1990 data, the 500,000 USD census cap, and harder spatial extrapolation; future work would explore Tobit censored regression loss, contemporary neighborhood amenities, and stacking XGBoost with our PyTorch MLP. Thank you for your attention — we are ready for your questions."</p>
  </div>
</div>

<!-- Q&A PAGE -->
<div class="page-break"></div>
<h2 class="qa-header">Word-for-Word Answers to 10 Probable Professor Questions</h2>

<div class="qa-card">
  <div class="qa-q">1. Why does XGBoost outperform your PyTorch MLP neural network here?</div>
  <p class="qa-a">"As shown in Grinsztajn et al. (2022) from Module 3, our dataset is medium-sized tabular data (20,640 rows) with irregular geographic boundaries. Decision trees make orthogonal axis-aligned splits that fit heterogeneous tabular features better than the overly smooth decision surfaces of MLPs. Still, our PyTorch MLP achieved the tightest overfitting gap (0.0332) thanks to Dropout, L2 weight decay, and Early Stopping."</p>
</div>

<div class="qa-card">
  <div class="qa-q">2. How do you guarantee there is zero data leakage with K-Means and scaling?</div>
  <p class="qa-a">"K-Means, outlier clipping bounds, and StandardScaler are encapsulated inside scikit-learn Pipelines. During cross-validation, fit() runs strictly on the 4 training folds and transform() is applied to the validation fold. Moreover, we select the champion model strictly by lowest 5-fold CV RMSE, never using the test set."</p>
</div>

<div class="qa-card">
  <div class="qa-q">3. Why is the PyTorch MLP validation loss slightly lower than its training loss?</div>
  <p class="qa-a">"That is a classic, healthy effect of 15 percent Dropout: during training mode, 15 percent of neurons are randomly disabled on each forward pass, making training harder. During evaluation mode, all neurons are active and averaged, producing a lower validation MSE."</p>
</div>

<div class="qa-card">
  <div class="qa-q">4. What is the mathematical difference between L2 (MSE) and L1 (MAE) loss?</div>
  <p class="qa-a">"As explained in the extra reading on loss functions, the L2 gradient is proportional to the error magnitude, so it heavily penalizes outliers and minimizes RMSE (41,409 USD). The L1 gradient has constant magnitude (only the sign of the error), making it robust to outliers and cutting HistGradientBoosting's overfitting gap in half (from 0.0874 to 0.0374)."</p>
</div>

<div class="qa-card">
  <div class="qa-q">5. Why use ReLU and He initialization instead of Sigmoid and zero weights in your MLP?</div>
  <p class="qa-a">"Zero initialization fails symmetry breaking — every neuron would compute identical gradients. Sigmoid saturates at the tails where its derivative approaches zero, causing the Vanishing Gradient problem. ReLU keeps a constant gradient of 1 on positive inputs, and He initialization (variance 2 divided by n) preserves activation variance across layers."</p>
</div>

<div class="qa-card">
  <div class="qa-q">6. XGBoost has 0.9675 Train R2 vs. 0.8642 CV R2 — isn't it overfitting?</div>
  <p class="qa-a">"There is a typical variance gap for depth-8 boosted trees, yet it generalizes better than every other candidate: its unseen Test R2 reaches 0.8788 with a very tight CV standard deviation (0.0058), and it also achieves the best Spatial GroupKFold RMSE (0.6925)."</p>
</div>

<div class="qa-card">
  <div class="qa-q">7. Why is Spatial GroupKFold RMSE higher (0.6925) than standard 5-Fold CV (0.4249)?</div>
  <p class="qa-a">"In standard K-Fold, neighboring districts appear in both train and validation folds due to spatial autocorrelation. Spatial GroupKFold holds out an entire geographic K-Means cluster to test true regional extrapolation. Under this strict test, HPO XGBoost (0.6925) and LASSO L1 (0.6949) prove the most robust."</p>
</div>

<div class="qa-card">
  <div class="qa-q">8. What concrete difference did you observe between LASSO (L1) and Ridge (L2)?</div>
  <p class="qa-a">"Ridge (L2) gives slightly better overall test RMSE (61,464 vs. 61,903 USD) because L2 spreads weights diffusely across correlated features. LASSO (L1) induces sparsity — zeroing out exactly 3 redundant features (Module 4-2 feature selection) — and extrapolates better spatially (0.6949 vs. 0.7277)."</p>
</div>

<div class="qa-card">
  <div class="qa-q">9. What is the difference between parameters and hyperparameters in your XGBoost model?</div>
  <p class="qa-a">"Parameters are learned automatically from the training data — the split features, thresholds, and leaf weights across the 700 trees. Hyperparameters are set before training (learning_rate 0.02, max_depth 8, colsample_bytree 0.6, reg_lambda 0.5) and were tuned via RandomizedSearchCV HPO on 5-fold CV."</p>
</div>

<div class="qa-card">
  <div class="qa-q">10. Why do Latitude and Longitude have near-zero linear correlation yet top permutation importance?</div>
  <p class="qa-a">"Pearson correlation only captures a monotonic 1D linear trend, whereas expensive California markets appear at distinct coastal hubs (San Francisco in the north, Los Angeles and San Diego in the south). Permuting Latitude or Longitude destroys both the 2D interaction and all derived Haversine and K-Means features, dropping R2 by over 0.63."</p>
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
print("English word-for-word Oral Script PDF generated successfully:")
print(" -", PDF_OUT_REPO, f"({PDF_OUT_REPO.stat().st_size / 1024:.1f} KB)")
print(" -", PDF_OUT_WORKSPACE, f"({PDF_OUT_WORKSPACE.stat().st_size / 1024:.1f} KB)")
