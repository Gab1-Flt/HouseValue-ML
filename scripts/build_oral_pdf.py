"""Generate the illustrated Oral Defense Guide PDF (Soutenance_Orale_HouseValue_ML.pdf)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path("/Users/corentinlepeltier/Desktop/Projet IA/HouseValue-ML")
FIG = ROOT / "assets" / "figures"
HTML_PATH = Path("/tmp/soutenance_orale_housevalue_ml.html")
PDF_OUT_REPO = ROOT / "Soutenance_Orale_HouseValue_ML.pdf"
PDF_OUT_WORKSPACE = Path("/Users/corentinlepeltier/Desktop/Projet IA/Soutenance_Orale_HouseValue_ML.pdf")


def img_uri(filename: str) -> str:
    return (FIG / filename).resolve().as_uri()


HTML_CONTENT = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Guide et Support de Soutenance Orale — HouseValue-ML</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 12mm 13mm 12mm 13mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #0F172A;
    font-size: 9.6pt;
    line-height: 1.42;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}
  .page {{
    page-break-after: always;
    break-after: page;
    position: relative;
  }}
  .page:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  .cover {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 62%, #0F766E 100%);
    color: #FFFFFF;
    padding: 26px 28px;
    border-radius: 12px;
    margin-bottom: 16px;
  }}
  .cover .badge {{
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.32);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 8.4pt;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 10px;
  }}
  .cover h1 {{
    margin: 0 0 8px 0;
    font-size: 21pt;
    line-height: 1.18;
    font-weight: 800;
  }}
  .cover p.subtitle {{
    margin: 0 0 14px 0;
    font-size: 10.6pt;
    color: #DBEAFE;
  }}
  .cover .meta {{
    font-size: 8.8pt;
    color: #E2E8F0;
    border-top: 1px solid rgba(255,255,255,0.22);
    padding-top: 10px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 16px;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-top: 4px solid #1D4ED8;
    border-radius: 8px;
    padding: 10px 10px;
    text-align: center;
  }}
  .kpi.green {{ border-top-color: #059669; }}
  .kpi.purple {{ border-top-color: #7C3AED; }}
  .kpi.amber {{ border-top-color: #D97706; }}
  .kpi .val {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 2px;
  }}
  .kpi .lbl {{
    font-size: 7.8pt;
    color: #475569;
    font-weight: 600;
  }}
  .slide-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2.5px solid #1E3A8A;
    padding-bottom: 6px;
    margin-bottom: 10px;
  }}
  .slide-header h2 {{
    margin: 0;
    font-size: 13.5pt;
    color: #1E3A8A;
    font-weight: 800;
  }}
  .slide-tag {{
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 8.2pt;
    font-weight: 700;
    white-space: nowrap;
  }}
  .fig-box {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 7px;
    margin-bottom: 10px;
    text-align: center;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border-radius: 4px;
    display: block;
    margin: 0 auto;
  }}
  .fig-caption {{
    font-size: 8pt;
    color: #475569;
    margin-top: 5px;
    font-style: italic;
  }}
  .two-figs {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .speech-box {{
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 5px solid #059669;
    border-radius: 8px;
    padding: 10px 13px;
    margin-bottom: 10px;
  }}
  .speech-title {{
    font-size: 8.8pt;
    font-weight: 800;
    color: #065F46;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin-bottom: 5px;
  }}
  .speech-box p {{
    margin: 0 0 6px 0;
    text-align: justify;
  }}
  .speech-box p:last-child {{
    margin-bottom: 0;
  }}
  .course-box {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 5px solid #1D4ED8;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 8px;
  }}
  .course-title {{
    font-size: 8.4pt;
    font-weight: 800;
    color: #1E3A8A;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin-bottom: 4px;
  }}
  .course-box ul {{
    margin: 0;
    padding-left: 16px;
  }}
  .course-box li {{
    margin-bottom: 2px;
    font-size: 8.8pt;
  }}
  .warn-box {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 5px solid #D97706;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 8px;
    font-size: 8.8pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.2pt;
    margin-bottom: 10px;
  }}
  th {{
    background: #1E293B;
    color: #FFFFFF;
    padding: 5px 6px;
    text-align: left;
    font-weight: 700;
  }}
  td {{
    border-bottom: 1px solid #E2E8F0;
    padding: 4.5px 6px;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  tr.highlight td {{
    background: #ECFDF5;
    font-weight: 700;
    color: #065F46;
  }}
  .pipeline-flow {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }}
  .step-card {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-top: 3.5px solid #2563EB;
    border-radius: 8px;
    padding: 8px;
    font-size: 8.3pt;
  }}
  .step-card > strong:first-child {{
    display: block;
    color: #1E3A8A;
    margin-bottom: 4px;
    font-size: 8.8pt;
  }}
  .qa-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #7C3AED;
    border-radius: 8px;
    padding: 8px 11px;
    margin-bottom: 8px;
  }}
  .qa-q {{
    font-weight: 800;
    color: #4C1D95;
    margin-bottom: 3px;
    font-size: 9pt;
  }}
  .qa-a {{
    margin: 0;
    font-size: 8.7pt;
    color: #1E293B;
    text-align: justify;
  }}
  .footer-note {{
    font-size: 7.8pt;
    color: #64748B;
    text-align: right;
    margin-top: 6px;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 : COUVERTURE ET PLAN ==================== -->
<div class="page">
  <div class="cover">
    <div class="badge">ITE 351 : AI AND APPLICATIONS — SUPPORT ILLUSTRE DE SOUTENANCE ORALE</div>
    <h1>HouseValue-ML : Prédiction des Prix Immobiliers en Californie</h1>
    <p class="subtitle">Guide complet de prise de parole, visuels exacts du projet, liens stricts avec le cours du Professeur Youngjoon Won et réponses aux questions pièges.</p>
    <div class="meta">
      <strong>Équipe :</strong> Corentin Lepeltier, Gabin Flotat, Roméo Poncelet — Computer Science, Hanyang University (ECE Paris)<br>
      <strong>Durée cible :</strong> 7 minutes 30 (strictement sous la limite de 10 minutes) + Questions du jury
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi green">
      <div class="val">40 248 USD</div>
      <div class="lbl">Test RMSE Champion<br>(XGBoost HPO Tuned)</div>
    </div>
    <div class="kpi">
      <div class="val">0.8788</div>
      <div class="lbl">Test R2 Expliqué<br>(contre 0.5758 initial)</div>
    </div>
    <div class="kpi purple">
      <div class="val">-26.93 %</div>
      <div class="lbl">Réduction RMSE du MLP<br>grâce au Feature Engineering</div>
    </div>
    <div class="kpi amber">
      <div class="val">10 Modèles</div>
      <div class="lbl">OLS, L1, L2, PyTorch MLP,<br>RF, HistGB et XGBoost</div>
    </div>
  </div>

  <h3 style="color:#1E3A8A; margin: 6px 0 8px 0; font-size:11pt;">Plan minuté de votre présentation orale</h3>
  <table>
    <thead>
      <tr>
        <th style="width:10%;">Slide</th>
        <th style="width:30%;">Séquence</th>
        <th style="width:12%;">Durée</th>
        <th style="width:48%;">Message clé à faire passer au professeur</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>Slide 1</strong></td><td>Problématique et thèse du cours</td><td>1 min 00</td><td>Pourquoi l'immobilier californien + tester empiriquement Grinsztajn et al. (2022).</td></tr>
      <tr><td><strong>Slide 2</strong></td><td>Données et 3 pièges en EDA</td><td>1 min 00</td><td>Censure à 500 000 USD (4,81 %), queues lourdes (skewness 97,64), non-linéarité côtière.</td></tr>
      <tr><td><strong>Slide 3</strong></td><td>Non supervisé : K-Means et PCA</td><td>0 min 45</td><td>Module 3 : clusters géographiques K-Means sans fuite et structure 2D en PCA.</td></tr>
      <tr><td><strong>Slide 4</strong></td><td>Pipeline sans fuite et 26 variables</td><td>1 min 00</td><td>Split stratifié, distances Haversine, ratios métier, nettoyage des outliers, verrouillage du test.</td></tr>
      <tr><td><strong>Slide 5</strong></td><td>Benchmark des 10 modèles</td><td>1 min 15</td><td>Arbres vs PyTorch MLP : confirmation empirique de Grinsztajn et al. et contrôle d'overfitting.</td></tr>
      <tr><td><strong>Slide 6</strong></td><td>PyTorch MLP et LASSO (L1)</td><td>0 min 45</td><td>Module 4 : ReLU, He init, Dropout, Early Stopping (époque 77) et parcimonie L1.</td></tr>
      <tr><td><strong>Slide 7</strong></td><td>Résidus et carte des erreurs</td><td>0 min 45</td><td>Diagonale de censure à 500 000 USD et concentration spatiale sur la côte de luxe.</td></tr>
      <tr><td><strong>Slide 8</strong></td><td>Explicabilité : TreeSHAP</td><td>0 min 45</td><td>3 des 4 variables les plus influentes sont issues de notre Feature Engineering.</td></tr>
      <tr><td><strong>Slide 9</strong></td><td>Ablations, Démo et Limites</td><td>0 min 45</td><td>Gain chiffré du FE, impact exact du plafond 500k, démo Bay Area contre Central Valley.</td></tr>
    </tbody>
  </table>

  <div class="warn-box">
    <strong>Conseil d'or pour la soutenance :</strong> Ne récitez jamais les slides mot pour mot. Regardez le professeur, pointez un détail précis sur chaque graphique (par exemple le mur vertical à 5.0 ou la barre verte de XGBoost HPO), et placez naturellement les mots-clés exacts du cours encadrés en bleu sur chaque page.
  </div>
</div>

<!-- ==================== PAGE 2 : SLIDE 1 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 1 — Problématique, Motivation et Thèse du Cours</h2>
    <span class="slide-tag">Durée : 1 min 00</span>
  </div>

  <div class="pipeline-flow">
    <div class="step-card">
      <strong>1. Tâche (Task)</strong>
      Prédire le prix médian immobilier d'un district californien (régression supervisée continue).
    </div>
    <div class="step-card">
      <strong>2. Données (Data)</strong>
      20 640 districts du recensement américain de 1990, 8 attributs socio-économiques et spatiaux.
    </div>
    <div class="step-card">
      <strong>3. Mesure (Metric)</strong>
      Erreur moyenne absolue (MAE), RMSE (L2), R2, validation croisée 5 plis et validation spatiale.
    </div>
    <div class="step-card">
      <strong>4. Question scientifique</strong>
      Les arbres surpassent-ils encore le Deep Learning (MLP) sur ces données tabulaires ?
    </div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Bonjour Professeur. Notre projet HouseValue-ML porte sur la prédiction des prix immobiliers en Californie à partir des 20 640 districts du recensement de 1990. Contrairement à un actif financier uniforme, un bien immobilier dépend simultanément du pouvoir d'achat local, des caractéristiques du logement et surtout de la géographie non linéaire, comme la proximité de l'océan Pacifique. »</p>
    <p>« Au-delà d'obtenir une bonne précision, nous avons conçu ce projet pour répondre empiriquement à une question centrale de votre Module 3, issue de l'article de Grinsztajn et al. de 2022 : sur des données tabulaires de taille moyenne, les modèles à base d'arbres surpassent-ils toujours un réseau de neurones profond bien régularisé ? »</p>
    <p>« Pour y répondre avec rigueur, nous avons construit un pipeline modulaire sans aucune fuite de données comparant 10 modèles couvrant l'ensemble du cours : régression linéaire, régularisations L1 LASSO et L2 Ridge, réseau de neurones tabulaire PyTorch, forêts aléatoires, HistGradientBoosting et XGBoost optimisé par recherche d'hyperparamètres. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Notions exactes du cours ITE 351 à placer ici</div>
    <ul>
      <li><strong>Module 3 (Components of a learning problem) :</strong> <em>Task</em>, <em>Data</em>, <em>Measurement of improvement</em> et apprentissage supervisé (couples entrée x et cible continue y).</li>
      <li><strong>Module 3 (Slide 30) :</strong> Article <em>Why do tree-based models still outperform deep learning on tabular data?</em> (Grinsztajn et al., 2022).</li>
      <li><strong>Module 5 :</strong> Transformation d'un problème réel en modèle mathématique paramétrique visant la généralisation.</li>
    </ul>
  </div>

  <div class="warn-box">
    <strong>Ce que le professeur vérifie dès la première minute :</strong> Que vous avez une vraie question scientifique reliée au cours, et pas juste un tutoriel copié-collé où l'on lance trois modèles sans justification.
  </div>
</div>

<!-- ==================== PAGE 3 : SLIDE 2 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 2 — Exploration des Données : 3 Pièges Critiques Découverts</h2>
    <span class="slide-tag">Durée : 1 min 00</span>
  </div>

  <div class="two-figs">
    <div class="fig-box">
      <img src="{img_uri('01_california_housing_map.png')}" alt="Carte Californie">
      <div class="fig-caption">Figure 1 : Carte des prix médians et centroïdes K-Means (k = 10 appris sur Train).</div>
    </div>
    <div class="fig-box">
      <img src="{img_uri('02_target_distribution_and_correlations.png')}" alt="Distribution et corrélations">
      <div class="fig-caption">Figure 2 : Plafond à 500 000 USD (4,81 %) et corrélations incluant Dist_Coast.</div>
    </div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Avant d'entraîner le moindre modèle, notre analyse exploratoire a mis en évidence trois caractéristiques critiques qui conditionnent toute la suite de notre méthodologie. »</p>
    <p>« Premièrement, sur la carte de gauche, les prix élevés se concentrent le long du littoral : Baie de San Francisco, bassin de Los Angeles et San Diego, face à une vallée centrale nettement moins chère. C'est pourquoi Latitude et Longitude prises séparément ont une corrélation linéaire presque nulle, alors que notre variable construite Dist_Coast montre une forte corrélation négative avec le prix. »</p>
    <p>« Deuxièmement, l'histogramme révèle une censure à droite artificielle : exactement 992 districts, soit 4,81 pour cent des données, sont plafonnés à 5.0, c'est-à-dire 500 000 USD. Ce n'est pas une erreur du modèle mais une limite du recensement. »</p>
    <p>« Troisièmement, nous avons détecté des valeurs aberrantes extrêmes : l'asymétrie (skewness) atteint 97,64 sur AveOccup et 20,70 sur AveRooms, ainsi qu'une forte multicolinéarité de 0.85 entre AveRooms et AveBedrms. Sans traitement adapté, ces queues lourdes déstabilisent fortement les modèles linéaires et les gradients d'un réseau de neurones. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Notions exactes du cours ITE 351 à placer ici</div>
    <ul>
      <li><strong>Module 3 (Slide 32) :</strong> <em>Noisy data</em>, <em>Special cases</em> et <em>Measurement errors</em> (la censure à 500 000 USD est un cas d'école d'erreur de mesure irréductible).</li>
      <li><strong>Module 3 (Slide 8) :</strong> Importance de la représentation des données avant l'apprentissage.</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 4 : SLIDE 3 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 3 — Apprentissage Non Supervisé : K-Means et PCA</h2>
    <span class="slide-tag">Durée : 0 min 45</span>
  </div>

  <div class="fig-box">
    <img src="{img_uri('03_unsupervised_eda_pca_kmeans.png')}" alt="K-Means et PCA">
    <div class="fig-caption">Figure 3 : (a) Méthode du coude K-Means sur coordonnées géographiques ; (b) Projection PCA 2D ; (c) Variance expliquée cumulée.</div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Pour enrichir notre compréhension structurelle du marché, nous avons appliqué deux techniques d'apprentissage non supervisé vues au Module 3 et dans les lectures complémentaires, strictement sur le jeu d'entraînement. »</p>
    <p>« À gauche, nous utilisons K-Means sur les coordonnées géographiques pour minimiser la variance intra-cluster V. La courbe du coude nous a conduits à retenir k égal à 10 zones géographiques homogènes. Ces centroïdes nous servent à deux choses : d'abord créer 10 variables de proximité gaussienne (RBF) pour nos modèles, et ensuite définir une validation croisée spatiale GroupKFold. »</p>
    <p>« Au centre et à droite, après centrage à moyenne nulle et normalisation par l'écart-type, l'analyse en composantes principales (PCA par décomposition SVD de la matrice de covariance) montre que les deux premières composantes capturent 48,4 pour cent de la variance et séparent clairement le nord et le sud de la Californie, tandis que 6 composantes suffisent pour conserver 97,1 pour cent de l'information totale. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Notions exactes du cours ITE 351 à placer ici</div>
    <ul>
      <li><strong>Module 3 (Slides 41 à 43) :</strong> <em>Unsupervised Learning</em>, <em>K-Means</em>, minimisation de la variance intra-cluster V.</li>
      <li><strong>Lecture complémentaire (extra-reading-nn-tech, pages 1 à 3) :</strong> <em>Mean subtraction</em> (zero-centering), <em>Normalization</em>, <em>PCA</em> via matrice de covariance et <em>SVD</em>.</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 5 : SLIDE 4 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 4 — Architecture Sans Fuite et Feature Engineering (8 vers 26 Variables)</h2>
    <span class="slide-tag">Durée : 1 min 00</span>
  </div>

  <div class="pipeline-flow">
    <div class="step-card">
      <strong>Étape 1 : Split Stratifié</strong>
      Partition 80 et 20 pour cent stratifiée sur 5 quantiles de revenu médian (MedInc). Jeu de test strictement verrouillé.
    </div>
    <div class="step-card">
      <strong>Étape 2 : 18 Variables Créées</strong>
      Ratios (BedroomsRatio, RoomsPerPerson), distances Haversine (côte et 4 métropoles) et 10 similarités K-Means RBF.
    </div>
    <div class="step-card">
      <strong>Étape 3 : Nettoyage Linéaire et MLP</strong>
      Écrêtage aux percentiles 0,5 et 99,5 pour cent, compression log1p et StandardScaler ajustés uniquement sur Train.
    </div>
    <div class="step-card">
      <strong>Étape 4 : Sélection Sans Biais</strong>
      Modèle champion choisi uniquement selon la plus faible RMSE en validation croisée 5 plis, jamais sur le jeu de test.
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Famille de variables créées</th>
        <th>Noms dans le code (src puis features.py)</th>
        <th>Justification métier et mathématique</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>Ratios structurels (2)</strong></td><td>BedroomsRatio, RoomsPerPerson</td><td>Casse la multicolinéarité de 0.85 entre AveRooms et AveBedrms et mesure l'espace par habitant.</td></tr>
      <tr><td><strong>Distances Haversine (6)</strong></td><td>Dist_SF, Dist_SJ, Dist_LA, Dist_SD, MinHubDist, Dist_Coast</td><td>Traduit la géographie non linéaire 2D en distances exactes en kilomètres vers la côte et les bassins d'emploi.</td></tr>
      <tr><td><strong>Proximité K-Means (10)</strong></td><td>GeoClusterSim_0 à GeoClusterSim_9</td><td>Similarité gaussienne RBF aux 10 centroïdes appris dans fit() uniquement : zéro fuite de données.</td></tr>
    </tbody>
  </table>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Sur le plan méthodologique, notre priorité absolue a été d'éliminer toute forme de fuite de données (data leakage) et tout biais de sélection. »</p>
    <p>« Nous commençons par un découpage 80 pour cent entraînement et 20 pour cent test, stratifié selon 5 tranches de revenu médian afin de conserver une distribution identique. Ensuite, chaque transformation dépendant des données — les centroïdes K-Means, les bornes d'écrêtage des valeurs extrêmes et la normalisation StandardScaler — est encapsulée dans un Pipeline scikit-learn et ajustée exclusivement à l'intérieur des plis d'entraînement. »</p>
    <p>« Nous faisons ainsi passer l'espace de représentation de 8 variables brutes à 26 variables enrichies. Enfin, contrairement à une erreur fréquente, nous ne regardons jamais le jeu de test pour choisir le meilleur modèle : la sélection finale et la recherche d'hyperparamètres reposent exclusivement sur la validation croisée à 5 plis. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Notions exactes du cours ITE 351 à placer ici</div>
    <ul>
      <li><strong>Module 5 :</strong> Séparation <em>Train, Validation et Test</em> (« entraînement comme en situation réelle »), <em>Feature Engineering</em>.</li>
      <li><strong>Module 3 (Slide 8) :</strong> Compromis de richesse de représentation (<em>richer representation</em>).</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 6 : SLIDE 5 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 5 — Benchmark des 10 Modèles : Arbres contre Deep Learning</h2>
    <span class="slide-tag">Durée : 1 min 15</span>
  </div>

  <div class="fig-box">
    <img src="{img_uri('04_model_comparison.png')}" alt="Comparaison 10 modèles">
    <div class="fig-caption">Figure 4 : (a) Test RMSE des 10 modèles ; (b) Comparaison Train R2 contre CV R2 5 plis pour diagnostiquer l'overfitting.</div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Modèle</th>
        <th>Train R2</th>
        <th>CV 5 plis RMSE</th>
        <th>Spatial CV RMSE</th>
        <th>Test MAE (USD)</th>
        <th>Test RMSE (USD)</th>
        <th>Test R2</th>
      </tr>
    </thead>
    <tbody>
      <tr class="highlight"><td>XGBoost (HPO Tuned) — Champion</td><td>0.9675</td><td>0.4249</td><td>0.6925</td><td>25 847</td><td>40 248</td><td>0.8788</td></tr>
      <tr><td>XGBoost (Baseline)</td><td>0.9646</td><td>0.4295</td><td>0.7519</td><td>26 236</td><td>40 851</td><td>0.8751</td></tr>
      <tr><td>HistGradientBoosting (Perte L2)</td><td>0.9408</td><td>0.4412</td><td>0.7333</td><td>27 012</td><td>41 409</td><td>0.8717</td></tr>
      <tr><td>HistGradientBoosting (Perte L1)</td><td>0.8843</td><td>0.4512</td><td>0.7077</td><td>27 069</td><td>43 953</td><td>0.8555</td></tr>
      <tr><td>Random Forest (Régularisé)</td><td>0.9525</td><td>0.4556</td><td>0.6994</td><td>28 061</td><td>44 038</td><td>0.8549</td></tr>
      <tr><td>PyTorch MLP (Deep Learning)</td><td>0.8616</td><td>0.4776</td><td>0.7301</td><td>30 538</td><td>46 193</td><td>0.8403</td></tr>
      <tr><td>Linear Regression (OLS) et Ridge (L2)</td><td>0.7073</td><td>0.6251</td><td>0.7264</td><td>45 195</td><td>61 464</td><td>0.7173</td></tr>
      <tr><td>LASSO (L1) et ElasticNet</td><td>0.7045</td><td>0.6282</td><td>0.6949</td><td>45 722</td><td>61 903</td><td>0.7133</td></tr>
    </tbody>
  </table>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Voici le cœur de nos résultats sur les 10 modèles évalués. Notre champion, sélectionné sur la plus faible RMSE en validation croisée 5 plis, est XGBoost optimisé par RandomizedSearchCV : il atteint un Test RMSE de 40 248 USD, un Test MAE de 25 847 USD et un R2 de 0.8788, soit une réduction d'erreur de plus de 34 000 USD par rapport à notre baseline linéaire initiale. »</p>
    <p>« Ce tableau confirme exactement l'article de Grinsztajn et al. (2022) vu au Module 3 : les trois familles à base d'arbres (XGBoost, HistGradientBoosting et Random Forest) surpassent notre réseau de neurones PyTorch MLP, qui obtient tout de même un très solide R2 de 0.8403 avec le plus faible écart d'overfitting parmi les modèles non linéaires (seulement 0.0332 entre Train et CV). »</p>
    <p>« Notez aussi deux observations fines : d'une part, passer d'une perte L2 à une perte L1 sur HistGradientBoosting réduit fortement le surapprentissage (écart divisé par deux) tout en maintenant presque le même MAE. D'autre part, en validation croisée spatiale sur des zones géographiques jamais vues, le RMSE monte à 0.6925, prouvant l'autocorrélation spatiale ; XGBoost HPO et LASSO L1 sont ceux qui extrapolent le mieux. »</p>
  </div>
</div>

<!-- ==================== PAGE 7 : SLIDE 6 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 6 — Zoom sur le Deep Learning (PyTorch MLP) et LASSO (L1)</h2>
    <span class="slide-tag">Durée : 0 min 45</span>
  </div>

  <div class="fig-box">
    <img src="{img_uri('05_mlp_learning_curve_and_lasso.png')}" alt="Courbe MLP et poids LASSO">
    <div class="fig-caption">Figure 5 : (a) Courbe d'apprentissage PyTorch MLP (Early Stopping à l'époque 77) ; (b) Poids standardisés LASSO (3 variables annulées sur 26).</div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Pour appliquer directement les Modules 4-1 et 4-2, nous avons codé un vrai Multi-Layer Perceptron sous PyTorch (couches 128, 64 et 32 neurones) intégrant toutes les bonnes pratiques du cours : activation ReLU pour éviter le Vanishing Gradient de la sigmoïde, initialisation de He adaptée à ReLU pour briser la symétrie, BatchNorm, Dropout à 15 pour cent, décroissance de poids L2 dans l'optimiseur Adam, et Early Stopping sur un jeu de validation interne. »</p>
    <p>« Sur la courbe de gauche, la perte de validation atteint son minimum à l'époque 77 sans remonter : il n'y a aucun surapprentissage. La perte de validation apparaît même légèrement sous la perte d'entraînement car le Dropout est actif pendant l'apprentissage mais désactivé en évaluation. »</p>
    <p>« À droite, la régularisation L1 (LASSO) illustre la sélection automatique de variables vue au Module 4-2 : parmi nos 26 attributs, LASSO met exactement 3 poids redondants à zéro (Dist_LA, Dist_SD et GeoClusterSim_8) tout en donnant les plus forts coefficients à BedroomsRatio, RoomsPerPerson, MedInc et Dist_Coast. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Notions exactes du cours ITE 351 à placer ici</div>
    <ul>
      <li><strong>Modules 4-1 et 4-2 :</strong> <em>Perceptron</em>, <em>MLP</em>, <em>Backpropagation</em>, <em>ReLU</em> vs <em>Vanishing Gradient</em>, <em>Dropout</em>, <em>Early Stopping</em>, <em>LASSO (L1 feature selection)</em> vs <em>L2 weight decay</em>.</li>
      <li><strong>Lecture complémentaire (extra-reading-nn-tech) :</strong> <em>Symmetry breaking</em> et <em>He initialization</em> pour les unités ReLU.</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 8 : SLIDE 7 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 7 — Analyse des Résidus et Carte Spatiale des Erreurs</h2>
    <span class="slide-tag">Durée : 0 min 45</span>
  </div>

  <div class="fig-box">
    <img src="{img_uri('06_predicted_vs_actual_and_residuals.png')}" alt="Résidus et carte erreurs">
    <div class="fig-caption">Figure 6 : (a) Prédit contre Réel ; (b) Résidus contre Prédit (diagonale nette du plafond 500k) ; (c) Carte californienne des erreurs absolues.</div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Une évaluation rigoureuse ne s'arrête pas à un score global : il faut comprendre où et pourquoi le modèle se trompe. »</p>
    <p>« Sur le graphique de gauche, les prédictions de XGBoost HPO suivent très fidèlement la diagonale idéale jusqu'à 450 000 USD, mais on observe un mur vertical à la valeur réelle 5.0. »</p>
    <p>« Ce phénomène devient limpide sur le graphique central des résidus : le nuage est bien centré autour de zéro, mais une droite oblique parfaitement nette apparaît en haut à droite. Elle correspond exactement aux districts censurés où le résidu vaut 5.0 moins la valeur prédite. »</p>
    <p>« Enfin, la carte spatiale des erreurs à droite confirme que les erreurs absolues les plus fortes (points sombres) ne sont pas aléatoires : elles sont concentrées sur les zones côtières très aisées — Baie de San Francisco, Santa Barbara, Malibu et San Diego — précisément là où le plafond du recensement tronque les vraies valeurs de marché. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Ce qui impressionne un évaluateur sur cette slide</div>
    <ul>
      <li>Relier visuellement un artefact statistique (la droite diagonale dans les résidus) à sa cause géographique réelle (la carte côtière des quartiers de luxe).</li>
      <li>Distinguer clairement l'erreur réductible du modèle de l'incertitude irréductible liée à la collecte des données.</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 9 : SLIDE 8 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 8 — Explicabilité : TreeSHAP Exact et Importance par Permutation</h2>
    <span class="slide-tag">Durée : 0 min 45</span>
  </div>

  <div class="fig-box">
    <img src="{img_uri('07_shap_and_permutation_importance.png')}" alt="TreeSHAP et Permutation">
    <div class="fig-caption">Figure 7 : (a) Résumé TreeSHAP exact (top 12 variables enrichies) ; (b) Importance par permutation sur les 8 entrées brutes (10 répétitions).</div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Pour ouvrir la boîte noire de notre modèle XGBoost, nous combinons deux méthodes complémentaires d'explicabilité. »</p>
    <p>« À gauche, le calcul exact des valeurs TreeSHAP donne à la fois l'importance globale et le sens économique de chaque variable. Le résultat est très parlant : 3 des 4 facteurs les plus influents du modèle sont des variables créées par notre Feature Engineering ! Après le revenu médian MedInc (impact moyen de 30 550 USD), on trouve immédiatement Dist_Coast (plus on est proche de l'océan en bleu, plus le prix grimpe), puis RoomsPerPerson et MinHubDist. »</p>
    <p>« À droite, l'importance par permutation sur les 8 entrées brutes confirme que permuter Latitude ou Longitude fait chuter le R2 de plus de 0.63 point chacun, car cela détruit simultanément toutes les distances géographiques et les clusters K-Means dérivés. »</p>
  </div>

  <div class="course-box">
    <div class="course-title">Message clé à retenir</div>
    <ul>
      <li><strong>Cohérence économique totale :</strong> Un revenu élevé, une faible distance à l'océan, plus de pièces par habitant et la proximité d'un grand bassin d'emploi tirent tous les prédictions vers le haut.</li>
      <li><strong>Validation du Feature Engineering :</strong> TreeSHAP prouve que nos variables métier ne sont pas du bruit mais les piliers décisionnels du modèle.</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 10 : SLIDE 9 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Slide 9 — Études d'Ablation, Démo en Direct et Conclusion</h2>
    <span class="slide-tag">Durée : 0 min 45</span>
  </div>

  <div class="fig-box">
    <img src="{img_uri('08_ablation_studies.png')}" alt="Études d'ablation">
    <div class="fig-caption">Figure 8 : (a) Ablation du Feature Engineering (8 brutes contre 26 enrichies) ; (b) Ablation du plafond de censure à 500 000 USD.</div>
  </div>

  <div class="two-figs" style="margin-bottom:8px;">
    <div class="step-card" style="border-top-color:#059669;">
      <strong>Démo d'inférence en direct (predict_house_value)</strong>
      Profil 1 — Baie de San Francisco (MedInc 7.80, côte) : <strong>403 419 USD</strong>.<br>
      Profil 2 — Vallée Centrale (MedInc 3.10, intérieur) : <strong>79 185 USD</strong>.
    </div>
    <div class="step-card" style="border-top-color:#D97706;">
      <strong>Limites honnêtes et perspectives</strong>
      Données historiques de 1990, censure à 500 000 USD (RMSE 69 780 USD sur les plafonnés contre 38 130 USD hors plafond), extrapolation spatiale plus difficile. Pistes : régression censurée (Tobit) et données contemporaines.
    </div>
  </div>

  <div class="speech-box">
    <div class="speech-title">Ce que tu dois dire à l'oral</div>
    <p>« Pour terminer, nous avons mené deux études d'ablation afin de prouver quantitativement chaque choix. À gauche, notre Feature Engineering réduit le Test RMSE de 15,8 pour cent sur la régression linéaire, de 26,9 pour cent sur le PyTorch MLP et de 5,4 pour cent sur XGBoost — auquel s'ajoute le gain de l'optimisation HPO pour atteindre 40 248 USD. »</p>
    <p>« À droite, l'ablation sur la censure est sans appel : sur les districts non plafonnés, notre RMSE descend à 38 130 USD, alors qu'elle bondit à 69 780 USD sur les 4,81 pour cent de districts plafonnés à 500 000 USD. »</p>
    <p>« Enfin, notre modèle sauvegardé répond en temps réel via predict_house_value : il estime à 403 419 USD un district côtier aisé de San Francisco contre 79 185 USD dans la Vallée Centrale. En résumé, nous avons livré un pipeline sans fuite, reproductible, et validé empiriquement les principes majeurs du cours ITE 351. Merci de votre attention, nous sommes prêts pour vos questions. »</p>
  </div>
</div>

<!-- ==================== PAGE 11 : QUESTIONS PIEGES 1 A 5 ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Fiches Réflexes — Questions Pièges du Professeur (1 à 5)</h2>
    <span class="slide-tag">Préparation Q et A</span>
  </div>

  <div class="qa-card">
    <div class="qa-q">1. Pourquoi un modèle à base d'arbres (XGBoost) bat-il votre réseau de neurones PyTorch MLP ici ?</div>
    <p class="qa-a"><strong>Réponse :</strong> Comme l'explique Grinsztajn et al. (2022) vu au Module 3, nos données sont tabulaires, de taille moyenne (20 640 lignes) avec des frontières géographiques irrégulières. Les arbres effectuent des découpes orthogonales très efficaces sur des variables hétérogènes, alors qu'un MLP favorise des fonctions trop lisses. En revanche, notre MLP obtient le plus faible écart train contre validation (0.0332) grâce au Dropout, à L2 et à l'Early Stopping.</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">2. Comment garantissez-vous qu'il n'y a aucune fuite de données (data leakage) avec K-Means et le scaling ?</div>
    <p class="qa-a"><strong>Réponse :</strong> K-Means, les seuils d'écrêtage des outliers et StandardScaler sont encapsulés dans des transformateurs scikit-learn placés dans un Pipeline. Lors de la validation croisée, fit() est appelé exclusivement sur les 4 plis d'entraînement et transform() est appliqué au pli de validation. De plus, le modèle champion est choisi uniquement sur la RMSE moyenne en CV 5 plis, jamais sur le jeu de test.</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">3. Pourquoi votre courbe de validation PyTorch MLP est-elle légèrement en dessous de la courbe d'entraînement ?</div>
    <p class="qa-a"><strong>Réponse :</strong> C'est un comportement classique et sain lié au Dropout (15 pour cent) : pendant la phase d'entraînement (model.train), 15 pour cent des neurones sont désactivés aléatoirement, ce qui rend la tâche plus difficile et augmente la perte d'entraînement. Pendant la validation (model.eval), tous les neurones sont actifs et produisent une prédiction moyennée plus précise.</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">4. Quelle différence mathématique entre la perte L2 (MSE) et la perte L1 (MAE) observée sur HistGradientBoosting ?</div>
    <p class="qa-a"><strong>Réponse :</strong> Comme vu dans la lecture complémentaire sur les fonctions de perte, le gradient de L2 est proportionnel à l'erreur : il pénalise très fortement les grosses erreurs et les valeurs aberrantes, ce qui minimise le RMSE (41 409 USD). Le gradient de L1 a une amplitude constante (uniquement le signe), ce qui le rend plus robuste aux outliers et réduit l'écart d'overfitting (de 0.0874 à 0.0374) tout en gardant un MAE quasi identique (27 069 USD).</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">5. Pourquoi utiliser ReLU et l'initialisation de He dans votre MLP au lieu d'une sigmoïde et de poids à zéro ?</div>
    <p class="qa-a"><strong>Réponse :</strong> Initialiser les poids à zéro empêche le symmetry breaking : tous les neurones calculeraient le même gradient. La sigmoïde sature aux extrêmes où sa dérivée tend vers zéro, provoquant le Vanishing Gradient. ReLU conserve une dérivée égale à 1 sur la partie positive, et l'initialisation de He (variance 2 divisé par n) stabilise la variance des activations à travers les couches.</p>
  </div>
</div>

<!-- ==================== PAGE 12 : QUESTIONS PIEGES 6 A 10 + CHECKLIST ==================== -->
<div class="page">
  <div class="slide-header">
    <h2>Fiches Réflexes — Questions Pièges (6 à 10) et Checklist Jour J</h2>
    <span class="slide-tag">Dernière ligne droite</span>
  </div>

  <div class="qa-card">
    <div class="qa-q">6. Pourquoi XGBoost a-t-il un R2 d'entraînement de 0.9675 contre 0.8642 en CV ? N'est-il pas en surapprentissage ?</div>
    <p class="qa-a"><strong>Réponse :</strong> Il y a un léger écart de variance typique des arbres boostés de profondeur 8, mais sa capacité de généralisation est excellente : son R2 sur le jeu de test jamais vu atteint 0.8788 (même supérieur au CV) avec un écart-type CV très faible (0.0058). De plus, notre ablation sur Random Forest montre comment la régularisation par profondeur réduit cet écart (de 0.1334 à 0.0963).</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">7. Pourquoi la validation croisée spatiale (GroupKFold) donne-t-elle un RMSE plus élevé (0.6925 contre 0.4249) ?</div>
    <p class="qa-a"><strong>Réponse :</strong> En K-Fold classique, des districts voisins se retrouvent à la fois en entraînement et en validation (autocorrélation spatiale). En GroupKFold spatial, on masque toute une région géographique (un cluster K-Means entier) pour tester l'extrapolation vers une zone jamais vue. C'est un test volontairement sévère qui montre que XGBoost HPO (0.6925) et LASSO L1 (0.6949) sont les plus robustes.</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">8. Quelle différence avez-vous constatée entre L1 (LASSO) et L2 (Ridge) sur vos 26 variables ?</div>
    <p class="qa-a"><strong>Réponse :</strong> En précision globale sur le jeu de test, Ridge (L2) est légèrement meilleur (61 464 USD contre 61 903 USD) car L2 répartit les poids de façon diffuse. En revanche, LASSO (L1) réalise une sélection automatique de variables en mettant exactement 3 poids redondants à zéro (Dist_LA, Dist_SD et GeoClusterSim_8), et généralise mieux en extrapolation spatiale (0.6949 contre 0.7277).</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">9. Quelle est la différence entre un paramètre et un hyperparamètre dans votre XGBoost ?</div>
    <p class="qa-a"><strong>Réponse :</strong> Les paramètres sont appris automatiquement sur les données d'entraînement (les variables de coupure, les seuils et les poids dans les feuilles des 700 arbres). Les hyperparamètres sont choisis avant l'entraînement (learning_rate 0.02, max_depth 8, colsample_bytree 0.6, reg_lambda 0.5) et ont été optimisés par RandomizedSearchCV (HPO) sur 5 plis.</p>
  </div>

  <div class="qa-card">
    <div class="qa-q">10. Que feriez-vous avec un mois de plus pour encore améliorer ce projet ?</div>
    <p class="qa-a"><strong>Réponse :</strong> Trois pistes concrètes : d'abord utiliser une fonction de perte censurée de type Tobit pour modéliser proprement le plafond à 500 000 USD sans biaiser les résidus ; ensuite enrichir les données avec des variables contemporaines (transports, qualité des écoles, criminalité) ; enfin tester un empilement (Stacking) combinant XGBoost et PyTorch MLP pour exploiter leur complémentarité.</p>
  </div>

  <div class="warn-box" style="margin-top:8px;">
    <strong>Checklist administrative avant la soutenance du 9 décembre (Building 304, Rm. 214) :</strong><br>
    1. Enregistrer la vidéo de présentation (Task 2, moins de 10 minutes, en suivant les Slides 1 à 9 de ce PDF) et coller le lien YouTube en haut de README.md.<br>
    2. Exporter le rapport final en PDF (au moins 4 pages, format double colonne IEEE) et le déposer sur le LMS.<br>
    3. Imprimer une copie papier du rapport final à apporter dans le bureau du professeur le 9 décembre.<br>
    4. Pousser vos modifications (src, train.py, housing_prediction.ipynb, README.md, assets et results) sur votre dépôt GitHub.
  </div>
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
res = subprocess.run(cmd, capture_output=True, text=True, check=True)
shutil.copy2(PDF_OUT_REPO, PDF_OUT_WORKSPACE)
print("PDF generated successfully:")
print(" -", PDF_OUT_REPO, f"({PDF_OUT_REPO.stat().st_size / 1024:.1f} KB)")
print(" -", PDF_OUT_WORKSPACE, f"({PDF_OUT_WORKSPACE.stat().st_size / 1024:.1f} KB)")
