"""Generate the word-for-word Oral Defense Script PDF synchronized with the visual blog."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path("/Users/corentinlepeltier/Desktop/Projet IA/HouseValue-ML")
HTML_PATH = Path("/tmp/script_oral_mot_pour_mot.html")
PDF_OUT_REPO = ROOT / "Script_Oral_Mot_Pour_Mot_HouseValue_ML.pdf"
PDF_OUT_WORKSPACE = Path("/Users/corentinlepeltier/Desktop/Projet IA/Script_Oral_Mot_Pour_Mot_HouseValue_ML.pdf")

HTML_CONTENT = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Script Oral Mot Pour Mot — HouseValue-ML</title>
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
  <div class="eyebrow">Script de Soutenance Orale — Synchronisé avec le Blog HouseValue-ML</div>
  <h1>Discours Mot pour Mot (7 min 30) et Réponses aux Questions Pièges</h1>
  <p>Le blog à l'écran reste purement visuel (schémas, tableaux, figures). Ce document contient exactement ce que tu dois dire à l'oral, y compris tous les liens avec les modules du cours ITE 351.</p>
</div>

<div class="note-top">
  <strong>Mode d'emploi pendant l'oral :</strong> Fais défiler le blog au fur et à mesure des 9 blocs ci-dessous. Les termes en <span class="kw">vert gras</span> sont les notions exactes du cours du Professeur Youngjoon Won à prononcer clairement.
</div>

<!-- BLOC 1 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">1. Haut du Blog et Section I — Introduction</div>
    <div class="time">0:00 à 1:00 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Bandeau Hero (KPIs 20 640 districts, 26 variables, R2 0.8788, RMSE 40 248 USD) puis tableau Section I.
  </div>
  <div class="speech-body">
    <p>« Bonjour Professeur. Aujourd'hui nous allons vous présenter notre projet HouseValue-ML, consacré à la prédiction des prix immobiliers en Californie. Si on formule le problème avec les trois composantes d'apprentissage vues dans le <span class="kw">Module 3 (Task, Data, Measurement of improvement)</span> : notre tâche est une <span class="kw">régression supervisée continue</span> qui prédit le prix médian d'un quartier ; nos données couvrent 20 640 districts du recensement californien ; et nous mesurons le progrès avec le RMSE, le MAE et le R2 en validation croisée et sur un jeu de test verrouillé. »</p>
    <p>« Mais au-delà d'un simple modèle de prédiction, nous avons construit ce projet pour tester empiriquement une question centrale que vous avez abordée dans le <span class="kw">Module 3 avec l'article de Grinsztajn et al. (2022)</span> : sur des données tabulaires de taille moyenne, les modèles à base d'arbres surpassent-ils toujours un réseau de neurones profond bien régularisé ? Comme vous le voyez en haut du blog, notre meilleur modèle atteint un <span class="kw">Test RMSE de 40 248 USD</span> et un <span class="kw">R2 de 0.8788</span>, soit 46 pour cent d'erreur en moins par rapport à notre baseline linéaire initiale. »</p>
  </div>
</div>

<!-- BLOC 2 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">2. Section II — Données et Figures 1 et 2 (Carte, Plafond 500k, Corrélations)</div>
    <div class="time">1:00 à 2:00 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Tableau descriptif, Figure 1 (carte de Californie) et Figure 2 (histogramme + matrice de corrélation).
  </div>
  <div class="speech-body">
    <p>« En explorant le jeu de données avant tout entraînement, nous avons identifié trois difficultés majeures qui correspondent exactement aux notions de <span class="kw">noisy data, special cases et measurement errors vues au Module 3</span>. »</p>
    <p>« D'abord, sur la Figure 1, les prix élevés se concentrent le long du littoral — Baie de San Francisco, Los Angeles et San Diego — face à une vallée centrale beaucoup moins chère. C'est une relation géographique fortement non linéaire : sur la matrice de corrélation (Figure 2b), Latitude et Longitude prises isolément ont une corrélation linéaire quasi nulle, alors que notre variable construite Dist_Coast présente une forte corrélation négative avec le prix. »</p>
    <p>« Deuxièmement, sur la Figure 2a, on voit un mur net à 5.0 : exactement <span class="kw">992 districts, soit 4,81 pour cent des données</span>, sont artificiellement plafonnés à 500 000 USD par le recensement. C'est une censure à droite qui crée une erreur de mesure irréductible. Troisièmement, le tableau montre des queues lourdes extrêmes — une asymétrie de 97,64 sur AveOccup et 20,70 sur AveRooms — ainsi qu'une multicolinéarité de 0.85 entre AveRooms et AveBedrms. »</p>
  </div>
</div>

<!-- BLOC 3 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">3. Section II — Figure 3 (K-Means et PCA : Apprentissage Non Supervisé)</div>
    <div class="time">2:00 à 2:45 (45 sec)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Figure 3 (courbe du coude K-Means à gauche, projection PCA 2D au centre, variance cumulée à droite).
  </div>
  <div class="speech-body">
    <p>« Pour exploiter l'<span class="kw">apprentissage non supervisé vu au Module 3</span>, nous avons combiné K-Means et PCA, ajustés strictement sur le jeu d'entraînement. »</p>
    <p>« À gauche, <span class="kw">K-Means</span> minimise la <span class="kw">variance intra-cluster V</span> sur les coordonnées géographiques. La courbe du coude nous a conduits à retenir k égal à 10 zones homogènes, visibles en croix rouges sur la carte précédente. Ces 10 centroïdes nous servent à la fois à créer des variables de proximité géographique et à bâtir une validation croisée spatiale. »</p>
    <p>« Au centre et à droite, après <span class="kw">centrage à moyenne nulle (zero-centering) et normalisation</span> — comme dans la lecture complémentaire sur le prétraitement — la <span class="kw">PCA par décomposition SVD de la matrice de covariance</span> montre que deux composantes capturent 48,4 pour cent de la variance en séparant clairement le nord et le sud de la Californie, et que 6 composantes conservent 97,1 pour cent de l'information. »</p>
  </div>
</div>

<!-- BLOC 4 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">4. Section III — Figure 4 (Schéma du Pipeline) et Tableaux Méthodologie</div>
    <div class="time">2:45 à 3:45 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Figure 4 (les 5 blocs du pipeline bleu et vert), tableau des 26 variables et tableau des 10 modèles.
  </div>
  <div class="speech-body">
    <p>« Voici l'architecture complète de notre pipeline dans la Section III. Conformément au <span class="kw">Module 5 sur la séparation Train, Validation et Test</span>, nous avons garanti zéro fuite de données en quatre points : d'abord un découpage 80 pour cent entraînement et 20 pour cent test <span class="kw">stratifié sur 5 quantiles de revenu médian</span> ; ensuite le jeu de test reste strictement verrouillé jusqu'à l'évaluation finale ; puis toutes les transformations dépendant des données — K-Means, écrêtage des valeurs extrêmes et StandardScaler — sont encapsulées dans un <span class="kw">Pipeline scikit-learn</span> ajusté uniquement sur les plis d'entraînement ; enfin, le modèle champion est choisi uniquement selon la plus faible RMSE en validation croisée 5 plis, jamais sur le test. »</p>
    <p>« En termes de <span class="kw">Feature Engineering</span>, nous passons de 8 variables brutes à <span class="kw">26 variables</span> : deux ratios structurels (BedroomsRatio et RoomsPerPerson), six distances exactes Haversine vers les métropoles et la côte Pacifique, et dix similarités gaussiennes aux centroïdes K-Means. Nous comparons ensuite 10 modèles couvrant tout le cours : régression linéaire, <span class="kw">Ridge L2, LASSO L1, ElasticNet</span>, un <span class="kw">réseau de neurones PyTorch</span>, Random Forest, HistGradientBoosting et XGBoost optimisé par <span class="kw">Hyperparameter Optimization (HPO)</span>. »</p>
  </div>
</div>

<!-- BLOC 5 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">5. Section IV — Tableau des 10 Modèles et Figure 5 (Benchmark et Overfitting)</div>
    <div class="time">3:45 à 5:00 (1 min 15)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Tableau complet des 10 modèles et Figure 5 (barres RMSE à gauche, Train R2 contre CV R2 à droite).
  </div>
  <div class="speech-body">
    <p>« Passons aux résultats quantitatifs dans la Section IV. Notre champion, sélectionné uniquement sur la validation croisée 5 plis, est <span class="kw">XGBoost optimisé par RandomizedSearchCV</span> : il obtient un <span class="kw">Test RMSE de 40 248 USD</span>, un <span class="kw">Test MAE de 25 847 USD</span> et un <span class="kw">Test R2 de 0.8788</span>. »</p>
    <p>« Ce classement confirme directement l'article de <span class="kw">Grinsztajn et al. (2022) du Module 3</span> : nos trois familles à base d'arbres — XGBoost, HistGradientBoosting et Random Forest — battent toutes notre réseau de neurones PyTorch MLP, qui reste pourtant très solide avec un R2 de 0.8403 et le plus petit écart d'overfitting parmi les modèles non linéaires, seulement 0.0332 entre Train et CV. »</p>
    <p>« Deux autres points importants dans ce tableau : d'abord, conformément à la <span class="kw">lecture complémentaire sur les fonctions de perte L2 contre L1</span>, passer de la perte L2 à la perte L1 sur HistGradientBoosting divise l'écart d'overfitting par deux (de 0.0874 à 0.0374) grâce à la robustesse aux outliers, tout en gardant le même MAE. Ensuite, en <span class="kw">validation croisée spatiale GroupKFold</span> — où l'on masque une région entière pour tester l'extrapolation — le RMSE monte à 0.6925 : ce sont XGBoost HPO et LASSO L1 qui extrapolent le mieux. »</p>
  </div>
</div>

<!-- BLOC 6 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">6. Section IV — Figure 6 (PyTorch MLP Early Stopping et LASSO L1)</div>
    <div class="time">5:00 à 5:40 (40 sec)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Figure 6 (courbe de perte Train contre Validation à gauche, poids LASSO à droite).
  </div>
  <div class="speech-body">
    <p>« Sur la Figure 6, nous zoomons sur deux notions clés des <span class="kw">Modules 4-1 et 4-2</span>. À gauche, notre <span class="kw">Multi-Layer Perceptron sous PyTorch</span> (couches 128, 64 et 32) utilise l'activation <span class="kw">ReLU</span> pour éviter le <span class="kw">Vanishing Gradient</span> de la sigmoïde, l'<span class="kw">initialisation de He</span> pour briser la symétrie, du <span class="kw">Dropout à 15 pour cent</span>, une décroissance de poids <span class="kw">L2 dans Adam</span> et de l'<span class="kw">Early Stopping</span>. Le meilleur modèle est sauvegardé à l'époque 77 sans aucune remontée de la perte de validation. Remarquez que la courbe rouge de validation est légèrement sous la courbe bleue : c'est normal et sain car le Dropout est actif pendant l'entraînement mais désactivé en évaluation. »</p>
    <p>« À droite, comme vu dans le <span class="kw">Module 4-2 sur la régression LASSO</span>, la pénalité <span class="kw">L1</span> réalise une sélection automatique de variables : elle annule exactement 3 variables redondantes sur 26 (Dist_LA, Dist_SD et GeoClusterSim_8) tout en donnant les plus forts poids à BedroomsRatio, RoomsPerPerson, MedInc et Dist_Coast. »</p>
  </div>
</div>

<!-- BLOC 7 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">7. Section IV — Figures 7 et 8 (Résidus, Carte des Erreurs et TreeSHAP)</div>
    <div class="time">5:40 à 6:40 (1 min)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Figure 7 (Prédit contre Réel, résidus, carte des erreurs) puis Figure 8 (TreeSHAP et permutation importance).
  </div>
  <div class="speech-body">
    <p>« Pour aller au-delà des scores globaux, la Figure 7 analyse où notre modèle se trompe. Au centre, les résidus sont bien centrés autour de zéro, mais une droite oblique parfaitement nette apparaît en haut à droite : elle correspond exactement aux quartiers plafonnés à 5.0 où le résidu vaut 5.0 moins la prédiction. La carte à droite confirme que les plus grosses erreurs absolues se concentrent sur les zones côtières de luxe — Baie de San Francisco, Santa Barbara, Malibu et San Diego — là où le plafond du recensement tronque les vrais prix. »</p>
    <p>« Juste en dessous, la Figure 8 ouvre la boîte noire grâce au calcul exact <span class="kw">TreeSHAP</span>. C'est un de nos résultats préférés : <span class="kw">3 des 4 variables les plus influentes du modèle sont des variables que nous avons créées</span> ! Juste après le revenu médian MedInc, on retrouve Dist_Coast (être proche de l'océan en bleu fait grimper le prix), puis RoomsPerPerson et MinHubDist. Cela prouve que notre Feature Engineering apporte un vrai signal économique et pas du bruit. »</p>
  </div>
</div>

<!-- BLOC 8 -->
<div class="section-block">
  <div class="screen-bar">
    <div class="title">8. Section IV — Figure 9 (Ablations), Démo en Direct et Section VI (Conclusion)</div>
    <div class="time">6:40 à 7:30 (50 sec)</div>
  </div>
  <div class="gesture-bar">
    <strong>À l'écran :</strong> Figure 9, tableau des 3 ablations, tableau d'inférence en direct et tableau Conclusion.
  </div>
  <div class="speech-body">
    <p>« Enfin, la Figure 9 et son tableau résument nos trois études d'ablation. Premièrement, notre Feature Engineering fait chuter le Test RMSE de <span class="kw">26,93 pour cent sur le PyTorch MLP</span>, de 15,80 pour cent sur la régression linéaire et de 5,36 pour cent sur XGBoost. Deuxièmement, l'ablation sur la censure à 500 000 USD prouve que le RMSE descend à <span class="kw">38 130 USD</span> sur les districts non plafonnés contre <span class="kw">69 780 USD</span> — presque le double — sur les 4,81 pour cent de districts plafonnés. Troisièmement, contraindre la profondeur du Random Forest réduit son écart d'overfitting de 0.1334 à 0.0963. »</p>
    <p>« Notre fonction d'inférence en direct illustre ce réalisme : 403 419 USD pour un district côtier de San Francisco contre 79 185 USD dans la Vallée Centrale. Pour conclure, nos principales limites sont l'ancienneté des données de 1990, la censure à 500 000 USD et la difficulté de l'extrapolation spatiale ; nos pistes futures seraient une perte censurée de type Tobit, des données contemporaines et un Stacking combinant XGBoost et notre PyTorch MLP. Merci de votre attention, nous sommes prêts pour vos questions. »</p>
  </div>
</div>

<!-- PAGE QUESTIONS PIEGES -->
<div class="page-break"></div>
<h2 class="qa-header">Réponses Mot pour Mot aux 10 Questions Pièges du Professeur</h2>

<div class="qa-card">
  <div class="qa-q">1. Pourquoi XGBoost bat-il votre réseau de neurones PyTorch MLP sur ce projet ?</div>
  <p class="qa-a">« Comme montré dans l'article de Grinsztajn et al. (2022) vu au Module 3, nos données sont tabulaires, de taille moyenne (20 640 lignes) avec des frontières géographiques irrégulières. Les arbres réalisent des découpes orthogonales très efficaces sur des variables hétérogènes, alors qu'un MLP favorise des surfaces de décision trop lisses. En revanche, notre MLP obtient le plus faible écart d'overfitting (0.0332) grâce au Dropout, à la décroissance L2 et à l'Early Stopping. »</p>
</div>

<div class="qa-card">
  <div class="qa-q">2. Comment prouvez-vous qu'il n'y a aucune fuite de données (data leakage) avec K-Means et le scaling ?</div>
  <p class="qa-a">« K-Means, les seuils d'écrêtage des outliers et StandardScaler sont encapsulés dans un Pipeline scikit-learn. Pendant la validation croisée, fit() est appelé uniquement sur les 4 plis d'entraînement et transform() est appliqué au pli de validation. De plus, nous choisissons le modèle champion exclusivement selon la RMSE de validation croisée 5 plis, jamais sur le jeu de test. »</p>
</div>

<div class="qa-card">
  <div class="qa-q">3. Pourquoi la perte de validation du PyTorch MLP est-elle plus basse que sa perte d'entraînement ?</div>
  <p class="qa-a">« C'est un effet normal du Dropout à 15 pour cent : en mode entraînement, 15 pour cent des neurones sont désactivés aléatoirement à chaque passe, ce qui pénalise volontairement le score d'entraînement. En mode évaluation, tous les neurones sont actifs et produisent une prédiction moyennée plus précise. »</p>
</div>

<div class="qa-card">
  <div class="qa-q">4. Quelle est la différence mathématique entre la perte L2 (MSE) et la perte L1 (MAE) ?</div>
  <p class="qa-a">« Comme dans la lecture complémentaire sur les fonctions de perte, le gradient de L2 est proportionnel à l'erreur : il pénalise très fortement les valeurs aberrantes, ce qui minimise le RMSE (41 409 USD). Le gradient de L1 a une amplitude constante (uniquement le signe), ce qui rend l'apprentissage plus robuste aux outliers et divise par deux l'écart d'overfitting sur HistGradientBoosting (de 0.0874 à 0.0374). »</p>
</div>

<div class="qa-card">
  <div class="qa-q">5. Pourquoi utiliser ReLU et l'initialisation de He plutôt qu'une sigmoïde et des poids nuls ?</div>
  <p class="qa-a">« Des poids initialisés à zéro empêchent le symmetry breaking : tous les neurones calculeraient exactement le même gradient. La sigmoïde sature aux extrêmes où sa dérivée tend vers zéro, provoquant le Vanishing Gradient. ReLU garde une dérivée égale à 1 sur la partie positive, et l'initialisation de He (variance 2 divisé par n) conserve une variance stable d'une couche à l'autre. »</p>
</div>

<div class="qa-card">
  <div class="qa-q">6. XGBoost a 0.9675 en Train R2 contre 0.8642 en CV : n'est-il pas en surapprentissage ?</div>
  <p class="qa-a">« C'est un écart de variance classique sur des arbres boostés de profondeur 8, mais sa généralisation reste la meilleure de tous nos modèles : son Test R2 atteint 0.8788 avec un écart-type en CV très faible (0.0058) et le meilleur score en validation spatiale (0.6925). »</p>
</div>

<div class="qa-card">
  <div class="qa-q">7. Pourquoi la validation croisée spatiale (GroupKFold) donne-t-elle 0.6925 contre 0.4249 en K-Fold classique ?</div>
  <p class="qa-a">« En K-Fold classique, des quartiers voisins se retrouvent à la fois en entraînement et en validation (autocorrélation spatiale). En GroupKFold spatial, on masque toute une région géographique (un cluster K-Means entier) pour tester l'extrapolation vers une zone jamais vue. C'est un test sévère où XGBoost HPO (0.6925) et LASSO L1 (0.6949) se montrent les plus robustes. »</p>
</div>

<div class="qa-card">
  <div class="qa-q">8. Quelle différence concrète entre LASSO (L1) et Ridge (L2) avez-vous observée ?</div>
  <p class="qa-a">« Ridge (L2) obtient une RMSE légèrement meilleure sur le test (61 464 USD contre 61 903 USD) car il répartit les poids de manière diffuse. LASSO (L1), lui, met exactement 3 poids redondants à zéro (sélection automatique de variables vue au Module 4-2) et généralise mieux en extrapolation spatiale (0.6949 contre 0.7277). »</p>
</div>

<div class="qa-card">
  <div class="qa-q">9. Quelle différence entre paramètre et hyperparamètre dans votre XGBoost ?</div>
  <p class="qa-a">« Les paramètres sont estimés automatiquement sur les données d'entraînement (les variables de coupure, les seuils et les poids des feuilles des 700 arbres). Les hyperparamètres sont fixés avant l'apprentissage (learning_rate 0.02, max_depth 8, colsample_bytree 0.6, reg_lambda 0.5) et ont été optimisés par HPO (RandomizedSearchCV sur 5 plis). »</p>
</div>

<div class="qa-card">
  <div class="qa-q">10. Pourquoi Latitude et Longitude ont-elles une corrélation linéaire proche de zéro mais dominent l'importance par permutation ?</div>
  <p class="qa-a">« La corrélation de Pearson ne mesure qu'une relation linéaire monotone d'une seule variable. Or les quartiers chers de Californie forment plusieurs pôles côtiers à des latitudes différentes (San Francisco au nord, Los Angeles et San Diego au sud). Permuter Latitude ou Longitude détruit l'interaction 2D ainsi que toutes nos distances Haversine et clusters K-Means, faisant chuter le R2 de plus de 0.63 point. »</p>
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
print("Word-for-word Oral Script PDF generated successfully:")
print(" -", PDF_OUT_REPO, f"({PDF_OUT_REPO.stat().st_size / 1024:.1f} KB)")
print(" -", PDF_OUT_WORKSPACE, f"({PDF_OUT_WORKSPACE.stat().st_size / 1024:.1f} KB)")
