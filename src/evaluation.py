"""Rigorous evaluation, HPO, spatial validation, ablation studies, and TreeSHAP explainability."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.features import CaliforniaFeatureEngineer, HeavyTailCleaner, RAW_FEATURES
from src.models import PyTorchMLPRegressor, build_candidate_models, make_tree_pipeline

TARGET_COL = "MedHouseVal"


def stratified_income_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 split based on 5 quantile strata of MedInc."""
    income_cat = pd.qcut(df["MedInc"], q=5, labels=False)
    X = df[RAW_FEATURES].copy()
    y = df[TARGET_COL].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=income_cat,
    )
    return X_train, X_test, y_train, y_test


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive stats, skewness, missingness, censoring, and correlations."""
    desc = df.describe().T
    skewness = df.skew(numeric_only=True)
    stats = {}
    for col in df.columns:
        row = desc.loc[col]
        stats[col] = {
            "mean": round(float(row["mean"]), 4),
            "std": round(float(row["std"]), 4),
            "min": round(float(row["min"]), 4),
            "q25": round(float(row["25%"]), 4),
            "median": round(float(row["50%"]), 4),
            "q75": round(float(row["75%"]), 4),
            "max": round(float(row["max"]), 4),
            "skewness": round(float(skewness[col]), 4),
        }

    capped_mask = df[TARGET_COL] >= 5.0
    capped_count = int(capped_mask.sum())
    capped_pct = round(float(capped_count / len(df) * 100.0), 2)

    corr_series = df.corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL)
    correlations = {
        feat: round(float(val), 4)
        for feat, val in corr_series.sort_values(ascending=False).items()
    }

    return {
        "n_samples": int(df.shape[0]),
        "n_features_raw": len(RAW_FEATURES),
        "feature_names_raw": list(RAW_FEATURES),
        "target_name": TARGET_COL,
        "missing_values_total": int(df.isna().sum().sum()),
        "capped_at_500k_count": capped_count,
        "capped_at_500k_pct": capped_pct,
        "descriptive_stats": stats,
        "target_correlations": correlations,
    }


def run_unsupervised_eda(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run K-Means elbow curve and PCA analysis strictly on training data."""
    coords = X_train[["Latitude", "Longitude"]].to_numpy(dtype=np.float64)
    k_values = list(range(2, 16))
    inertias = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(coords)
        inertias.append(round(float(km.inertia_), 2))

    # PCA on cleaned & standardized raw features
    cleaner = HeavyTailCleaner()
    scaler = StandardScaler()
    X_clean = scaler.fit_transform(cleaner.fit_transform(X_train))
    pca = PCA(random_state=random_state)
    X_pca = pca.fit_transform(X_clean)

    return {
        "kmeans_k_values": k_values,
        "kmeans_inertias": inertias,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_cumulative_variance": [
            round(float(v), 4) for v in np.cumsum(pca.explained_variance_ratio_)
        ],
        "pca_2d_coords": X_pca[:, :2],
        "pca_targets": y_train.to_numpy(dtype=np.float64),
    }


def tune_xgboost_hpo(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Run RandomizedSearchCV HPO on XGBoost strictly inside the training set."""
    base_pipe = make_tree_pipeline(
        XGBRegressor(
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        ),
        random_state=random_state,
    )
    param_distributions = {
        "model__n_estimators": [350, 500, 700, 900],
        "model__learning_rate": [0.02, 0.03, 0.05, 0.07],
        "model__max_depth": [5, 6, 7, 8],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.75, 0.85, 1.0],
        "model__reg_lambda": [0.5, 1.0, 2.0, 5.0],
        "model__reg_alpha": [0.0, 0.1, 0.5],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_distributions,
        n_iter=18,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    hpo_seconds = time.perf_counter() - t0

    clean_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    hpo_summary = {
        "n_iter": 18,
        "cv_folds": 5,
        "best_cv_rmse": round(float(-search.best_score_), 4),
        "best_params": clean_params,
        "search_time_sec": round(hpo_seconds, 2),
    }
    return search.best_estimator_, hpo_summary


def evaluate_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Pipeline],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Train and cross-validate all candidate models + HPO XGBoost, tracking Train vs CV vs Test."""
    models = build_candidate_models(random_state=random_state)

    print("Running RandomizedSearchCV HPO for XGBoost...")
    best_xgb_pipe, hpo_summary = tune_xgboost_hpo(X_train, y_train, random_state=random_state)
    models["XGBoost (HPO Tuned)"] = best_xgb_pipe

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    # Spatial GroupKFold based on 10 geographic K-Means clusters on X_train
    spatial_km = KMeans(n_clusters=10, n_init=10, random_state=random_state)
    spatial_groups = spatial_km.fit_predict(X_train[["Latitude", "Longitude"]].to_numpy())
    spatial_cv = GroupKFold(n_splits=5)

    metrics_list: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        print(f"Evaluating: {name}...")
        t0 = time.perf_counter()
        est_fit = clone(estimator)
        est_fit.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0

        # Train predictions (for overfitting / bias-variance diagnosis)
        y_train_pred = est_fit.predict(X_train)
        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        train_r2 = float(r2_score(y_train, y_train_pred))

        # Standard 5-Fold CV on X_train
        n_jobs_cv = 1 if "PyTorch" in name else -1
        cv_res = cross_validate(
            clone(estimator),
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_rmse": "neg_root_mean_squared_error",
                "neg_mae": "neg_mean_absolute_error",
            },
            n_jobs=n_jobs_cv,
        )
        cv_r2_mean = float(np.mean(cv_res["test_r2"]))
        cv_r2_std = float(np.std(cv_res["test_r2"]))
        cv_rmse_mean = float(-np.mean(cv_res["test_neg_rmse"]))
        cv_rmse_std = float(np.std(-cv_res["test_neg_rmse"]))
        cv_mae_mean = float(-np.mean(cv_res["test_neg_mae"]))

        # Spatial GroupKFold CV (measures generalization to unseen geographic regions)
        sp_res = cross_validate(
            clone(estimator),
            X_train,
            y_train,
            cv=spatial_cv,
            groups=spatial_groups,
            scoring={"r2": "r2", "neg_rmse": "neg_root_mean_squared_error"},
            n_jobs=n_jobs_cv,
        )
        spatial_cv_rmse = float(-np.mean(sp_res["test_neg_rmse"]))
        spatial_cv_r2 = float(np.mean(sp_res["test_r2"]))

        # Held-out Test Set evaluation (never used for selection!)
        y_pred = est_fit.predict(X_test)
        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_mse = float(mean_squared_error(y_test, y_pred))
        test_rmse = float(np.sqrt(test_mse))
        test_r2 = float(r2_score(y_test, y_pred))

        metrics_list.append(
            {
                "model": name,
                "train_rmse": round(train_rmse, 4),
                "train_r2": round(train_r2, 4),
                "cv_rmse_mean": round(cv_rmse_mean, 4),
                "cv_rmse_std": round(cv_rmse_std, 4),
                "cv_mae_mean": round(cv_mae_mean, 4),
                "cv_r2_mean": round(cv_r2_mean, 4),
                "cv_r2_std": round(cv_r2_std, 4),
                "spatial_cv_rmse": round(spatial_cv_rmse, 4),
                "spatial_cv_r2": round(spatial_cv_r2, 4),
                "test_mae": round(test_mae, 4),
                "test_mse": round(test_mse, 4),
                "test_rmse": round(test_rmse, 4),
                "test_r2": round(test_r2, 4),
                "test_mae_usd": round(test_mae * 100_000.0, 0),
                "test_rmse_usd": round(test_rmse * 100_000.0, 0),
                "overfit_gap_r2": round(train_r2 - cv_r2_mean, 4),
                "fit_time_sec": round(fit_seconds, 3),
            }
        )
        fitted_models[name] = est_fit
        predictions[name] = y_pred

    return metrics_list, fitted_models, predictions, hpo_summary


def run_ablation_studies(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    best_model: Pipeline,
    best_pred: np.ndarray,
    random_state: int = 42,
) -> dict[str, Any]:
    """Quantify impact of Feature Engineering, 500k USD censoring, and RF regularization."""
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    # 1. Feature Engineering Ablation (Raw 8 features vs Engineered 24 features)
    fe_ablation = []
    pairs = [
        (
            "Linear Regression",
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            Pipeline(
                [
                    ("fe", CaliforniaFeatureEngineer(n_geo_clusters=10, random_state=random_state)),
                    ("clean", HeavyTailCleaner()),
                    ("scaler", StandardScaler()),
                    ("model", LinearRegression()),
                ]
            ),
        ),
        (
            "PyTorch MLP",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", PyTorchMLPRegressor(max_epochs=100, random_state=random_state)),
                ]
            ),
            Pipeline(
                [
                    ("fe", CaliforniaFeatureEngineer(n_geo_clusters=10, random_state=random_state)),
                    ("clean", HeavyTailCleaner()),
                    ("scaler", StandardScaler()),
                    ("model", PyTorchMLPRegressor(max_epochs=100, random_state=random_state)),
                ]
            ),
        ),
        (
            "XGBoost",
            XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
            ),
            make_tree_pipeline(
                XGBRegressor(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=7,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                    tree_method="hist",
                ),
                random_state=random_state,
            ),
        ),
    ]
    for label, raw_est, fe_est in pairs:
        raw_est.fit(X_train, y_train)
        raw_pred = raw_est.predict(X_test)
        raw_rmse = float(np.sqrt(mean_squared_error(y_test, raw_pred)))
        raw_r2 = float(r2_score(y_test, raw_pred))

        fe_est.fit(X_train, y_train)
        fe_pred = fe_est.predict(X_test)
        fe_rmse = float(np.sqrt(mean_squared_error(y_test, fe_pred)))
        fe_r2 = float(r2_score(y_test, fe_pred))

        fe_ablation.append(
            {
                "family": label,
                "raw_test_rmse": round(raw_rmse, 4),
                "fe_test_rmse": round(fe_rmse, 4),
                "rmse_reduction_pct": round((raw_rmse - fe_rmse) / raw_rmse * 100.0, 2),
                "raw_test_r2": round(raw_r2, 4),
                "fe_test_r2": round(fe_r2, 4),
            }
        )

    # 2. Censoring Ablation (MedHouseVal >= 5.0 cap)
    uncapped_test_mask = y_test < 5.0
    capped_test_mask = y_test >= 5.0

    all_rmse = float(np.sqrt(mean_squared_error(y_test, best_pred)))
    all_mae = float(mean_absolute_error(y_test, best_pred))
    all_r2 = float(r2_score(y_test, best_pred))

    uncapped_rmse = float(
        np.sqrt(mean_squared_error(y_test[uncapped_test_mask], best_pred[uncapped_test_mask]))
    )
    uncapped_mae = float(mean_absolute_error(y_test[uncapped_test_mask], best_pred[uncapped_test_mask]))
    uncapped_r2 = float(r2_score(y_test[uncapped_test_mask], best_pred[uncapped_test_mask]))

    capped_rmse = float(
        np.sqrt(mean_squared_error(y_test[capped_test_mask], best_pred[capped_test_mask]))
    )
    capped_mae = float(mean_absolute_error(y_test[capped_test_mask], best_pred[capped_test_mask]))

    # Train a clone exclusively on uncapped districts
    uncapped_train_mask = y_train < 5.0
    uncapped_model = clone(best_model)
    uncapped_model.fit(X_train[uncapped_train_mask], y_train[uncapped_train_mask])
    pred_uncapped_only = uncapped_model.predict(X_test[uncapped_test_mask])
    retrained_uncapped_rmse = float(
        np.sqrt(mean_squared_error(y_test[uncapped_test_mask], pred_uncapped_only))
    )
    retrained_uncapped_r2 = float(r2_score(y_test[uncapped_test_mask], pred_uncapped_only))

    censoring_ablation = {
        "full_test_rmse": round(all_rmse, 4),
        "full_test_mae": round(all_mae, 4),
        "full_test_r2": round(all_r2, 4),
        "uncapped_subset_rmse": round(uncapped_rmse, 4),
        "uncapped_subset_mae": round(uncapped_mae, 4),
        "uncapped_subset_r2": round(uncapped_r2, 4),
        "capped_subset_rmse": round(capped_rmse, 4),
        "capped_subset_mae": round(capped_mae, 4),
        "retrained_on_uncapped_rmse": round(retrained_uncapped_rmse, 4),
        "retrained_on_uncapped_r2": round(retrained_uncapped_r2, 4),
    }

    # 3. Overfitting Ablation (Unconstrained RF vs Regularized RF)
    rf_unconstrained = make_tree_pipeline(
        RandomForestRegressor(n_estimators=150, max_depth=None, min_samples_leaf=1, random_state=random_state, n_jobs=-1),
        random_state=random_state,
    )
    rf_reg = make_tree_pipeline(
        RandomForestRegressor(n_estimators=150, max_depth=16, min_samples_leaf=4, random_state=random_state, n_jobs=-1),
        random_state=random_state,
    )
    rf_ablation = []
    for lbl, est in [("RF Unconstrained (max_depth=None)", rf_unconstrained), ("RF Regularized (max_depth=16, min_leaf=4)", rf_reg)]:
        est.fit(X_train, y_train)
        tr_r2 = float(r2_score(y_train, est.predict(X_train)))
        cv_sc = cross_validate(clone(est), X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        cv_r2 = float(np.mean(cv_sc["test_score"]))
        te_r2 = float(r2_score(y_test, est.predict(X_test)))
        rf_ablation.append(
            {
                "config": lbl,
                "train_r2": round(tr_r2, 4),
                "cv_r2": round(cv_r2, 4),
                "test_r2": round(te_r2, 4),
                "overfit_gap": round(tr_r2 - cv_r2, 4),
            }
        )

    return {
        "feature_engineering": fe_ablation,
        "censoring_500k": censoring_ablation,
        "rf_overfitting": rf_ablation,
    }


def compute_xgboost_treeshap(
    xgb_pipeline: Pipeline,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame, list[dict[str, Any]]]:
    """Compute exact TreeSHAP values natively using XGBoost pred_contribs=True."""
    fe = xgb_pipeline.named_steps["fe"]
    model: XGBRegressor = xgb_pipeline.named_steps["model"]
    X_test_fe = fe.transform(X_test)
    feature_names = list(X_test_fe.columns)

    dmat = xgb.DMatrix(X_test_fe, feature_names=feature_names)
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    shap_values = contribs[:, :-1]  # last column is expected bias term

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_summary = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_records = [
        {"feature": row["feature"], "mean_abs_shap": round(float(row["mean_abs_shap"]), 4)}
        for _, row in shap_summary.iterrows()
    ]
    return shap_values, X_test_fe, shap_records


def extract_lasso_sparsity(lasso_pipeline: Pipeline) -> dict[str, Any]:
    """Extract LASSO (L1) coefficients to demonstrate automatic feature selection."""
    fe = lasso_pipeline.named_steps["fe"]
    lasso = lasso_pipeline.named_steps["model"]
    names = list(fe.get_feature_names_out())
    coefs = lasso.coef_
    items = [
        {"feature": name, "coef": round(float(c), 4)}
        for name, c in sorted(zip(names, coefs), key=lambda x: abs(x[1]), reverse=True)
    ]
    zero_count = int(np.sum(np.abs(coefs) < 1e-6))
    return {
        "best_alpha": round(float(lasso.alpha_), 5),
        "total_features": len(names),
        "zeroed_features": zero_count,
        "nonzero_features": len(names) - zero_count,
        "coefficients": items,
    }


def compute_permutation_importance_raw(
    best_model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute test-set permutation importance on the 8 raw input features."""
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=random_state,
        n_jobs=-1,
        scoring="r2",
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
