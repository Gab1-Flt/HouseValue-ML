"""End-to-end reproducible ML training, evaluation, HPO, explainability, and plotting pipeline
for the HouseValue-ML California Housing project (ITE 351 Stage B Final Submission).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.datasets import fetch_california_housing

from src.evaluation import (
    TARGET_COL,
    compute_dataset_summary,
    compute_permutation_importance_raw,
    compute_xgboost_treeshap,
    evaluate_all_models,
    extract_lasso_sparsity,
    run_ablation_studies,
    run_unsupervised_eda,
    stratified_income_split,
)
from src.features import RAW_FEATURES
from src.plots import generate_all_figures

RANDOM_STATE = 42
TEST_SIZE = 0.20

ROOT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = ROOT_DIR / "assets" / "figures"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"


def predict_house_value(model: Any, sample_features: dict[str, float]) -> float:
    """Predict median house value in USD for a single 8-feature district dictionary."""
    sample_df = pd.DataFrame(
        [[sample_features[c] for c in RAW_FEATURES]],
        columns=RAW_FEATURES,
    )
    pred_100k = float(model.predict(sample_df)[0])
    return round(pred_100k * 100_000.0, 2)


def main() -> None:
    """Execute the full leak-free Stage B machine learning workflow."""
    dataset = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = dataset.frame.copy()

    dataset_summary = compute_dataset_summary(df)
    X_train, X_test, y_train, y_test = stratified_income_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    unsupervised_eda = run_unsupervised_eda(X_train, y_train, random_state=RANDOM_STATE)

    metrics_list, fitted_models, predictions, hpo_summary = evaluate_all_models(
        X_train, X_test, y_train, y_test, random_state=RANDOM_STATE
    )

    # STRICT SELECTION ON 5-FOLD CV RMSE (never on test set -> zero selection bias)
    best_metric = min(metrics_list, key=lambda m: m["cv_rmse_mean"])
    best_model_name = best_metric["model"]
    best_model = fitted_models[best_model_name]
    best_pred = predictions[best_model_name]

    # Interpretability: Exact TreeSHAP on HPO XGBoost + Raw Permutation Importance on Best Model
    xgb_hpo_pipe = fitted_models["XGBoost (HPO Tuned)"]
    shap_values, X_test_fe, shap_records = compute_xgboost_treeshap(xgb_hpo_pipe, X_test)
    perm_df = compute_permutation_importance_raw(
        best_model, X_test, y_test, random_state=RANDOM_STATE
    )
    lasso_info = extract_lasso_sparsity(fitted_models["LASSO Regression (L1)"])

    # Extract PyTorch MLP learning curve for Early Stopping diagnostic
    mlp_est = fitted_models["PyTorch MLP (Deep Learning)"].named_steps["model"]
    mlp_info = {
        "best_epoch": int(mlp_est.best_epoch_),
        "epochs_ran": len(mlp_est.train_losses_),
        "final_train_mse": round(float(mlp_est.train_losses_[-1]), 4),
        "best_val_mse": round(float(min(mlp_est.val_losses_)), 4),
    }

    # Ablation studies
    ablation = run_ablation_studies(
        X_train, X_test, y_train, y_test, best_model, best_pred, random_state=RANDOM_STATE
    )

    # Persist best model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)

    # Single-sample inference examples
    sample_profiles = [
        {
            "profile": "Coastal Bay Area District",
            "features": {
                "MedInc": 7.80,
                "HouseAge": 32.0,
                "AveRooms": 6.40,
                "AveBedrms": 1.08,
                "Population": 1150.0,
                "AveOccup": 2.60,
                "Latitude": 37.75,
                "Longitude": -122.42,
            },
        },
        {
            "profile": "Inland Central Valley District",
            "features": {
                "MedInc": 3.10,
                "HouseAge": 22.0,
                "AveRooms": 5.10,
                "AveBedrms": 1.05,
                "Population": 1600.0,
                "AveOccup": 3.10,
                "Latitude": 36.75,
                "Longitude": -119.77,
            },
        },
    ]
    sample_predictions = []
    for item in sample_profiles:
        pred_usd = predict_house_value(best_model, item["features"])
        sample_predictions.append(
            {
                "profile": item["profile"],
                "features": item["features"],
                "predicted_value_usd": pred_usd,
                "predicted_value_100k": round(pred_usd / 100_000.0, 4),
            }
        )

    # Generate all 8 figures
    generate_all_figures(
        figures_dir=FIGURES_DIR,
        df=df,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        dataset_summary=dataset_summary,
        unsupervised_eda=unsupervised_eda,
        metrics_list=metrics_list,
        best_model_name=best_model_name,
        best_pred=best_pred,
        mlp_train_losses=mlp_est.train_losses_,
        mlp_val_losses=mlp_est.val_losses_,
        mlp_best_epoch=mlp_est.best_epoch_,
        lasso_info=lasso_info,
        shap_values=shap_values,
        X_test_fe=X_test_fe,
        perm_importance_df=perm_df,
        ablation=ablation,
    )

    # Export complete JSON metrics report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_payload = {
        "split": {
            "strategy": "Stratified by 5 MedInc quantiles",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "dataset_summary": dataset_summary,
        "unsupervised_eda": {
            "kmeans_k_values": unsupervised_eda["kmeans_k_values"],
            "kmeans_inertias": unsupervised_eda["kmeans_inertias"],
            "pca_explained_variance_ratio": unsupervised_eda["pca_explained_variance_ratio"],
            "pca_cumulative_variance": unsupervised_eda["pca_cumulative_variance"],
        },
        "hpo_summary": hpo_summary,
        "mlp_training_summary": mlp_info,
        "lasso_sparsity": lasso_info,
        "models": metrics_list,
        "best_model_selection_criterion": "lowest 5-fold CV RMSE (test set locked)",
        "best_model": best_model_name,
        "treeshap_importance_top12": shap_records[:12],
        "permutation_importance": [
            {
                "feature": row["feature"],
                "importance_mean": round(float(row["importance_mean"]), 4),
                "importance_std": round(float(row["importance_std"]), 4),
            }
            for _, row in perm_df.iterrows()
        ],
        "ablation_studies": ablation,
        "sample_predictions": sample_predictions,
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print("\n=== Stage B Model Benchmark (Selected strictly via 5-Fold CV RMSE) ===")
    for row in sorted(metrics_list, key=lambda r: r["cv_rmse_mean"]):
        print(
            f"{row['model']:31s} | CV RMSE={row['cv_rmse_mean']:.4f} +/- {row['cv_rmse_std']:.4f} | "
            f"Test RMSE={row['test_rmse']:.4f} ({row['test_rmse_usd']:,.0f} USD) | "
            f"Train R2={row['train_r2']:.4f} | CV R2={row['cv_r2_mean']:.4f} | Test R2={row['test_r2']:.4f}"
        )
    print(f"\nBest model (via CV RMSE): {best_model_name} (saved to {model_path})")
    for pred in sample_predictions:
        print(f"Inference -> {pred['profile']}: {pred['predicted_value_usd']:,.2f} USD")


if __name__ == "__main__":
    main()
