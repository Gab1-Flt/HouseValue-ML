"""Publication-quality EDA, unsupervised, model benchmark, residual, and TreeSHAP figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.features import CaliforniaFeatureEngineer

TARGET_COL = "MedHouseVal"


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "font.size": 10.0,
        }
    )


def generate_all_figures(
    figures_dir: Path,
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    dataset_summary: dict[str, Any],
    unsupervised_eda: dict[str, Any],
    metrics_list: list[dict[str, Any]],
    best_model_name: str,
    best_pred: np.ndarray,
    mlp_train_losses: list[float],
    mlp_val_losses: list[float],
    mlp_best_epoch: int,
    lasso_info: dict[str, Any],
    shap_values: np.ndarray,
    X_test_fe: pd.DataFrame,
    perm_importance_df: pd.DataFrame,
    ablation: dict[str, Any],
) -> None:
    """Generate and save all 8 publication-quality figures for the report and oral defense."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _set_style()

    # ------------------------------------------------------------------
    # Figure 1: Spatial Map of California Housing + K-Means Cluster Centers
    # ------------------------------------------------------------------
    fe_vis = CaliforniaFeatureEngineer(n_geo_clusters=10, random_state=42).fit(X_train)
    centers = fe_vis.kmeans_.cluster_centers_

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=200)
    scatter = ax.scatter(
        df["Longitude"],
        df["Latitude"],
        c=df[TARGET_COL],
        s=np.clip(df["Population"] / 70.0, 6.0, 90.0),
        cmap="viridis",
        alpha=0.45,
        edgecolors="none",
    )
    ax.scatter(
        centers[:, 1],
        centers[:, 0],
        c="#DC2626",
        marker="X",
        s=110,
        edgecolors="white",
        linewidths=1.2,
        zorder=5,
        label="K-Means Centroids (k = 10, Train Only)",
    )
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02, shrink=0.92)
    cbar.set_label("Median House Value (100,000 USD)", fontsize=10.5, fontweight="bold")

    hubs = [
        ("San Francisco Bay Area", (-122.42, 37.77), (-124.30, 36.75)),
        ("Los Angeles Basin", (-118.24, 34.05), (-121.70, 33.35)),
        ("San Diego", (-117.16, 32.72), (-120.30, 32.10)),
        ("Central Valley", (-119.78, 36.75), (-117.30, 38.05)),
    ]
    for label, target_xy, text_xy in hubs:
        ax.annotate(
            label,
            xy=target_xy,
            xytext=text_xy,
            fontsize=9.3,
            fontweight="bold",
            color="#1F2937",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#6B7280", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 1.2},
        )
    ax.set_title(
        "Spatial Distribution of California Median House Values & K-Means Centroids (n = 20,640)",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Longitude (Degrees West)", fontsize=10.8)
    ax.set_ylabel("Latitude (Degrees North)", fontsize=10.8)
    ax.set_xlim(-124.8, -113.8)
    ax.set_ylim(31.8, 42.3)
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(figures_dir / "01_california_housing_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Target Distribution & Enriched Correlation Matrix
    # ------------------------------------------------------------------
    df_corr = df.copy()
    df_corr["BedroomsRatio"] = df_corr["AveBedrms"] / np.maximum(df_corr["AveRooms"], 1e-6)
    df_fe_preview = fe_vis.transform(df.drop(columns=[TARGET_COL]))
    df_corr["Dist_Coast"] = df_fe_preview["Dist_Coast"].to_numpy()
    corr_cols = [
        "MedHouseVal",
        "MedInc",
        "Dist_Coast",
        "BedroomsRatio",
        "AveRooms",
        "HouseAge",
        "AveOccup",
        "Latitude",
        "Longitude",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=200)
    sns.histplot(
        df[TARGET_COL],
        bins=45,
        kde=True,
        color="#2563EB",
        alpha=0.65,
        ax=axes[0],
        line_kws={"linewidth": 2.0, "color": "#1E3A8A"},
    )
    axes[0].axvline(5.0, color="#DC2626", linestyle="--", linewidth=2.0)
    capped_cnt = dataset_summary["capped_at_500k_count"]
    capped_pct = dataset_summary["capped_at_500k_pct"]
    axes[0].annotate(
        f"Census Cap at 5.0 (500k USD)\n{capped_cnt} blocks ({capped_pct:.2f}%)",
        xy=(5.0, axes[0].get_ylim()[1] * 0.72),
        xytext=(3.20, axes[0].get_ylim()[1] * 0.80),
        fontsize=9.3,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#DC2626"},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
    )
    axes[0].set_title("(a) Target Distribution (MedHouseVal)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Median House Value (100,000 USD)", fontsize=10.5)
    axes[0].set_ylabel("Number of Block Groups", fontsize=10.5)

    sns.heatmap(
        df_corr[corr_cols].corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8.5},
        cbar_kws={"shrink": 0.82},
        ax=axes[1],
    )
    axes[1].set_title("(b) Correlation Matrix (Raw + Engineered Features)", fontsize=12, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "02_target_distribution_and_correlations.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Unsupervised EDA (K-Means Elbow + PCA 2D + Variance)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)

    axes[0].plot(
        unsupervised_eda["kmeans_k_values"],
        unsupervised_eda["kmeans_inertias"],
        marker="o",
        color="#1D4ED8",
        linewidth=2.0,
    )
    axes[0].axvline(10, color="#DC2626", linestyle="--", linewidth=1.6, label="Selected k = 10")
    axes[0].set_title("(a) K-Means Elbow Curve (Geographic Coordinates)", fontsize=11.2, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Intra-Cluster Variance (Inertia V)")
    axes[0].legend()

    pca_2d = unsupervised_eda["pca_2d_coords"]
    pca_y = unsupervised_eda["pca_targets"]
    sc = axes[1].scatter(
        pca_2d[:, 0],
        pca_2d[:, 1],
        c=pca_y,
        cmap="viridis",
        s=8,
        alpha=0.35,
        edgecolors="none",
    )
    fig.colorbar(sc, ax=axes[1], shrink=0.85, label="MedHouseVal (100k USD)")
    axes[1].set_title("(b) PCA 2D Projection (Zero-Centered & Scaled)", fontsize=11.2, fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({unsupervised_eda['pca_explained_variance_ratio'][0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({unsupervised_eda['pca_explained_variance_ratio'][1]*100:.1f}% var)")

    comps = np.arange(1, len(unsupervised_eda["pca_explained_variance_ratio"]) + 1)
    axes[2].bar(
        comps,
        [v * 100 for v in unsupervised_eda["pca_explained_variance_ratio"]],
        color="#60A5FA",
        label="Individual Variance (%)",
    )
    axes[2].plot(
        comps,
        [v * 100 for v in unsupervised_eda["pca_cumulative_variance"]],
        color="#0F172A",
        marker="o",
        linewidth=2.0,
        label="Cumulative Variance (%)",
    )
    axes[2].axhline(90, color="#DC2626", linestyle=":", linewidth=1.4, label="90% Threshold")
    axes[2].set_xticks(comps)
    axes[2].set_ylim(0, 108)
    axes[2].set_title("(c) PCA Explained Variance Spectrum", fontsize=11.2, fontweight="bold")
    axes[2].set_xlabel("Principal Component")
    axes[2].set_ylabel("Explained Variance (%)")
    axes[2].legend(loc="center right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "03_unsupervised_eda_pca_kmeans.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Full Model Benchmark (RMSE + Train vs CV R2 Overfitting Check)
    # ------------------------------------------------------------------
    models_df = pd.DataFrame(metrics_list).sort_values("cv_rmse_mean", ascending=False)
    y_pos = np.arange(len(models_df))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=200)

    bar_colors = []
    for m in models_df["model"]:
        if m == best_model_name:
            bar_colors.append("#047857")
        elif "PyTorch" in m:
            bar_colors.append("#7C3AED")
        elif any(k in m for k in ["Linear", "Ridge", "LASSO", "ElasticNet"]):
            bar_colors.append("#64748B")
        else:
            bar_colors.append("#2563EB")

    bars = axes[0].barh(
        y_pos,
        models_df["test_rmse"],
        xerr=models_df["cv_rmse_std"],
        capsize=3.5,
        color=bar_colors,
        alpha=0.90,
    )
    for bar, val in zip(bars, models_df["test_rmse"]):
        axes[0].text(
            val + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({val*100:.1f}k)",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
        )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(models_df["model"], fontsize=9.5)
    axes[0].set_xlim(0, max(models_df["test_rmse"]) * 1.28)
    axes[0].set_xlabel("Test RMSE (100,000 USD) — Lower is Better", fontsize=10.5)
    axes[0].set_title("(a) Benchmark RMSE Across All Model Families", fontsize=11.8, fontweight="bold")

    height = 0.36
    axes[1].barh(
        y_pos + height / 2,
        models_df["train_r2"],
        height,
        label="Train R2",
        color="#93C5FD",
    )
    axes[1].barh(
        y_pos - height / 2,
        models_df["cv_r2_mean"],
        height,
        xerr=models_df["cv_r2_std"],
        capsize=3.0,
        label="5-Fold CV R2 (mean +/- std)",
        color="#059669",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(models_df))
    axes[1].set_xlim(0.50, 1.04)
    axes[1].set_xlabel("Coefficient of Determination (R2) — Higher is Better", fontsize=10.5)
    axes[1].set_title("(b) Generalization & Overfitting Check (Train vs. 5-Fold CV)", fontsize=11.8, fontweight="bold")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(figures_dir / "04_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: PyTorch MLP Learning Curve (Early Stopping) + LASSO (L1) Sparsity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5), dpi=200)

    epochs = np.arange(1, len(mlp_train_losses) + 1)
    axes[0].plot(epochs, mlp_train_losses, label="Training MSE Loss", color="#2563EB", lw=2.0)
    axes[0].plot(epochs, mlp_val_losses, label="Validation MSE Loss", color="#DC2626", lw=2.0)
    axes[0].axvline(
        mlp_best_epoch,
        color="#047857",
        linestyle="--",
        lw=1.8,
        label=f"Early Stopping Best Epoch ({mlp_best_epoch})",
    )
    axes[0].set_title("(a) PyTorch MLP Training & Validation Loss (Early Stopping)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss (100k USD squared)")
    axes[0].legend()

    lasso_df = pd.DataFrame(lasso_info["coefficients"]).head(14).iloc[::-1]
    l_colors = ["#059669" if c > 0 else "#DC2626" for c in lasso_df["coef"]]
    axes[1].barh(lasso_df["feature"], lasso_df["coef"], color=l_colors, alpha=0.88)
    axes[1].axvline(0.0, color="#1F2937", lw=1.0)
    axes[1].set_title(
        f"(b) LASSO (L1) Standardized Weights ({lasso_info['zeroed_features']} of {lasso_info['total_features']} Zeroed)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("LASSO Standardized Coefficient")

    fig.tight_layout()
    fig.savefig(figures_dir / "05_mlp_learning_curve_and_lasso.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Predicted vs Actual, Residuals, and Spatial Error Map
    # ------------------------------------------------------------------
    residuals = y_test.to_numpy() - best_pred
    abs_err = np.abs(residuals)
    best_row = next(m for m in metrics_list if m["model"] == best_model_name)

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=200)

    axes[0].scatter(y_test, best_pred, s=12, alpha=0.35, color="#2563EB", edgecolors="none")
    axes[0].plot([0.1, 5.2], [0.1, 5.2], "r--", lw=1.8, label="Ideal (y = x)")
    axes[0].axvline(5.0, color="#D97706", linestyle=":", lw=1.5, label="500k Cap")
    axes[0].text(
        0.04,
        0.84,
        f"{best_model_name}\nTest RMSE = {best_row['test_rmse']:.4f}\nTest R2 = {best_row['test_r2']:.4f}",
        transform=axes[0].transAxes,
        fontsize=8.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#94A3B8"},
    )
    axes[0].set_title("(a) Predicted vs. Actual Values", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Actual MedHouseVal (100k USD)")
    axes[0].set_ylabel("Predicted MedHouseVal (100k USD)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].scatter(best_pred, residuals, s=12, alpha=0.35, color="#0F766E", edgecolors="none")
    axes[1].axhline(0.0, color="#DC2626", linestyle="--", lw=1.6)
    axes[1].set_title("(b) Residuals vs. Predicted Values", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Predicted MedHouseVal (100k USD)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    sc_err = axes[2].scatter(
        X_test["Longitude"],
        X_test["Latitude"],
        c=np.clip(abs_err, 0.0, 1.5),
        cmap="magma_r",
        s=14,
        alpha=0.65,
        edgecolors="none",
    )
    fig.colorbar(sc_err, ax=axes[2], shrink=0.88, label="Absolute Error (100k USD, clipped 1.5)")
    axes[2].set_title("(c) Spatial Map of Test Absolute Errors", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Longitude")
    axes[2].set_ylabel("Latitude")

    fig.tight_layout()
    fig.savefig(figures_dir / "06_predicted_vs_actual_and_residuals.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 7: TreeSHAP Summary Beeswarm + Permutation Importance
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.0), dpi=200)

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-12:]  # top 12 engineered features ascending
    top_names = [X_test_fe.columns[i] for i in top_idx]

    rng = np.random.default_rng(42)
    sample_n = min(1500, shap_values.shape[0])
    sub_rows = rng.choice(shap_values.shape[0], size=sample_n, replace=False)

    for plot_row, feat_idx in enumerate(top_idx):
        sv = shap_values[sub_rows, feat_idx]
        fv = X_test_fe.iloc[sub_rows, feat_idx].to_numpy(dtype=np.float64)
        lo, hi = np.percentile(fv, [2, 98])
        fv_norm = np.clip((fv - lo) / (hi - lo + 1e-9), 0.0, 1.0)
        jitter = rng.normal(0.0, 0.14, size=sample_n)
        axes[0].scatter(
            sv,
            np.full(sample_n, plot_row) + jitter,
            c=fv_norm,
            cmap="coolwarm",
            s=8,
            alpha=0.55,
            edgecolors="none",
        )
    axes[0].axvline(0.0, color="#1F2937", lw=1.0, linestyle="--")
    axes[0].set_yticks(np.arange(len(top_names)))
    axes[0].set_yticklabels(top_names, fontsize=9.5)
    axes[0].set_xlabel("SHAP Value (Impact on Predicted Price in 100k USD)", fontsize=10.2)
    axes[0].set_title("(a) Exact TreeSHAP Summary (Top 12 Features)", fontsize=11.8, fontweight="bold")

    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[0], shrink=0.75, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature Value", fontsize=9.2)

    perm_sorted = perm_importance_df.sort_values("importance_mean", ascending=True)
    y_p = np.arange(len(perm_sorted))
    bars_p = axes[1].barh(
        y_p,
        perm_sorted["importance_mean"],
        xerr=perm_sorted["importance_std"],
        capsize=3.5,
        color="#0F766E",
        alpha=0.88,
    )
    max_imp = float(perm_sorted["importance_mean"].max())
    for bar, val in zip(bars_p, perm_sorted["importance_mean"]):
        axes[1].text(
            val + max_imp * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_yticks(y_p)
    axes[1].set_yticklabels(perm_sorted["feature"], fontsize=9.8)
    axes[1].set_xlim(0, max_imp * 1.22)
    axes[1].set_xlabel("Mean R2 Decrease on Test Set (10 Repeats)", fontsize=10.2)
    axes[1].set_title("(b) Raw Input Permutation Importance (Best Model)", fontsize=11.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(figures_dir / "07_shap_and_permutation_importance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 8: Ablation Studies (Feature Engineering + 500k Censoring)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=200)

    fe_df = pd.DataFrame(ablation["feature_engineering"])
    x_fe = np.arange(len(fe_df))
    w = 0.35
    b1 = axes[0].bar(x_fe - w / 2, fe_df["raw_test_rmse"], w, label="Raw 8 Features", color="#94A3B8")
    b2 = axes[0].bar(x_fe + w / 2, fe_df["fe_test_rmse"], w, label="Engineered 26 Features", color="#1D4ED8")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.012,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    axes[0].set_xticks(x_fe)
    axes[0].set_xticklabels(fe_df["family"], fontsize=10)
    axes[0].set_ylim(0, max(fe_df["raw_test_rmse"]) * 1.18)
    axes[0].set_ylabel("Test RMSE (100k USD) — Lower is Better")
    axes[0].set_title("(a) Feature Engineering Ablation Study", fontsize=11.8, fontweight="bold")
    axes[0].legend()

    cens = ablation["censoring_500k"]
    labels_c = [
        "Full Test Set\n(All Districts)",
        "Uncapped Test\n(< 500k USD)",
        "Capped Test\n(>= 500k USD)",
        "Retrained on\nUncapped Only",
    ]
    vals_c = [
        cens["full_test_rmse"],
        cens["uncapped_subset_rmse"],
        cens["capped_subset_rmse"],
        cens["retrained_on_uncapped_rmse"],
    ]
    colors_c = ["#2563EB", "#059669", "#DC2626", "#0D9488"]
    bars_c = axes[1].bar(labels_c, vals_c, color=colors_c, width=0.55)
    for bar, val in zip(bars_c, vals_c):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(vals_c) * 1.20)
    axes[1].set_ylabel("Test RMSE (100k USD) — Lower is Better")
    axes[1].set_title("(b) 500,000 USD Census Censoring Ablation Study", fontsize=11.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(figures_dir / "08_ablation_studies.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
