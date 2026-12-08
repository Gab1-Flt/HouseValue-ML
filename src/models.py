"""Model definitions including regularized linear models, PyTorch MLP, and tree ensembles."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.features import CaliforniaFeatureEngineer, HeavyTailCleaner


class _TabularMLPNet(nn.Module):
    """Feedforward Multi-Layer Perceptron with He initialization, BatchNorm, ReLU, and Dropout."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            # He initialization tailored for ReLU units (Course extra-reading-nn-tech)
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        out_layer = nn.Linear(prev_dim, 1)
        nn.init.xavier_normal_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible PyTorch MLP regressor with L2 weight decay, Dropout, and Early Stopping."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.15,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        max_epochs: int = 80,
        patience: int = 10,
        val_fraction: float = 0.15,
        random_state: int = 42,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PyTorchMLPRegressor":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_arr,
            y_arr,
            test_size=self.val_fraction,
            random_state=self.random_state,
        )

        X_tr_t = torch.from_numpy(X_tr)
        y_tr_t = torch.from_numpy(y_tr)
        X_val_t = torch.from_numpy(X_val)
        y_val_t = torch.from_numpy(y_val)
        n_tr = len(X_tr)

        self.model_ = _TabularMLPNet(
            in_features=X_arr.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        )
        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model_.state_dict())
        epochs_no_improve = 0
        self.train_losses_: list[float] = []
        self.val_losses_: list[float] = []
        self.best_epoch_: int = 1
        gen = torch.Generator().manual_seed(self.random_state)

        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            perm = torch.randperm(n_tr, generator=gen)
            epoch_loss_sum = 0.0
            for start in range(0, n_tr, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = X_tr_t[idx]
                yb = y_tr_t[idx]
                optimizer.zero_grad(set_to_none=True)
                preds = self.model_(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss_sum += float(loss.item()) * len(idx)

            train_mse = epoch_loss_sum / n_tr

            self.model_.eval()
            with torch.no_grad():
                val_preds = self.model_(X_val_t)
                val_mse = float(criterion(val_preds, y_val_t).item())

            self.train_losses_.append(train_mse)
            self.val_losses_.append(val_mse)

            if val_mse < best_val_loss - 1e-5:
                best_val_loss = val_mse
                best_state = copy.deepcopy(self.model_.state_dict())
                self.best_epoch_ = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            preds = self.model_(X_t).numpy()
        return preds.astype(np.float64)


def make_linear_pipeline(estimator: Any, random_state: int = 42) -> Pipeline:
    """Pipeline for linear models and neural networks: FE -> heavy-tail clean -> zero-center/scale."""
    return Pipeline(
        [
            ("fe", CaliforniaFeatureEngineer(n_geo_clusters=10, random_state=random_state)),
            ("clean", HeavyTailCleaner()),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def make_tree_pipeline(estimator: Any, random_state: int = 42) -> Pipeline:
    """Pipeline for tree-based models: domain & K-Means geo FE without monotonic scaling."""
    return Pipeline(
        [
            ("fe", CaliforniaFeatureEngineer(n_geo_clusters=10, random_state=random_state)),
            ("model", estimator),
        ]
    )


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Build the full benchmark suite covering all model families studied in ITE 351."""
    alphas = np.logspace(-4, 2, 30)
    return {
        "Linear Regression (OLS)": make_linear_pipeline(
            LinearRegression(), random_state=random_state
        ),
        "Ridge Regression (L2)": make_linear_pipeline(
            RidgeCV(alphas=alphas), random_state=random_state
        ),
        "LASSO Regression (L1)": make_linear_pipeline(
            LassoCV(
                alphas=np.logspace(-3, 0, 20),
                cv=5,
                max_iter=10000,
                tol=1e-3,
                random_state=random_state,
            ),
            random_state=random_state,
        ),
        "ElasticNet (L1+L2)": make_linear_pipeline(
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.9],
                alphas=np.logspace(-3, 0, 15),
                cv=5,
                max_iter=10000,
                tol=1e-3,
                random_state=random_state,
            ),
            random_state=random_state,
        ),
        "PyTorch MLP (Deep Learning)": make_linear_pipeline(
            PyTorchMLPRegressor(
                hidden_dims=(128, 64, 32),
                dropout=0.15,
                lr=3e-3,
                weight_decay=1e-4,
                batch_size=512,
                max_epochs=80,
                patience=10,
                random_state=random_state,
            ),
            random_state=random_state,
        ),
        "Random Forest (Regularized)": make_tree_pipeline(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=-1,
            ),
            random_state=random_state,
        ),
        "HistGradientBoosting (L2 Loss)": make_tree_pipeline(
            HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=350,
                learning_rate=0.06,
                max_leaf_nodes=45,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=random_state,
            ),
            random_state=random_state,
        ),
        "HistGradientBoosting (L1 Loss)": make_tree_pipeline(
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=350,
                learning_rate=0.06,
                max_leaf_nodes=45,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=random_state,
            ),
            random_state=random_state,
        ),
        "XGBoost (Baseline)": make_tree_pipeline(
            XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
            ),
            random_state=random_state,
        ),
    }
