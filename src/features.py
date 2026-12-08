"""Leak-free feature engineering and preprocessing transformers for California Housing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans

RAW_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

# Major California economic hubs (lat, lon)
CALIFORNIA_HUBS = {
    "Dist_SF": (37.7749, -122.4194),
    "Dist_SJ": (37.3382, -121.8863),
    "Dist_LA": (34.0522, -118.2437),
    "Dist_SD": (32.7157, -117.1611),
}

# Representative Pacific coastline reference points from northern to southern California
COASTLINE_POINTS = np.array(
    [
        [41.7558, -124.2026],  # Crescent City
        [40.8021, -124.1637],  # Eureka
        [39.4457, -123.8053],  # Fort Bragg
        [38.3110, -123.0644],  # Bodega Bay
        [37.7749, -122.5100],  # San Francisco Coast
        [36.9741, -122.0308],  # Santa Cruz
        [36.6002, -121.8947],  # Monterey
        [35.3658, -120.8499],  # Morro Bay
        [34.4208, -119.6982],  # Santa Barbara
        [34.0195, -118.4912],  # Santa Monica
        [33.6189, -117.9298],  # Newport Beach
        [33.1959, -117.3795],  # Oceanside
        [32.7157, -117.2500],  # San Diego Coast
    ],
    dtype=np.float64,
)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    """Compute vectorized great-circle Haversine distance in kilometers."""
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def min_coast_distance_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Compute minimum Haversine distance (km) from each block to the Pacific coastline."""
    dists = [haversine_km(lat, lon, c_lat, c_lon) for c_lat, c_lon in COASTLINE_POINTS]
    return np.min(np.vstack(dists), axis=0)


class CaliforniaFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain feature engineering + leak-free K-Means geographic RBF similarities.

    All data-dependent parameters (K-Means geographic centroids) are fitted exclusively
    inside .fit(X_train) to prevent any data leakage across cross-validation folds.
    """

    def __init__(
        self,
        n_geo_clusters: int = 10,
        rbf_gamma: float = 0.5,
        random_state: int = 42,
    ) -> None:
        self.n_geo_clusters = n_geo_clusters
        self.rbf_gamma = rbf_gamma
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CaliforniaFeatureEngineer":
        df = self._to_dataframe(X)
        coords = df[["Latitude", "Longitude"]].to_numpy(dtype=np.float64)
        self.kmeans_ = KMeans(
            n_clusters=self.n_geo_clusters,
            n_init=10,
            random_state=self.random_state,
        )
        self.kmeans_.fit(coords)
        self.feature_names_out_ = self._build_feature_names()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._to_dataframe(X).copy()
        eps = 1e-6

        # Structural housing ratios (breaks AveRooms / AveBedrms collinearity r = 0.85)
        df["BedroomsRatio"] = df["AveBedrms"] / np.maximum(df["AveRooms"], eps)
        df["RoomsPerPerson"] = df["AveRooms"] / np.maximum(df["AveOccup"], eps)

        # Geographic Haversine distances to economic hubs and Pacific coastline
        lat = df["Latitude"].to_numpy(dtype=np.float64)
        lon = df["Longitude"].to_numpy(dtype=np.float64)
        hub_dists = []
        for col_name, (h_lat, h_lon) in CALIFORNIA_HUBS.items():
            d = haversine_km(lat, lon, h_lat, h_lon)
            df[col_name] = d
            hub_dists.append(d)
        df["MinHubDist"] = np.min(np.vstack(hub_dists), axis=0)
        df["Dist_Coast"] = min_coast_distance_km(lat, lon)

        # Unsupervised K-Means geographic cluster RBF similarities (fitted on train only)
        coords = df[["Latitude", "Longitude"]].to_numpy(dtype=np.float64)
        centers = self.kmeans_.cluster_centers_
        sq_dists = ((coords[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        rbf_feats = np.exp(-self.rbf_gamma * sq_dists)
        for idx in range(self.n_geo_clusters):
            df[f"GeoClusterSim_{idx}"] = rbf_feats[:, idx]

        return df[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)

    def _build_feature_names(self) -> list[str]:
        names = list(RAW_FEATURES) + [
            "BedroomsRatio",
            "RoomsPerPerson",
            *CALIFORNIA_HUBS.keys(),
            "MinHubDist",
            "Dist_Coast",
        ]
        names += [f"GeoClusterSim_{i}" for i in range(self.n_geo_clusters)]
        return names

    @staticmethod
    def _to_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[RAW_FEATURES]
        return pd.DataFrame(X, columns=RAW_FEATURES)


class HeavyTailCleaner(BaseEstimator, TransformerMixin):
    """Leak-free quantile clipping + log1p transform for skewed positive features.

    Designed for linear models, regularized regressions (L1/L2), and Neural Networks (MLP)
    that are sensitive to extreme heavy-tailed outliers (e.g., AveOccup = 1243, AveRooms = 141).
    """

    SKEWED_COLS = [
        "MedInc",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "BedroomsRatio",
        "RoomsPerPerson",
        "Dist_Coast",
        "MinHubDist",
    ]

    def __init__(self, lower_q: float = 0.005, upper_q: float = 0.995) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "HeavyTailCleaner":
        df = pd.DataFrame(X)
        self.columns_ = list(df.columns)
        self.bounds_: dict[str, tuple[float, float]] = {}
        for col in self.SKEWED_COLS:
            if col in df.columns:
                lo = float(df[col].quantile(self.lower_q))
                hi = float(df[col].quantile(self.upper_q))
                self.bounds_[col] = (lo, hi)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X, columns=self.columns_).copy()
        for col, (lo, hi) in self.bounds_.items():
            clipped = np.clip(df[col].to_numpy(dtype=np.float64), lo, hi)
            df[col] = np.log1p(np.maximum(clipped, 0.0))
        return df


# Allow type hint Any without extra import clutter
from typing import Any  # noqa: E402
