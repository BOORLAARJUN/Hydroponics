"""Consistent feature preprocessing, scaling, and sequence generation across federated clients."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.datasets.schema import (
    CANONICAL_FEATURES,
    FEATURE_TO_MASK,
    MASK_FEATURES,
    TARGET_FEATURES,
    TARGET_MASKS,
)

# Physically grounded default mean/std in case no global stats have been computed yet
DEFAULT_MEANS: Dict[str, float] = {
    "tds_ppm": 600.0,
    "ph": 6.5,
    "ec_ms_cm": 1.5,
    "water_temp_c": 23.0,
    "air_temp_c": 24.0,
    "humidity_pct": 60.0,
    "light_lux": 10000.0,
    "co2_ppm": 450.0,
    "plant_green_fraction": 0.20,
    "plant_foreground_fraction": 0.30,
}

DEFAULT_STDS: Dict[str, float] = {
    "tds_ppm": 300.0,
    "ph": 1.0,
    "ec_ms_cm": 0.8,
    "water_temp_c": 4.0,
    "air_temp_c": 5.0,
    "humidity_pct": 15.0,
    "light_lux": 10000.0,
    "co2_ppm": 150.0,
    "plant_green_fraction": 0.20,
    "plant_foreground_fraction": 0.25,
}


@dataclass
class FeaturePreprocessor:
    """Deterministic, serializable preprocessor shared across all federated clients."""

    feature_order: List[str]
    mask_order: List[str]
    target_order: List[str]
    means: Dict[str, float]
    stds: Dict[str, float]
    window_size: int = 12
    forecast_horizon: int = 4

    @classmethod
    def default(cls, window_size: int = 12, forecast_horizon: int = 4) -> "FeaturePreprocessor":
        return cls(
            feature_order=list(CANONICAL_FEATURES),
            mask_order=list(MASK_FEATURES),
            target_order=list(TARGET_FEATURES),
            means=dict(DEFAULT_MEANS),
            stds=dict(DEFAULT_STDS),
            window_size=window_size,
            forecast_horizon=forecast_horizon,
        )

    def transform_inputs(self, df: pd.DataFrame) -> np.ndarray:
        """Transform observations into normalized values plus explicit availability masks."""
        feats = np.zeros((len(df), len(self.feature_order)), dtype=np.float32)
        masks = np.zeros((len(df), len(self.mask_order)), dtype=np.float32)

        for i, col in enumerate(self.feature_order):
            m_col = FEATURE_TO_MASK[col]
            m = df[m_col].to_numpy(dtype=np.float32) if m_col in df.columns else np.zeros(len(df), dtype=np.float32)
            v = df[col].to_numpy(dtype=np.float32) if col in df.columns else np.zeros(len(df), dtype=np.float32)
            norm = (v - self.means[col]) / max(self.stds[col], 1e-6)
            # Keep unobserved entries strictly 0.0 so they do not inject spurious signal
            feats[:, i] = np.where(m > 0.5, norm, 0.0)
            masks[:, i] = m

        return np.concatenate([feats, masks], axis=1)

    def transform_targets(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Extract normalized targets (T, 3) and availability masks (T, 3)."""
        y = np.zeros((len(df), len(self.target_order)), dtype=np.float32)
        y_mask = np.zeros((len(df), len(self.target_order)), dtype=np.float32)

        for i, (t_col, m_col) in enumerate(zip(self.target_order, TARGET_MASKS)):
            m = df[m_col].to_numpy(dtype=np.float32) if m_col in df.columns else np.zeros(len(df), dtype=np.float32)
            v = df[t_col].to_numpy(dtype=np.float32) if t_col in df.columns else np.zeros(len(df), dtype=np.float32)
            norm = (v - self.means[t_col]) / max(self.stds[t_col], 1e-6)
            y[:, i] = np.where(m > 0.5, norm, 0.0)
            y_mask[:, i] = m

        return y, y_mask

    def inverse_transform_targets(self, y_norm: np.ndarray) -> np.ndarray:
        """Convert normalized target predictions (..., 3) back to physical units."""
        out = np.empty_like(y_norm, dtype=np.float32)
        for i, t_col in enumerate(self.target_order):
            out[..., i] = y_norm[..., i] * max(self.stds[t_col], 1e-6) + self.means[t_col]
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeaturePreprocessor":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


def compute_global_scaler_stats(
    train_csv_paths: List[Path],
    window_size: int = 12,
    forecast_horizon: int = 4,
) -> FeaturePreprocessor:
    """Compute aggregate mean/std across client training sets without sharing raw rows centrally.

    Uses sufficient statistics (count, sum, sum_sq) per client so raw records remain local.
    """
    counts = {c: 0 for c in CANONICAL_FEATURES}
    sums = {c: 0.0 for c in CANONICAL_FEATURES}
    sum_sqs = {c: 0.0 for c in CANONICAL_FEATURES}

    for p in train_csv_paths:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for col in CANONICAL_FEATURES:
            m_col = FEATURE_TO_MASK[col]
            if col in df.columns and m_col in df.columns:
                obs = df.loc[df[m_col] > 0.5, col].to_numpy(dtype=np.float64)
                if len(obs) > 0:
                    counts[col] += len(obs)
                    sums[col] += float(obs.sum())
                    sum_sqs[col] += float((obs ** 2).sum())

    means = dict(DEFAULT_MEANS)
    stds = dict(DEFAULT_STDS)
    for col in CANONICAL_FEATURES:
        n = counts[col]
        if n >= 10:
            mean = sums[col] / n
            var = max((sum_sqs[col] / n) - (mean ** 2), 1e-4)
            means[col] = float(mean)
            stds[col] = float(np.sqrt(var))

    return FeaturePreprocessor(
        feature_order=list(CANONICAL_FEATURES),
        mask_order=list(MASK_FEATURES),
        target_order=list(TARGET_FEATURES),
        means=means,
        stds=stds,
        window_size=window_size,
        forecast_horizon=forecast_horizon,
    )


def build_sequences(
    df: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
    window_size: Optional[int] = None,
    horizon: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding-window (X, y, y_mask) arrays from a canonical client DataFrame."""
    w = window_size or preprocessor.window_size
    h = horizon or preprocessor.forecast_horizon

    X_all = preprocessor.transform_inputs(df)
    y_all, mask_all = preprocessor.transform_targets(df)

    total = len(df)
    if total < w + h:
        return (
            np.empty((0, w, X_all.shape[1]), dtype=np.float32),
            np.empty((0, h, len(TARGET_FEATURES)), dtype=np.float32),
            np.empty((0, h, len(TARGET_FEATURES)), dtype=np.float32),
        )

    xs, ys, ms = [], [], []
    for i in range(total - w - h + 1):
        y_m = mask_all[i + w : i + w + h]
        # Skip windows that have zero observed targets in the forecast horizon
        if y_m.sum() == 0:
            continue
        xs.append(X_all[i : i + w])
        ys.append(y_all[i + w : i + w + h])
        ms.append(y_m)

    if not xs:
        return (
            np.empty((0, w, X_all.shape[1]), dtype=np.float32),
            np.empty((0, h, len(TARGET_FEATURES)), dtype=np.float32),
            np.empty((0, h, len(TARGET_FEATURES)), dtype=np.float32),
        )

    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        np.stack(ms).astype(np.float32),
    )
