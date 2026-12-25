"""Tests for dataset preprocessing, schema harmonization, and temporal splitting."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ml.datasets.downloader import import_manual_dataset
from ml.datasets.preprocessor import resample_to_canonical, temporal_train_val_test_split
from ml.datasets.schema import CANONICAL_FEATURES, MASK_FEATURES


def test_resample_preserves_missing_masks_and_cleans_glitches():
    ts = pd.date_range("2025-01-01 00:00:00", periods=10, freq="5min")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "tds_ppm": [600, 610, 99999, 620, 625, 630, 635, 640, 645, 650],  # 99999 is out of bounds
            "ph": [6.1, 6.2, 6.2, -2.0, 6.3, 6.3, 6.4, 6.4, 6.5, 6.5],  # -2.0 is out of bounds
        }
    )
    canon = resample_to_canonical(df, freq="15min", max_ffill_steps=0)
    assert list(canon.columns) == ["timestamp"] + CANONICAL_FEATURES + MASK_FEATURES
    # Unavailable sensors (ec_ms_cm, air_temp_c, etc.) MUST remain 0.0 and masked 0.0
    assert (canon["has_ec"] == 0.0).all()
    assert (canon["ec_ms_cm"] == 0.0).all()
    assert (canon["has_tds"] == 1.0).all()
    # Glitch 99999 should be excluded from mean
    assert canon["tds_ppm"].max() < 1000.0
    assert canon["ph"].min() >= 0.0


def test_temporal_split_no_leakage():
    ts = pd.date_range("2025-01-01", periods=100, freq="15min")
    df = pd.DataFrame({"timestamp": ts, "tds_ppm": np.arange(100, dtype=float)})
    gap = 16
    train_df, val_df, test_df = temporal_train_val_test_split(df, leakage_gap=gap)
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert pd.to_datetime(train_df["timestamp"].max()) < pd.to_datetime(val_df["timestamp"].min())
    assert pd.to_datetime(val_df["timestamp"].max()) < pd.to_datetime(test_df["timestamp"].min())
    # Verify exact index gap >= leakage_gap
    assert val_df["tds_ppm"].iloc[0] - train_df["tds_ppm"].iloc[-1] >= gap


def test_manual_dataset_import(tmp_path: Path):
    src = tmp_path / "custom.csv"
    src.write_text("dt,tds_val,ph_val\n2025-02-01 00:00:00,700,6.2\n2025-02-01 00:15:00,710,6.3\n", encoding="utf-8")
    dest = tmp_path / "norm.csv"
    out = import_manual_dataset(src, "dt", {"tds_val": "tds_ppm", "ph_val": "ph"}, dest)
    df = pd.read_csv(out)
    assert list(df.columns) == ["timestamp", "tds_ppm", "ph"]
    assert len(df) == 2
