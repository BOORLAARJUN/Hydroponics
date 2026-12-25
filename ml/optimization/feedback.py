"""Feedback error computation and local client training buffer persistence."""

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ml.datasets.schema import CANONICAL_FEATURES, FEATURE_TO_MASK, MASK_FEATURES


def compute_prediction_error(
    predicted: Dict[str, Optional[float]],
    actual: Dict[str, Optional[float]],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute signed and absolute prediction errors for each available target."""
    errors: Dict[str, Dict[str, Optional[float]]] = {}
    for key in ("tds_ppm", "ph", "ec_ms_cm"):
        p = predicted.get(key)
        a = actual.get(key)
        if p is not None and a is not None:
            signed = float(p) - float(a)
            errors[key] = {
                "predicted": round(float(p), 4),
                "actual": round(float(a), 4),
                "signed_error": round(signed, 4),
                "abs_error": round(abs(signed), 4),
            }
        else:
            errors[key] = {
                "predicted": p,
                "actual": a,
                "signed_error": None,
                "abs_error": None,
            }
    return errors


def append_feedback_to_client_buffer(
    client_data_dir: Path,
    timestamp: str,
    actual: Dict[str, Optional[float]],
) -> Path:
    """Append verified actual observations to a client's local feedback_buffer.csv.

    Used during subsequent local personalization and federated learning rounds.
    """
    row: Dict[str, object] = {"timestamp": timestamp}
    for col in CANONICAL_FEATURES:
        m_col = FEATURE_TO_MASK[col]
        val = actual.get(col)
        if val is not None:
            row[col] = float(val)
            row[m_col] = 1.0
        else:
            row[col] = 0.0
            row[m_col] = 0.0

    fb_path = client_data_dir / "feedback_buffer.csv"
    df_new = pd.DataFrame([row], columns=["timestamp"] + CANONICAL_FEATURES + MASK_FEATURES)
    if fb_path.exists():
        df_old = pd.read_csv(fb_path)
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_combined = df_new
    df_combined.to_csv(fb_path, index=False)
    return fb_path
