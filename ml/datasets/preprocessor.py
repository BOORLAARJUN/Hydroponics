"""Dataset parsing, cleaning, harmonization, resampling, and chronological partitioning."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.datasets.schema import (
    CANONICAL_FEATURES,
    DATASET_REGISTRY,
    FEATURE_TO_MASK,
    MASK_FEATURES,
    VALID_BOUNDS,
)

logger = logging.getLogger(__name__)


def _clean_and_bound(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric columns and replace out-of-bounds sensor glitches with NaN."""
    for col in CANONICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            low, high = VALID_BOUNDS[col]
            df.loc[(df[col] < low) | (df[col] > high), col] = np.nan
    return df


def resample_to_canonical(
    df: pd.DataFrame,
    freq: str = "15min",
    max_ffill_steps: int = 2,
) -> pd.DataFrame:
    """Normalize irregular timestamps to a uniform frequency and build canonical schema + masks.

    Missing sensors in a dataset remain 0.0 in value and 0.0 in their `has_*` mask.
    Bounded forward-fill (`max_ffill_steps`) is applied ONLY to sensors that actually
    have observations in the dataset, preventing fabrication across long outages.
    """
    if df.empty:
        raise ValueError("Cannot resample empty DataFrame")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last")
    df = _clean_and_bound(df)

    # Ensure all canonical columns exist
    for col in CANONICAL_FEATURES:
        if col not in df.columns:
            df[col] = np.nan

    df = df.set_index("timestamp")
    resampled = df[CANONICAL_FEATURES].resample(freq).mean()

    # Build availability masks before filling
    out = pd.DataFrame(index=resampled.index)
    for col in CANONICAL_FEATURES:
        mask_col = FEATURE_TO_MASK[col]
        has_any = resampled[col].notna().any()
        if has_any and max_ffill_steps > 0:
            filled = resampled[col].ffill(limit=max_ffill_steps)
        else:
            filled = resampled[col]
        observed = filled.notna().astype(np.float32)
        out[col] = filled.fillna(0.0).astype(np.float32)
        out[mask_col] = observed

    out = out.reset_index().rename(columns={"index": "timestamp"})
    out = out[["timestamp"] + CANONICAL_FEATURES + MASK_FEATURES]
    # Drop leading/trailing rows where NO sensor was observed at all
    any_obs = out[MASK_FEATURES].sum(axis=1) > 0
    out = out.loc[any_obs].reset_index(drop=True)
    return out


def parse_aquaponic_lettuce(csv_path: Path) -> pd.DataFrame:
    """Parse Mendeley 447dppnf9h (Water Quality Parameters for Lettuce Aquaponic System)."""
    df = pd.read_csv(csv_path)
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df["created_date"], errors="coerce"),
            "tds_ppm": pd.to_numeric(df["TDS"], errors="coerce"),
            "ph": pd.to_numeric(df["water_pH"], errors="coerce"),
            "water_temp_c": pd.to_numeric(df["water_temp"], errors="coerce"),
        }
    )
    return out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def parse_hydroponic_tds(xlsx_path: Path) -> pd.DataFrame:
    """Parse Mendeley kjkpy2zv7m (Hydroponic Lettuce TDS Time-Series Dataset)."""
    df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df["Datetime"], errors="coerce"),
            "tds_ppm": pd.to_numeric(df["TDS"], errors="coerce"),
        }
    )
    return out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def _parse_hydrogrownet_date(val: Any) -> Optional[pd.Timestamp]:
    if pd.isna(val):
        return None
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val
    if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
        ts = pd.Timestamp(val)
        return None if pd.isna(ts) else ts
    ts = pd.to_datetime(str(val).strip(), dayfirst=True, errors="coerce")
    return None if pd.isna(ts) else ts


def _parse_hydrogrownet_experiment(xlsx_path: Path) -> pd.DataFrame:
    """Parse one HydroGrowNet experiment workbook (hourly air + twice-daily portable water)."""
    # 1. Hourly air telemetry from 'Water quality measurments Senso'
    senso = pd.read_excel(xlsx_path, sheet_name="Water quality measurments Senso")
    air_rows: List[Dict[str, Any]] = []
    for idx in range(1, len(senso)):
        d_val = senso.iloc[idx, 6]
        t_val = senso.iloc[idx, 7]
        rh = senso.iloc[idx, 8]
        air_t = senso.iloc[idx, 9]
        co2 = senso.iloc[idx, 10]
        dt_date = _parse_hydrogrownet_date(d_val)
        if dt_date is None or pd.isna(t_val):
            continue
        ts = pd.to_datetime(f"{dt_date.strftime('%Y-%m-%d')} {str(t_val).strip()}", errors="coerce")
        if pd.isna(ts):
            continue
        air_rows.append(
            {
                "timestamp": ts,
                "humidity_pct": pd.to_numeric(rh, errors="coerce"),
                "air_temp_c": pd.to_numeric(air_t, errors="coerce"),
                "co2_ppm": pd.to_numeric(co2, errors="coerce"),
            }
        )
    air_df = pd.DataFrame(air_rows)

    # 2. Twice-daily portable measurements (10:00 and 14:00) across 6 replicates
    port = pd.read_excel(xlsx_path, sheet_name="Water quality parametersPortabl")
    port_rows: List[Dict[str, Any]] = []
    # Replicate column blocks: 10:00 at cols 1..24 (6 reps x 4 cols), air at 26..28
    # 14:00 at cols 29..52 (6 reps x 4 cols), air at 53..55
    for idx in range(2, len(port)):
        dt_date = _parse_hydrogrownet_date(port.iloc[idx, 0])
        if dt_date is None:
            continue
        for hour_str, rep_start, air_start in [("10:00:00", 1, 26), ("14:00:00", 29, 53)]:
            ts = pd.to_datetime(f"{dt_date.strftime('%Y-%m-%d')} {hour_str}", errors="coerce")
            if pd.isna(ts):
                continue
            phs, ecs, tdss, wts = [], [], [], []
            for r in range(6):
                c0 = rep_start + r * 4
                ph_v = pd.to_numeric(port.iloc[idx, c0], errors="coerce")
                ec_v = pd.to_numeric(port.iloc[idx, c0 + 1], errors="coerce")
                tds_v = pd.to_numeric(port.iloc[idx, c0 + 2], errors="coerce")
                wt_v = pd.to_numeric(port.iloc[idx, c0 + 3], errors="coerce")
                if pd.notna(ph_v):
                    phs.append(float(ph_v))
                if pd.notna(ec_v):
                    ecs.append(float(ec_v))
                if pd.notna(tds_v):
                    # HydroGrowNet records TDS in ppt (g/L), e.g. 1.0 ppt = 1000 ppm
                    tdss.append(float(tds_v) * 1000.0 if float(tds_v) < 10.0 else float(tds_v))
                if pd.notna(wt_v):
                    wts.append(float(wt_v))

            lux_v = pd.to_numeric(port.iloc[idx, air_start], errors="coerce")
            if phs or ecs or tdss or wts or pd.notna(lux_v):
                port_rows.append(
                    {
                        "timestamp": ts,
                        "ph": float(np.mean(phs)) if phs else np.nan,
                        "ec_ms_cm": float(np.mean(ecs)) if ecs else np.nan,
                        "tds_ppm": float(np.mean(tdss)) if tdss else np.nan,
                        "water_temp_c": float(np.mean(wts)) if wts else np.nan,
                        "light_lux": float(lux_v) if pd.notna(lux_v) else np.nan,
                    }
                )
    port_df = pd.DataFrame(port_rows)

    if air_df.empty and port_df.empty:
        return pd.DataFrame(columns=["timestamp"])
    if air_df.empty:
        return port_df
    if port_df.empty:
        return air_df
    merged = pd.merge(air_df, port_df, on="timestamp", how="outer")
    return merged.sort_values("timestamp").reset_index(drop=True)


def parse_hydrogrownet(extract_dir: Path) -> pd.DataFrame:
    """Parse all three HydroGrowNet Batavia lettuce experiments."""
    frames: List[pd.DataFrame] = []
    for xlsx_path in sorted(extract_dir.glob("*.xlsx")):
        frames.append(_parse_hydrogrownet_experiment(xlsx_path))
    if not frames:
        raise FileNotFoundError(f"No .xlsx files found in {extract_dir}")
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values("timestamp").reset_index(drop=True)


def join_hydrogrownet_vision_features(sensor_df: pd.DataFrame, image_features_path: Path) -> pd.DataFrame:
    """Join sampled image growth proxies to sensor rows by nearest timestamp.

    Joins only within 30 minutes and never fills image features across longer gaps.
    The aggregate represents a camera/segment sample, not a persistent plant identity.
    """
    if not image_features_path.is_file():
        return sensor_df
    image_df = pd.read_csv(image_features_path, parse_dates=["timestamp"])
    if image_df.empty:
        return sensor_df
    image_df = image_df.sort_values("timestamp")
    sensor_df = sensor_df.copy()
    sensor_df["timestamp"] = pd.to_datetime(sensor_df["timestamp"], errors="coerce")
    sensor_df = sensor_df.dropna(subset=["timestamp"]).sort_values("timestamp")
    cols = ["timestamp", "plant_green_fraction", "plant_foreground_fraction"]
    vision = image_df[cols].dropna(subset=["timestamp"]).sort_values("timestamp")
    joined = pd.merge_asof(
        sensor_df,
        vision,
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta("30min"),
    )
    return joined


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    leakage_gap: int = 16,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically ordered DataFrame into train/val/test without temporal leakage.

    Inserts a gap of `leakage_gap` rows between splits so sliding windows never overlap.
    """
    n = len(df)
    if n < (leakage_gap * 2 + 30):
        raise ValueError(f"Dataset too small ({n} rows) for leakage-free split with gap={leakage_gap}")

    available = n - 2 * leakage_gap
    train_end = max(1, int(available * train_ratio))
    val_start = train_end + leakage_gap
    val_end = val_start + max(1, int(available * val_ratio))
    test_start = val_end + leakage_gap

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[val_start:val_end].reset_index(drop=True)
    test_df = df.iloc[test_start:].reset_index(drop=True)
    return train_df, val_df, test_df


def prepare_client_partitions(
    raw_dir: Path,
    clients_dir: Path,
    freq: str = "15min",
    window_size: int = 12,
    forecast_horizon: int = 4,
) -> Dict[str, Dict[str, Any]]:
    """Preprocess the 3 public datasets into 3 simulated dataset-level clients.

    Clients:
        1. client_aquaponic: Aquaponic Lettuce (447dppnf9h)
        2. client_hydroponic_tds: Hydroponic Lettuce TDS (kjkpy2zv7m)
        3. client_hydrogrownet: HydroGrowNet Batavia Lettuce (g6cm3v3wdp)
    """
    clients_dir.mkdir(parents=True, exist_ok=True)
    gap = window_size + forecast_horizon

    # 1. Aquaponic Lettuce -> one dataset-level client
    aqua_raw = parse_aquaponic_lettuce(raw_dir / DATASET_REGISTRY["aquaponic_lettuce"].local_filename)
    aqua_canon = resample_to_canonical(aqua_raw, freq=freq, max_ffill_steps=2)

    # 2. Hydroponic TDS -> 1 client
    tds_raw = parse_hydroponic_tds(raw_dir / DATASET_REGISTRY["hydroponic_tds"].local_filename)
    tds_canon = resample_to_canonical(tds_raw, freq=freq, max_ffill_steps=1)

    # 3. HydroGrowNet -> 1 client (1h air + twice-daily water; bounded ffill up to 4 steps = 1h)
    hgn_raw = parse_hydrogrownet(raw_dir / "hydrogrownet")
    vision_path = raw_dir.parent / "derived" / "hydrogrownet_image_features.csv"
    hgn_raw = join_hydrogrownet_vision_features(hgn_raw, vision_path)
    hgn_canon = resample_to_canonical(hgn_raw, freq=freq, max_ffill_steps=4)

    client_specs = [
        ("client_aquaponic", "Simulated Aquaponic NFT Dataset Client", "aquaponic_lettuce", "Lettuce (Aquaponic)", aqua_canon),
        ("client_hydroponic_tds", "Simulated Hydroponic Lettuce Unit C", "hydroponic_tds", "Lettuce (Hydroponic)", tds_canon),
        ("client_hydrogrownet", "Simulated Batavia NFT Unit D", "hydrogrownet", "Batavia Lettuce (NFT)", hgn_canon),
    ]

    # Keep historical partitions on disk for reproducibility, but exclude the
    # former aquaponic A/B split from all future global training runs.
    for retired_id in ("client_aquaponic_a", "client_aquaponic_b"):
        retired_meta_path = clients_dir / retired_id / "metadata.json"
        if retired_meta_path.is_file():
            retired_meta = json.loads(retired_meta_path.read_text(encoding="utf-8"))
            retired_meta["federated_active"] = False
            retired_meta_path.write_text(json.dumps(retired_meta, indent=2), encoding="utf-8")

    summary: Dict[str, Dict[str, Any]] = {}
    for client_id, display_name, ds_key, crop_type, df_canon in client_specs:
        c_dir = clients_dir / client_id
        c_dir.mkdir(parents=True, exist_ok=True)

        train_df, val_df, test_df = temporal_train_val_test_split(
            df_canon, train_ratio=0.70, val_ratio=0.15, leakage_gap=gap
        )
        train_df.to_csv(c_dir / "train.csv", index=False)
        val_df.to_csv(c_dir / "val.csv", index=False)
        test_df.to_csv(c_dir / "test.csv", index=False)

        observed_features = [
            col for col in CANONICAL_FEATURES if df_canon[FEATURE_TO_MASK[col]].sum() > 0
        ]
        meta = {
            "client_id": client_id,
            "display_name": display_name,
            "is_simulated": True,
            "federated_active": True,
            "dataset_key": ds_key,
            "dataset_doi": DATASET_REGISTRY[ds_key].doi,
            "crop_type": crop_type,
            "resample_freq": freq,
            "total_rows": len(df_canon),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "leakage_gap_steps": gap,
            "observed_features": observed_features,
            "vision_features_included": bool(
                client_id == "client_hydrogrownet"
                and "plant_green_fraction" in df_canon
                and float(df_canon["has_plant_green_fraction"].sum()) > 0
            ),
            "start_timestamp": str(df_canon["timestamp"].min()),
            "end_timestamp": str(df_canon["timestamp"].max()),
        }
        (c_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary[client_id] = meta
        logger.info(
            "Prepared %s (%s): train=%d, val=%d, test=%d, features=%s",
            client_id,
            ds_key,
            len(train_df),
            len(val_df),
            len(test_df),
            observed_features,
        )

    return summary
