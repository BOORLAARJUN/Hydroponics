"""Dataset acquisition from Mendeley Data and manual CSV/XLSX import."""

import json
import logging
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ml.datasets.schema import CANONICAL_FEATURES, DATASET_REGISTRY, DatasetProvenance

logger = logging.getLogger(__name__)


def _download_with_urllib_or_curl(url: str, referer: str, dest: Path) -> None:
    """Download file using urllib, falling back to curl if 403/WAF blocks urllib."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Referer": referer,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)
        if dest.exists() and dest.stat().st_size > 0:
            return
    except Exception as exc:
        logger.warning("urllib download failed (%s), trying curl...", exc)

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_bin:
        raise RuntimeError(
            f"Failed to download {url} via urllib and curl is not installed. "
            f"Please download manually from {referer} and place at {dest}."
        )
    res = subprocess.run(
        [
            curl_bin,
            "-fSL",
            "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "-e",
            referer,
            "-o",
            str(dest),
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError(
            f"Dataset download failed (rc={res.returncode}): {res.stderr.strip()}. "
            f"Manual import supported: place file at {dest} or use import_manual_dataset()."
        )


def download_mendeley_dataset(key: str, raw_dir: Path, force: bool = False) -> Path:
    """Download a registered Mendeley Data dataset into raw_dir."""
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset key: {key}. Valid keys: {list(DATASET_REGISTRY)}")

    prov: DatasetProvenance = DATASET_REGISTRY[key]
    dest = raw_dir / prov.local_filename
    if dest.exists() and dest.stat().st_size > 0 and not force:
        logger.info("Dataset '%s' already present at %s", key, dest)
    else:
        api_url = (
            f"https://data.mendeley.com/public-api/datasets/"
            f"{prov.mendeley_id}/files?folder_id=root&version={prov.version}"
        )
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                files = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Unable to reach Mendeley Data API for {key} ({prov.url}): {exc}. "
                f"You can manually download '{prov.target_filename}' and save it as '{dest}'."
            ) from exc

        match = next((f for f in files if f.get("filename") == prov.target_filename), None)
        if not match:
            raise FileNotFoundError(
                f"Target file '{prov.target_filename}' not found in Mendeley dataset {prov.mendeley_id}."
            )
        dl_url = match["content_details"]["download_url"]
        logger.info("Downloading '%s' from Mendeley Data -> %s", prov.name, dest)
        _download_with_urllib_or_curl(dl_url, prov.url, dest)

    if key == "hydrogrownet":
        extract_dir = raw_dir / "hydrogrownet"
        if not extract_dir.exists() or not any(extract_dir.glob("*.xlsx")) or force:
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(extract_dir)
            logger.info("Extracted HydroGrowNet Excel files to %s", extract_dir)
        return extract_dir

    return dest


def download_all_datasets(raw_dir: Path, force: bool = False) -> Dict[str, Path]:
    """Download all registered public datasets. Returns mapping of dataset key -> local path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Path] = {}
    for key in DATASET_REGISTRY:
        results[key] = download_mendeley_dataset(key, raw_dir, force=force)
    return results


def import_manual_dataset(
    source_path: Path,
    timestamp_col: str,
    column_mapping: Dict[str, str],
    dest_csv_path: Path,
) -> Path:
    """Import a user-provided CSV or XLSX file and normalize column names to canonical schema.

    Args:
        source_path: Path to CSV or XLSX file.
        timestamp_col: Name of timestamp column in source file.
        column_mapping: Mapping of {source_column_name: canonical_feature_name}.
        dest_csv_path: Output CSV path with 'timestamp' + canonical feature columns.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Manual dataset file not found: {source_path}")

    if source_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(source_path)
    else:
        df = pd.read_csv(source_path)

    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in {list(df.columns)}")

    invalid_targets = set(column_mapping.values()) - set(CANONICAL_FEATURES)
    if invalid_targets:
        raise ValueError(f"Invalid canonical feature targets: {invalid_targets}")

    selected = [timestamp_col] + [c for c in column_mapping if c in df.columns]
    out_df = df[selected].rename(columns={timestamp_col: "timestamp", **column_mapping})
    out_df["timestamp"] = pd.to_datetime(out_df["timestamp"], errors="coerce")
    out_df = out_df.dropna(subset=["timestamp"]).sort_values("timestamp")

    dest_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(dest_csv_path, index=False)
    logger.info("Imported manual dataset (%d rows) -> %s", len(out_df), dest_csv_path)
    return dest_csv_path
