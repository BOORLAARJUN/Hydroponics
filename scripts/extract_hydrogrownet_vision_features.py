"""Sample HydroGrowNet segmented images and export timestamped growth proxy features.

The input ZIPs remain untouched. Sampling is deterministic and caps work per date/camera;
raise --max-images-per-day-camera when a denser visual series is needed.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from PIL import Image, UnidentifiedImageError

from ml.vision.plant_features import extract_plant_image_features

logger = logging.getLogger("hydrogrownet_vision")
IMAGE_CLOCK = re.compile(r"cam(?P<camera>\d+)=(?P<hour>\d{2})-(?P<minute>\d{2})-(?P<second>\d{2})_segment_")


def _select_members(names: List[str], max_per_group: int, seed: int) -> List[str]:
    groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for name in names:
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        parts = name.split("/")
        if len(parts) < 2:
            continue
        date_str = parts[-2]
        match = IMAGE_CLOCK.search(parts[-1])
        if not match:
            continue
        groups[(date_str, match.group("camera"))].append(name)

    selected: List[str] = []
    for key in sorted(groups):
        group = sorted(groups[key])
        if len(group) > max_per_group:
            group_seed = seed + sum(ord(ch) for ch in f"{key[0]}:{key[1]}")
            group = sorted(random.Random(group_seed).sample(group, max_per_group))
        selected.extend(group)
    return selected


def extract_archive(zip_path: Path, max_per_group: int, seed: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as archive:
        selected = _select_members(archive.namelist(), max_per_group, seed)
        logger.info("%s: selected %d image segments", zip_path.name, len(selected))
        for index, member in enumerate(selected, start=1):
            parts = member.split("/")
            date_text = parts[-2]
            match = IMAGE_CLOCK.search(parts[-1])
            if not match:
                continue
            try:
                timestamp = datetime.strptime(
                    f"{date_text} {match.group('hour')}:{match.group('minute')}:{match.group('second')}",
                    "%Y-%m-%d %H:%M:%S",
                )
                with archive.open(member) as image_stream:
                    with Image.open(image_stream) as image:
                        features = extract_plant_image_features(image)
            except (ValueError, OSError, UnidentifiedImageError):
                continue
            rows.append({
                "timestamp": timestamp,
                "archive": zip_path.stem,
                "camera": int(match.group("camera")),
                **features,
            })
            if index % 1000 == 0:
                logger.info("%s: processed %d/%d selected images", zip_path.name, index, len(selected))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/HydroGrowNet of Batavia Dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/derived/hydrogrownet_image_features.csv"))
    parser.add_argument("--max-images-per-day-camera", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    archives = sorted(args.raw_dir.glob("Month*.zip"))
    if not archives:
        raise FileNotFoundError(f"No HydroGrowNet Month*.zip archives found under {args.raw_dir}")
    rows: List[Dict[str, Any]] = []
    for index, zip_path in enumerate(archives):
        rows.extend(extract_archive(zip_path, args.max_images_per_day_camera, args.seed + index))
    if not rows:
        raise ValueError("No timestamped image segments could be decoded")

    images = pd.DataFrame(rows)
    images["timestamp"] = pd.to_datetime(images["timestamp"]).dt.floor("15min")
    grouped = images.groupby(["archive", "timestamp"], as_index=False).agg(
        plant_green_fraction=("plant_green_fraction", "mean"),
        plant_foreground_fraction=("plant_foreground_fraction", "mean"),
        plant_green_ratio=("plant_green_ratio", "mean"),
        plant_bbox_fraction=("plant_bbox_fraction", "mean"),
        plant_image_count=("foreground_pixels", "count"),
        camera_count=("camera", "nunique"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grouped.sort_values(["archive", "timestamp"]).to_csv(args.output, index=False)
    summary = {
        "source_archives": [str(path) for path in archives],
        "sampling_cap_per_day_camera": args.max_images_per_day_camera,
        "image_segments_processed": len(images),
        "feature_rows": len(grouped),
        "feature_columns": list(grouped.columns),
        "warning": "Pixel metrics are relative growth proxies from segmented images; no physical leaf area or verified growth-stage labels are inferred.",
        "output_csv": str(args.output),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote %s (%d rows)", args.output, len(grouped))


if __name__ == "__main__":
    main()
