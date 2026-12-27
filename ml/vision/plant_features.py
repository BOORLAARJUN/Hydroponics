"""Deterministic image metrics for plant coverage and green fraction.

These metrics are growth proxies, not calibrated leaf area or a supervised growth-stage
classifier. Dataset images are already segmented, while user photos may include background;
foreground fraction should therefore be compared cautiously across the two sources.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from PIL import Image


def extract_plant_image_features(image: Image.Image, max_side: int = 256) -> Dict[str, Any]:
    """Return robust low-resolution pixel metrics from a segmented image or user photo."""
    rgb = image.convert("RGB")
    rgb.thumbnail((max_side, max_side))
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.size == 0:
        raise ValueError("Image has no pixel data")

    pixels = arr.astype(np.int16)
    channel_max = pixels.max(axis=2)
    channel_min = pixels.min(axis=2)
    saturation_delta = channel_max - channel_min
    foreground = (channel_max > 18) & ((saturation_delta > 14) | (channel_max > 75))
    red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    green_mask = foreground & (green > red * 1.08) & (green > blue * 0.92) & (green > 35)
    n_pixels = int(foreground.size)
    n_fg = int(foreground.sum())
    n_green = int(green_mask.sum())

    if n_fg:
        ys, xs = np.nonzero(foreground)
        bbox_fraction = float(((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / n_pixels)
    else:
        bbox_fraction = 0.0

    return {
        "plant_green_fraction": round(n_green / max(1, n_pixels), 6),
        "plant_foreground_fraction": round(n_fg / max(1, n_pixels), 6),
        "plant_green_ratio": round(n_green / max(1, n_fg), 6),
        "plant_bbox_fraction": round(bbox_fraction, 6),
        "image_width": int(image.width),
        "image_height": int(image.height),
        "foreground_pixels": n_fg,
        "green_pixels": n_green,
    }
