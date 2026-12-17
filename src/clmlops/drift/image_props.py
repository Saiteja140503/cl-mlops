"""Layer 1: interpretable image property statistics."""

from __future__ import annotations

from pathlib import Path

import cv2


def image_properties(paths: list[Path]) -> dict[str, list[float]]:
    """Extract per-image brightness, contrast, sharpness, saturation, height, and aspect ratio."""
    feats: dict[str, list[float]] = {
        k: [] for k in ["brightness", "contrast", "sharpness", "saturation", "height", "aspect"]
    }
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        feats["brightness"].append(float(gray.mean()))
        feats["contrast"].append(float(gray.std()))
        feats["sharpness"].append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        feats["saturation"].append(float(hsv[..., 1].mean()))
        feats["height"].append(float(img.shape[0]))
        feats["aspect"].append(float(img.shape[1] / max(1, img.shape[0])))
    return feats
