#!/usr/bin/env python3

from pathlib import Path

import cv2
import numpy as np
import yaml


def load_map(yaml_path: str) -> tuple[np.ndarray, float, float, float]:
    """Load a map YAML and its PGM image; return (img_gray, resolution, origin_x, origin_y)."""
    yp = Path(yaml_path)
    with yp.open() as f:
        meta = yaml.safe_load(f)
    pgm_path = yp.parent / meta["image"]
    img = cv2.imread(str(pgm_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read {pgm_path}")
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    return img, res, ox, oy


def binarize(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    free_mask = (img == 254).astype(np.uint8)
    occ_mask  = (img != 254).astype(np.uint8)   # Both 205 and 0 are inaccessible.
    return free_mask, occ_mask


def w2g(x: float, y: float, ox: float, oy: float, res: float, h: int
        ) -> tuple[int, int]:
   
    col = int((x - ox) / res)
    row = h - 1 - int((y - oy) / res)
    return col, row


def g2w(col: int, row: int, ox: float, oy: float, res: float, h: int
        ) -> tuple[float, float]:
    
    wx = (col + 0.5) * res + ox
    wy = oy + (h - 1 - row + 0.5) * res
    return wx, wy
