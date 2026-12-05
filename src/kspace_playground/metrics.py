from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _norm(a: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=float), 0, 1)


def psnr(ref: np.ndarray, test: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(_norm(ref), _norm(test), data_range=1.0))


def ssim(ref: np.ndarray, test: np.ndarray) -> float:
    return float(structural_similarity(_norm(ref), _norm(test), data_range=1.0))
