"""Compare classic denoisers on a noisy slice. Each takes/returns a 2D float image in [0, 1]."""
from __future__ import annotations

import numpy as np
from scipy import ndimage, signal
from skimage.restoration import denoise_wavelet


def add_noise(img: np.ndarray, sigma: float = 0.08, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Not clipped: clipping at 0 would bias the dark background upward.
    return img + rng.normal(0, sigma, img.shape)


def gaussian(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return ndimage.gaussian_filter(img, sigma)


def median(img: np.ndarray, size: int = 3) -> np.ndarray:
    return ndimage.median_filter(img, size=size)


def mean(img: np.ndarray, size: int = 3) -> np.ndarray:
    return ndimage.uniform_filter(img, size=size)


def wiener(img: np.ndarray, size: int = 5) -> np.ndarray:
    return np.clip(signal.wiener(img, mysize=size), 0, 1)


def wavelet(img: np.ndarray) -> np.ndarray:
    return np.clip(denoise_wavelet(img, wavelet="db4", method="BayesShrink", mode="soft",
                                   rescale_sigma=True), 0, 1)


DENOISERS = {
    "Mean (3x3)": mean,
    "Gaussian": gaussian,
    "Median (3x3)": median,
    "Wiener (5x5)": wiener,
    "Wavelet (db4, BayesShrink)": wavelet,
}
