"""One place that maps a named operation + one slider value to (modified k-space, reconstruction).

Shared by the Gradio app, the figure script and the tests so they can never drift apart.
"""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.transform import resize

from . import kspace as ks

# name -> (slider label, min, max, step, default, one-line explanation)
OPERATIONS: dict[str, tuple[str, float, float, float, float, str]] = {
    "Low-pass (keep centre of k-space)": (
        "Cutoff radius (fraction of Nyquist)", 0.02, 1.0, 0.01, 0.25,
        "The centre of k-space holds overall contrast and brightness. Drop the outside and the image blurs."),
    "High-pass (keep only the outside)": (
        "Cutoff radius (fraction of Nyquist)", 0.0, 0.6, 0.01, 0.08,
        "The outer k-space holds fine detail. Drop the centre and only edges survive."),
    "Gaussian low-pass (smooth filter)": (
        "Sigma (fraction of Nyquist)", 0.05, 1.0, 0.01, 0.2,
        "Multiplying k-space by a Gaussian equals convolving the image with one (convolution theorem). No hard-cutoff ringing."),
    "Undersample (accelerated MRI)": (
        "Acceleration factor (x)", 1, 16, 1, 4,
        "Scan only ~1/x of the phase-encode lines. The skipped lines show up as aliasing artifacts."),
    "Spike artifact": (
        "Number of spikes", 1, 10, 1, 1,
        "A single bad point in k-space becomes a stripe pattern across the whole image (the 'herringbone' artifact)."),
    "Noise in k-space": (
        "Noise sigma (image-domain, fraction of intensity range)", 0.0, 0.3, 0.005, 0.05,
        "Scanners measure noise in k-space, so it spreads across the whole image after the inverse FFT."),
}


def prepare_image(arr: np.ndarray, size: int = 256) -> np.ndarray:
    """Any uploaded image -> square grayscale float in [0, 1]."""
    a = np.asarray(arr, dtype=float)
    if a.ndim == 3:
        a = rgb2gray(a[..., :3] / (255.0 if a.max() > 1.0 else 1.0))
    a = resize(a, (size, size), anti_aliasing=True)
    return (a - a.min()) / (np.ptp(a) + 1e-12)


def run_operation(img: np.ndarray, op: str, value: float, seed: int = 0):
    """Return (k_after, reconstruction). `img` is a 2D float image in [0, 1]."""
    k = ks.to_kspace(img)
    if op.startswith("Low-pass"):
        k2 = ks.apply_mask(k, ks.radial_mask(img.shape, value, "low"))
    elif op.startswith("High-pass"):
        k2 = ks.apply_mask(k, ks.radial_mask(img.shape, value, "high"))
    elif op.startswith("Gaussian"):
        k2 = k * ks.gaussian_lowpass(img.shape, max(value, 1e-3))
    elif op.startswith("Undersample"):
        k2, _ = ks.undersample(k, int(value), seed=seed)
    elif op.startswith("Spike"):
        k2 = ks.add_spikes(k, int(value), seed=seed)
    elif op.startswith("Noise"):
        k2 = ks.add_kspace_noise(k, value, seed=seed)
    else:
        raise ValueError(f"unknown operation: {op}")
    return k2, ks.from_kspace(k2)


def to_uint8(a: np.ndarray) -> np.ndarray:
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)
