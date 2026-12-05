"""Core k-space operations. Everything here is plain numpy so it is easy to read and test.

Convention: images are 2D float arrays in [0, 1]. k-space is the *centred* 2D FFT
(low frequencies in the middle), which is how MRI scanners display it.
"""
from __future__ import annotations

import numpy as np
from skimage.transform import resize

# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #

def to_kspace(img: np.ndarray) -> np.ndarray:
    """Image -> centred complex k-space. Uses fft2 (2D), not fft (1D, column-wise)."""
    return np.fft.fftshift(np.fft.fft2(img))


def from_kspace(k: np.ndarray) -> np.ndarray:
    """Centred k-space -> magnitude image (what a scanner shows)."""
    return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))


def log_magnitude(k: np.ndarray) -> np.ndarray:
    """k-space for display. log1p compresses the huge dynamic range; scaled to [0, 1]."""
    m = np.log1p(np.abs(k))
    return (m - m.min()) / (np.ptp(m) + 1e-12)


# --------------------------------------------------------------------------- #
# Masks / filters in the frequency domain
# --------------------------------------------------------------------------- #

def _radius_grid(shape: tuple[int, int]) -> np.ndarray:
    """Normalised distance from the k-space centre: 0 at DC, 1 at the Nyquist edge."""
    ny, nx = shape
    y = (np.arange(ny) - ny // 2) / (ny / 2)
    x = (np.arange(nx) - nx // 2) / (nx / 2)
    return np.sqrt(y[:, None] ** 2 + x[None, :] ** 2)


def radial_mask(shape: tuple[int, int], cutoff: float, mode: str = "low") -> np.ndarray:
    """Hard circular mask. cutoff in (0, 1], relative to Nyquist. mode: 'low' or 'high'."""
    r = _radius_grid(shape)
    keep = r <= cutoff
    return keep if mode == "low" else ~keep


def apply_mask(k: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return k * mask


def gaussian_lowpass(shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Smooth Gaussian low-pass transfer function H(w) = exp(-r^2 / (2 sigma^2)).

    Multiplying k-space by this equals convolving the image with a Gaussian
    (the convolution theorem), and avoids the ringing of a hard cutoff.
    """
    r = _radius_grid(shape)
    return np.exp(-(r ** 2) / (2 * sigma ** 2))


# --------------------------------------------------------------------------- #
# Acquisition effects
# --------------------------------------------------------------------------- #

def undersample(k: np.ndarray, acceleration: int = 4, center_frac: float = 0.08,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian undersampling along phase-encode lines (rows), like accelerated MRI.

    Keeps a fully-sampled block of central lines (low frequencies hold contrast)
    plus randomly chosen outer lines so roughly 1/acceleration of lines remain.
    Returns (undersampled_k, mask).
    """
    ny, nx = k.shape
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(ny / max(1, acceleration))))
    n_center = min(n_keep, max(1, int(round(ny * center_frac))))
    start = ny // 2 - n_center // 2
    centre_idx = np.arange(start, start + n_center)
    others = np.setdiff1d(np.arange(ny), centre_idx)
    n_rand = max(0, n_keep - n_center)
    rand_idx = rng.choice(others, size=min(n_rand, others.size), replace=False)
    lines = np.zeros(ny, dtype=bool)
    lines[centre_idx] = True
    lines[rand_idx] = True
    mask = np.repeat(lines[:, None], nx, axis=1)
    return k * mask, mask


def add_spikes(k: np.ndarray, n_spikes: int = 1, strength: float = 5.0,
               seed: int = 0) -> np.ndarray:
    """Inject bright single-point 'spikes' into k-space (electrical glitches in a real scan).

    One spike in k-space becomes a full-image sinusoidal stripe pattern after the
    inverse FFT: the classic 'herringbone' artifact. `strength` is in units of 3% of the
    image's intensity range, so strength=5 gives stripes of about +/-0.15.
    """
    rng = np.random.default_rng(seed)
    out = k.copy()
    ny, nx = k.shape
    for _ in range(int(n_spikes)):
        i, j = rng.integers(ny // 8, ny - ny // 8), rng.integers(nx // 8, nx - nx // 8)
        out[i, j] += strength * 0.03 * k.size * np.exp(1j * rng.uniform(0, 2 * np.pi))
    return out


def add_kspace_noise(k: np.ndarray, sigma: float = 0.05, seed: int = 0) -> np.ndarray:
    """Complex Gaussian noise added in k-space, with `sigma` = noise std in the *image*
    domain (so 0.05 means about 5% of the intensity range). Real scanners measure noise
    in k-space, so image-domain noise comes out Gaussian, or Rician after taking magnitude.
    """
    rng = np.random.default_rng(seed)
    scale = sigma * np.sqrt(k.size)  # ifft2 divides by N, so std shrinks by sqrt(N)
    noise = rng.normal(0, scale, k.shape) + 1j * rng.normal(0, scale, k.shape)
    return k + noise


# --------------------------------------------------------------------------- #
# Sample data
# --------------------------------------------------------------------------- #

def load_sample(name: str = "auto", size: int = 256) -> tuple[np.ndarray, str]:
    """Return (image in [0,1], name actually used).

    'brain' needs scikit-image's optional data download (needs internet + pooch).
    'auto' tries the brain MRI and falls back to the bundled Shepp-Logan phantom.
    """
    from skimage import data

    img, used = None, "phantom"
    if name in ("auto", "brain"):
        try:
            img, used = np.asarray(data.brain())[5].astype(float), "brain"
        except Exception:
            if name == "brain":
                raise
    if img is None:
        img = data.shepp_logan_phantom().astype(float)
    img = resize(img, (size, size), anti_aliasing=True)
    img = (img - img.min()) / (np.ptp(img) + 1e-12)
    return img, used
