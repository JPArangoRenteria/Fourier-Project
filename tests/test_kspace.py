import numpy as np
import pytest

from kspace_playground import (
    to_kspace, from_kspace, radial_mask, apply_mask, gaussian_lowpass,
    undersample, add_spikes, add_kspace_noise, load_sample, psnr, ssim,
)
from kspace_playground import denoise


@pytest.fixture(scope="module")
def img():
    return load_sample("phantom", 128)[0]


def test_roundtrip_is_lossless(img):
    assert np.allclose(from_kspace(to_kspace(img)), img, atol=1e-10)


def test_parseval_energy_preserved(img):
    k = to_kspace(img)
    assert np.isclose((img ** 2).sum(), (np.abs(k) ** 2).sum() / img.size)


def test_lowpass_plus_highpass_reconstructs(img):
    k = to_kspace(img)
    lo = apply_mask(k, radial_mask(img.shape, 0.3, "low"))
    hi = apply_mask(k, radial_mask(img.shape, 0.3, "high"))
    assert np.allclose(lo + hi, k)


def test_lowpass_blurs_more_as_cutoff_drops(img):
    k = to_kspace(img)
    scores = [ssim(img, from_kspace(apply_mask(k, radial_mask(img.shape, c)))) for c in (0.6, 0.3, 0.1)]
    assert scores[0] > scores[1] > scores[2]


def test_gaussian_filter_equals_spatial_convolution_property(img):
    """Gaussian in k-space is smooth (no hard-cutoff ringing): output stays within input range."""
    k = to_kspace(img) * gaussian_lowpass(img.shape, 0.2)
    out = from_kspace(k)
    assert out.max() <= img.max() * 1.01


def test_undersample_keeps_about_one_over_acceleration(img):
    k = to_kspace(img)
    _, mask = undersample(k, acceleration=4)
    frac = mask[:, 0].mean()
    assert abs(frac - 0.25) < 0.02
    # centre lines are always kept
    assert mask[img.shape[0] // 2].all()


def test_more_acceleration_lowers_psnr(img):
    # PSNR falls monotonically with acceleration. (SSIM does not on this sampling
    # pattern: few random lines leave a clean blur, many leave incoherent aliasing.)
    k = to_kspace(img)
    p = [psnr(img, from_kspace(undersample(k, a)[0])) for a in (2, 4, 8, 16)]
    assert p[0] > p[1] > p[2] > p[3]


def test_undersampling_preserves_mean_brightness(img):
    ku, _ = undersample(to_kspace(img), 8)
    assert np.isclose(from_kspace(ku).mean(), img.mean(), rtol=0.15)


def test_spike_creates_stripes_not_local_damage(img):
    k = to_kspace(img)
    out = from_kspace(add_spikes(k, 1, 5.0))
    diff = np.abs(out - from_kspace(k))
    # a single k-space point changes pixels everywhere in the image
    assert (diff > 1e-6).mean() > 0.9


def test_denoisers_improve_psnr(img):
    noisy = denoise.add_noise(img, 0.08)
    base = psnr(img, noisy)
    for name, fn in denoise.DENOISERS.items():
        assert psnr(img, fn(noisy)) > base, name


def test_kspace_noise_sigma_is_image_domain_sigma(img):
    k = to_kspace(img)
    noisy = np.fft.ifft2(np.fft.ifftshift(add_kspace_noise(k, 0.05)))
    clean = np.fft.ifft2(np.fft.ifftshift(k))
    assert np.isclose(np.std(noisy.real - clean.real), 0.05, rtol=0.1)
