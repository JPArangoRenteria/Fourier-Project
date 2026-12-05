"""Regenerate the README figures:  python make_figures.py [--image path/to/slice.png]

Without --image it uses load_sample('auto'): the scikit-image brain MRI when it can be
downloaded, otherwise the bundled Shepp-Logan phantom.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from kspace_playground import denoise, load_sample, log_magnitude, psnr, ssim, to_kspace  # noqa: E402
from kspace_playground.ops import prepare_image, run_operation, to_uint8  # noqa: E402

OUT = Path(__file__).parent / "assets"
OUT.mkdir(exist_ok=True)


def hero(img):
    cases = [("Original", None, 0), ("Low-pass\n(cutoff 0.15)", "Low-pass (keep centre of k-space)", 0.15),
             ("High-pass\n(cutoff 0.08)", "High-pass (keep only the outside)", 0.08),
             ("Undersampled\n(4x)", "Undersample (accelerated MRI)", 4),
             ("Spike\nartifact", "Spike artifact", 1),
             ("k-space noise\n(sigma 0.05)", "Noise in k-space", 0.05)]
    fig, ax = plt.subplots(2, len(cases), figsize=(2.6 * len(cases), 5.7))
    for c, (title, op, val) in enumerate(cases):
        if op is None:
            k2, rec = to_kspace(img), img
            sub = ""
        else:
            k2, rec = run_operation(img, op, val)
            sub = f"\nPSNR {psnr(img, rec):.1f} dB | SSIM {ssim(img, rec):.2f}"
        ax[0, c].imshow(np.clip(rec, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax[0, c].set_title(title + sub, fontsize=9)
        ax[1, c].imshow(log_magnitude(k2), cmap="magma")
        for r in (0, 1):
            ax[r, c].axis("off")
    ax[0, 0].text(-0.02, 0.5, "Image", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
    ax[1, 0].text(-0.02, 0.5, "k-space (log)", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "hero.png", dpi=130)
    plt.close(fig)


def denoise_fig(img, sigma=0.08):
    noisy = denoise.add_noise(img, sigma)
    panels = [("Original", img), (f"Noisy\n{psnr(img, noisy):.1f} dB", noisy)]
    panels += [(f"{n}\n{psnr(img, f(noisy)):.1f} dB", f(noisy)) for n, f in denoise.DENOISERS.items()]
    fig, ax = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.9))
    for a, (t, im) in zip(ax, panels):
        a.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
        a.set_title(t, fontsize=8)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "denoise.png", dpi=130)
    plt.close(fig)


def sweep_gif(img):
    op = "Low-pass (keep centre of k-space)"
    cutoffs = list(np.linspace(0.02, 0.6, 24)) + [1.0] * 4
    frames = []
    for c in cutoffs:
        k2, rec = run_operation(img, op, float(c))
        tile = np.hstack([to_uint8(log_magnitude(k2)), to_uint8(rec)])
        im = Image.fromarray(tile).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 16], fill=(0, 0, 0))
        d.text((4, 2), f"k-space (cutoff {c:.2f})", fill=(255, 255, 255))
        d.text((im.width // 2 + 4, 2), f"reconstruction  PSNR {psnr(img, rec):.1f} dB", fill=(255, 255, 255))
        frames.append(np.asarray(im))
    imageio.mimsave(OUT / "lowpass_sweep.gif", frames, duration=0.12, loop=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="optional grayscale/RGB image to use instead of the sample")
    args = ap.parse_args()
    if args.image:
        image, name = prepare_image(np.asarray(Image.open(args.image))), "custom"
    else:
        image, name = load_sample("auto", 256)
    print("using:", name)
    hero(image)
    denoise_fig(image)
    sweep_gif(image)
    print("wrote", sorted(p.name for p in OUT.iterdir()))
