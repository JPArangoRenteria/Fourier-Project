# k-space playground

**An interactive look at how MRI really works: scanners don't take a picture, they measure the Fourier transform of one.**

Change k-space, watch the image change. Built in Python with `numpy`, `scikit-image` and Gradio.

![k-space operations](assets/hero.png)

![Low-pass sweep](assets/lowpass_sweep.gif)

<!-- TODO: add your live demo link here once deployed, e.g. [Try it in your browser](https://huggingface.co/spaces/<you>/kspace-playground) -->

## Quick start

```bash
git clone https://github.com/<you>/kspace-playground
cd kspace-playground
pip install -r requirements.txt
python app.py          # opens the interactive demo at http://127.0.0.1:7860
```

Other commands:

```bash
pytest                                   # 11 tests
python make_figures.py                   # regenerate the images above
python make_figures.py --image slice.png # ...from your own image
```

## What you can do

| Operation | What it shows |
|---|---|
| Low-pass | The centre of k-space carries contrast and brightness; removing the rest blurs (with Gibbs ringing). |
| High-pass | The outer k-space carries fine detail; keeping only it leaves edges. |
| Gaussian low-pass | Same idea with a smooth filter: multiplying in k-space equals convolving in image space. |
| Undersampling | Skip phase-encode lines like an accelerated scan; the missing lines come back as aliasing. |
| Spike artifact | One bad point in k-space becomes stripes over the whole image ("herringbone" artifact). |
| k-space noise | Noise is measured in k-space, so it spreads across the whole image. |

A second tab compares **mean, Gaussian, median, Wiener and wavelet** denoisers with PSNR and SSIM.

## The maths in four lines

```python
k     = fftshift(fft2(image))            # image -> k-space (low frequencies in the centre)
k_mod = k * mask                         # whatever you do to k-space...
image = abs(ifft2(ifftshift(k_mod)))     # ...shows up in the reconstruction
```

Everything else is a choice of `mask`. See [`src/kspace_playground/kspace.py`](src/kspace_playground/kspace.py).

## Denoising results

Gaussian noise (sigma 0.08) on the Shepp-Logan phantom, 256x256. Reproduce with the second tab or `src/kspace_playground/denoise.py`.

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Noisy input | 23.55 | 0.215 |
| Mean (3x3) | 25.75 | 0.562 |
| Gaussian (sigma 1) | 25.74 | 0.628 |
| Median (3x3) | 29.98 | 0.500 |
| Wavelet (db4, BayesShrink) | 28.94 | 0.522 |
| Wiener (5x5) | 31.86 | 0.757 |

![Denoising comparison](assets/denoise.png)

These numbers come from a synthetic phantom with sharp edges and flat regions, which flatters Wiener and median filters. Rankings can differ on real anatomy, so try your own slice via the upload box.

## Origin, and what I fixed

This started as a MATLAB project for SYSC 3500 at Carleton in 2022 (*MRIs and Fourier Transforms*). Revisiting it, several of my original figures looked wrong, and the code showed why. This repo is the corrected version:

- **`fft` vs `fft2`.** I used the 1D `fft`, which transforms column by column. An image needs the 2D transform.
- **Mismatched domains.** Filters were applied in one domain and inverted from another (for example, a spatial median filter result passed to `ifft` as if it were a spectrum). Here every operation is applied to k-space and inverted with the matching `ifft2`.
- **No `fftshift` / magnitude handling.** Complex output was displayed directly. Now k-space is centred and shown as log-magnitude, and reconstructions are magnitude images.
- **Hough transform on a Fourier-transformed accumulator.** That isn't a meaningful operation, so it's dropped.
- **Tests.** Round-trip, Parseval, mask completeness, undersampling fraction and noise calibration are now checked in `tests/`.

## Layout

```
app.py                      Gradio app
make_figures.py             README figure generator
src/kspace_playground/
    kspace.py               FFT, masks, Gaussian filter, undersampling, artifacts
    denoise.py              denoisers for the benchmark tab
    ops.py                  named operations shared by the app, figures and tests
    metrics.py              PSNR / SSIM
tests/                      pytest suite
```

## Deploy free on Hugging Face Spaces

1. Create a new Space, choose the **Gradio** SDK.
2. Upload `app.py`, `requirements.txt` and the `src/` folder.
3. The Space builds on its own. Paste its URL into the README above.

## Notes

- The built-in sample is scikit-image's brain MRI when it can be downloaded (needs internet and `pooch`), otherwise the Shepp-Logan phantom. The figures in this README were generated with the phantom.
- This is an educational tool, not a clinical reconstruction pipeline.

## License

MIT
