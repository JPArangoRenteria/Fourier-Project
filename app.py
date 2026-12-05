"""Gradio app: `python app.py`  (also works as-is on Hugging Face Spaces)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr  # noqa: E402

from kspace_playground import denoise, load_sample, log_magnitude, psnr, ssim  # noqa: E402
from kspace_playground.ops import OPERATIONS, prepare_image, run_operation, to_uint8  # noqa: E402

SAMPLE, SAMPLE_NAME = load_sample("auto", 256)
DEFAULT_OP = next(iter(OPERATIONS))


def _base(upload):
    return SAMPLE if upload is None else prepare_image(upload)


def explore(upload, op, value):
    img = _base(upload)
    k2, recon = run_operation(img, op, value)
    metrics = (f"**PSNR:** {psnr(img, recon):.1f} dB &nbsp;|&nbsp; **SSIM:** {ssim(img, recon):.3f}  \n"
               f"{OPERATIONS[op][5]}")
    from kspace_playground import to_kspace
    return (to_uint8(img), to_uint8(log_magnitude(to_kspace(img))),
            to_uint8(log_magnitude(k2)), to_uint8(recon), metrics)


def on_op_change(op):
    label, lo, hi, step, default, _ = OPERATIONS[op]
    return gr.update(label=label, minimum=lo, maximum=hi, step=step, value=default)


def benchmark(upload, noise_sigma):
    img = _base(upload)
    noisy = denoise.add_noise(img, noise_sigma)
    items = [(to_uint8(img), "Original"),
             (to_uint8(noisy), f"Noisy (PSNR {psnr(img, noisy):.1f} dB)")]
    rows = ["| Method | PSNR (dB) | SSIM |", "|---|---|---|",
            f"| Noisy input | {psnr(img, noisy):.2f} | {ssim(img, noisy):.3f} |"]
    for name, fn in denoise.DENOISERS.items():
        out = fn(noisy)
        items.append((to_uint8(out), f"{name}: {psnr(img, out):.1f} dB"))
        rows.append(f"| {name} | {psnr(img, out):.2f} | {ssim(img, out):.3f} |")
    return items, "\n".join(rows)


with gr.Blocks(title="k-space playground") as demo:
    gr.Markdown(
        "# k-space playground\n"
        "MRI scanners don't photograph anatomy. They measure **k-space** (the 2D Fourier transform of the image) "
        "and reconstruct with an inverse FFT. Change k-space below and watch the image change.\n\n"
        f"*Using the built-in {SAMPLE_NAME} image. Upload your own to try it.*")
    upload = gr.Image(label="Optional: your own image", type="numpy", height=160)

    with gr.Tab("k-space explorer"):
        op = gr.Dropdown(list(OPERATIONS), value=DEFAULT_OP, label="What to do to k-space")
        _l, lo, hi, step, default, _e = OPERATIONS[DEFAULT_OP]
        value = gr.Slider(lo, hi, value=default, step=step, label=_l)
        with gr.Row():
            o_img = gr.Image(label="Original", show_label=True)
            o_k0 = gr.Image(label="Original k-space (log magnitude)")
            o_k1 = gr.Image(label="Modified k-space")
            o_rec = gr.Image(label="Reconstruction (inverse FFT)")
        info = gr.Markdown()
        outs = [o_img, o_k0, o_k1, o_rec, info]
        op.change(on_op_change, op, value)
        for trig in (op, value, upload):
            trig.change(explore, [upload, op, value], outs)
        demo.load(explore, [upload, op, value], outs)

    with gr.Tab("Denoising benchmark"):
        gr.Markdown("Add Gaussian noise, then compare classic denoisers by PSNR and SSIM.")
        nsig = gr.Slider(0.0, 0.3, value=0.08, step=0.01, label="Noise sigma")
        gal = gr.Gallery(label="Results", columns=4, height="auto")
        table = gr.Markdown()
        nsig.change(benchmark, [upload, nsig], [gal, table])
        upload.change(benchmark, [upload, nsig], [gal, table])
        demo.load(benchmark, [upload, nsig], [gal, table])

if __name__ == "__main__":
    demo.launch()
