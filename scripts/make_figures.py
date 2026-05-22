"""
Combine the 5 per-metric plots for each run into a single 2x3 panel image.

Produces:
  figures/llama_en/panel.png
  figures/mistral_en/panel.png
  figures/llama_es/panel.png
  figures/mistral_es/panel.png
"""
import os
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.join(os.path.dirname(HERE), "figures")

RUNS    = ["llama_en", "mistral_en", "llama_es", "mistral_es", "llama_hi"]
METRICS = ["entropy_mean", "entropy_std", "heaps", "repetition", "tail_mass"]

for run in RUNS:
    paths = [os.path.join(FIG, run, f"{m}.png") for m in METRICS]
    imgs  = [Image.open(p).convert("RGB") for p in paths]
    cols, rows = 3, 2
    w = max(im.width  for im in imgs)
    h = max(im.height for im in imgs)
    canvas = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        x = c * w + (w - im.width) // 2
        y = r * h + (h - im.height) // 2
        canvas.paste(im, (x, y))
    out = os.path.join(FIG, run, "panel.png")
    canvas.save(out, "PNG")
    print(f"Wrote {out}")
