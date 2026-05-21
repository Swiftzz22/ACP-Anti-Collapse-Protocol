"""
Generate the two composite figures referenced in README.md:
  - figures/pipeline_overview.png   (ACP closed-loop diagram)
  - figures/metrics_5panel.png      (2x3 grid of the 5 metric plots)
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(FIG, exist_ok=True)


# ---------- 1. Pipeline overview ----------
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.set_xlim(0, 13)
ax.set_ylim(0, 3.6)
ax.axis("off")

steps = [
    ("Teacher\nGeneration",     "#dbeafe", "#1e40af"),
    ("T1\nEntropy",             "#fee2e2", "#991b1b"),
    ("T2\nTail + Novelty",      "#fef3c7", "#92400e"),
    ("T3\nIsotropy",            "#dcfce7", "#166534"),
    ("Student\nFine-tune",      "#ede9fe", "#5b21b6"),
]

box_w, box_h, gap = 2.0, 1.6, 0.4
x = 0.4
y = 0.9

for i, (label, fill, edge) in enumerate(steps):
    ax.add_patch(FancyBboxPatch(
        (x, y), box_w, box_h,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        linewidth=1.4, edgecolor=edge, facecolor=fill,
    ))
    ax.text(x + box_w/2, y + box_h/2, label,
            ha="center", va="center", fontsize=11, color=edge,
            fontweight="bold")
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch(
            (x + box_w + 0.04, y + box_h/2),
            (x + box_w + gap - 0.04, y + box_h/2),
            arrowstyle="->", mutation_scale=14, linewidth=1.4, color="#64748b",
        ))
    x += box_w + gap

# Loop arrow from Fine-tune back to Teacher Generation
loop_y_low  = y - 0.15
loop_y_high = y + box_h + 0.30
start_x = 0.4 + (len(steps) - 1) * (box_w + gap) + box_w / 2
end_x   = 0.4 + box_w / 2
ax.annotate(
    "",
    xy=(end_x,   loop_y_high - 0.05),
    xytext=(start_x, loop_y_high - 0.05),
    arrowprops=dict(arrowstyle="->", color="#7c3aed", linewidth=1.6,
                    connectionstyle="arc3,rad=-0.30"),
)
ax.text((start_x + end_x) / 2, loop_y_high + 0.20,
        "5 rounds", ha="center", va="bottom", fontsize=10,
        color="#7c3aed", style="italic")

ax.text(6.5, 0.30,
        "Teacher proposes  →  three gates filter  →  surviving samples fine-tune the student  →  loop",
        ha="center", va="bottom", fontsize=10, color="#475569")

plt.savefig(os.path.join(FIG, "pipeline_overview.png"),
            dpi=160, bbox_inches="tight", facecolor="white")
plt.close()
print("Wrote figures/pipeline_overview.png")


# ---------- 2. 5-panel combined plot ----------
paths = [
    os.path.join(FIG, "entropy_mean_over_rounds.png"),
    os.path.join(FIG, "entropy_std_over_rounds.png"),
    os.path.join(FIG, "heaps_over_rounds.png"),
    os.path.join(FIG, "repetition_over_rounds.png"),
    os.path.join(FIG, "tail_mass_over_rounds.png"),
]
imgs = [Image.open(p).convert("RGB") for p in paths]

# Lay out as 2 rows x 3 cols; last cell is blank
cols, rows = 3, 2
w = max(im.width  for im in imgs)
h = max(im.height for im in imgs)
canvas = Image.new("RGB", (cols * w, rows * h), "white")
for i, im in enumerate(imgs):
    r, c = divmod(i, cols)
    x = c * w + (w - im.width) // 2
    y = r * h + (h - im.height) // 2
    canvas.paste(im, (x, y))

canvas.save(os.path.join(FIG, "metrics_5panel.png"), "PNG")
print("Wrote figures/metrics_5panel.png")
