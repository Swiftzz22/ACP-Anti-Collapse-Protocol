"""
LIGHT-themed ACP overview diagram reflecting the ACTUAL run configuration
implemented in the five notebooks (Llama + Mistral students, English + Spanish
+ Hindi datasets, Qwen2.5-7B-Instruct teacher).

Methodology (verified against notebook code):
  - T1: fresh q20-q80 percentile band per round on the generated pool;
        scored by a frozen reference copy of the student model.
  - T2: seed-anchored tail floor (0.8 x seed_tail_mass on first 500 docs)
        + novelty floor + (semantic dedup at cos >= 0.93) + template dedup.
  - T3: 8-cluster KMeans on sentence embeddings; KL <= 1.5 to the seed prior.
  - Train: fine-tune the student on the cumulative accepted set each round.

Output: figures/acp_overview.png
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(FIG, exist_ok=True)

BG      = "#ffffff"
PANEL   = "#f8fafc"
SOFT    = "#f1f5f9"
BORDER  = "#cbd5e1"
INK     = "#0f172a"
BODY    = "#334155"
MUTED   = "#64748b"

COLORS = {
    "step1": "#2563eb",
    "step2": "#16a34a",
    "step3": "#dc2626",
    "step4": "#7c3aed",
    "step5": "#d97706",
    "t1":    "#2563eb",
    "t2":    "#16a34a",
    "t3":    "#d97706",
}

fig, ax = plt.subplots(figsize=(18, 10.4), facecolor=BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 18)
ax.set_ylim(0, 10.4)
ax.axis("off")

ax.text(9, 10.05, "ANTI-COLLAPSE PROTOCOL (ACP) · OVERVIEW",
        ha="center", va="center", color=MUTED, fontsize=10, weight="bold")
ax.text(9, 9.65,
        "Teacher-Student Pipeline · Three Quality Gates · Five Runs (Llama+Mistral × EN+ES+HI)",
        ha="center", va="center", color=INK, fontsize=13, weight="bold")

def step_box(ax, x, w, hint, title, color, lines, y=5.9, h=2.4):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        linewidth=1.6, edgecolor=color, facecolor=SOFT,
    ))
    ax.text(x + w/2, y + h - 0.32, hint, ha="center", va="center",
            color=MUTED, fontsize=8, weight="bold")
    ax.text(x + w/2, y + h - 0.78, title, ha="center", va="center",
            color=color, fontsize=14, weight="bold")
    line_y = y + h - 1.25
    for line in lines:
        ax.text(x + w/2, line_y, line, ha="center", va="center",
                color=BODY, fontsize=9.5)
        line_y -= 0.32

STEPS = [
    (0.4,  2.4, "STEP 1", "Synthesize", COLORS["step1"],
     ["Qwen2.5-7B teacher", "80 candidates / round"]),
    (10.6, 2.0, "STEP 3", "Train",      COLORS["step3"],
     ["Llama-3-8B / Mistral-7B", "LoRA r=16, α=32", "Cumulative accepted set"]),
    (12.9, 2.0, "STEP 4", "Measure",    COLORS["step4"],
     ["Heaps β · Tail mass", "Repetition · Entropy μ/σ"]),
    (15.2, 2.4, "STEP 5", "Iterate",    COLORS["step5"],
     ["Refresh entropy band", "Reseed prompts", "Next round"]),
]
for x, w, hint, title, color, lines in STEPS:
    step_box(ax, x, w, hint, title, color, lines)

# ---------- step 2: big screen box ----------
S2_X, S2_Y, S2_W, S2_H = 3.1, 5.3, 7.2, 3.4
ax.add_patch(FancyBboxPatch(
    (S2_X, S2_Y), S2_W, S2_H,
    boxstyle="round,pad=0.05,rounding_size=0.20",
    linewidth=2.0, edgecolor=COLORS["step2"], facecolor=PANEL,
))
ax.text(S2_X + S2_W/2, S2_Y + S2_H + 0.10,
        "STEP 2 · THREE INTERLOCKED GATES",
        ha="center", va="bottom", color=MUTED, fontsize=8.5, weight="bold")
ax.text(S2_X + S2_W/2, S2_Y + S2_H - 0.30, "Screen",
        ha="center", va="center", color=COLORS["step2"], fontsize=13, weight="bold")

GATES = [
    ("T1", "Entropy Banding", COLORS["t1"],
     ["q20–q80 percentile",  "fresh each round",  "frozen reference model",  "compresses entropy σ"]),
    ("T2", "Tail + Novelty + Dedup",  COLORS["t2"],
     ["seed-anchored floor",  "0.8 × seed tail mass",  "novelty ≥ 6%",  "cosine dedup ≥ 0.93"]),
    ("T3", "Domain Isotropy", COLORS["t3"],
     ["MiniLM clusters (8)",  "KL to seed ≤ 1.5",  "50-sample warmup",  "light isotropy gate"]),
]

GBOX_Y = S2_Y + 0.35
GBOX_H = 2.20
gate_w = 2.05
gap = 0.20
gx = S2_X + (S2_W - 3 * gate_w - 2 * gap) / 2
for tag, name, color, lines in GATES:
    ax.add_patch(FancyBboxPatch(
        (gx, GBOX_Y), gate_w, GBOX_H,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        linewidth=1.4, edgecolor=color, facecolor=SOFT,
    ))
    ax.text(gx + gate_w/2, GBOX_Y + GBOX_H - 0.22, tag,
            ha="center", va="center", color=color, fontsize=11, weight="bold")
    ax.text(gx + gate_w/2, GBOX_Y + GBOX_H - 0.55, name,
            ha="center", va="center", color=INK, fontsize=8.6, weight="bold")
    ax.plot([gx + 0.20, gx + gate_w - 0.20],
            [GBOX_Y + GBOX_H - 0.78, GBOX_Y + GBOX_H - 0.78],
            color=color, alpha=0.35, linewidth=0.8)
    line_y = GBOX_Y + GBOX_H - 1.00
    for line in lines:
        ax.text(gx + gate_w/2, line_y, line, ha="center", va="center",
                color=BODY, fontsize=7.7)
        line_y -= 0.22
    gx += gate_w + gap

ax.text(S2_X + S2_W/2, S2_Y + 0.10,
        "Accepted set A ⊂ C passes all gates",
        ha="center", va="bottom", color=COLORS["step2"], fontsize=8.5,
        style="italic")

def arrow(ax, x0, x1, y, color=BORDER):
    ax.add_patch(FancyArrowPatch(
        (x0, y), (x1, y),
        arrowstyle="->", mutation_scale=14, linewidth=1.5, color=color,
    ))

arrow(ax, 0.4 + 2.4 + 0.05, S2_X - 0.05, y=7.10)
arrow(ax, S2_X + S2_W + 0.05, 10.6 - 0.05, y=7.10)
arrow(ax, 10.6 + 2.0 + 0.05, 12.9 - 0.05, y=7.10)
arrow(ax, 12.9 + 2.0 + 0.05, 15.2 - 0.05, y=7.10)

# ---------- runs row ----------
ax.text(1.5, 4.95, "Runs →", color=MUTED, fontsize=9.5,
        weight="bold", ha="left", va="center")
runs = [
    ("Llama · EN",   COLORS["step1"]),
    ("Mistral · EN", COLORS["step3"]),
    ("Llama · ES",   COLORS["step1"]),
    ("Mistral · ES", COLORS["step3"]),
    ("Llama · HI",   COLORS["step1"]),
]
runs_x = 2.8
for i, (name, color) in enumerate(runs):
    ax.add_patch(FancyBboxPatch(
        (runs_x + i * 1.55, 4.70), 1.45, 0.55,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        linewidth=1.2, edgecolor=color, facecolor=PANEL,
    ))
    ax.text(runs_x + i * 1.55 + 0.725, 4.975, name,
            ha="center", va="center", color=INK, fontsize=8.8, weight="bold")
ax.text(runs_x + 5 * 1.55 + 0.10, 4.95,
        "5 rounds each · 80 candidates/round · self-distillation",
        color=MUTED, fontsize=8.5, ha="left", va="center", style="italic")

# ---------- bottom 2-column section ----------
BOX_Y, BOX_H = 0.65, 3.70

# Left: models and datasets
ax.add_patch(FancyBboxPatch(
    (0.4, BOX_Y), 8.4, BOX_H,
    boxstyle="round,pad=0.04,rounding_size=0.15",
    linewidth=1.4, edgecolor=COLORS["step4"], facecolor=PANEL,
))
ax.text(0.65, BOX_Y + BOX_H - 0.25, "MODELS · DATASETS · EMBEDDERS",
        ha="left", va="top", color=COLORS["step4"], fontsize=10, weight="bold")

models = [
    ("Student A",  "meta-llama/Meta-Llama-3-8B   (LoRA r=16, α=32, Q/K/V/O, 8-bit)"),
    ("Student B",  "mistralai/Mistral-7B-v0.3    (LoRA r=16, α=32, Q/K/V/O, 8-bit)"),
    ("Teacher",    "Qwen/Qwen2.5-7B-Instruct     (frozen, 8-bit)"),
    ("Reference",  "frozen copy of student        (entropy scoring only)"),
    ("Data — EN",  "HuggingFaceFW/fineweb         (2000 docs streamed)"),
    ("Data — ES",  "HuggingFaceFW/fineweb-2 · spa_Latn   (langdetect=es, 2000 docs)"),
    ("Data — HI",  "HuggingFaceFW/fineweb-2 · hin_Deva   (Devanagari-only filter, 2000 docs)"),
    ("Embedder",   "EN: all-MiniLM-L6-v2   ·   ES, HI: paraphrase-multilingual-MiniLM-L12-v2"),
]
row_y = BOX_Y + BOX_H - 0.62
for head, body in models:
    ax.text(0.65, row_y, head, color=COLORS["step4"], fontsize=8.6,
            weight="bold", ha="left", va="top")
    ax.text(2.10, row_y, body, color=BODY, fontsize=8.4, ha="left", va="top")
    row_y -= 0.40

# Right: cross-run results
ax.add_patch(FancyBboxPatch(
    (9.2, BOX_Y), 8.4, BOX_H,
    boxstyle="round,pad=0.04,rounding_size=0.15",
    linewidth=1.4, edgecolor=COLORS["step5"], facecolor=PANEL,
))
ax.text(9.45, BOX_Y + BOX_H - 0.25, "HEADLINE RESULTS · ALL FIVE RUNS",
        ha="left", va="top", color=COLORS["step5"], fontsize=10, weight="bold")

results = [
    ("Repetition (3-gram)", "Generated ≈ 0.39–0.49   →   Accepted 0.04–0.35   (filter wins in every run)"),
    ("Heaps β (vocab)",     "Accepted ≥ 0.54 in every run; English runs in [0.72, 0.80]"),
    ("Entropy std",         "Accepted ≈ ½ of Generated every round — T1 band-pass works"),
    ("Acceptance rate",     "L-EN 39%  ·  M-EN 44%  ·  L-ES 22%  ·  M-ES 21%  ·  L-HI 21%"),
    ("Best repetition",     "Spanish:  Llama 0.07  ·  Mistral 0.08    (4× lower than English)"),
    ("Hardest config",      "Hindi Llama:  Heaps β 0.65 → 0.54, repetition 0.24, still above paper's 0.52"),
    ("No collapse",         "Heaps β never crosses paper's 0.52 failure threshold in any of the 5 runs"),
]
row_y = BOX_Y + BOX_H - 0.62
for head, body in results:
    ax.text(9.45, row_y, head, color=COLORS["step5"], fontsize=8.4,
            weight="bold", ha="left", va="top")
    ax.text(11.95, row_y, body, color=BODY, fontsize=8.2, ha="left", va="top")
    row_y -= 0.40

ax.add_patch(FancyArrowPatch((0.4, 0.30), (17.6, 0.30),
    arrowstyle="<->", mutation_scale=14, linewidth=1.2, color=COLORS["step1"]))
ax.text(9, 0.30,
        "Closed-loop feedback:  Step 5  →  Step 1  (next round)",
        ha="center", va="center", color=INK, fontsize=9, weight="bold",
        bbox=dict(facecolor=PANEL, edgecolor=COLORS["step5"],
                  boxstyle="round,pad=0.3", linewidth=1.0))

ax.set_ylim(-0.10, 10.4)

plt.savefig(os.path.join(FIG, "acp_overview.png"),
            dpi=160, bbox_inches="tight", facecolor=BG)
plt.close()
print("Wrote figures/acp_overview.png")
