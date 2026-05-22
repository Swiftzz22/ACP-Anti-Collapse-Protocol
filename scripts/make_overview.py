"""
Generate a comprehensive ACP overview diagram matching the style of the
project's headline infographic (dark theme, 5-step flow with sub-gates).

Output: figures/acp_overview.png
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- canvas ----------
BG = "#0a0e1a"
INK = "#e2e8f0"
MUTED = "#94a3b8"
ACC = "#7AB8E8"

fig, ax = plt.subplots(figsize=(18, 10), facecolor=BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis("off")

# ---------- title ----------
ax.text(9, 9.65, "ANTI-COLLAPSE PROTOCOL (ACP) · OVERVIEW",
        ha="center", va="center", color=ACC, fontsize=10, weight="bold", alpha=0.85)
ax.text(9, 9.25, "Preserving Heterozygosity in Synthetic Repeated Fine-Tuning",
        ha="center", va="center", color="white", fontsize=14, weight="bold")

# ---------- step palette ----------
STEPS = [
    # (x, w, title, color, lines)
    (0.4, 2.4, "STEP 1", "Synthesize", "#3b82f6",
     ["Teacher lattice", "Candidate pool C"]),
    # Step 2 is the big middle box, drawn separately
    (10.6, 2.0, "STEP 3", "Train", "#ef4444",
     ["Llama-3 8B", "LoRA / QLoRA", "NLL on A"]),
    (12.9, 2.0, "STEP 4", "Measure", "#8b5cf6",
     ["Diagnostics &", "Tripwires"]),
    (15.2, 2.4, "STEP 5", "Adapt", "#f59e0b",
     ["Tighten floors", "Refresh bands", "Reweight domains"]),
]

def step_box(ax, x, w, hint, title, color, lines, y=5.5, h=2.4):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        linewidth=1.8, edgecolor=color, facecolor="#101724",
    ))
    ax.text(x + w/2, y + h - 0.32, hint, ha="center", va="center",
            color=MUTED, fontsize=8, weight="bold", alpha=0.9)
    ax.text(x + w/2, y + h - 0.75, title, ha="center", va="center",
            color="white", fontsize=14, weight="bold")
    line_y = y + h - 1.15
    for line in lines:
        ax.text(x + w/2, line_y, line, ha="center", va="center",
                color=INK, fontsize=9.5)
        line_y -= 0.32

# Draw steps 1, 3, 4, 5
for x, w, hint, title, color, lines in STEPS:
    step_box(ax, x, w, hint, title, color, lines)

# ---------- step 2: big screen box ----------
S2_X, S2_Y, S2_W, S2_H = 3.1, 4.9, 7.2, 3.4
ax.add_patch(FancyBboxPatch(
    (S2_X, S2_Y), S2_W, S2_H,
    boxstyle="round,pad=0.05,rounding_size=0.20",
    linewidth=2.0, edgecolor="#22c55e", facecolor="#0e1a14",
))
ax.text(S2_X + S2_W/2, S2_Y + S2_H + 0.10, "STEP 2 · THREE INTERLOCKED GATES",
        ha="center", va="bottom", color=MUTED, fontsize=8.5, weight="bold")
ax.text(S2_X + S2_W/2, S2_Y + S2_H - 0.30, "Screen",
        ha="center", va="center", color="white", fontsize=13, weight="bold")

# Three sub-gates inside
GATES = [
    ("T1", "Entropy Banding", "#3b82f6",
     ["Mid-entropy band", "[q15 – q85]", "Filter rote & junk", "ECE ↓ 0.3 – 0.8%"]),
    ("T2", "Tail + Novelty", "#22c55e",
     ["Zipf tail ≥ 8%", "Novel n-grams ≥ γ", "Near-dup caps", "Heaps-β stable"]),
    ("T3", "Domain Isotropy", "#f59e0b",
     ["KL to prior ≤ 0.02", "W1 drift ≤ 0.05", "Style entropy floor", "No recency lock-in"]),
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
        linewidth=1.4, edgecolor=color, facecolor="#0a121c",
    ))
    # Tag at the top
    ax.text(gx + gate_w/2, GBOX_Y + GBOX_H - 0.22, tag,
            ha="center", va="center", color=color, fontsize=11, weight="bold")
    # Name below tag
    ax.text(gx + gate_w/2, GBOX_Y + GBOX_H - 0.55, name,
            ha="center", va="center", color="white", fontsize=8.6, weight="bold")
    # Separator
    ax.plot([gx + 0.20, gx + gate_w - 0.20],
            [GBOX_Y + GBOX_H - 0.78, GBOX_Y + GBOX_H - 0.78],
            color=color, alpha=0.35, linewidth=0.8)
    # Detail lines
    line_y = GBOX_Y + GBOX_H - 1.00
    for line in lines:
        ax.text(gx + gate_w/2, line_y, line, ha="center", va="center",
                color=INK, fontsize=7.7)
        line_y -= 0.22
    gx += gate_w + gap

ax.text(S2_X + S2_W/2, S2_Y + 0.10, "Accepted set A ⊂ C passes all gates",
        ha="center", va="bottom", color="#22c55e", fontsize=8.5, style="italic")

# ---------- arrows between steps ----------
def arrow(ax, x0, x1, y=6.7, color="#475569"):
    ax.add_patch(FancyArrowPatch(
        (x0, y), (x1, y),
        arrowstyle="->", mutation_scale=14, linewidth=1.5, color=color,
    ))

# Step 1 → Step 2
arrow(ax, 0.4 + 2.4 + 0.05, S2_X - 0.05, y=6.7)
# Step 2 → Step 3
arrow(ax, S2_X + S2_W + 0.05, 10.6 - 0.05, y=6.7)
# Step 3 → Step 4
arrow(ax, 10.6 + 2.0 + 0.05, 12.9 - 0.05, y=6.7)
# Step 4 → Step 5
arrow(ax, 12.9 + 2.0 + 0.05, 15.2 - 0.05, y=6.7)

# ---------- windows row ----------
ax.text(2.0, 4.65, "Windows →", color=MUTED, fontsize=9, ha="left", va="center")
wins_x = 3.3
for i, name in enumerate(["R1", "R2", "R3", "R4"]):
    ax.add_patch(FancyBboxPatch(
        (wins_x + i * 0.85, 4.40), 0.75, 0.55,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        linewidth=1.2, edgecolor="#3b82f6", facecolor="#0a121c",
    ))
    ax.text(wins_x + i * 0.85 + 0.375, 4.675, name,
            ha="center", va="center", color="white", fontsize=10, weight="bold")
ax.text(wins_x + 4 * 0.85 + 0.15, 4.65,
        "cumulative fine-tuning over English Wikipedia seed",
        color=MUTED, fontsize=8.5, ha="left", va="center", style="italic")

# ---------- tripwires row ----------
ax.text(2.0, 3.85, "Tripwires:", color=MUTED, fontsize=9, ha="left", va="center")
trip_data = [
    ("T1 · band-pass < θH or ECE ↑", "#3b82f6", 3.3),
    ("T2 · tail/novelty breach or β ↓", "#22c55e", 6.7),
    ("T3 · KL cap breached or W1 spike", "#f59e0b", 10.1),
]
for label, color, x in trip_data:
    ax.add_patch(FancyBboxPatch(
        (x, 3.60), 3.20, 0.55,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        linewidth=1.2, edgecolor=color, facecolor="#0a121c",
    ))
    ax.text(x + 1.6, 3.875, label, ha="center", va="center",
            color="white", fontsize=8.5)
ax.text(9, 3.20, "2 CONSECUTIVE WINDOW BREACHES → TRIGGERS ADAPT",
        ha="center", va="center", color=MUTED, fontsize=8, weight="bold")

# ---------- bottom 2-column section ----------
BOX_Y, BOX_H = 0.55, 2.30

# Left: Measure / Diagnostics
ax.add_patch(FancyBboxPatch(
    (0.4, BOX_Y), 8.4, BOX_H,
    boxstyle="round,pad=0.04,rounding_size=0.15",
    linewidth=1.4, edgecolor="#8b5cf6", facecolor="#120e1c",
))
ax.text(0.65, BOX_Y + BOX_H - 0.22, "MEASURE · DIAGNOSTICS",
        ha="left", va="top", color="#8b5cf6", fontsize=10, weight="bold")

diag = [
    (("TAIL HEALTH",       "Zipf-tail mass · Heaps-β · unseen n-grams"),
     ("CALIBRATION",       "ECE / Brier score per window")),
    (("HARD SLICES",       "CVaR-NLL (worst 5–10% of batches)"),
     ("COVERAGE",          "Domain KL · Time KL · W1 drift")),
    (("DIVERSITY",         "Style cluster entropy · Repetition / burstiness"),
     ("GLUE MACRO",        "Downstream task: no degradation target (+0.3%)")),
]
row_y = BOX_Y + BOX_H - 0.60
for left, right in diag:
    for (head, body), col_x in [(left, 0.65), (right, 4.65)]:
        ax.text(col_x, row_y, head, color=ACC, fontsize=8, weight="bold",
                ha="left", va="top")
        ax.text(col_x, row_y - 0.24, body, color=INK, fontsize=8.4,
                ha="left", va="top")
    row_y -= 0.62

# Right: Adapt / Remediation
ax.add_patch(FancyBboxPatch(
    (9.2, BOX_Y), 8.4, BOX_H,
    boxstyle="round,pad=0.04,rounding_size=0.15",
    linewidth=1.4, edgecolor="#f59e0b", facecolor="#1c1408",
))
ax.text(9.45, BOX_Y + BOX_H - 0.22, "ADAPT · REMEDIATION ACTIONS",
        ha="left", va="top", color="#f59e0b", fontsize=10, weight="bold")

remed = [
    ("T1 breach", "Widen/nudge entropy band; raise θH; apply center or width nudge (≤ 0.1 bits/token)"),
    ("T2 breach", "Raise tail floor ηq or novelty floor γn; tighten dup caps (τlex, τsem); lower clone cap κ"),
    ("T3 breach", "Tighten δD / δW / τDW; raise quotas for under-served domain-time cells; repair sampler re-weighted"),
    ("All",       "Adaption logged with pre-registered rationale; next synthesis window proceeds only after checks clear"),
]
row_y = BOX_Y + BOX_H - 0.60
for head, body in remed:
    ax.text(9.45, row_y, head + ":", color="#f59e0b",
            fontsize=8.6, weight="bold", ha="left", va="top")
    ax.text(10.45, row_y, body, color=INK, fontsize=8.4, ha="left", va="top")
    row_y -= 0.46

# ---------- closed-loop footer ----------
ax.add_patch(FancyArrowPatch((0.4, 0.30), (17.6, 0.30),
    arrowstyle="<->", mutation_scale=14, linewidth=1.2, color="#3b82f6"))
ax.text(9, 0.30, " Closed-Loop Feedback: Adapt → Synthesize (next window) ",
        ha="center", va="center", color="white", fontsize=9, weight="bold",
        bbox=dict(facecolor="#0a121c", edgecolor="#f59e0b",
                  boxstyle="round,pad=0.3", linewidth=1.0))

# ---------- footer attributes ----------
attrs = [
    ("Student:",  "Llama-3 8B · LoRA/QLoRA"),
    ("Teachers:", "Llama-3 70B · Mixtral 8×22B · Qwen2-72B"),
    ("Seed:",     "English Wikipedia (fixed human slice)"),
    ("Goal:",     "Heterozygosity under synthetic recursion"),
]
fx = 0.4
for label, val in attrs:
    ax.add_patch(FancyBboxPatch(
        (fx, -0.55), 4.4, 0.40,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        linewidth=1.0, edgecolor="#1f2937", facecolor="#0a121c",
    ))
    ax.text(fx + 0.15, -0.35, label, color="white", fontsize=8.5,
            weight="bold", ha="left", va="center")
    ax.text(fx + 1.10, -0.35, val, color=INK, fontsize=8.5,
            ha="left", va="center")
    fx += 4.5

ax.set_ylim(-0.7, 10)

plt.savefig(os.path.join(FIG, "acp_overview.png"),
            dpi=160, bbox_inches="tight", facecolor=BG)
plt.close()
print("Wrote figures/acp_overview.png")
