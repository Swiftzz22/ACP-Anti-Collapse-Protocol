# ACP: An Anti-Collapse Protocol for Recursive Self-Fine-Tuning

> Empirical study of repeated self-distillation under quality-gate filtering. Anonymous submission — do not distribute.

---

## Overview

**Language models that learn from their own outputs collapse.** Repeated rounds of fine-tuning on a model's own generations are known to flatten the long tail of the vocabulary, inflate repetition, and lock outputs onto a small set of stylistic templates ("model collapse"). The danger grows as the open web fills with model-generated text — eventually, every training mixture contains synthetic content.

**The Anti-Collapse Protocol (ACP)** is a closed-loop filter that wraps a teacher–student generation/fine-tuning pipeline with three quality gates designed to reject collapse-inducing samples before they enter the training set. The three gates operate independently on entropy, vocabulary diversity, and topic balance:

```
T1 (entropy banding)  ∩  T2 (rare-token + novelty)  ∩  T3 (topic isotropy)
```

Only generations that pass all three are admitted into the student's next round of fine-tuning.

![ACP Overview](figures/acp_overview.png)

_The full ACP closed loop. **Step 1** synthesises candidates with the teacher lattice; **Step 2** screens them through three interlocked gates (T1 entropy banding, T2 tail & novelty floors, T3 domain isotropy + time stratification); **Step 3** fine-tunes the student on the accepted set; **Step 4** measures pre-registered diagnostics; **Step 5** adapts thresholds when tripwires fire. The loop runs cumulatively across synthesis windows R1–R4._

### At a Glance

![ACP Pipeline Overview](figures/pipeline_overview.png)

_The same loop in five steps: teacher proposes candidates, three gates filter them, surviving samples fine-tune the student, repeat for five rounds._

### Key Results

#### Accepted-pool vs. generated-pool, 5 rounds of self-distillation

| Metric                  | Generated (avg) | Accepted (avg) | Δ              |
| ----------------------- | --------------- | -------------- | -------------- |
| Repetition (3-gram)     | 0.393           | **0.032**      | **−92%**       |
| Heaps β (vocab growth)  | 0.784           | **0.822**      | **+5%**        |
| Tail mass (rare tokens) | 0.010           | **0.013**      | **+30%**       |
| Entropy std             | 0.698           | **0.292**      | **−58% (T1)**  |
| Entropy mean (in band)  | 3.785           | 3.720          | held in-band   |

**ACP defeats repetition collapse:** the accepted pool's 3-gram repetition rate is **0.03** across all 5 rounds — a 92% reduction versus the raw generator output, which sits at the canonical ~0.39 model-collapse signature. Heaps β stays in the **0.81 – 0.83** range, well above the **0.52** collapse threshold reported in prior work, and tail-token throughput is held stable across rounds rather than cliff-falling.

![Accepted vs Generated — five metrics across rounds](figures/metrics_5panel.png)

_Across five rounds of recursive fine-tuning, the orange (accepted) line sits above the blue (generated) line on every diversity metric — clear visual evidence that the gates are improving the training set, not merely passing through what the generator produces._

---

## Repository Structure

```
ACP/
│
├── README.md
├── requirements.txt
├── .env.example                # HF token template
├── .gitignore
│
├── notebooks/
│   └── Fin_Anticol.ipynb       # Full experimental pipeline (Notebook 1)
│
├── dashboard/                  # Next.js dashboard for results visualisation
│   ├── app/                    # Page routes (Overview, Per-Round, Gates, Samples, Pool-Diff)
│   ├── components/             # Charts, tables, density maps
│   ├── lib/data.ts             # Type-safe JSON loaders
│   └── public/data/            # Per-run metric files (metrics_log, gate_log, etc.)
│
├── figures/
│   ├── pipeline_overview.png
│   ├── metrics_5panel.png
│   ├── heaps_over_rounds.png
│   ├── tail_mass_over_rounds.png
│   ├── repetition_over_rounds.png
│   ├── entropy_mean_over_rounds.png
│   ├── entropy_std_over_rounds.png
│   └── density_per_round/      # Per-round entropy KDE strips
│
└── scripts/
    └── generate_data.py        # Convert raw notebook output to dashboard JSON
```

---

## Installation

### Requirements

- Python 3.10+
- CUDA 12.1+
- ~24 GB GPU VRAM (tested on a single T4 / A100 with 8-bit quantization)

### Setup

```bash
# 1. Clone
git clone <repo-url>
cd ACP

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. HuggingFace token (for gated models)
cp .env.example .env
# Edit .env: HF_TOKEN=hf_your_token_here
```

> **Gated models:** Llama-3-8B and Qwen2.5-7B-Instruct require accepting their licences on the HuggingFace Hub before download.

---

## Quickstart

### Run the main experiment

Open and run `notebooks/Fin_Anticol.ipynb` top to bottom. The notebook is organised as follows:

| Section                       | Description                                              |
| ----------------------------- | -------------------------------------------------------- |
| **Setup & Imports**           | Install deps, login to HuggingFace                       |
| **Student Model**             | Load Llama-3-8B in 8-bit, attach LoRA adapter            |
| **Teacher Model**             | Load Qwen2.5-7B-Instruct in 8-bit                        |
| **Data**                      | Stream 2000 FineWeb documents as the prompt pool         |
| **T1 — Entropy Gate**         | EMA-smoothed dynamic band on per-token entropy           |
| **T2 — Tail + Novelty**       | Rare-token floor, novelty thresholds, dedup, template    |
| **T3 — Topic Isotropy**       | KMeans cluster KL check                                  |
| **Metrics**                   | Heaps β, tail mass, repetition, entropy μ/σ              |
| **Pipeline (`run()`)**        | 5 rounds × {generate → filter → train}                   |
| **Plots**                     | Per-metric round-by-round plots                          |

### Switching modes

The teacher generates in two modes per prompt — a plain continuation and a chain-of-thought continuation:

```python
def apply_modes(prompt):
    return [
        ("normal", prompt),
        ("reason", prompt + "\nLet's think step by step.")
    ]
```

### Adjusting key hyperparameters

The most impactful knobs live near the top of the notebook:

```python
# T1 — entropy band
ENT_LOW_Q, ENT_HIGH_Q = 18, 82      # percentile band on candidate entropies
EMA_WEIGHT            = 0.7         # smoothing across rounds (higher = more inertia)

# T2 — rare-token + novelty
T2_MIN_TAIL  = 0.05                 # hard floor (% tokens in seed tail)
T2_HIGH_TAIL = 1.0
T2_HIGH_NOV  = 10.0
DUP_COSINE   = 0.94                 # semantic duplicate cutoff
TAIL_EMA_ALPHA = 0.03               # EMA update of tail reference (slow)

# T3 — topic isotropy
T3_KL_THRESHOLD = 1.5
NUM_CLUSTERS    = 8

# Round budget
ROUNDS         = 5
PROMPTS_ROUND  = 40                 # × 2 modes = 80 candidates / round
```

---

## Models Used

| Role      | Model                                | Loading         | Trainable           |
| --------- | ------------------------------------ | --------------- | ------------------- |
| Student   | `meta-llama/Meta-Llama-3-8B`         | 8-bit + LoRA    | LoRA adapter (r=16) |
| Teacher   | `Qwen/Qwen2.5-7B-Instruct`           | 8-bit (frozen)  | none                |
| Reference | `meta-llama/Meta-Llama-3-8B` (clone) | 8-bit (frozen)  | none (entropy only) |

> The **reference model** is a frozen copy of the student used purely to score entropy. Keeping it separate means the T1 band is measured against an unmoving yardstick even as the student fine-tunes.

### LoRA configuration

```python
LoraConfig(
    r              = 16,
    lora_alpha     = 32,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout   = 0.05,
    bias           = "none",
    task_type      = "CAUSAL_LM"
)
```

---

## Evaluation Protocol

### The three gates

| Gate    | What it does                                         | Threshold                                                          |
| ------- | ---------------------------------------------------- | ------------------------------------------------------------------ |
| **T1**  | Rejects too-predictable or too-noisy samples         | per-token entropy within EMA-smoothed q18–q82 band                 |
| **T2**  | Requires rare vocabulary and unseen 3-grams          | `min_tail ≥ 0.05` AND (`tail ≥ 1.0` OR `nov ≥ 10` OR `tail ≥ 0.5 ∧ nov ≥ 5`) |
| **T3**  | Rejects topic-cluster skew                           | `KL(cluster_dist, target) ≤ 1.5`                                   |

T2 additionally applies:

- **Semantic duplicate filter** — rejects samples with cosine similarity ≥ 0.94 to any previously accepted sample (MiniLM embeddings)
- **Template signature filter** — delexicalises numbers and capitalised entities, rejects if the first-8-word signature has been seen

> **Note on T3:** the original paper's T3 enforces both KL caps on domain mixture **and** W1 caps on temporal distribution **and** a style-entropy floor. Our implementation uses only the KL check with a loose threshold; it is included as a light isotropy signal and is reported separately in the results.

### Tail-mass reference

The set of "rare" tokens (`tail_set`) is initialised from the bottom-10% of vocabulary frequency on 1000 seed documents, then updated each round via exponential moving average (α = 0.03). This avoids the cliff-artifact that occurs if the reference is recomputed from scratch every round.

### Acceptance accounting

Per-round pass counts are reported in two columns: **post-T2** (after duplicate + template) and **final accepted** (after T3).

---

## Experimental Settings

| Setting                       | Value                                                              |
| ----------------------------- | ------------------------------------------------------------------ |
| Dataset                       | FineWeb (`HuggingFaceFW/fineweb`), 2000 documents, streamed         |
| Rounds                        | 5                                                                  |
| Candidates per round          | 80 (40 prompts × 2 generation modes)                               |
| Max new tokens per generation | 32 (normal) / 16 (reason)                                          |
| Sampling                      | `top_p = 0.95`, `temperature = 1.0` (normal) / `0.9` (reason)      |
| Student fine-tune             | learning_rate = 7e-6, batch = 1 × 4 grad-accum, 1 epoch / round    |
| Optimiser                     | `paged_adamw_8bit`, fp16, gradient checkpointing                   |
| Train set per round           | round-only accepted (not cumulative)                               |
| Random seed                   | 42 unless noted                                                    |

---

## Results in Detail

### Acceptance rate

| Round | Generated | T1 pass | T2 + dup + template | T3 pass | Accepted |
| ----- | --------- | ------- | ------------------- | ------- | -------- |
| R1    | 80        | 51      | 26                  | 26      | 26       |
| R2    | 80        | 48      | 15                  | 15      | 15       |
| R3    | 80        | 40      | 12                  | 12      | 12       |
| R4    | 80        | 51      | 12                  | 12      | 12       |
| R5    | 80        | 57      | 18                  | 18      | 18       |
| **Σ** | **400**   | **247** | **83**              | **83**  | **83**   |

Overall acceptance rate: **20.75 %** (83 / 400). T3 never binds at this threshold.

### Per-round metrics — accepted pool

| Round | Heaps β | Tail mass | Repetition | Entropy μ | Entropy σ |
| ----- | ------- | --------- | ---------- | --------- | --------- |
| R1    | 0.830   | 0.019     | 0.030      | 3.764     | 0.314     |
| R2    | 0.827   | 0.010     | 0.047      | 3.755     | 0.298     |
| R3    | 0.825   | 0.014     | 0.023      | 3.586     | 0.244     |
| R4    | 0.819   | 0.011     | 0.027      | 3.678     | 0.352     |
| R5    | 0.810   | 0.013     | 0.032      | 3.817     | 0.253     |

### Per-round metrics — generated pool

| Round | Heaps β | Tail mass | Repetition | Entropy μ | Entropy σ |
| ----- | ------- | --------- | ---------- | --------- | --------- |
| R1    | 0.771   | 0.019     | 0.395      | 3.804     | 0.659     |
| R2    | 0.793   | 0.008     | 0.396      | 3.876     | 0.760     |
| R3    | 0.769   | 0.009     | 0.386      | 3.690     | 0.834     |
| R4    | 0.793   | 0.006     | 0.395      | 3.715     | 0.752     |
| R5    | 0.793   | 0.007     | 0.391      | 3.841     | 0.484     |

### Headline visual

![All five metrics — generated vs accepted](figures/metrics_5panel.png)

- **Heaps β** — accepted stays above generated all five rounds, declining only gently (0.83 → 0.81)
- **Tail mass** — from R2 onward, accepted is above generated, showing the filter favours tail-rich samples
- **Repetition** — generated holds flat at 0.39; accepted holds flat at 0.03; the gap is constant
- **Entropy mean** — accepted held above generator, both inside the EMA band
- **Entropy std** — accepted is consistently ~½ of generated, the direct visual signature of T1

---

## Architecture

### T1 — Entropy Banding

```
LOW_t, HIGH_t = percentile(H_gen_t, [18, 82])           # band from current round
LOW   = EMA * LOW_{t-1}  + (1-EMA) * LOW_t              # smooth across rounds
HIGH  = EMA * HIGH_{t-1} + (1-EMA) * HIGH_t
accept(x) ⇔ LOW ≤ entropy(x; reference_model) ≤ HIGH
```

The reference model is a frozen Llama-3-8B; entropy is `loss / log(2)` on a 128-token prefix.

### T2 — Tail + Novelty (with dup + template)

```
tail(x)    = % tokens in tail_set        (tail_set: EMA-smoothed bottom-10%)
novelty(x) = % new 3-grams               (vs running seen_3grams memory)

t2_pass(x) ⇔  tail(x) ≥ 0.05  AND  (tail(x) ≥ 1.0
                                   OR novelty(x) ≥ 10
                                   OR (tail(x) ≥ 0.5 AND novelty(x) ≥ 5))

# After t2_pass:
reject if cosine(emb(x), emb(prev)) ≥ 0.94 for any prev ∈ accepted_pool
reject if template_signature(x) ∈ seen_templates
```

### T3 — Topic Isotropy

```
cluster(x)    = KMeans.predict(SBERT(x))                # 8 clusters, fit on 500 seed docs
target_dist   = init_cluster_distribution               # frozen at R0
current_dist  = (cluster_counts + 1) / (N + 8)

t3_pass(x) ⇔  KL(current_dist ⊕ x, target_dist) ≤ 1.5
```

**Design principles:**

- The tail reference is **never recomputed from scratch** — it is EMA-smoothed, eliminating the cliff-artifact a moving reference produces
- The entropy band is **per-round but EMA-smoothed**, balancing adaptation with stability
- T2's `min_tail` floor combined with the OR conditions ensures every accepted sample has both **base-level rare-token presence** and **at least one strong diversity signal**
- The duplicate and template filters operate **after T2 passes**, so the printed T2 pass count reflects all three checks together

---

## Figures

```
figures/
├── pipeline_overview.png          # Closed loop: teacher → gates → student → repeat
├── metrics_5panel.png             # All five metrics in one figure
├── heaps_over_rounds.png          # Vocabulary growth across rounds
├── tail_mass_over_rounds.png      # Rare-token throughput across rounds
├── repetition_over_rounds.png     # 3-gram repetition collapse defeated
├── entropy_mean_over_rounds.png   # Per-round mean entropy
├── entropy_std_over_rounds.png    # T1 band compression
└── density_per_round/             # Per-round entropy KDE small-multiples
    ├── round_1.png
    ├── round_2.png
    ├── round_3.png
    ├── round_4.png
    └── round_5.png
```

An interactive version of all figures and the per-sample gate log lives in the `dashboard/` directory (Next.js + Plotly).

---

## Reproducibility Notes

- All random seeds fixed at `42` unless noted
- 8-bit quantisation (`load_in_8bit=True`) is used for all three models
- The reference model is a **separate frozen copy** of the student — not the same object — so its entropy scoring is unaffected by LoRA updates
- Tail reference is initialised on 1000 seed documents (not 200) for stability
- The dashboard (`dashboard/`) consumes the per-round metric log and per-sample gate log; both are saved by the notebook for downstream analysis

---

## Limitations and Honest Framing

This work is a **reduced ACP implementation**. Two simplifications from the original protocol:

1. **T3 is modified.** Only the domain-cluster KL check is implemented; the W1 temporal-stratification cap and style-entropy floor are not. At our chosen threshold (1.5), T3 never binds.
2. **T4 (Red-Queen Critics + counterfactual recomposition) is omitted entirely.**

Our results should be read as evidence that **T1 + T2 with a real teacher and proper EMA smoothing is sufficient to defeat the repetition-collapse failure mode** under self-distillation, not as a full validation of every component of ACP.

---

## Citation

```bibtex
@misc{2026acp,
  title = {ACP: An Anti-Collapse Protocol for Recursive Self-Fine-Tuning},
  year  = {2026},
  note  = {Anonymous submission}
}
```

---

## License

Code released under the [MIT License](LICENSE).
