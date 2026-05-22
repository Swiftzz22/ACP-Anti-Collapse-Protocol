# ACP: An Anti-Collapse Protocol for Recursive Self-Fine-Tuning

> Empirical study of repeated self-distillation under quality-gate filtering.
> Two student backbones (Llama-3-8B, Mistral-7B-v0.3) × two languages (English, Spanish).
> Anonymous submission — do not distribute.

---

## Overview

**Language models that learn from their own outputs collapse.** Repeated rounds of fine-tuning on a model's own generations are known to flatten the long tail of the vocabulary, inflate repetition, and lock outputs onto a small set of stylistic templates ("model collapse"). The danger grows as the open web fills with model-generated text — eventually, every training mixture contains synthetic content.

**The Anti-Collapse Protocol (ACP)** is a closed-loop filter that wraps a teacher–student generation/fine-tuning pipeline with three quality gates designed to reject collapse-inducing samples before they enter the training set:

```
T1 (entropy banding)  ∩  T2 (rare-token + novelty + dedup)  ∩  T3 (topic isotropy)
```

Only generations that pass all three are admitted into the student's next round of fine-tuning. We evaluate ACP across **four runs** — two student backbones crossed with two languages — to test whether the protocol holds independently of model family and language.

![ACP Overview](figures/acp_overview.png)

_The full ACP closed loop. **Step 1** synthesises candidates with a Qwen2.5-7B-Instruct teacher; **Step 2** screens them through three interlocked gates (T1 entropy banding, T2 tail + novelty + dedup, T3 domain isotropy); **Step 3** fine-tunes the student on the accepted set; **Step 4** measures pre-registered diagnostics; **Step 5** adapts thresholds when needed. The loop runs cumulatively across five rounds, separately for each of the four (student × language) configurations._

---

## The Three Gates

### T1 · Entropy Banding

Each candidate is scored for per-token entropy against a **frozen reference model** (a separate copy of the student that never updates). Samples whose entropy falls outside an EMA-smoothed q18–q82 band are rejected. **Too low** means clichéd or memorised text; **too high** means noise. T1 keeps the training pool in the learnable middle.

### T2 · Tail + Novelty + Dedup

A sample passes if it has enough rare-token mass, enough genuinely unseen 3-grams, **and** is not a near-duplicate of anything already accepted (cosine similarity ≥ 0.94 on MiniLM embeddings) **and** does not share a delexicalised first-8-word template with anything seen. Protects the long tail of the vocabulary and prevents recursive rounds from converging on a small set of common phrasings.

### T3 · Domain Isotropy

Documents are grouped into eight style clusters via sentence-transformer embeddings. T3 checks that no single cluster takes over the training set. A loose KL threshold (1.5) makes T3 a light isotropy signal rather than a binding gate.

---

## Models and Datasets

| Role           | Model                                      | Notes                               |
| -------------- | ------------------------------------------ | ----------------------------------- |
| Student A      | `meta-llama/Meta-Llama-3-8B`               | 8-bit + LoRA (r=16, α=32, Q/K/V/O)  |
| Student B      | `mistralai/Mistral-7B-v0.3`                | 8-bit + LoRA (r=16, α=32, Q/K/V/O)  |
| Teacher        | `Qwen/Qwen2.5-7B-Instruct`                 | 8-bit, frozen                       |
| Reference      | Frozen copy of the active student          | Entropy scoring only                |
| Data — English | `HuggingFaceFW/fineweb` (2000 docs)        | Streamed, len > 50                  |
| Data — Spanish | `HuggingFaceFW/fineweb-2 · spa_Latn`       | Streamed, `langdetect == "es"` strict |

---

## Key Results · All Four Runs

### Accepted-pool vs. generated-pool (averaged across 5 rounds)

| Run            | Acceptance | Heaps β (acc avg) | Repetition (acc avg) | Entropy std ratio (acc / gen) |
| -------------- | :--------: | :---------------: | :------------------: | :---------------------------: |
| **Llama · EN** |    39 %    |       0.791       |        0.283         |             42 %              |
| **Mistral · EN** |  44 %    |       0.750       |        0.322         |             50 %              |
| **Llama · ES** |    22 %    |       0.743       |        **0.067**     |             46 %              |
| **Mistral · ES** |  21 %    |       0.710       |        **0.084**     |             39 %              |

**Headline:** T1 entropy compression is **~½ of generated std in every run**. Repetition is **crushed** in all four runs — even the worst (Mistral-EN, 0.322) is well below the unfiltered generator's 0.39–0.43 range. Spanish runs achieve **dramatically lower** repetition (0.04–0.10) because Spanish tokenisation produces denser, less-repeated n-grams. Heaps β never drops below the 0.52 collapse threshold in any run, all 5 rounds.

---

## Per-Run Results

Each run uses 80 candidates per round × 5 rounds = 400 generations. Blue line = generated; orange line = accepted (after all three gates).

### Llama-3-8B on English FineWeb

![Llama EN panel](figures/llama_en/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    49    |     0.802     |      0.273       |      3.741      |      0.294      |
| 2 |    29    |     0.794     |      0.291       |      3.618      |      0.389      |
| 3 |    29    |     0.793     |      0.296       |      3.762      |      0.298      |
| 4 |    30    |     0.787     |      0.268       |      3.800      |      0.340      |
| 5 |    20    |     0.781     |      0.289       |      3.713      |      0.164      |

**Read:** Heaps β extremely stable (0.78–0.80). Accepted repetition fixed in [0.27, 0.30] — a steady gap below the generator's 0.39. T1 std-ratio averages 42%.

### Mistral-7B-v0.3 on English FineWeb

![Mistral EN panel](figures/mistral_en/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    45    |     0.779     |      0.294       |      3.305      |      0.305      |
| 2 |    32    |     0.763     |      0.348       |      3.128      |      0.331      |
| 3 |    32    |     0.750     |      0.323       |      3.169      |      0.292      |
| 4 |    31    |     0.735     |      0.298       |      3.346      |      0.326      |
| 5 |    35    |     0.722     |      0.345       |      3.327      |      0.280      |

**Read:** Heaps β shows a gentle decline (0.78 → 0.72) — Mistral's larger cumulative pool (40k tokens) brings the slope down naturally. Acceptance rate is the highest of the four runs (44%).

### Llama-3-8B on Spanish FineWeb-2

![Llama ES panel](figures/llama_es/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    31    |     0.778     |    **0.099**     |      3.398      |      0.210      |
| 2 |    16    |     0.755     |    **0.073**     |      3.305      |      0.231      |
| 3 |    17    |     0.739     |    **0.046**     |      3.487      |      0.283      |
| 4 |    13    |     0.727     |    **0.077**     |      3.385      |      0.231      |
| 5 |    12    |     0.718     |    **0.039**     |      3.364      |      0.170      |

**Read:** Repetition is **an order of magnitude lower** than the English runs — Spanish tokenisation produces denser n-grams, so the filter has more headroom. Acceptance rate drops to 22% as the duplicate filter bites harder on the smaller Spanish output distribution.

### Mistral-7B-v0.3 on Spanish FineWeb-2

![Mistral ES panel](figures/mistral_es/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    24    |     0.767     |    **0.051**     |      3.096      |      0.193      |
| 2 |    12    |     0.743     |    **0.084**     |      2.982      |      0.142      |
| 3 |    15    |     0.709     |    **0.090**     |      3.347      |      0.231      |
| 4 |    19    |     0.677     |    **0.104**     |      3.039      |      0.214      |
| 5 |    13    |     0.655     |    **0.091**     |      3.025      |      0.176      |

**Read:** Lowest acceptance (21%) but lowest repetition floor. Heaps β decline is steeper (0.77 → 0.66) than the other three — Mistral on Spanish is the most strained configuration, but still well above the collapse threshold of 0.52.

---

## Cross-Run Comparison

### Heaps β across all four runs

| Round | Llama · EN | Mistral · EN | Llama · ES | Mistral · ES |
| ----- | :--------: | :----------: | :--------: | :----------: |
| R1    |   0.802    |    0.779     |   0.778    |    0.767     |
| R2    |   0.794    |    0.763     |   0.755    |    0.743     |
| R3    |   0.793    |    0.750     |   0.739    |    0.709     |
| R4    |   0.787    |    0.735     |   0.727    |    0.677     |
| R5    |   0.781    |    0.722     |   0.718    |    0.655     |
| Δ     |  −0.021    |   −0.057     |  −0.060    |   −0.112     |

**Llama-EN is the most stable**; **Mistral-ES drifts the most**. All four remain above the 0.52 paper-failure threshold.

### Repetition across all four runs

| Round | Llama · EN | Mistral · EN | Llama · ES | Mistral · ES |
| ----- | :--------: | :----------: | :--------: | :----------: |
| R1    |   0.273    |    0.294     |   0.099    |    0.051     |
| R2    |   0.291    |    0.348     |   0.073    |    0.084     |
| R3    |   0.296    |    0.323     |   0.046    |    0.090     |
| R4    |   0.268    |    0.298     |   0.077    |    0.104     |
| R5    |   0.289    |    0.345     |   0.039    |    0.091     |
| avg   |   0.283    |    0.322     |   0.067    |    0.084     |

Spanish runs have **~4× lower repetition** than English runs — a function of denser tokenisation in Spanish, not a difference in the protocol.

### Acceptance rate per round

| Round | Llama · EN | Mistral · EN | Llama · ES | Mistral · ES |
| ----- | :--------: | :----------: | :--------: | :----------: |
| R1    |    49      |     45       |    31      |     24       |
| R2    |    29      |     32       |    16      |     12       |
| R3    |    29      |     32       |    17      |     15       |
| R4    |    30      |     31       |    13      |     19       |
| R5    |    20      |     35       |    12      |     13       |
| Σ     |   **157**  |   **175**    |   **89**   |    **83**    |

English runs accept more samples per round; Spanish runs accept fewer because the semantic-duplicate filter bites harder when the model's output distribution is narrower. All four runs have plenty of accepted tokens for fine-tuning.

---

## Installation

### Requirements

- Python 3.10+
- CUDA 12.1+
- ~24 GB GPU VRAM (tested on a single T4 / A100 with 8-bit quantisation)

### Setup

```bash
git clone https://github.com/Swiftzz22/ACP-Anti-Collapse-Protocol
cd ACP-Anti-Collapse-Protocol

python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

pip install -r requirements.txt

cp .env.example .env
# Edit .env: HF_TOKEN=hf_your_token_here
```

> **Gated models:** `meta-llama/Meta-Llama-3-8B`, `mistralai/Mistral-7B-v0.3`, and `Qwen/Qwen2.5-7B-Instruct` all require accepting their licences on the HuggingFace Hub before download.

---

## Quickstart

The four runs live in separate notebooks. Open the one matching the configuration you want and run top to bottom:

| Notebook                                  | Student              | Dataset               |
| ----------------------------------------- | -------------------- | --------------------- |
| `notebooks/ANTIFIN_LLAMA_RESULTS_FINAL.ipynb`  | Llama-3-8B    | FineWeb (EN)          |
| `notebooks/ANTIFIN_MISTRAL_FINAL.ipynb`        | Mistral-7B-v0.3 | FineWeb (EN)         |
| `notebooks/ANTIFIN_Spanish_Llama.ipynb`        | Llama-3-8B    | FineWeb-2 (ES)        |
| `notebooks/ANTIFIN_Spanish_Mistral.ipynb`      | Mistral-7B-v0.3 | FineWeb-2 (ES)       |

Each notebook is self-contained and produces the same five metric plots that appear in the per-run sections above.

### Adjusting key hyperparameters

The most impactful knobs are near the top of every notebook:

```python
# T1 — entropy band
ENT_LOW_Q, ENT_HIGH_Q = 18, 82      # percentile band on candidate entropies
EMA_WEIGHT            = 0.7         # smoothing across rounds

# T2 — rare-token + novelty
T2_MIN_TAIL  = 0.05                 # hard tail floor
T2_HIGH_TAIL = 1.0
T2_HIGH_NOV  = 10.0
DUP_COSINE   = 0.94                 # semantic duplicate cutoff
TAIL_EMA_ALPHA = 0.03

# T3 — topic isotropy
T3_KL_THRESHOLD = 1.5
NUM_CLUSTERS    = 8

# Round budget
ROUNDS         = 5
PROMPTS_ROUND  = 40                 # × 2 modes = 80 candidates / round
```

---

## Architecture

### T1 — Entropy Banding

```
LOW_t, HIGH_t = percentile(H_gen_t, [18, 82])           # band from current round
LOW   = EMA * LOW_{t-1}  + (1-EMA) * LOW_t              # smooth across rounds
HIGH  = EMA * HIGH_{t-1} + (1-EMA) * HIGH_t
accept(x) ⇔ LOW ≤ entropy(x; reference_model) ≤ HIGH
```

The reference model is a frozen copy of the student; entropy is `loss / log(2)` on a 128-token prefix.

### T2 — Tail + Novelty + Dedup

```
tail(x)    = % tokens in tail_set       (EMA-smoothed bottom-10%, α=0.03)
novelty(x) = % new 3-grams              (vs running seen_3grams memory)

t2_pass(x) ⇔  tail(x) ≥ 0.05  AND  (tail(x) ≥ 1.0
                                   OR novelty(x) ≥ 10
                                   OR (tail(x) ≥ 0.5 AND novelty(x) ≥ 5))

# After t2_pass:
reject if cosine(emb(x), emb(prev)) ≥ 0.94 for any prev ∈ accepted_pool
reject if template_signature(x) ∈ seen_templates
```

### T3 — Domain Isotropy

```
cluster(x)    = KMeans.predict(SBERT(x))                # 8 clusters
target_dist   = init_cluster_distribution               # frozen at R0
current_dist  = (cluster_counts + 1) / (N + 8)

t3_pass(x) ⇔  KL(current_dist ⊕ x, target_dist) ≤ 1.5
```

---

## Experimental Settings

| Setting                       | Value                                                              |
| ----------------------------- | ------------------------------------------------------------------ |
| Rounds                        | 5                                                                  |
| Candidates per round          | 80 (40 prompts × 2 generation modes)                               |
| Generation modes              | plain continuation + chain-of-thought                              |
| Max new tokens per generation | 32 (plain) / 16 (CoT)                                              |
| Sampling                      | `top_p = 0.95`, `temperature = 1.0` (plain) / `0.9` (CoT)          |
| Student fine-tune             | lr = 7e-6, batch = 1 × 4 grad-accum, 1 epoch / round               |
| Optimiser                     | `paged_adamw_8bit`, fp16, gradient checkpointing                   |
| Train set per round           | round-only accepted (not cumulative)                               |
| Random seed                   | 42 unless noted                                                    |

---

## Reproducibility Notes

- All random seeds fixed at `42` unless noted.
- 8-bit quantisation (`load_in_8bit=True`) is used for student, teacher, and reference model alike.
- The reference model is a **separate frozen copy** of the student — its entropy scoring is unaffected by LoRA updates.
- The tail reference is initialised on 1000 seed documents (not 200) for stability, and updated each round via slow EMA (α=0.03).
- Spanish data is pre-filtered with `langdetect == "es"` to guarantee Spanish-only inputs.
- The four notebooks produce identical metric printouts (`Heaps β`, `Tail Mass`, `Repetition`, `Entropy Mean/Std`) — figures in this README are the matplotlib outputs of those notebooks.

---

## Limitations and Honest Framing

This work is a **reduced ACP implementation**. Two simplifications from the original protocol:

1. **T3 is light.** Only the domain-cluster KL check is implemented; the W1 temporal-stratification cap and style-entropy floor from the original paper are not. At the chosen threshold (1.5), T3 rarely binds.
2. **T4 (Red-Queen Critics + counterfactual recomposition) is omitted entirely.**

Our results should be read as evidence that **T1 + T2 with a real teacher and proper EMA smoothing is sufficient to defeat the repetition-collapse failure mode** under self-distillation, across two student backbones and two languages.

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
