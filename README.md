# ACP: An Anti-Collapse Protocol for Recursive Self-Fine-Tuning

> Empirical study of repeated self-distillation under quality-gate filtering.
> Two student backbones (Llama-3-8B, Mistral-7B-v0.3) × three languages
> (English, Spanish, Hindi).  Anonymous submission — do not distribute.

---

## Overview

**Language models that learn from their own outputs collapse.** Repeated rounds of fine-tuning on a model's own generations are known to flatten the long tail of the vocabulary, inflate repetition, and lock outputs onto a small set of stylistic templates ("model collapse"). The danger grows as the open web fills with model-generated text — eventually, every training mixture contains synthetic content.

**The Anti-Collapse Protocol (ACP)** is a closed-loop filter that wraps a teacher–student generation/fine-tuning pipeline with three quality gates designed to reject collapse-inducing samples before they enter the training set:

```
T1 (entropy banding)  ∩  T2 (tail + novelty + dedup)  ∩  T3 (topic isotropy)
```

Only generations that pass all three are admitted into the student's next round of fine-tuning. We evaluate ACP across **five runs** — two student backbones (Llama-3-8B and Mistral-7B-v0.3) crossed with three languages (English, Spanish, Hindi) — to test whether the protocol holds independently of model family and language.

![ACP Overview](figures/acp_overview.png)

_The full ACP closed loop. **Step 1** synthesises candidates with a Qwen2.5-7B-Instruct teacher; **Step 2** screens them through three interlocked gates (T1 entropy banding, T2 tail + novelty + dedup, T3 domain isotropy); **Step 3** fine-tunes the student on the cumulative accepted set; **Step 4** measures pre-registered diagnostics; **Step 5** refreshes the entropy band and reseeds prompts. The loop runs cumulatively across five rounds, separately for each of the five (student × language) configurations._

---

## The Three Gates

### T1 · Entropy Banding

Each candidate is scored for per-token entropy against a **frozen reference model** (a separate copy of the student that never updates). On every round, the entropy band is recomputed fresh from the **q20 – q80 percentile range** of the current round's candidate entropies. Samples outside the band are rejected. **Too low** means clichéd or memorised text; **too high** means noise. T1 keeps the training pool in the learnable middle.

> Implementation detail: there is no smoothing across rounds — the band is re-derived from each round's generation pool. This makes T1 adaptive to the student's evolving distribution.

### T2 · Tail + Novelty + Dedup

A sample passes T2 only if **all three** independent checks hold:

1. **Tail-mass floor (seed-anchored).** The rare-token set is the bottom 10 % of the seed-corpus vocabulary (computed once on the first 500 documents). The floor is fixed at `0.8 × seed_tail_mass` — never updated, never moves.
2. **Novelty.** A sample passes if its share of previously-unseen 3-grams is high (`novelty ≥ 6 %`) **or** it has a combined signal (`tail ≥ 0.5 % AND novelty ≥ 3 %`).
3. **Dedup.** After (1) and (2), the sample is rejected if its sentence embedding has cosine similarity ≥ 0.93 to any previously accepted sample, **or** if its delexicalised first-8-word template signature has been seen before.

Together, T2 protects the long tail of the vocabulary and prevents recursive rounds from converging on a small set of common phrasings or stylistic templates.

### T3 · Domain Isotropy

Documents are grouped into 8 KMeans clusters over sentence-transformer embeddings (warmup: first 50 samples auto-pass). For each new sample, T3 checks that the running cluster distribution would remain close to the seed distribution (`KL ≤ 1.5`) after adding it. A loose threshold by design — T3 is a light isotropy signal rather than a binding gate.

---

## Models and Datasets

| Role            | Model                                       | Notes                              |
| --------------- | ------------------------------------------- | ---------------------------------- |
| Student A       | `meta-llama/Meta-Llama-3-8B`                | 8-bit + LoRA (r=16, α=32, Q/K/V/O) |
| Student B       | `mistralai/Mistral-7B-v0.3`                 | 8-bit + LoRA (r=16, α=32, Q/K/V/O) |
| Teacher         | `Qwen/Qwen2.5-7B-Instruct`                  | 8-bit, frozen                      |
| Reference       | Frozen copy of the active student           | Entropy scoring only               |
| Data — English  | `HuggingFaceFW/fineweb` (2000 docs)         | Streamed, `len > 50`               |
| Data — Spanish  | `HuggingFaceFW/fineweb-2 · spa_Latn`        | Streamed, `langdetect == "es"`     |
| Data — Hindi    | `HuggingFaceFW/fineweb-2 · hin_Deva`        | Streamed, Devanagari-only filter   |
| Embedder · EN   | `all-MiniLM-L6-v2`                          | For T3 clustering + dedup          |
| Embedder · ES, HI | `paraphrase-multilingual-MiniLM-L12-v2`   | Multilingual replacement           |

Chain-of-thought generation prompts are language-matched:

```python
# English: prompt + "\nLet's think step by step in detail and write."
# Spanish: prompt + "\nPensemos paso a paso en detalle y escribamos."
# Hindi:   prompt + "\nआइए चरण दर चरण विस्तार से सोचें और लिखें।"
```

---

## Key Results · All Five Runs

### Accepted-pool vs. generated-pool, averaged across 5 rounds

| Run               | Acceptance | Heaps β (acc avg) | Repetition (acc avg) | Entropy std ratio (acc / gen) |
| ----------------- | :--------: | :---------------: | :------------------: | :---------------------------: |
| **Llama · EN**    |    39 %    |       0.791       |        0.283         |             42 %              |
| **Mistral · EN**  |    44 %    |       0.750       |        0.322         |             50 %              |
| **Llama · ES**    |    22 %    |       0.743       |       **0.067**      |             46 %              |
| **Mistral · ES**  |    21 %    |       0.710       |       **0.084**      |             39 %              |
| **Llama · HI**    |    21 %    |       0.589       |        0.252         |             45 %              |

**Headline.** T1 entropy compression is **≈ ½ of generated std in every run**. Repetition is **crushed** in all five runs — the worst case (Mistral-EN, 0.322) is still well below the unfiltered generator's 0.39 – 0.49 range. Spanish runs achieve **dramatically lower** repetition (0.04 – 0.10) thanks to denser tokenisation. Hindi is the **hardest configuration** — accepted Heaps β starts at 0.65 and ends at 0.54, the closest any run comes to the paper's 0.52 collapse threshold — but it stays above it.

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

**Read.** Heaps β extremely stable (0.78 – 0.80). Accepted repetition fixed in [0.27, 0.30] — a steady gap below the generator's 0.39. T1 std-ratio averages 42 %.

### Mistral-7B-v0.3 on English FineWeb

![Mistral EN panel](figures/mistral_en/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    45    |     0.779     |      0.294       |      3.305      |      0.305      |
| 2 |    32    |     0.763     |      0.348       |      3.128      |      0.331      |
| 3 |    32    |     0.750     |      0.323       |      3.169      |      0.292      |
| 4 |    31    |     0.735     |      0.298       |      3.346      |      0.326      |
| 5 |    35    |     0.722     |      0.345       |      3.327      |      0.280      |

**Read.** Heaps β shows a gentle decline (0.78 → 0.72) — Mistral's larger cumulative pool (≈ 40k tokens) brings the slope down naturally. Acceptance rate is the highest of the five runs (44 %).

### Llama-3-8B on Spanish FineWeb-2

![Llama ES panel](figures/llama_es/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    31    |     0.778     |     **0.099**    |      3.398      |      0.210      |
| 2 |    16    |     0.755     |     **0.073**    |      3.305      |      0.231      |
| 3 |    17    |     0.739     |     **0.046**    |      3.487      |      0.283      |
| 4 |    13    |     0.727     |     **0.077**    |      3.385      |      0.231      |
| 5 |    12    |     0.718     |     **0.039**    |      3.364      |      0.170      |

**Read.** Repetition is **an order of magnitude lower** than the English runs — denser Spanish tokenisation gives the filter more headroom. Acceptance rate drops to 22 % as the duplicate filter bites harder on the narrower Spanish output distribution.

### Mistral-7B-v0.3 on Spanish FineWeb-2

![Mistral ES panel](figures/mistral_es/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    24    |     0.767     |     **0.051**    |      3.096      |      0.193      |
| 2 |    12    |     0.743     |     **0.084**    |      2.982      |      0.142      |
| 3 |    15    |     0.709     |     **0.090**    |      3.347      |      0.231      |
| 4 |    19    |     0.677     |     **0.104**    |      3.039      |      0.214      |
| 5 |    13    |     0.655     |     **0.091**    |      3.025      |      0.176      |

**Read.** Lowest acceptance (21 %) but lowest repetition floor. Heaps β decline is steeper (0.77 → 0.66) than the other four English-and-Spanish runs — Mistral on Spanish is more strained, but still well above the 0.52 collapse threshold.

### Llama-3-8B on Hindi FineWeb-2

![Llama HI panel](figures/llama_hi/panel.png)

| R | Accepted | Heaps β (acc) | Repetition (acc) | Entropy μ (acc) | Entropy σ (acc) |
| - | :------: | :-----------: | :--------------: | :-------------: | :-------------: |
| 1 |    20    |     0.650     |      0.237       |      2.885      |      0.379      |
| 2 |    17    |     0.616     |      0.246       |      2.591      |      0.258      |
| 3 |    20    |     0.579     |      0.285       |      2.630      |      0.191      |
| 4 |    14    |     0.557     |      0.240       |      2.583      |      0.160      |
| 5 |    13    |     0.542     |      0.254       |      2.687      |      0.246      |

**Read.** Hindi is the hardest configuration. Generated repetition is **0.49** (vs. ≈ 0.39 in English) because Llama is much less fluent in Hindi than in English, so it loops on the same patterns more. The accepted-pool repetition is still **half of generated** (0.24 vs 0.49). Heaps β drops from 0.65 to 0.54 over 5 rounds — close to the paper's 0.52 failure threshold but never crossing it. Acceptance is 21 %.

---

## Cross-Run Comparison

### Heaps β across all five runs

| Round | Llama · EN | Mistral · EN | Llama · ES | Mistral · ES | Llama · HI |
| ----- | :--------: | :----------: | :--------: | :----------: | :--------: |
| R1    |   0.802    |    0.779     |   0.778    |    0.767     |   0.650    |
| R2    |   0.794    |    0.763     |   0.755    |    0.743     |   0.616    |
| R3    |   0.793    |    0.750     |   0.739    |    0.709     |   0.579    |
| R4    |   0.787    |    0.735     |   0.727    |    0.677     |   0.557    |
| R5    |   0.781    |    0.722     |   0.718    |    0.655     |   0.542    |
| Δ     |  −0.021    |   −0.057     |  −0.060    |   −0.112     |  −0.108    |

**Llama-EN is the most stable**; **Mistral-ES and Llama-HI drift the most**. All five remain above the 0.52 paper-failure threshold.

### Repetition across all five runs

| Round | Llama · EN | Mistral · EN | Llama · ES | Mistral · ES | Llama · HI |
| ----- | :--------: | :----------: | :--------: | :----------: | :--------: |
| R1    |   0.273    |    0.294     |   0.099    |    0.051     |   0.237    |
| R2    |   0.291    |    0.348     |   0.073    |    0.084     |   0.246    |
| R3    |   0.296    |    0.323     |   0.046    |    0.090     |   0.285    |
| R4    |   0.268    |    0.298     |   0.077    |    0.104     |   0.240    |
| R5    |   0.289    |    0.345     |   0.039    |    0.091     |   0.254    |
| avg   |   0.283    |    0.322     |   0.067    |    0.084     |   0.252    |

Spanish runs have **≈ 4× lower repetition** than English runs — a function of denser tokenisation in Spanish, not a difference in the protocol. Hindi repetition (0.25) is comparable to English despite the model's lower Hindi fluency, because the filter is doing more work to suppress it (generator repetition is 0.49 in Hindi vs 0.39 in English).

### Acceptance rate per round

| Round | Llama · EN | Mistral · EN | Llama · ES | Mistral · ES | Llama · HI |
| ----- | :--------: | :----------: | :--------: | :----------: | :--------: |
| R1    |    49      |     45       |    31      |     24       |    20      |
| R2    |    29      |     32       |    16      |     12       |    17      |
| R3    |    29      |     32       |    17      |     15       |    20      |
| R4    |    30      |     31       |    13      |     19       |    14      |
| R5    |    20      |     35       |    12      |     13       |    13      |
| Σ     |   **157**  |   **175**    |   **89**   |    **83**    |   **84**   |

English runs accept more samples per round; Spanish and Hindi runs accept fewer because the semantic-duplicate filter bites harder when the model's output distribution is narrower. All five runs have enough accepted tokens for fine-tuning.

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

The five runs live in separate notebooks. Open the one matching the configuration you want and run top to bottom:

| Notebook                                       | Student              | Dataset                     |
| ---------------------------------------------- | -------------------- | --------------------------- |
| `notebooks/ANTIFIN_LLAMA_RESULTS_FINAL.ipynb`  | Llama-3-8B           | FineWeb (English)           |
| `notebooks/ANTIFIN_MISTRAL_FINAL.ipynb`        | Mistral-7B-v0.3      | FineWeb (English)           |
| `notebooks/ANTIFIN_Spanish_Llama.ipynb`        | Llama-3-8B           | FineWeb-2 spa_Latn          |
| `notebooks/ANTIFIN_Spanish_Mistral.ipynb`      | Mistral-7B-v0.3      | FineWeb-2 spa_Latn          |
| `notebooks/ANTIFIN_Hindi_Llama.ipynb`          | Llama-3-8B           | FineWeb-2 hin_Deva          |

Each notebook is self-contained and produces the same five metric plots that appear in the per-run sections above.

### Key hyperparameters

The most impactful knobs are near the top of every notebook:

```python
# T1 — entropy band (recomputed each round, no smoothing)
ENT_LOW_Q, ENT_HIGH_Q = 20, 80      # percentile band on current round's entropies

# T2 — tail + novelty + dedup
SEED_TAIL_FRACTION = 0.10           # bottom 10% of seed vocab is the "tail"
TAIL_FLOOR_ALPHA   = 0.8            # SEED_TAIL_FLOOR = 0.8 * seed_tail_mass
NOV_HIGH           = 6              # novelty threshold (%)
NOV_COMBO          = 3              # combo novelty threshold
TAIL_COMBO         = 0.5            # combo tail threshold (%)
DUP_COSINE         = 0.93           # semantic duplicate cutoff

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
H_gen_t      = [ entropy(x ; reference_model)  for x in generated_t ]
LOW_t, HIGH_t = percentile(H_gen_t, [20, 80])             # fresh each round
accept(x)    ⇔ LOW_t ≤ entropy(x ; reference_model) ≤ HIGH_t
```

The reference model is a frozen copy of the student; entropy is `loss / log(2)` on a 128-token prefix.

### T2 — Tail + Novelty + Dedup

```
# Seed-anchored floor, computed once on first 500 docs
seed_tail_set, seed_tail_mass = bottom_decile(tokens of seed[:500])
SEED_TAIL_FLOOR = 0.8 × seed_tail_mass        # fixed forever, never updated

tail(x)    = % tokens of x in seed_tail_set
novelty(x) = % new 3-grams in x vs running seen_3grams memory

tail_ok      = tail(x) ≥ SEED_TAIL_FLOOR * 10
high_novelty = novelty(x) ≥ 6
combo        = tail(x) ≥ 0.5  AND  novelty(x) ≥ 3

t2_pass(x) ⇔  tail_ok  AND  (high_novelty  OR  combo)

# After t2_pass, two additional rejections:
reject if max_cosine(emb(x), accepted_pool) ≥ 0.93
reject if template_signature(x) ∈ seen_templates
```

### T3 — Domain Isotropy

```
cluster(x)    = KMeans(8).predict(SBERT(x))             # SBERT = MiniLM (multilingual for ES/HI)
target_dist   = seed_cluster_distribution               # frozen at R0 on first 500 docs

# Warmup: first 50 samples auto-pass
current_dist  = (cluster_counts + 1) / (N + 8)
t3_pass(x) ⇔  KL(current_dist with x added, target_dist) ≤ 1.5
```

---

## Experimental Settings

| Setting                       | Value                                                              |
| ----------------------------- | ------------------------------------------------------------------ |
| Rounds                        | 5                                                                  |
| Candidates per round          | 80 (40 prompts × 2 generation modes)                               |
| Generation modes              | plain continuation + language-matched chain-of-thought             |
| Max new tokens                | EN/ES 32 (plain) / 16 (CoT)  ·  HI 50 (plain) / 40 (CoT)           |
| Sampling                      | `top_p = 0.95`, `temperature = 1.0` (plain) / `0.9 – 1.0` (CoT)    |
| Student fine-tune             | lr = 7e-6, batch = 1 × 4 grad-accum, 1 epoch / round               |
| Optimiser                     | `paged_adamw_8bit`, fp16, gradient checkpointing                   |
| Train set per round           | cumulative accepted pool (`global_dataset`)                        |
| Random seed                   | 42 unless noted                                                    |

---

## Reproducibility Notes

- All random seeds fixed at `42` unless noted.
- 8-bit quantisation (`load_in_8bit=True`) is used for student, teacher, and reference model alike.
- The reference model is a **separate frozen copy** of the student — its entropy scoring is unaffected by LoRA updates.
- The tail floor is computed **once** on the first 500 documents of the seed corpus and never refreshed; the tail set is likewise fixed at initialisation.
- Spanish and Hindi data are pre-filtered (`langdetect`, Devanagari-only regex) to guarantee target-language-only inputs.
- The five notebooks produce identical metric printouts (`Heaps β`, `Tail Mass`, `Repetition`, `Entropy Mean/Std`) — figures in this README are the matplotlib outputs of those notebooks.

---

## Limitations and Honest Framing

This work is a **reduced ACP implementation**. Two simplifications from the original protocol:

1. **T3 is light.** Only the domain-cluster KL check is implemented; the W1 temporal-stratification cap and style-entropy floor from the original paper are not. At the chosen threshold (1.5), T3 rarely binds.
2. **T4 (Red-Queen Critics + counterfactual recomposition) is omitted entirely.**

Our results should be read as evidence that **T1 + T2 with a real teacher and seed-anchored floors is sufficient to defeat the repetition-collapse failure mode** under self-distillation, across two student backbones and three languages (including a low-fluency one).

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
