# E000035 — Lion against AdamW with ternary weights in a small character-level transformer

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000035 |
| Techniques | Lion optimizer, AdamW, ternary weights (absmean, straight-through), small transformer, independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered two-sided test with 10 seeds and independent tuning for each optimizer: AdamW beats Lion with ternary weights by 0.0225 nats/char (d = 2.16, Holm p = 0.0003), a clear answer to the queue's original idea that sign updates suit ternary weights; Lion is stable here: 0 diverged and 0 failed-to-train runs among the 40 final runs and the 48 tuning trials, so the loss gap is not an instability artefact; In full precision Lion is not worse (-0.0110 nats/char, CI spans 0), so the ternary result is specific to ternary weights, not a bad Lion setup / − The full-precision comparison is inconclusive (not equivalent within +-0.02 and not a difference), so the contrast between precisions rests on a significant ternary result and a non-significant full-precision one; The best ternary AdamW learning rate (0.0079) is near the upper edge of its range (0.01) and the ternary Lion arm won with trial 1 of 12: a 12-trial search for Lion may be shallow; One text, character level, 0.84 M parameters, 3 000 steps: no tokenized text, no larger models |
| Potential benefits | Tells us to keep AdamW for ternary weights in small models: the sign update of Lion does not fit the ternary quantizer better, and costs 0.023 nats/char |
| Processing time | 02:06:38 |
| Conclusion | H1 is supported, but against Lion: with ternary hidden weights Lion is worse than AdamW by +0.0225 nats/char (95% CI [+0.0128, +0.0323], d = 2.16, Holm p = 0.0003), while in full precision the difference is inconclusive (Lion -0.0110, CI [-0.0247, +0.0027], Holm p = 0.11, not equivalent within +-0.02), after 3 000 steps, 12 independent tuning trials per optimizer and 10 seeds. No arm diverged or failed to train, so the F-014 instability of Lion was not seen in this setup. The ternary penalty is +0.0424 nats/char with AdamW and +0.0760 with Lion (exploratory). |
| Concluded on | 2026-12-25 |
| Fields that may benefit | efficient language models, low-precision training, optimization |
| Relevance at conclusion | 2.40 |
| Relevance at last commit | 2.40 |
| DOI (Zenodo) | [10.5281/zenodo.25643956](https://doi.org/10.5281/zenodo.25643956) (all versions); v1.0.0: [10.5281/zenodo.25643957](https://doi.org/10.5281/zenodo.25643957) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000035](https://huggingface.co/datasets/Vigomba/experimentsAI-E000035) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.40 · ERS at last commit: 2.40 · Total processing time: 02:06:37 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; arms ran in two parallel groups, so the wall time was about 1.1 h) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `4397035` (pushed to `origin/exp/E000035` before the first tuning run).

## 1. Intention and hypothesis

Lion updates every weight by the sign of an interpolated momentum, so each step has the same magnitude whatever the gradient scale. That looks compatible with ternary weights, whose forward value only depends on the sign and relative size of a latent weight, and Lion is reported to be robust to quantization of gradients and optimizer states. E000005 compared Muon, AdamW and Lion in full precision, and in our own earlier runs 6 of 12 Lion tuning trials were unstable (F-014). The question is whether Lion fits ternary training better than AdamW.

- **Arms (4):** `tern_adamw` (baseline), `tern_lion` (treatment), `fp_adamw`, `fp_lion` (full-precision twins that separate a ternary-specific effect from a general optimizer effect). Ternary = absmean ternary weights with straight-through estimator on the 16 hidden matrices; embeddings, LayerNorm and the output layer stay in full precision. Both optimizers update all parameters; weight decay on the 16 hidden matrices only (as E000005).
- **Primary metric:** mean test loss (nats per character) after 3 000 steps; 10 seeds per arm.
- **Confirmatory family (Holm over 2, two-sided, TOST margin ±0.02 nats/char):** `tern_lion` − `tern_adamw`; `fp_lion` − `fp_adamw`. Rule: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; otherwise inconclusive.
- **H1:** at least one of the two differs by at least 0.02 nats/char. **H0:** both are equivalent within ±0.02. The hypothesis is two-sided: the queue text said Lion would win, but the unstable Lion trials of F-014 make a loss equally possible.
- **Divergence is an outcome (defined before the run):** a non-finite loss is "diverged"; a test loss above 3.0 nats/char (unigram level, 3.3) is "failed to train". Both are counted per arm and per tuning trial; a diverged final run enters the mean as 10.0.
- **Exploratory (no correction):** ternary penalty under each optimizer (`tern_adamw` − `fp_adamw`, `tern_lion` − `fp_lion`) and its difference; share of tuning trials that diverged or failed; seconds per run.
- **Expectation written before the run:** Lion is not better than AdamW in full precision (E000005); with ternary weights no direction is predicted.
- **Source of the question / literature (two real searches, 2026-12-25):** Lion is tuned separately from AdamW and needs a smaller learning rate (2302.06675, 2605.10335 in the results); Lion is robust to quantizing gradients and optimizer states but ternary weights were not studied (2310.07147); in a 2025 comparison Lion and AdamW reached similar loss, with AdamW best downstream (2507.08472). No paper was found that trains ternary weights with Lion.

## 2. Methodology

### 2.1 Data and model
Tiny Shakespeare, character level, 90% / 5% / 5% contiguous split (as E000005, E000016, E000029). GPT of E000029: 4 layers, d = 128, 4 heads, FFN 4·d, context 128, dropout 0.1, pre-LayerNorm, about 0.84 M parameters.

### 2.2 Training and tuning (fixed before the first run, `configs/search_space.yaml`)
Batch 64, 3 000 steps, 5% warm-up, cosine to 10%, bf16 autocast. **Per arm:** 12 random-search trials of three hyperparameters (AdamW: lr in [1e-4, 1e-2], weight decay in [1e-3, 0.3], β2 in [0.9, 0.999]; Lion: lr in [3e-5, 3e-3], weight decay in [1e-2, 1], β2 in [0.9, 0.99], the ranges of E000005, so each optimizer searches its own region) with **independent random draws per arm**, each **as long as the final run (3 000 steps)**, tuning seed 1000, validation loss; the **3 best trials are re-run with tuning seeds 1001 and 1002**; the winner has the lowest mean validation loss over its three tuning seeds; then 10 final seeds (0–9) on the test split. Both optimizers tune the same number of hyperparameters (3).

### 2.3 Statistics
Welch two-sided on the per-seed test loss, 95% CI, Cohen's d, Holm over the 2 confirmatory comparisons, TOST margin ±0.02 nats/char (as E000016 and E000033; chosen from the expected seed noise, not from a pilot).

### 2.4 Reproduce
```bash
cd experiments/E000035-lion-ternary-weights
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads Tiny Shakespeare (about 1.1 MB) on first use.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic. Seconds per run are indicative only (arms run in parallel groups).

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted. No tuning trial and no final run diverged or failed to train.

### 3.1 Main result

| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Failed to train (> 3.0) | Tuning: best val / median val (12 trials), trials diverged / failed |
|---|---|---|---|---|---|---|---|
| fp_adamw | 10 | 1.5809 ± 0.0134 | [1.5713, 1.5905] | 47 | 0 | 0 | 1.4076 / 1.4689, 0 / 0 |
| fp_lion | 10 | 1.5699 ± 0.0157 | [1.5587, 1.5811] | 70 | 0 | 0 | 1.4055 / 1.4381, 0 / 0 |
| tern_adamw | 10 | 1.6233 ± 0.0105 | [1.6158, 1.6309] | 60 | 0 | 0 | 1.5032 / 1.5924, 0 / 0 |
| tern_lion | 10 | 1.6459 ± 0.0103 | [1.6385, 1.6533] | 83 | 0 | 0 | 1.5153 / 1.5816, 0 / 0 |

### 3.2 Confirmatory and exploratory comparisons

Confirmatory differences (treatment minus baseline, nats/char, positive = treatment worse; Welch; Holm over 2 comparisons; TOST margin ±0.02)

| Comparison | Δ (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| tern_lion_vs_tern_adamw | +0.0225 | [+0.0128, +0.0323] | +2.16 | 0.0001 | 0.0003 | 0.7043 | no |
| fp_lion_vs_fp_adamw | -0.0110 | [-0.0247, +0.0027] | -0.75 | 0.1092 | 0.1092 | 0.0925 | no |
| tern_adamw_vs_fp_adamw (exploratory) | +0.0424 | [+0.0311, +0.0538] | +3.53 | 0.0000 | nan | 0.9997 | no |
| tern_lion_vs_fp_lion (exploratory) | +0.0760 | [+0.0634, +0.0886] | +5.72 | 0.0000 | nan | 1.0000 | no |

**Reading by the pre-registered rule** (Holm-significant and |Δ| ≥ 0.02 nats/char: difference; TOST significant: equivalent): with ternary weights Lion is a **difference** (worse by 0.0225); in full precision the result is **inconclusive** (Lion lower by 0.0110, CI spans zero, equivalence not shown). H1 is supported, in the direction opposite to the queue's original wording (Lion better); the design was two-sided.

### 3.3 Unexpected and negative findings
- The instability of Lion seen in E000005 (6 of 12 trials, F-014) did not appear here: 0 of 24 Lion tuning trials diverged or failed to train.
- The ternary penalty is +0.0424 nats/char with AdamW and +0.0760 with Lion (exploratory): ternary weights cost Lion about 1.8 times as much.
- The best ternary AdamW learning rate (0.0079) is near the upper edge of its range (0.01), and the best ternary Lion trial is trial 1 of 12 (learning rate 0.00106); the difference in ternary arms may partly reflect a shallow 12-trial search.
- Lion arms run 1.4 to 1.5 times slower per run than AdamW arms here (70 s against 47 s in full precision, 83 s against 60 s ternary), because arms ran in parallel groups on a shared GPU; seconds per run are indicative only.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 seeds vary initialization and the order of the random training windows on one fixed text and one fixed contiguous train/validation/test split, so the intervals describe initialization and mini-batch variance only.
- **Tuning.** 12 trials per arm with independent draws, tuning as long as the final run, 3 tuning seeds for the best candidates, the same number of tuned hyperparameters per arm; the Lion ranges follow E000005 and a winner at an edge of its range is reported. A 12-trial random search is a noisy optimum, and an optimizer whose good region is narrow (Lion, F-014) is at a disadvantage in a shallow search; a Lion loss could therefore reflect the search, not the optimizer.
- **Compute.** Equal steps and batch size; Lion needs less optimizer memory (one momentum buffer) and is slightly cheaper per step; no compute matching is claimed.
- **Fixed settings.** Momentum β1 = 0.9 for both optimizers, the absmean quantizer, dropout 0.1, warm-up 5% and the cosine schedule are fixed, not tuned.
- **Power.** A difference of 0.02 nats/char against seed SD of about 0.01–0.02 is detectable with 10 seeds; a larger SD in an unstable arm lowers power and the verdict then reads "inconclusive".
- **Multiple comparisons.** Holm over the 2 confirmatory comparisons; the rest is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One text, character level, 3 000 steps, 0.84 M parameters, d = 128, 4 layers; no tokenized text, no larger models.
- **Results-time caveats.** The ternary AdamW arm sits near the top of its learning-rate range and the Lion search is 12 trials: a deeper search could move either arm; 3 000 steps with a cosine schedule favours the optimizer whose best region is wide.

### 3.5 Findings registered
- **F-131 (negative):** with ternary weights Lion is worse than AdamW by +0.0225 nats/char (d = 2.16).
- **F-132 (null):** in full precision the Lion-AdamW difference (-0.0110) is inconclusive.
- **F-133 (negative):** the ternary penalty is +0.0424 (AdamW) and +0.0760 (Lion) nats/char (exploratory).

## 4. Paper draft

**Abstract.** Lion updates weights by the sign of an interpolated momentum, which looks compatible with ternary weights, and no work was found that trains ternary weights with it. We compared Lion with AdamW in a 4-layer character transformer with ternary (absmean, straight-through) hidden weights and in full precision, each optimizer tuned separately with 12 independent trials as long as the final run, the best 3 confirmed on two more tuning seeds, and 10 final seeds. With ternary weights Lion is worse than AdamW by +0.0225 nats/char (95% CI [+0.0128, +0.0323], d = 2.16, Holm p = 0.0003); in full precision the difference is inconclusive (-0.0110, CI [-0.0247, +0.0027]). Neither optimizer diverged. The ternary penalty is +0.0424 with AdamW and +0.0760 with Lion.

**Discussion.** The sign update of Lion was expected to fit ternary weights, whose forward value depends only on the sign and relative size of a latent weight. It does not: the latent weights of the ternary arm are cut to {-1, 0, +1} by a threshold at the mean absolute value, and an update of fixed magnitude per step moves many weights across that threshold, which may be the reason for the larger penalty, but this experiment cannot tell. In full precision the two optimizers are within noise. The result holds for one text, character level, 3 000 steps, and 12-trial searches whose upper edge the ternary AdamW arm approaches.

**Conclusion.** Keep AdamW for small ternary transformers; Lion costs 0.0225 nats/char in this setup.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, a known optimizer on a new combination scored below it; A: "no measurable practical gain" = 0, narrow setting = 1). Hand computation: 0.25·2.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.625 + 0.750 + 0.450 + 0.125 + 0.150 + 0.300 = 2.400. ERS = **2.40** (N 2.5, E 3.0, R 3.0, TRL 3 -> T 1.25, A 1.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | Lion is tuned separately from AdamW and robust to quantized optimizer states (2302.06675, 2310.07147), but the two 2026-12-25 searches (snippet-level) found no paper that trains ternary weights with Lion: a known optimizer on a combination not found. |
| E evidence | 3.0 | 10 seeds per arm, 4 arms with independent 12-trial tuning draws and 3 tuning seeds; the ternary difference is +0.0225 nats/char (d = 2.16, Holm p = 0.0003) while the full-precision difference is inconclusive (-0.0110, CI [-0.0247, +0.0027]); scored 3.0 because one comparison is clear and the other is not, on one text and one scale. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 4397035); one-command script; the text downloads automatically; 2.1 h of summed run time (1.1 h wall) on one consumer GPU, run once without interruption; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on a 0.84 M-parameter character model; no application. |
| A applicability | 1.0 | Practical gain: none from Lion (it is worse with ternary weights); the usable result is the advice to keep AdamW for small ternary models, in a narrow small-scale setting. |
| C timeliness | 3.0 | Lion and other sign-based optimizers are active but not central topics (several 2025-2026 papers in the searches); ternary language models are a larger topic. |

Search queries: "Lion optimizer sign update ternary weights quantization-aware training BitNet comparison AdamW"; "Lion optimizer instability learning rate sensitivity small transformers versus AdamW character-level language model".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000027-r2 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.5 | 2.85 |
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000031 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |
| **E000035 (this)** | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |

- WARN: R: sentence identical to E000031: "no clean-clone run and no third-party reproduction...."

<!-- END:ers-validation -->

## 6. References
1. Chen et al. Symbolic Discovery of Optimization Algorithms (arXiv:2302.06675).
2. Lion robustness to quantization of gradients and optimizer states (arXiv:2310.07147).
3. Pre-Training LLMs on a budget: A comparison of three optimizers (arXiv:2507.08472).
4. E000005, E000007 and E000011 (this repository), parents.
