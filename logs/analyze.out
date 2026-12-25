| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Failed to train (> 3.0) | Tuning: best val / median val (12 trials), trials diverged / failed |
|---|---|---|---|---|---|---|---|
| fp_adamw | 10 | 1.5809 ± 0.0134 | [1.5713, 1.5905] | 47 | 0 | 0 | 1.4076 / 1.4689, 0 / 0 |
| fp_lion | 10 | 1.5699 ± 0.0157 | [1.5587, 1.5811] | 70 | 0 | 0 | 1.4055 / 1.4381, 0 / 0 |
| tern_adamw | 10 | 1.6233 ± 0.0105 | [1.6158, 1.6309] | 60 | 0 | 0 | 1.5032 / 1.5924, 0 / 0 |
| tern_lion | 10 | 1.6459 ± 0.0103 | [1.6385, 1.6533] | 83 | 0 | 0 | 1.5153 / 1.5816, 0 / 0 |

Confirmatory differences (treatment minus baseline, nats/char, positive = treatment worse; Welch; Holm over 2 comparisons; TOST margin ±0.02)

| Comparison | Δ (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| tern_lion_vs_tern_adamw | +0.0225 | [+0.0128, +0.0323] | +2.16 | 0.0001 | 0.0003 | 0.7043 | no |
| fp_lion_vs_fp_adamw | -0.0110 | [-0.0247, +0.0027] | -0.75 | 0.1092 | 0.1092 | 0.0925 | no |
| tern_adamw_vs_fp_adamw (exploratory) | +0.0424 | [+0.0311, +0.0538] | +3.53 | 0.0000 | nan | 0.9997 | no |
| tern_lion_vs_fp_lion (exploratory) | +0.0760 | [+0.0634, +0.0886] | +5.72 | 0.0000 | nan | 1.0000 | no |
