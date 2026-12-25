"""Pre-registered analysis (E000035): results/final/*.json -> results/summary.{json,md}, results/loss.png. Test loss in nats/char, lower is better."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MARGIN = 0.02         # equivalence margin in nats/char (pre-registered, as E000016)
ALPHA = 0.05
# confirmatory family (Holm over 2): treatment, baseline
PAIRS = [("tern_lion", "tern_adamw"), ("fp_lion", "fp_adamw")]
EXPLORATORY = [("tern_adamw", "fp_adamw"), ("tern_lion", "fp_lion")]
FAILED = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))["failed_loss"]


def load(arm, key="loss"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def compare(a, b):
    """a = treatment, b = baseline; difference in accuracy points (a - b), Welch."""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tcrit = stats.t.ppf(1 - ALPHA / 2, df)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_lo = stats.t.sf((diff + MARGIN) / se, df)       # H0: diff <= -margin
    p_hi = stats.t.cdf((diff - MARGIN) / se, df)      # H0: diff >= +margin
    return {"diff": diff, "ci95": [diff - tcrit * se, diff + tcrit * se], "welch_t": diff / se, "df": df,
            "p_raw": p, "cohens_d": diff / sp, "p_tost": max(p_lo, p_hi),
            "equivalent_within_margin": bool(max(p_lo, p_hi) < ALPHA)}


def main():
    arms = sorted({p.name.split("_seed")[0] for p in (RES / "final").glob("*_seed*.json")})
    acc = {a: load(a) for a in arms}
    summary = {"margin_pp": MARGIN, "alpha": ALPHA, "arms": {}, "comparisons": {}}
    for a, x in acc.items():
        n = len(x)
        h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        secs = load(a, "train_seconds")
        summary["arms"][a] = {"n": n, "mean": x.mean(), "std": x.std(ddof=1), "ci95": [x.mean() - h, x.mean() + h],
                              "min": x.min(), "max": x.max(), "train_seconds_mean": secs.mean(),
                              "diverged": int(load(a, "diverged").sum()), "failed_to_train": int((x > FAILED).sum())}
    pairs = [p for p in PAIRS if p[0] in acc and p[1] in acc]
    res = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in pairs}
    adj = holm(np.array([r["p_raw"] for r in res.values()])) if res else []
    for r, p in zip(res.values(), adj):
        r["p_holm"] = p
    comps = list(res)
    exp = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in EXPLORATORY if t in acc and b in acc}
    for r in exp.values():
        r["p_holm"] = float("nan")     # exploratory: no correction
    summary["comparisons"] = res
    summary["exploratory"] = exp

    # tuning summary
    tune = {}
    for a in arms:
        t = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{a}_trial*.json")]
        tune[a] = {"trials": len(t), "best_val": min(x["loss"] for x in t), "diverged": sum(x["diverged"] for x in t),
                   "median_val": float(np.median([x["loss"] for x in t])), "failed": sum(x["loss"] > FAILED for x in t)}
    summary["tuning"] = tune
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    lines = ["| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Failed to train (> 3.0) | Tuning: best val / median val (12 trials), trials diverged / failed |", "|---|---|---|---|---|---|---|---|"]
    for a, s in summary["arms"].items():
        lines.append(f"| {a} | {s['n']} | {s['mean']:.4f} ± {s['std']:.4f} | [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}] | "
                     f"{s['train_seconds_mean']:.0f} | {s['diverged']} | {s['failed_to_train']} | {tune[a]['best_val']:.4f} / {tune[a]['median_val']:.4f}, {tune[a]['diverged']} / {tune[a]['failed']} |")
    lines += ["", f"Confirmatory differences (treatment minus baseline, nats/char, positive = treatment worse; Welch; Holm over {len(comps)} comparisons; TOST margin ±{MARGIN})", "",
              "| Comparison | Δ (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |", "|---|---|---|---|---|---|---|---|"]
    for c, r in list(res.items()) + [(k + " (exploratory)", v) for k, v in exp.items()]:
        lines.append(f"| {c} | {r['diff']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['cohens_d']:+.2f} | "
                     f"{r['p_raw']:.4f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {'yes' if r['equivalent_within_margin'] else 'no'} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.boxplot([acc[a] for a in acc], tick_labels=list(acc)); ax.set_ylim(top=min(4.0, max(v.max() for v in acc.values()) + .05))
    for i, a in enumerate(acc, 1):
        ax.scatter(np.full(len(acc[a]), i) + np.linspace(-.1, .1, len(acc[a])), acc[a], s=10, zorder=3)
    ax.set_ylabel("test loss (nats/char)")
    fig.tight_layout(); fig.savefig(RES / "loss.png", dpi=150)


if __name__ == "__main__":
    main()
