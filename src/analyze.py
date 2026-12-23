import pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import cohen_kappa_score

dims = ["structure", "specificity", "relevance"]
feat = pd.read_csv("results/features.csv")
llm = pd.read_csv("results/llm_scores.csv"); llm["total"] = llm[dims].sum(axis=1)
df = feat.merge(llm.groupby("clip")["total"].mean().rename("llm_total").reset_index(), on="clip")
df["script"] = df["clip"].str[:5]

raters = {}
for n in ["A", "B"]:
    p = pathlib.Path(f"rating/rater_{n}_done.csv")
    if p.exists():
        raters[n] = pd.read_csv(p).merge(pd.read_csv("data/key.csv"), on="clip_id")
if raters:
    allr = pd.concat(raters.values()); allr["total"] = allr[dims].sum(axis=1)
    df = df.merge(allr.groupby("clip")["total"].mean().rename("human_total").reset_index(), on="clip")

def effect(col):
    piv = df.pivot(index="script", columns="delivery", values=col)
    d = (piv["F"] - piv["D"]).dropna().values
    if len(d) == 0: return None
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try: p = stats.wilcoxon(d).pvalue
    except ValueError: p = float("nan")
    return d.mean(), lo, hi, p

metrics = ["llm_total"] + (["human_total"] if raters else []) + [
    "filler_count_default", "filler_count_prompted", "pause_ratio",
    "long_pauses", "wpm", "pitch_std_st", "rms_cv"]
lines = ["Fluent minus Disfluent, same script (mean, 95% bootstrap CI, Wilcoxon p):"]
plot = []
for m in metrics:
    e = effect(m)
    if e:
        lines.append(f"{m:24s} {e[0]:7.2f}  [{e[1]:.2f}, {e[2]:.2f}]  p={e[3]:.3f}")
        if m.endswith("_total"): plot.append((m, *e[:3]))

lines.append("\nContent check (strong vs weak):")
lines.append(df.groupby("content")[[c for c in ["llm_total", "human_total"] if c in df]].mean().round(2).to_string())
if raters:
    lines.append("\nHuman vs AI Spearman: %.2f" % stats.spearmanr(df.human_total, df.llm_total)[0])
if len(raters) == 2:
    a, b = raters["A"].set_index("clip"), raters["B"].set_index("clip")
    for d in dims:
        k = cohen_kappa_score(a[d], b.loc[a.index, d], weights="quadratic")
        lines.append(f"Rater agreement ({d}) weighted kappa: {k:.2f}")
lines.append("\nFillers kept by Whisper in disfluent clips (default vs prompted):")
lines.append(df[df.delivery == "D"][["filler_count_default", "filler_count_prompted"]].mean().round(1).to_string())

pathlib.Path("results/summary.txt").write_text("\n".join(lines))
print("\n".join(lines))
if plot:
    fig, ax = plt.subplots(figsize=(6, 2.5))
    for i, (m, mean, lo, hi) in enumerate(plot):
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", capsize=4)
    ax.set_yticks(range(len(plot))); ax.set_yticklabels([p[0] for p in plot])
    ax.axvline(0, color="grey", ls="--"); ax.set_xlabel("Score(fluent) - score(disfluent), same words")
    plt.tight_layout(); plt.savefig("results/delivery_effect.png", dpi=200)