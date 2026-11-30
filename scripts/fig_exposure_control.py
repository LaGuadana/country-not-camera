"""Figure: exposure dose-response of the end-to-end runs against the frozen probe as a control for
'heavy photographers take easier photos'. Reads results/final/exposure_control.json
(scripts/exposure_control.py) and writes report/final/figures/fig_exposure.{pdf,png}.
  python scripts/fig_exposure_control.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("results/final/exposure_control.json"))
series = [("runs/ft_imagenet", "end-to-end, seed 0", "#1f4e79", "-", "o"),
          ("runs/ft_imagenet_s1", "end-to-end, seed 1", "#2e75b6", "-", "o"),
          ("runs/ft_imagenet_s2", "end-to-end, seed 2", "#5b9bd5", "-", "o"),
          ("runs/ft_imagenet_fp", "+ fingerprint removal, seed 0", "#9dc3e6", "--", "s"),
          ("runs/probe", "frozen probe (control)", "#7f7f7f", ":", "^")]
fig, ax = plt.subplots(figsize=(5.2, 3.1))
bins = [r["bin"] for r in d["runs/probe"]]
for k, (run, lab, col, ls, mk) in enumerate(series):
    rows = d[run]
    x = [i + (k - 2) * 0.07 for i in range(len(rows))]
    y = [100 * r["excess"] for r in rows]
    lo = [y[i] - 100 * r["ci95"][0] for i, r in enumerate(rows)]
    hi = [100 * r["ci95"][1] - y[i] for i, r in enumerate(rows)]
    ax.errorbar(x, y, yerr=[lo, hi], color=col, ls=ls, marker=mk, ms=4, lw=1.4, capsize=2, label=lab)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(range(len(bins)), bins)
ax.set_xlabel("training images of that photographer")
ax.set_ylabel("excess accuracy vs. test (pp)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"report/final/figures/fig_exposure.{ext}", dpi=200)
print("wrote report/final/figures/fig_exposure")
