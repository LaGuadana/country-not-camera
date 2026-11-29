"""Summary figure of the 2x2 design and the paired training interventions (from report_numbers.json)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results/final/report_numbers.json"))
M, P = R["models"], R["pairs"]
plt.rcParams.update({"font.size": 7.6, "axes.titlesize": 8.2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.05, 1]})
cells = [("ImageNet", ["e2e_r0", "e2e_s1", "e2e_s2"], "#1f4e79"),
         ("ImageNet\n+FP", ["e2e_fp_r0", "e2e_fp_s1", "e2e_fp_s2"], "#6fa8dc"),
         ("scratch", ["scratch_s1"], "#8c2d04"), ("scratch\n+FP", ["scratch_fp_s1"], "#e6a07a")]
for i, (lab, ks, c) in enumerate(cells):
    t = [100 * M[k]["test"]["top1"] for k in ks]; g = [100 * M[k]["gap"] for k in ks]
    a1.bar(i - 0.18, np.mean(t), 0.34, color=c, alpha=0.9)
    a1.scatter([i - 0.18] * len(t), t, s=9, color="k", zorder=3)
    a1.bar(i + 0.18, np.mean(g), 0.34, color=c, alpha=0.45, hatch="///", edgecolor=c)
    a1.scatter([i + 0.18] * len(g), g, s=9, color="k", zorder=3)
a1.set_xticks(range(4), [c[0] for c in cells])
a1.set_ylabel("%  /  pp")
a1.set_title("(a) test BA (solid) and photographer gap (hatched);\ndots = individual runs", loc="left")
rows = [("FP removal, ImageNet run 0", "fp_r0"), ("FP removal, ImageNet seed 1", "fp_s1"),
        ("FP removal, ImageNet seed 2", "fp_s2"), ("blanking only (seed 1)", "blank_only_s1"),
        ("JPEG + colour only (seed 1)", "jitter_only_s1"), ("FP removal, scratch (seed 1)", "fp_scratch_s1")]
y = np.arange(len(rows))[::-1]
for yy, (lab, n) in zip(y, rows):
    p = P[n]; g = 100 * p["gap_change"]; lo, hi = (100 * v for v in p["gap_change_ci"])
    a2.errorbar(g, yy, xerr=[[g - lo], [hi - g]], fmt="o", color="#4d4d4d", ms=3.5, capsize=2, lw=1)
    a2.text(hi + 0.2, yy, f"test {100 * p['test_change']:+.1f}", va="center", fontsize=6.4, color="0.35")
a2.axvline(0, color="0.3", lw=0.8)
a2.set_yticks(y, [r[0] for r in rows], fontsize=6.6)
a2.set_xlabel("paired change in photographer gap (pp), 95% CI")
a2.set_title("(b) training interventions vs their baseline", loc="left")
a2.set_xlim(-6.5, 1.8)
fig.tight_layout(w_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(f"report/final/figures/fig_design.{ext}")
print("wrote report/final/figures/fig_design")
