"""LaTeX table of the same-country place-vs-camera excess (pp) for all runs, from
results/final/place_vs_camera_all.json -> report/final/tables/place_vs_camera.tex.
  python scripts/table_place.py
"""
import json

d = json.load(open("results/final/place_vs_camera_all.json"))["same_country_only"]
cols = [("Run 0", "runs/ft_imagenet", "runs/ft_imagenet_fp"), ("Seed 1", "runs/ft_imagenet_s1", "runs/ft_imagenet_fp_s1"),
        ("Seed 2", "runs/ft_imagenet_s2", "runs/ft_imagenet_fp_s2"), ("Scratch", "runs/scratch_s1", "runs/scratch_fp_s1")]


def f(x):
    return f"{'$+$' if x >= 0 else '$-$'}{abs(100 * x):.1f}"


lines = [r"\begin{tabular}{@{}lrr" + "c" * len(cols) + "@{}}", r"\toprule",
         "Distance & images & photographers & " + " & ".join(c[0] for c in cols) + r" \\", r"\midrule"]
for i, b in enumerate(d[cols[0][1]]):
    cells = [f"{f(d[s][i]['excess'])} / {f(d[p][i]['excess'])}" for _, s, p in cols]
    lab = b["bin"].replace("<", "$<$").replace(">=", r"$\geq$").replace(" km", r"\,km").replace("-", "--")
    lines.append(f"{lab} & {b['images']:,} & {b['photographers']:,} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open("report/final/tables/place_vs_camera.tex", "w").write(
    "% excess accuracy (pp), standard / + fingerprint removal; same-country trips only\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
