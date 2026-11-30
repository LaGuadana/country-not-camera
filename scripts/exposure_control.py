"""Control for the exposure dose-response: are heavily represented photographers' photos simply easier?
Bins test_shared images by the number of the photographer's images in the manifest train split (what the
end-to-end runs saw) and computes the country-adjusted excess accuracy for every listed run. A frozen model
(the linear probe) cannot fit individual photographers, so a rise in its curve would mean easier photos,
not memorisation. Photographer-clustered bootstrap, 1,000 draws.
  python scripts/exposure_control.py
"""
import json

import numpy as np
import pandas as pd

BINS = [(2, 5, "2-5"), (6, 12, "6-12"), (13, 25, "13-25"), (26, 10**9, "26+")]
RUNS = ["runs/probe", "runs/probe_wide", "runs/ft_imagenet", "runs/ft_imagenet_s1", "runs/ft_imagenet_s2",
        "runs/ft_imagenet_fp", "runs/scratch_s1"]


def main():
    man = pd.read_csv("data/c32/manifest.csv", dtype=str, keep_default_na=False)
    counts = man[man.split == "train"].groupby("creator_id").size()
    rng = np.random.default_rng(0)
    out = {}
    for run in RUNS:
        p = pd.read_csv(f"{run}/eval/predictions.csv", dtype=str, keep_default_na=False)
        p["correct"] = (p.pred == p.country).astype(float)
        acc_c = p[p.split == "test"].groupby("country").correct.mean()
        q = p[p.split == "test_shared"].copy()
        q["n"] = q.creator_id.map(counts).fillna(0)
        q["ex"] = q.correct - q.country.map(acc_c)
        rows = []
        for lo, hi, lab in BINS:
            b = q[(q.n >= lo) & (q.n <= hi)]
            codes, inv = np.unique(b.creator_id, return_inverse=True)
            w = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=1000)[:, inv]
            d = (w @ b.ex.to_numpy()) / w.sum(1)
            rows.append({"bin": lab, "images": int(len(b)), "photographers": int(len(codes)),
                         "excess": float(b.ex.mean()),
                         "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]})
        out[run] = rows
        print(f"{run:24s}", "  ".join(f"{r['bin']}: {100*r['excess']:+.1f} [{100*r['ci95'][0]:+.1f},{100*r['ci95'][1]:+.1f}]" for r in rows))
    json.dump(out, open("results/final/exposure_control.json", "w"), indent=1)



def paired_vs_probe(control="runs/probe"):
    """Paired bootstrap (same photographer draws) of the excess of each run minus the probe's, in the top
    exposure bin and for the rise from the lowest to the highest bin."""
    man = pd.read_csv("data/c32/manifest.csv", dtype=str, keep_default_na=False)
    counts = man[man.split == "train"].groupby("creator_id").size()

    def excess(run):
        p = pd.read_csv(f"{run}/eval/predictions.csv", dtype=str, keep_default_na=False)
        p["correct"] = (p.pred == p.country).astype(float)
        acc_c = p[p.split == "test"].groupby("country").correct.mean()
        q = p[p.split == "test_shared"].set_index("id")
        return (q.correct - q.country.map(acc_c)), q.creator_id, q.creator_id.map(counts).fillna(0)

    ex0, cr, n = excess(control)
    top, low = (n >= 26).to_numpy(), ((n >= 2) & (n <= 5)).to_numpy()
    codes, inv = np.unique(cr.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(1)
    W = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=2000)[:, inv]
    res = {}
    for run in [r for r in RUNS if "probe" not in r]:
        ex, _, _ = excess(run)
        dlt = (ex.reindex(ex0.index) - ex0).to_numpy()
        def stat(m): return (W[:, m] @ dlt[m]) / W[:, m].sum(1)
        t, l = stat(top), stat(low)
        res[run] = {"top_bin_minus_probe": [float(dlt[top].mean()), *np.percentile(t, [2.5, 97.5]).tolist()],
                    "rise_minus_probe": [float(dlt[top].mean() - dlt[low].mean()), *np.percentile(t - l, [2.5, 97.5]).tolist()]}
        print(f"{run:24s} top bin minus probe {100*res[run]['top_bin_minus_probe'][0]:+.1f} "
              f"[{100*res[run]['top_bin_minus_probe'][1]:+.1f}, {100*res[run]['top_bin_minus_probe'][2]:+.1f}]   "
              f"rise minus probe {100*res[run]['rise_minus_probe'][0]:+.1f} "
              f"[{100*res[run]['rise_minus_probe'][1]:+.1f}, {100*res[run]['rise_minus_probe'][2]:+.1f}]")
    json.dump(res, open("results/final/exposure_control_paired.json", "w"), indent=1)


if __name__ == "__main__":
    main()
    paired_vs_probe()
