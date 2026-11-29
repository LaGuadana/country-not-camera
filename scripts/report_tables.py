"""Consolidated, verified numbers and LaTeX tables for the final report.

One bootstrap for everything (as in scripts/final_results.py): photographers are resampled
independently in test and test_shared, and the same draws are shared by all models within a split,
so every paired difference uses identical resamples. 2,000 draws, seed 0.

Inputs: runs/<run>/<evaldir>/predictions.csv (true country, top-1, top-3 per image) and
data/c32/manifest.csv (GPS). Metrics are balanced over the 32 countries (mean per-country rate):
  top-1 (balanced accuracy), top-2, top-3 (from the saved top-3 list),
  neighbour-tolerant top-1 (a wrong guess counts if it shares a land border with the true country),
  median error distance (km from the photo to the predicted country's centroid, wrong answers),
  share of errors in the true country's world region.
Writes results/final/report_numbers.json and report/final/tables/*.tex.

  python -I scripts/report_tables.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000
MODELS = {  # key: (run dir, eval subdir, label)
    "classical": ("classical", "eval", "Classical HSV+HOG $k$-NN"),
    "probe": ("probe", "eval", "Linear probe (original grid)"),
    "probe_wide": ("probe_wide", "eval", "Linear probe (wider grid)"),
    "cpu_ft": ("cpu_ft", "eval", "Partial fine-tune"),
    "stage_1": ("stage_1", "eval", "\\quad + chunk 1"),
    "stage_2": ("stage_2", "eval", "\\quad + chunk 2"),
    "stage_3": ("stage_3", "eval", "\\quad + chunk 3 (stage 3)"),
    "e2e_r0": ("ft_imagenet", "eval", "ImageNet E2E, run 0 (6 ep)"),
    "e2e_fp_r0": ("ft_imagenet_fp", "eval", "ImageNet E2E + FP, run 0"),
    "e2e_s1": ("ft_imagenet_s1", "eval", "ImageNet E2E, seed 1"),
    "e2e_fp_s1": ("ft_imagenet_fp_s1", "eval", "ImageNet E2E + FP, seed 1"),
    "e2e_s2": ("ft_imagenet_s2", "eval", "ImageNet E2E, seed 2"),
    "e2e_fp_s2": ("ft_imagenet_fp_s2", "eval", "ImageNet E2E + FP, seed 2"),
    "e2e_blank_s1": ("ft_imagenet_fpblank_s1", "eval", "ImageNet E2E + blanking only, s1"),
    "e2e_jitter_s1": ("ft_imagenet_fpjitter_s1", "eval", "ImageNet E2E + JPEG/colour only, s1"),
    "scratch_s1": ("scratch_s1", "eval", "Scratch, seed 1"),
    "scratch_fp_s1": ("scratch_fp_s1", "eval", "Scratch + FP, seed 1"),
    # test-time interventions (same images, no retraining)
    "stage_3_bot": ("stage_3", "eval_blank", "stage 3, bottom 20\\% blanked"),
    "stage_3_top": ("stage_3", "eval_blank_top", "stage 3, top 20\\% blanked"),
    "e2e_r0_bot": ("ft_imagenet", "eval_blank", "E2E run 0, bottom blanked"),
    "e2e_r0_top": ("ft_imagenet", "eval_blank_top", "E2E run 0, top blanked"),
    "e2e_s1_bot": ("ft_imagenet_s1", "eval_blank", "E2E seed 1, bottom blanked"),
    "e2e_s1_top": ("ft_imagenet_s1", "eval_blank_top", "E2E seed 1, top blanked"),
    "e2e_s2_bot": ("ft_imagenet_s2", "eval_blank", "E2E seed 2, bottom blanked"),
    "e2e_s2_top": ("ft_imagenet_s2", "eval_blank_top", "E2E seed 2, top blanked"),
}
PAIRS = [  # (name, baseline, other): other minus baseline
    ("fp_r0", "e2e_r0", "e2e_fp_r0"), ("fp_s1", "e2e_s1", "e2e_fp_s1"), ("fp_s2", "e2e_s2", "e2e_fp_s2"),
    ("blank_only_s1", "e2e_s1", "e2e_blank_s1"), ("jitter_only_s1", "e2e_s1", "e2e_jitter_s1"),
    ("fp_scratch_s1", "scratch_s1", "scratch_fp_s1"), ("scratch_vs_imagenet_s1", "e2e_s1", "scratch_s1"),
    ("e2e_s1_vs_stage3", "stage_3", "e2e_s1"), ("e2e_r0_vs_stage3", "stage_3", "e2e_r0"),
    ("stage3_vs_cpu_ft", "cpu_ft", "stage_3"), ("probe_wide_vs_probe", "probe", "probe_wide"),
    ("stage3_bottom", "stage_3", "stage_3_bot"), ("stage3_top", "stage_3", "stage_3_top"),
    ("e2e_r0_bottom", "e2e_r0", "e2e_r0_bot"), ("e2e_r0_top", "e2e_r0", "e2e_r0_top"),
    ("e2e_s1_bottom", "e2e_s1", "e2e_s1_bot"), ("e2e_s1_top", "e2e_s1", "e2e_s1_top"),
    ("e2e_s2_bottom", "e2e_s2", "e2e_s2_bot"), ("e2e_s2_top", "e2e_s2", "e2e_s2_top"),
]
# land borders among the 32 classes (Kaliningrad for PL-RU, Borneo for ID-MY)
BORDERS = {("AT", "CH"), ("AT", "CZ"), ("AT", "DE"), ("AT", "HU"), ("AT", "IT"), ("BE", "DE"), ("BE", "FR"),
           ("BE", "NL"), ("CH", "DE"), ("CH", "FR"), ("CH", "IT"), ("CZ", "DE"), ("CZ", "PL"), ("DE", "DK"),
           ("DE", "FR"), ("DE", "NL"), ("DE", "PL"), ("ES", "FR"), ("ES", "PT"), ("FR", "IT"), ("GR", "TR"),
           ("HR", "HU"), ("PL", "RU"), ("BR", "CO"), ("CA", "US"), ("MX", "US"), ("ID", "MY"), ("MY", "TH")}
REGION = {**{c: "Europe" for c in "AT BE CH CZ DE DK ES FR GB GR HR HU IT NL PL PT SE RU TR".split()},
          **{c: "Americas" for c in "BR CA CO MX US".split()},
          **{c: "Asia" for c in "ID IN JP MY TH TW".split()}, "AU": "Oceania", "ET": "Africa"}


def neighbours(a, b):
    return (a, b) in BORDERS or (b, a) in BORDERS


def main():
    classes = json.loads((ROOT / "data/c32/classes.json").read_text())
    cidx = {c: i for i, c in enumerate(classes)}
    man = pd.read_csv(ROOT / "data/c32/manifest.csv", dtype=str, keep_default_na=False).set_index("id")
    lat = np.radians(man.latitude.astype(float)); lon = np.radians(man.longitude.astype(float))
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    cent = {}
    for c, idx in man.reset_index().groupby("country").indices.items():
        v = xyz[idx].mean(0); cent[c] = v / np.linalg.norm(v)

    preds = {}
    for k, (run, sub, _) in MODELS.items():
        p = pd.read_csv(ROOT / "runs" / run / sub / "predictions.csv", dtype=str, keep_default_na=False)
        p = p[p.split.isin(["test", "test_shared"])].set_index(["split", "id"]).sort_index()
        preds[k] = p
    ref = preds["stage_3"]
    for k, p in preds.items():
        if not p.index.equals(ref.index) or not (p.country == ref.country).all() or not (p.creator_id == ref.creator_id).all():
            raise SystemExit(f"{k}: evaluation images differ from stage_3")

    rng = np.random.default_rng(0)
    out = {"n_boot": N_BOOT, "models": {}, "pairs": {}, "seed_summary": {}}
    draws = {}
    for split in ("test", "test_shared"):
        r = ref.loc[split]
        y = r.country.map(cidx).to_numpy()
        codes, g = np.unique(r.creator_id.to_numpy(), return_inverse=True)
        M = len(codes)
        W = rng.multinomial(M, np.full(M, 1 / M), size=N_BOOT).astype(np.float32)
        tot = np.zeros((M, 32)); np.add.at(tot, (g, y), 1)
        T = W @ tot
        ids = r.index.to_numpy()
        img_xyz = xyz[man.index.get_indexer(ids)]
        for k, p in preds.items():
            q = p.loc[split]
            pred = q.pred.to_numpy(); true = q.country.to_numpy()
            has_topk = "top3" in q.columns
            top3 = q.top3.str.split("|") if has_topk else pd.Series([[x] for x in pred])
            c1 = (pred == true)
            c2 = np.array([t in s[:2] for t, s in zip(true, top3)])
            c3 = np.array([t in s[:3] for t, s in zip(true, top3)])
            cn = c1 | np.array([neighbours(t, s) for t, s in zip(true, pred)])
            res = {}
            for name, c in (("top1", c1), ("top2", c2), ("top3", c3), ("neighbour", cn)):
                hit = np.zeros((M, 32)); np.add.at(hit, (g, y), c.astype(float))
                point = float(np.mean(hit.sum(0) / tot.sum(0)))
                d = np.nanmean((W @ hit) / np.where(T > 0, T, np.nan), axis=1)
                res[name] = point if (has_topk or name in ("top1", "neighbour")) else None
                if name == "top1":
                    draws[(k, split)] = d
                    res["top1_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            wrong = ~c1
            if wrong.any():
                pc = np.stack([cent[x] for x in pred[wrong]])
                km = 6371.0 * np.arccos(np.clip((img_xyz[wrong] * pc).sum(1), -1, 1))
                res["median_error_km"] = float(np.median(km))
                res["errors_same_region"] = float(np.mean([REGION[t] == REGION[s] for t, s in zip(true[wrong], pred[wrong])]))
                res["errors_neighbour"] = float(np.mean([neighbours(t, s) for t, s in zip(true[wrong], pred[wrong])]))
            out["models"].setdefault(k, {"label": MODELS[k][2]})[split] = res
    for k in MODELS:
        gd = draws[(k, "test_shared")] - draws[(k, "test")]
        m = out["models"][k]
        m["gap"] = m["test_shared"]["top1"] - m["test"]["top1"]
        m["gap_ci"] = [float(np.percentile(gd, 2.5)), float(np.percentile(gd, 97.5))]
    for name, a, b in PAIRS:
        dt = draws[(b, "test")] - draws[(a, "test")]
        ds = draws[(b, "test_shared")] - draws[(a, "test_shared")]
        dg = ds - dt
        pt = out["models"][b]["test"]["top1"] - out["models"][a]["test"]["top1"]
        pg = out["models"][b]["gap"] - out["models"][a]["gap"]
        out["pairs"][name] = {"baseline": a, "other": b,
                              "test_change": pt, "test_change_ci": [float(np.percentile(dt, 2.5)), float(np.percentile(dt, 97.5))],
                              "gap_change": pg, "gap_change_ci": [float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))],
                              "p_gap_change_ge_0": float(np.mean(dg >= 0))}
    fx = [out["pairs"][n]["gap_change"] for n in ("fp_r0", "fp_s1", "fp_s2")]
    cx = [out["pairs"][n]["test_change"] for n in ("fp_r0", "fp_s1", "fp_s2")]
    out["seed_summary"] = {"fp_gap_change_mean": float(np.mean(fx)), "fp_gap_change_range": [min(fx), max(fx)],
                           "fp_test_change_mean": float(np.mean(cx)), "fp_test_change_range": [min(cx), max(cx)],
                           "e2e_test_ba": [out["models"][k]["test"]["top1"] for k in ("e2e_r0", "e2e_s1", "e2e_s2")],
                           "e2e_gap": [out["models"][k]["gap"] for k in ("e2e_r0", "e2e_s1", "e2e_s2")],
                           "e2e_fp_gap": [out["models"][k]["gap"] for k in ("e2e_fp_r0", "e2e_fp_s1", "e2e_fp_s2")]}
    os.makedirs(ROOT / "results/final", exist_ok=True)
    json.dump(out, open(ROOT / "results/final/report_numbers.json", "w"), indent=1)
    write_tables(out)
    print(json.dumps(out["seed_summary"], indent=1))


def f(x, d=1):
    return f"{100 * x:.{d}f}"


def s(x, d=1):
    v = 100 * x
    return f"$+${v:.{d}f}" if v >= 0 else f"$-${-v:.{d}f}"


def ci(c, signed=False):
    return "[" + ", ".join((s(v) if signed else f(v)).replace("$+$", "") for v in c) + "]"


def write_tables(out):
    T = ROOT / "report/final/tables"
    os.makedirs(T, exist_ok=True)
    M, P = out["models"], out["pairs"]

    def row(k):
        m = M[k]
        return (f"{m['label']} & {f(m['test']['top1'])} {{\\scriptsize{ci(m['test']['top1_ci'])}}} & "
                f"{f(m['test_shared']['top1'])} & {s(m['gap'])} {{\\scriptsize{ci(m['gap_ci'], True)}}} & "
                f"{f(m['test']['top2']) if m['test']['top2'] is not None else 'n/a'} & {f(m['test']['top3']) if m['test']['top3'] is not None else 'n/a'} \\\\")
    head = ("\\begin{tabular}{@{}lllllr@{}}\n\\toprule\nModel & test BA & test\\textsubscript{shared} BA & "
            "gap $\\Delta$ (pp) & top-2 & top-3 \\\\\n\\midrule\n")
    groups = [["classical", "probe", "probe_wide"], ["cpu_ft", "stage_1", "stage_2", "stage_3"],
              ["e2e_r0", "e2e_s1", "e2e_s2"], ["e2e_fp_r0", "e2e_fp_s1", "e2e_fp_s2"],
              ["e2e_blank_s1", "e2e_jitter_s1"], ["scratch_s1", "scratch_fp_s1"]]
    body = "\\midrule\n".join("\n".join(row(k) for k in g) + "\n" for g in groups)
    (T / "main_results.tex").write_text(head + body + "\\bottomrule\n\\end{tabular}\n")

    def prow(label, n):
        p = P[n]
        return (f"{label} & {s(p['test_change'])} {{\\scriptsize{ci(p['test_change_ci'], True)}}} & "
                f"{s(p['gap_change'])} {{\\scriptsize{ci(p['gap_change_ci'], True)}}} \\\\")
    rows = [("Fingerprint removal, ImageNet run 0 (6 ep)", "fp_r0"), ("Fingerprint removal, ImageNet seed 1", "fp_s1"),
            ("Fingerprint removal, ImageNet seed 2", "fp_s2"), ("Blanking only, seed 1", "blank_only_s1"),
            ("JPEG + colour only, seed 1", "jitter_only_s1"), ("Fingerprint removal, scratch seed 1", "fp_scratch_s1"),
            ("Scratch vs ImageNet init, seed 1", "scratch_vs_imagenet_s1")]
    (T / "paired_training.tex").write_text(
        "\\begin{tabular}{@{}lll@{}}\n\\toprule\nComparison (other minus baseline) & test BA (pp) & gap $\\Delta$ (pp) \\\\\n\\midrule\n"
        + "\n".join(prow(l, n) for l, n in rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = [("Stage 3", "stage3"), ("ImageNet E2E run 0", "e2e_r0"), ("ImageNet E2E seed 1", "e2e_s1"), ("ImageNet E2E seed 2", "e2e_s2")]
    lines = []
    for l, n in rows:
        b, t = P[f"{n}_bottom"], P[f"{n}_top"]
        lines.append(f"{l} & {s(b['test_change'])} & {s(b['gap_change'])} {{\\scriptsize{ci(b['gap_change_ci'], True)}}} & "
                     f"{s(t['test_change'])} & {s(t['gap_change'])} {{\\scriptsize{ci(t['gap_change_ci'], True)}}} \\\\")
    (T / "band_controls.tex").write_text(
        "\\begin{tabular}{@{}lllll@{}}\n\\toprule\n & \\multicolumn{2}{c}{bottom 20\\% blanked} & \\multicolumn{2}{c}{top 20\\% blanked (control)} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nModel & test BA & gap $\\Delta$ & test BA & gap $\\Delta$ \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    keys = ["classical", "probe_wide", "stage_3", "e2e_s1", "e2e_fp_s1", "scratch_s1"]
    short = {"stage_3": "Partial fine-tune + 3 chunks (stage 3)"}
    lines = [f"{short.get(k, M[k]['label'])} & {f(M[k]['test']['top1'])} & {f(M[k]['test']['neighbour'])} & "
             f"{f(M[k]['test']['errors_same_region'])} & {f(M[k]['test']['errors_neighbour'])} & "
             + f"{M[k]['test']['median_error_km']:,.0f}".replace(",", "{,}") + " \\\\" for k in keys]
    (T / "error_geography.tex").write_text(
        "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nModel & top-1 & neighbour-tolerant & errors in region & errors to a neighbour & median error (km) \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("wrote", sorted(os.listdir(T)))


if __name__ == "__main__":
    main()
