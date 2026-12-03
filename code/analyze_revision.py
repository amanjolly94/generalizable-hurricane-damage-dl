"""Revision analysis: turns the per-sample prediction files of the revision
kernels (kernels/rev/_out/<slug>/<job>/) into the manuscript's numbers.

  * per run: accuracy, macro F1 (binary: also damage-class F1, precision,
    recall), 95% bootstrap CIs (2,000 resamples), xView2 hurricane-only subset
  * per model: mean +- SD over seeds
  * paired comparisons on identical test buildings, per seed: McNemar exact
    test and paired-bootstrap 95% CIs of the accuracy / macro-F1 difference
  * leakage gap: random split minus tile split, per seed
  * operating threshold for the binary Harvey models: chosen on validation
    predictions to minimise c*FN + FP (c = 1..5), then applied to test
  * cross-hurricane: zero-shot / fine-tuned / class-weighted fine-tuned

Writes results/revision/{runs,summary,comparisons,thresholds,cross_hurricane,
leakage}.csv, SUMMARY.md and numbers.json. Missing runs are listed and
skipped, so it can be re-run as kernels finish.

    python code/analyze_revision.py [--out-root kernels/rev/_out] [--self-test]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy.stats import binomtest

SEEDS = (42, 43, 44)
N_BOOT = 2000
COST_RATIOS = (1, 2, 3, 4, 5)
MAIN_COST = 3

# (group, model label, job dir pattern, probability column for multi-model files)
MODELS = [
    ("xview_tile", "Pretrained multi-stage", "pt_tile_s{s}", None),
    ("xview_tile", "Pretrained multi-stage, image-only", "pt_tile_nogeo_s{s}", None),
    ("xview_tile", "Pretrained multi-stage, no augmentation", "pt_tile_noaug_s{s}", None),
    ("xview_tile", "Multi-stage, random init", "scratch_tile_s{s}", None),
    ("xview_tile", "Lightweight bitemporal", "lw_tile_s{s}", None),
    ("xview_tile", "Lightweight bitemporal, image-only", "lw_tile_nogeo_s{s}", None),
    ("xview_tile", "Fuse_HV retrained (11 h budget)", "fuse_hv_full_s{s}", None),
    ("xview_tile", "Fuse_HV retrained (22 h budget)", "fuse_hv_cont_s{s}", None),
    ("xview_tile", "Fuse_HV retrained (release recipe)", "fuse_hv_release_s{s}", None),
    ("xview_random", "Pretrained multi-stage", "pt_random_s{s}", None),
    ("severity_tile", "Single-image severity", "severity_tile_s{s}", None),
    ("severity_tile", "Single-image severity, class-weighted", "severity_tile_cw_s{s}", None),
    ("harvey_block", "Proposed", "harvey_block_geo_s{s}", None),
    ("harvey_block", "Proposed, image-only", "harvey_block_nogeo_s{s}", None),
    ("harvey_block", "Proposed, reconstruction-pretrained", "harvey_block_aepre_s{s}", None),
    ("harvey_block", "ViT-B/16", "vit_block_s{s}", None),
] + [("harvey_block", f"{a} ({m})", f"baselines_{m}_block_s{{s}}", f"{a}_prob")
     for m in ("frozen", "ft") for a in ("VGG16", "MobileNetV2", "DenseNet121")] + [
    ("harvey_random", "Proposed", "harvey_random_geo_s{s}", None),
    ("harvey_random", "Proposed, image-only", "harvey_random_nogeo_s{s}", None),
] + [("harvey_random", f"{a} (frozen)", "baselines_frozen_random_s{s}", f"{a}_prob")
     for a in ("VGG16", "MobileNetV2", "DenseNet121")]

COMPARISONS = [  # (group, model A, model B): A - B on identical buildings
    ("xview_tile", "Pretrained multi-stage", "Fuse_HV retrained (11 h budget)"),
    ("xview_tile", "Pretrained multi-stage", "Fuse_HV retrained (22 h budget)"),
    ("xview_tile", "Pretrained multi-stage, no augmentation", "Fuse_HV retrained (22 h budget)"),
    ("xview_tile", "Pretrained multi-stage", "Pretrained multi-stage, no augmentation"),
    ("xview_tile", "Multi-stage, random init", "Fuse_HV retrained (22 h budget)"),
    ("xview_tile", "Fuse_HV retrained (22 h budget)", "Fuse_HV retrained (11 h budget)"),
    ("xview_tile", "Pretrained multi-stage", "Fuse_HV retrained (release recipe)"),
    ("xview_tile", "Pretrained multi-stage", "Pretrained multi-stage, image-only"),
    ("xview_tile", "Pretrained multi-stage", "Multi-stage, random init"),
    ("xview_tile", "Pretrained multi-stage", "Lightweight bitemporal"),
    ("xview_tile", "Lightweight bitemporal", "Lightweight bitemporal, image-only"),
    ("severity_tile", "Single-image severity, class-weighted", "Single-image severity"),
    ("harvey_block", "Proposed", "Proposed, image-only"),
    ("harvey_block", "Proposed", "Proposed, reconstruction-pretrained"),
    ("harvey_block", "Proposed", "ViT-B/16"),
] + [("harvey_block", "Proposed", f"{a} ({m})") for m in ("frozen", "ft")
     for a in ("VGG16", "MobileNetV2", "DenseNet121")] + [
    ("harvey_random", "Proposed", "Proposed, image-only"),
] + [("harvey_random", "Proposed", f"{a} (frozen)") for a in ("VGG16", "MobileNetV2", "DenseNet121")]

HARVEY_OFFICIAL = ("test_another", "test")


# ---------------------------------------------------------------- metrics
def key_of(path):
    """Join key: last three path parts (Harvey names are coordinates and can
    repeat across label/split folders); bitemporal files are unique names."""
    return "/".join(path.replace("\\", "/").split("/")[-3:])


def to_pred(P):
    return P.argmax(axis=1)


def f1s(y, yhat, C):
    out = []
    for c in range(C):
        tp = np.sum((yhat == c) & (y == c))
        fp = np.sum((yhat == c) & (y != c))
        fn = np.sum((yhat != c) & (y == c))
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return np.array(out)


def metrics(y, yhat, C):
    f = f1s(y, yhat, C)
    m = {"accuracy": float(np.mean(y == yhat)), "macro_f1": float(f.mean()),
         "per_class_f1": [float(x) for x in f], "n": int(len(y))}
    if C == 2:
        tp = int(np.sum((yhat == 1) & (y == 1)))
        m.update(damage_f1=float(f[1]), precision=tp / max(1, int(np.sum(yhat == 1))),
                 recall=tp / max(1, int(np.sum(y == 1))))
    return m


def boot_idx(n, rng):
    return rng.integers(0, n, size=(N_BOOT, n))


def boot_ci(y, yhat, C, seed=0):
    idx = boot_idx(len(y), np.random.default_rng(seed))
    acc = np.mean(y[idx] == yhat[idx], axis=1)
    mf1 = np.array([f1s(y[i], yhat[i], C).mean() for i in idx])
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"accuracy_ci": q(acc), "macro_f1_ci": q(mf1)}


def mcnemar(y, a, b):
    """Exact McNemar test on the discordant pairs."""
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return n01, n10, p


def paired_boot(y, a, b, C, seed=0):
    idx = boot_idx(len(y), np.random.default_rng(seed))
    dacc = np.mean(a[idx] == y[idx], axis=1) - np.mean(b[idx] == y[idx], axis=1)
    dmf1 = np.array([f1s(y[i], a[i], C).mean() - f1s(y[i], b[i], C).mean() for i in idx])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return q(dacc), q(dmf1)


def pick_threshold(y_val, p_val, c):
    """Threshold on P(damage) minimising c*FN + FP on validation (ties -> 0.5-closest)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    cost = [c * np.sum((p_val < t) & (y_val == 1)) + np.sum((p_val >= t) & (y_val == 0)) for t in grid]
    best = np.flatnonzero(cost == np.min(cost))
    return float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]])


# ---------------------------------------------------------------- loading
def read_preds(path, column=None):
    """-> (keys, y, P[n, C], disasters or None). Binary files give C=2."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = np.array([key_of(r["path"]) for r in rows])
    assert len(set(keys)) == len(keys), f"duplicate keys in {path}"
    y = np.array([int(r["true_label"]) for r in rows])
    cols = [column] if column else sorted((c for c in rows[0] if re.fullmatch(r"pred_prob(_\d+)?", c)),
                                          key=lambda c: int(c.rsplit("_", 1)[1]) if c[-1].isdigit() else 0)
    P = np.array([[float(r[c]) for c in cols] for r in rows])
    if P.shape[1] == 1:
        P = np.hstack([1 - P, P])
    dis = np.array([r["disaster"] for r in rows]) if "disaster" in rows[0] else None
    return keys, y, P, dis


def find_job(out_root, job):
    hits = [d for d in glob.glob(os.path.join(out_root, "*", job)) if "_invalid" not in d and os.path.isdir(d)]
    assert len(hits) <= 1, f"{job} found in several kernels: {hits}"
    return hits[0] if hits else None


def load_runs(out_root):
    runs, missing = {}, []
    for group, label, pattern, col in MODELS:
        for s in SEEDS:
            job = pattern.format(s=s)
            d = find_job(out_root, job)
            if d is None or not os.path.exists(os.path.join(d, "predictions.csv")):
                missing.append(job)
                continue
            sets = {"test": os.path.join(d, "predictions.csv")}
            if group.startswith("harvey"):
                # official Harvey splits are themselves called "test_another" and "test": prefix them
                sets.update({f"official_{o}": os.path.join(d, f"predictions_{o}.csv") for o in HARVEY_OFFICIAL})
            for set_name, path in sets.items():
                if os.path.exists(path):
                    runs[(group, label, s, set_name)] = read_preds(path, col)
            val = os.path.join(d, "predictions_val.csv")
            if os.path.exists(val):
                runs[(group, label, s, "val")] = read_preds(val, col)
    return runs, sorted(set(missing))


# ---------------------------------------------------------------- analysis
def mean_sd(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def analyze(runs, cross_results):
    res = {"runs": [], "summary": [], "comparisons": [], "thresholds": [], "leakage": [], "cross": []}
    for (group, label, s, set_name), (keys, y, P, dis) in sorted(runs.items()):
        if set_name == "val":
            continue
        C, yhat = P.shape[1], to_pred(P)
        row = {"group": group, "model": label, "seed": s, "set": set_name, **metrics(y, yhat, C),
               **boot_ci(y, yhat, C)}
        res["runs"].append(row)
        if dis is not None:
            h = np.char.startswith(dis.astype(str), "hurricane")
            if h.any():
                res["runs"].append({"group": group, "model": label, "seed": s, "set": "test_hurricanes",
                                    **metrics(y[h], yhat[h], C), **boot_ci(y[h], yhat[h], C)})

    by = {}
    for r in res["runs"]:
        by.setdefault((r["group"], r["model"], r["set"]), []).append(r)
    for (group, label, set_name), rs in by.items():
        row = {"group": group, "model": label, "set": set_name, "n_seeds": len(rs), "seeds": [r["seed"] for r in rs]}
        for m in ("accuracy", "macro_f1", "damage_f1", "recall", "precision"):
            if m in rs[0]:
                row[m + "_mean"], row[m + "_sd"] = mean_sd([r[m] for r in rs])
        res["summary"].append(row)

    for group, a, b in COMPARISONS:
        for s in SEEDS:
            for set_name in ("test",) + (tuple(f"official_{o}" for o in HARVEY_OFFICIAL) if group.startswith("harvey") else ()):
                ka, kb = (group, a, s, set_name), (group, b, s, set_name)
                if ka not in runs or kb not in runs:
                    continue
                (keys_a, y_a, P_a, _), (keys_b, y_b, P_b, _) = runs[ka], runs[kb]
                assert set(keys_a) == set(keys_b), f"{a} vs {b} seed {s} {set_name}: different test buildings"
                order = {k: i for i, k in enumerate(keys_b)}
                ib = np.array([order[k] for k in keys_a])
                assert np.array_equal(y_a, y_b[ib]), "labels disagree on the same buildings"
                pa, pb, C = to_pred(P_a), to_pred(P_b)[ib], P_a.shape[1]
                n01, n10, p = mcnemar(y_a, pa, pb)
                ci_acc, ci_mf1 = paired_boot(y_a, pa, pb, C)
                ma, mb = metrics(y_a, pa, C), metrics(y_a, pb, C)
                res["comparisons"].append({
                    "group": group, "model_a": a, "model_b": b, "seed": s, "set": set_name, "n": len(y_a),
                    "acc_a": ma["accuracy"], "acc_b": mb["accuracy"], "macro_f1_a": ma["macro_f1"],
                    "macro_f1_b": mb["macro_f1"], "a_only_correct": n01, "b_only_correct": n10, "mcnemar_p": p,
                    "d_acc_ci": ci_acc, "d_macro_f1_ci": ci_mf1})

    for (group, label, s, set_name), (keys, y, P, _) in sorted(runs.items()):
        if not group.startswith("harvey") or set_name != "test" or (group, label, s, "val") not in runs:
            continue
        _, yv, Pv, _ = runs[(group, label, s, "val")]
        for c in COST_RATIOS:
            t = pick_threshold(yv, Pv[:, 1], c)
            yhat = (P[:, 1] >= t).astype(int)
            fn, fp = int(np.sum((yhat == 0) & (y == 1))), int(np.sum((yhat == 1) & (y == 0)))
            res["thresholds"].append({"group": group, "model": label, "seed": s, "cost_ratio": c, "threshold": t,
                                      "fn": fn, "fp": fp, "cost": c * fn + fp, **metrics(y, yhat, 2)})

    for s in SEEDS:
        kr, kt = ("xview_random", "Pretrained multi-stage", s, "test"), ("xview_tile", "Pretrained multi-stage", s, "test")
        if kr in runs and kt in runs:
            mr, mt = (metrics(runs[k][1], to_pred(runs[k][2]), 4) for k in (kr, kt))
            res["leakage"].append({"seed": s, "acc_random": mr["accuracy"], "acc_tile": mt["accuracy"],
                                   "macro_f1_random": mr["macro_f1"], "macro_f1_tile": mt["macro_f1"],
                                   "d_acc": mr["accuracy"] - mt["accuracy"],
                                   "d_macro_f1": mr["macro_f1"] - mt["macro_f1"]})

    for r in cross_results:
        for stage in ("zero_shot", "finetuned", "finetuned_class_weighted"):
            cm = r[f"{stage}_metrics"]["confusion"]
            tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
            f1_dmg = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
            f1_none = 0.0 if tn == 0 else 2 * tn / (2 * tn + fn + fp)
            res["cross"].append({"held_out": r["held_out_hurricane"], "seed": r["seed"], "stage": stage,
                                 "n": tp + tn + fp + fn, "accuracy": (tp + tn) / (tp + tn + fp + fn),
                                 "damage_f1": f1_dmg, "macro_f1": (f1_dmg + f1_none) / 2,
                                 "pred_damage_rate": (tp + fp) / (tp + tn + fp + fn)})
    return res


def load_cross(out_root):
    out = []
    for f in sorted(glob.glob(os.path.join(out_root, "*", "cross_*", "results_*_s*.json"))):
        if "_invalid" not in f:
            out.append(json.load(open(f, encoding="utf-8")))
    return out


# ---------------------------------------------------------------- output
def pct(x):
    return f"{100 * x:.1f}"


def write_outputs(res, missing, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name in ("runs", "summary", "comparisons", "thresholds", "leakage", "cross"):
        rows = res[name]
        if not rows:
            continue
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    with open(os.path.join(out_dir, "numbers.json"), "w", encoding="utf-8") as f:
        json.dump({**res, "missing_runs": missing}, f, indent=1)

    L = ["# Revision results (generated by code/analyze_revision.py; do not edit)", ""]
    for group in dict.fromkeys(r["group"] for r in res["summary"]):
        L += [f"## {group}", "", "| Model | Set | Seeds | Accuracy % | Macro F1 % | Damage F1 % |", "|---|---|---|---|---|---|"]
        for r in (r for r in res["summary"] if r["group"] == group):
            dmg = f"{pct(r['damage_f1_mean'])} ± {pct(r['damage_f1_sd'])}" if "damage_f1_mean" in r else ""
            L.append(f"| {r['model']} | {r['set']} | {r['n_seeds']} | {pct(r['accuracy_mean'])} ± {pct(r['accuracy_sd'])}"
                     f" | {pct(r['macro_f1_mean'])} ± {pct(r['macro_f1_sd'])} | {dmg} |")
        L.append("")
    if res["comparisons"]:
        L += ["## Paired comparisons (A − B, same buildings)", "",
              "| Group | A | B | Seed | Set | ΔAcc pp [95% CI] | ΔMacro F1 pp [95% CI] | McNemar p |", "|---|---|---|---|---|---|---|---|"]
        for r in res["comparisons"]:
            L.append(f"| {r['group']} | {r['model_a']} | {r['model_b']} | {r['seed']} | {r['set']} | "
                     f"{pct(r['acc_a'] - r['acc_b'])} [{pct(r['d_acc_ci'][0])}, {pct(r['d_acc_ci'][1])}] | "
                     f"{pct(r['macro_f1_a'] - r['macro_f1_b'])} [{pct(r['d_macro_f1_ci'][0])}, {pct(r['d_macro_f1_ci'][1])}] | "
                     f"{r['mcnemar_p']:.2g} |")
        L.append("")
    if res["leakage"]:
        L += ["## Leakage gap (random − tile split, pretrained multi-stage)", "", "| Seed | ΔAcc pp | ΔMacro F1 pp |", "|---|---|---|"]
        L += [f"| {r['seed']} | {pct(r['d_acc'])} | {pct(r['d_macro_f1'])} |" for r in res["leakage"]]
        L.append("")
    if res["thresholds"]:
        L += [f"## Validation-chosen threshold (cost = c·FN + FP)", "",
              "| Group | Model | Seed | c | Threshold | Acc % | Recall % | FN | FP |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['group']} | {r['model']} | {r['seed']} | {r['cost_ratio']} | {r['threshold']:.2f} | {pct(r['accuracy'])} | "
              f"{pct(r['recall'])} | {r['fn']} | {r['fp']} |" for r in res["thresholds"]]
        L.append("")
    if res["cross"]:
        L += ["## Cross-hurricane (mean ± SD over seeds)", "", "| Held out | Stage | Seeds | Accuracy % | Damage F1 % | Macro F1 % |",
              "|---|---|---|---|---|---|"]
        cb = {}
        for r in res["cross"]:
            cb.setdefault((r["held_out"], r["stage"]), []).append(r)
        for (h, st), rs in cb.items():
            f = lambda m: "{} ± {}".format(*map(pct, mean_sd([r[m] for r in rs])))
            L.append(f"| {h} | {st} | {len(rs)} | {f('accuracy')} | {f('damage_f1')} | {f('macro_f1')} |")
        L.append("")
    L += ["## Missing runs", "", ", ".join(missing) if missing else "none", ""]
    with open(os.path.join(out_dir, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------- self-test
def _self_test():
    y = np.array([0, 0, 1, 1, 1, 0])
    m = metrics(y, np.array([0, 1, 1, 1, 0, 0]), 2)
    assert abs(m["accuracy"] - 4 / 6) < 1e-12 and abs(m["damage_f1"] - 2 / 3) < 1e-12 and abs(m["macro_f1"] - 2 / 3) < 1e-12
    # McNemar: A right / B wrong on 10 buildings, the reverse on 0 -> p = 2 * 0.5**10
    yy = np.ones(12, int)
    n01, n10, p = mcnemar(yy, np.r_[np.ones(10), 0, 0].astype(int), np.zeros(12, int))
    assert (n01, n10) == (10, 0) and abs(p - 2 * 0.5 ** 10) < 1e-12
    # threshold: with cost 5 the chosen threshold must sit lower than with cost 1
    rng = np.random.default_rng(0)
    yv = rng.integers(0, 2, 500)
    pv = np.clip(0.5 + 0.25 * (yv - 0.5) + rng.normal(0, 0.2, 500), 0, 1)
    assert pick_threshold(yv, pv, 5) < pick_threshold(yv, pv, 1)
    # paired bootstrap of identical predictions has a zero-width difference interval
    a = rng.integers(0, 4, 300)
    ci_acc, ci_mf1 = paired_boot(rng.integers(0, 4, 300), a, a, 4)
    assert ci_acc == [0.0, 0.0] and ci_mf1 == [0.0, 0.0]
    assert key_of("C:\\x\\train_another\\damage\\-95.1_29.7.jpeg") == "train_another/damage/-95.1_29.7.jpeg"
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out-root", default=os.path.join(here, "kernels", "rev", "_out"))
    ap.add_argument("--dest", default=os.path.join(here, "results", "revision"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    else:
        runs, missing = load_runs(args.out_root)
        res = analyze(runs, load_cross(args.out_root))
        write_outputs(res, missing, args.dest)
        print(f"{len(res['runs'])} run rows, {len(res['comparisons'])} comparisons; "
              f"{len(missing)} runs missing -> {args.dest}")
