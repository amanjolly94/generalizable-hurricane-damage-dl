"""Result figures of the revised paper, drawn from results/revision/ and the per-run outputs.

Every bar is the mean over seeds 42/43/44 with a +-1 SD error bar; dots are the individual seeds.
    python code/make_paper_figures.py --out scientific_reports
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "revision")
OUTR = os.path.join(REPO, "kernels", "rev", "_out")
SEEDS = (42, 43, 44)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # validated categorical order
GRAY, INK = "#9a9a9a", "#222222"
W = 4.75   # text width of the journal template, inches

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def rows(name):
    return list(csv.DictReader(open(os.path.join(RES, name), encoding="utf-8")))


RUNS = rows("runs.csv")


def per_seed(group, model, test_set, metric):
    vals = {int(r["seed"]): float(r[metric]) * 100 for r in RUNS
            if r["group"] == group and r["model"] == model and r["set"] == test_set}
    return np.array([vals[s] for s in SEEDS])


def bars(ax, x, vals_list, color, width, label=None):
    """Mean bar, SD error bar, seed dots."""
    means = [v.mean() for v in vals_list]
    sds = [v.std(ddof=1) for v in vals_list]
    ax.bar(x, means, width, color=color, label=label, edgecolor="white", linewidth=0.6, zorder=2)
    ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=3)
    for xi, v in zip(x, vals_list):
        ax.scatter(np.full(len(v), xi), v, s=4, color=INK, alpha=0.55, zorder=4, linewidths=0)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- partition (leakage)
def fig_partition(out):
    lk = rows("leakage.csv")
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.85))
    x = np.arange(3)
    def dumbbell(ax, r, t, title, labels=True):
        for xi, a, b in zip(x, r, t):
            ax.plot([xi, xi], [a, b], color="#bbbbbb", lw=1.2, zorder=1)
        ax.scatter(x, r, s=22, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3,
                   label="Random" if labels else None)
        ax.scatter(x, t, s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3,
                   label="Grouped (tile or block)" if labels else None)
        ax.set_xticks(x, [str(s_) for s_ in SEEDS])
        ax.set_xlabel("Seed")
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title)

    for ax, (mr, mt, title) in zip(axes[:2], [("acc_random", "acc_tile", "xBD/xView2, accuracy"),
                                              ("macro_f1_random", "macro_f1_tile", "xBD/xView2, macro F1")]):
        r = [float(next(d for d in lk if int(d["seed"]) == s_)[mr]) * 100 for s_ in SEEDS]
        t = [float(next(d for d in lk if int(d["seed"]) == s_)[mt]) * 100 for s_ in SEEDS]
        dumbbell(ax, r, t, title, labels=ax is axes[0])
    axes[0].set_ylabel("%")
    dumbbell(axes[2], per_seed("harvey_random", "Proposed", "test", "accuracy"),
             per_seed("harvey_block", "Proposed", "test", "accuracy"), "Harvey, accuracy", labels=False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.75, -0.32), ncol=2)
    fig.subplots_adjust(wspace=0.35)
    save(fig, out, "fig_partition.pdf")


# ---------------------------------------------------------------- bitemporal comparison
def fig_bitemporal(out):
    models = [("Pretrained multi-stage", "Multi-stage, pretrained", BLUE),
              ("Pretrained multi-stage, image-only", "Multi-stage, image only", BLUE),
              ("Multi-stage, random init", "Multi-stage, random init.", BLUE),
              ("Pretrained multi-stage, no augmentation", "Multi-stage, no augmentation", BLUE),
              ("Lightweight bitemporal", "Lightweight", AQUA),
              ("Lightweight bitemporal, image-only", "Lightweight, image only", AQUA),
              ("Fuse_HV retrained (22 h budget)", "Fuse_HV, 22 h", ORANGE),
              ("Fuse_HV retrained (release recipe)", "Fuse_HV, release schedule", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.55), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, test_set, title in zip(axes, ("test", "test_hurricanes"), ("All events", "Hurricane buildings")):
        for yi, (m, _, c) in zip(y, models):
            v = per_seed("xview_tile", m, test_set, "macro_f1")
            ax.barh(yi, v.mean(), 0.62, color=c, edgecolor="white", linewidth=0.6, zorder=2)
            ax.errorbar(v.mean(), yi, xerr=v.std(ddof=1), fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=3)
            ax.scatter(v, np.full(3, yi), s=4, color=INK, alpha=0.55, zorder=4, linewidths=0)
            ax.text(v.mean() + v.std(ddof=1) + 0.8, yi, f"{v.mean():.1f}", va="center", fontsize=6.5, color=INK)
        ax.set_title(title)
        ax.set_xlabel("Macro F1 (%)")
        ax.set_xlim(0, 80)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [m[1] for m in models])
    save(fig, out, "fig_bitemporal.pdf")


# ---------------------------------------------------------------- Harvey baselines
def fig_harvey(out):
    models = [("Proposed", "Proposed"), ("Proposed, image-only", "  image only"),
              ("Proposed, reconstruction-pretrained", "  reconstruction-pretrained"),
              ("VGG16 (frozen)", "VGG16, frozen"), ("MobileNetV2 (frozen)", "MobileNetV2, frozen"),
              ("DenseNet121 (frozen)", "DenseNet121, frozen"), ("VGG16 (ft)", "VGG16, fine-tuned"),
              ("MobileNetV2 (ft)", "MobileNetV2, fine-tuned"), ("DenseNet121 (ft)", "DenseNet121, fine-tuned"),
              ("ViT-B/16", "ViT-B/16")]
    sets = [("test", "Block split", BLUE), ("official_test", "Balanced official test", ORANGE),
            ("official_test_another", "Imbalanced official test", AQUA)]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    y = np.arange(len(models))[::-1] * 1.0
    h = 0.26
    for k, (st, lab, c) in enumerate(sets):
        yy = y + (1 - k) * h
        for yi, (m, _) in zip(yy, models):
            v = per_seed("harvey_block", m, st, "accuracy")
            ax.errorbar(v.mean(), yi, xerr=v.std(ddof=1), fmt="o", ms=3.6, color=c, mec="white", mew=0.5,
                        ecolor=c, elinewidth=0.8, capsize=1.4, zorder=3, label=lab if m == "Proposed" else None)
    ax.set_yticks(y, [m[1] for m in models])
    ax.set_xlim(85, 100.5)
    ax.set_xlabel("Accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    save(fig, out, "fig_harvey.pdf")


# ---------------------------------------------------------------- confusion matrices
def confusion(job_glob, n_cls):
    cm = np.zeros((n_cls, n_cls))
    files = sorted(f for f in glob.glob(os.path.join(OUTR, "*", job_glob, "predictions.csv")) if "_invalid" not in f)
    assert len(files) == 3, files
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            t = int(r["true_label"])
            p = int(float(r["pred_prob"]) >= 0.5) if n_cls == 2 else int(np.argmax([float(r[f"pred_prob_{c}"]) for c in range(n_cls)]))
            cm[t, p] += 1
    return cm


def draw_cm(ax, cm, names, title):
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#1757ac"]), vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(names)), names, rotation=30 if len(names) > 2 else 0, ha="right" if len(names) > 2 else "center")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_title(title)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_confusion(out):
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.05), gridspec_kw={"width_ratios": [0.62, 1, 1]})
    draw_cm(axes[0], confusion("harvey_block_geo_s4?", 2), ["No\ndamage", "Damage"], "Harvey, binary")
    sev = ["None", "Minor", "Major", "Destr."]
    draw_cm(axes[1], confusion("severity_tile_s4?", 4), sev, "Severity, no weights")
    draw_cm(axes[2], confusion("severity_tile_cw_s4?", 4), sev, "Severity, class-weighted")
    axes[0].set_ylabel("True")
    axes[2].set_yticklabels([])
    fig.subplots_adjust(wspace=0.55)
    save(fig, out, "fig_confusion.pdf")


# ---------------------------------------------------------------- cross-hurricane
def fig_cross(out):
    cr = rows("cross.csv")
    folds = ["florence", "harvey", "matthew", "michael"]
    stages = [("zero_shot", "Zero-shot", GRAY), ("finetuned", "Fine-tuned", BLUE),
              ("finetuned_class_weighted", "Fine-tuned, class-weighted", ORANGE)]
    fig, ax = plt.subplots(figsize=(W, 1.85))
    x = np.arange(len(folds))
    for k, (st, lab, c) in enumerate(stages):
        vals = [np.array([float(r["macro_f1"]) * 100 for r in cr
                          if r["held_out"] == f"hurricane-{f}" and r["stage"] == st]) for f in folds]
        bars(ax, x + (k - 1) * 0.26, vals, c, 0.24, label=lab)
    ax.set_xticks(x, [f.capitalize() for f in folds])
    ax.set_xlabel("Held-out hurricane")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3)
    save(fig, out, "fig_cross.pdf")


# ---------------------------------------------------------------- severity per class
def fig_severity(out):
    names = ["No damage", "Minor", "Major", "Destroyed"]
    fig, ax = plt.subplots(figsize=(W, 1.8))
    x = np.arange(4)
    for k, (m, lab, c) in enumerate([("Single-image severity", "No class weights", BLUE),
                                     ("Single-image severity, class-weighted", "Class-weighted", ORANGE)]):
        pcs = np.array([json.loads(r["per_class_f1"]) for s in SEEDS for r in RUNS
                        if r["group"] == "severity_tile" and r["model"] == m and r["set"] == "test" and int(r["seed"]) == s]) * 100
        bars(ax, x + (k - 0.5) * 0.36, [pcs[:, c_] for c_ in range(4)], c, 0.34, label=lab)
    support = sum(np.array(json.load(open(os.path.join(OUTR, f"sev-s{s_}", f"severity_tile_s{s_}", "results.json")))
                           ["split_counts"]["test"]) for s_ in SEEDS)
    share = support / support.sum() * 100
    ax.set_xticks(x, [f"{n}\n({p:.0f}% of test)" for n, p in zip(names, share)])
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right")
    save(fig, out, "fig_severity.pdf")


# ---------------------------------------------------------------- Grad-CAM pointing game
def fig_gradcam(out):
    gc = {s_: json.load(open(os.path.join(OUTR, f"gcl-s{s_}", f"gradcam_logit_s{s_}", "gradcam_results.json")))
          for s_ in SEEDS}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.8), gridspec_kw={"width_ratios": [0.7, 1]})
    x = np.arange(3)
    for k, (g, lab, c) in enumerate([("true_damage", "Damaged", ORANGE), ("true_no_damage", "Undamaged", BLUE)]):
        v = [gc[s_][g]["empty_maps"] / gc[s_][g]["n"] * 100 for s_ in SEEDS]
        a1.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=lab, edgecolor="white", linewidth=0.6, zorder=2)
    a1.set_xticks(x, [str(s_) for s_ in SEEDS])
    a1.set_xlabel("Seed")
    a1.set_ylabel("Empty maps (%)")
    a1.set_ylim(0, 100)
    a1.set_title("Maps with no positive value")
    for k, (g, lab, c) in enumerate([("all", "All non-empty maps", GRAY), ("true_damage", "Damaged", ORANGE),
                                     ("true_no_damage", "Undamaged", BLUE)]):
        v = [gc[s_][g]["hits"] / (gc[s_][g]["n"] - gc[s_][g]["empty_maps"]) * 100 for s_ in SEEDS]
        a2.bar(x + (k - 1) * 0.26, v, 0.24, color=c, label=lab, edgecolor="white", linewidth=0.6, zorder=2)
    a2.axhline(25, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=3, label="Chance (25%)")
    a2.set_xticks(x, [str(s_) for s_ in SEEDS])
    a2.set_xlabel("Seed")
    a2.set_ylabel("Hit rate (%)")
    a2.set_ylim(0, 60)
    a2.set_title("Pointing game, non-empty maps")
    a2.legend(loc="upper center", bbox_to_anchor=(0.2, -0.3), ncol=4)
    fig.subplots_adjust(wspace=0.35)
    save(fig, out, "fig_gradcam_rate.pdf")


def fig_gradcam_examples(out):
    f = os.path.join(OUTR, "gcl-s42", "gradcam_logit_s42", "gradcam_examples.npz")
    if not os.path.exists(f):
        print("skip fig_gradcam_examples: run rev-gcl-s42 first")
        return
    from matplotlib.patches import Rectangle
    d = np.load(f)
    n = len(d["labels"]) // 2
    fig, axes = plt.subplots(4, n, figsize=(W, 4 * W / n + 0.15))
    for r, cls in enumerate((1, 0)):
        idx = np.flatnonzero(d["labels"] == cls)[:n]
        for c, i in enumerate(idx):
            img = d["images"][i]
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            hm = d["maps"][i]
            yx = np.unravel_index(np.argmax(hm), hm.shape)
            for k, ax in enumerate((axes[2 * r, c], axes[2 * r + 1, c])):
                if k == 0:     # image with the central building region and the map maximum
                    size = img.shape[0]
                    ax.imshow(img)
                else:          # Grad-CAM map on its own 32 x 32 grid
                    size = hm.shape[0]
                    ax.imshow(hm, cmap="inferno", vmin=0, vmax=1)
                sc = size / hm.shape[0]
                ax.add_patch(Rectangle((size / 4 - 0.5, size / 4 - 0.5), size / 2, size / 2,
                                       fill=False, ec="white", lw=0.8, ls=(0, (2, 1.5))))
                ax.plot((yx[1] + 0.5) * sc - 0.5, (yx[0] + 0.5) * sc - 0.5, marker="x", color="#2fd3ff",
                        ms=5, mew=1.4)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
        name = "Damaged" if cls == 1 else "Undamaged"
        axes[2 * r, 0].set_ylabel(f"{name}\nimage", fontsize=7)
        axes[2 * r + 1, 0].set_ylabel(f"{name}\nGrad-CAM", fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.05)
    save(fig, out, "fig_gradcam_examples.pdf")


# ---------------------------------------------------------------- accuracy vs latency
def fig_latency(out):
    lat = {}
    for fw in ("tf", "torch"):
        lat.update(json.load(open(os.path.join(OUTR, "lat", f"latency_{fw}", f"latency_{fw}.json")))["models"])
    pts = [("Proposed", "Single-image (binary)", "Proposed", BLUE),
           ("Proposed, image-only", "Single-image (binary), image only", "image only", BLUE),
           ("VGG16 (ft)", "VGG16", "VGG16", GRAY), ("MobileNetV2 (ft)", "MobileNetV2", "MobileNetV2", GRAY),
           ("DenseNet121 (ft)", "DenseNet121", "DenseNet121", GRAY), ("ViT-B/16", "ViT-B/16", "ViT-B/16", ORANGE)]
    fig, ax = plt.subplots(figsize=(W * 0.62, 1.9))
    for m, lk, lab, c in pts:
        v = per_seed("harvey_block", m, "official_test", "accuracy")
        ms = lat[lk]["median_ms"]
        ax.errorbar(ms, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=4.5, color=c, mec="white", mew=0.6,
                    ecolor=c, elinewidth=0.7, capsize=1.5, zorder=3)
        off, ha = {"image only": ((4, -8), "left"), "MobileNetV2": ((-3, -10), "right")}.get(lab, ((4, -3), "left"))
        ax.annotate(lab, (ms, v.mean()), xytext=off, textcoords="offset points", fontsize=6.5, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(1.2, 30)
    ax.set_xlabel("Latency per image, T4 GPU (ms, log scale)")
    ax.set_ylabel("Accuracy, balanced\nofficial test set (%)")
    save(fig, out, "fig_latency.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "scientific_reports"))
    a = ap.parse_args()
    for fn in (fig_partition, fig_bitemporal, fig_harvey, fig_confusion, fig_cross, fig_severity,
               fig_gradcam, fig_gradcam_examples, fig_latency):
        fn(a.out)
