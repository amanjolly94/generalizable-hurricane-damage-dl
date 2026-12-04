"""
Exp A: cross-hurricane generalization. Train on 3 of xBD's 4 hurricanes,
evaluate zero-shot on the held-out 4th, then fine-tune on a small labeled
slice of the held-out hurricane and re-evaluate.

Run inside a Kaggle kernel with GPU enabled, code dataset mounted, and the
xbd-hurricane-preprocess kernel's output available via kernel_sources.
"""
import argparse
import csv
import json
import os
import time
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_full_model, IMAGE_SIZE
import tensorflow as tf
from train import samples_to_arrays, fit_geo_norm, evaluate_binary

HURRICANES = ("hurricane-harvey", "hurricane-florence", "hurricane-matthew", "hurricane-michael")


def load_xbd_samples_by_disaster(root):
    """Returns {disaster_name: [(path, lat, lon, binary_label, severity_label), ...]}."""
    metadata_path = os.path.join(root, "metadata.csv")
    patches_dir = os.path.join(root, "patches")
    by_disaster = {h: [] for h in HURRICANES}
    with open(metadata_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            disaster = row["disaster"]
            if disaster not in by_disaster:
                continue
            full_path = os.path.join(patches_dir, row["patch_filename"])
            if not os.path.exists(full_path):
                continue
            by_disaster[disaster].append((
                full_path, float(row["lat"]), float(row["lon"]),
                int(row["binary_label"]), int(row["severity_label"]),
            ))
    return {h: sorted(s) for h, s in by_disaster.items()}



LR = 1e-4  # lr 1e-3 collapsed the source model to a single class


def inverse_freq_weights(y):
    """Keras class_weight {c: n / (2 n_c)}."""
    counts = np.bincount(y, minlength=2)
    return {c: float(len(y) / (2 * counts[c])) for c in (0, 1)}


def assert_not_collapsed(y_prob, name):
    """Fail the run when a model predicts one class for (almost) every building."""
    rate = float((y_prob.ravel() >= 0.5).mean())
    assert 0.01 < rate < 0.99, f"{name}: model predicts one class (positive rate {rate:.3f})"
    return rate


def _finetune(model, weights, x_ft, y_ft, x_eval, y_eval, finetune_epochs, class_weight):
    """Restore the source-trained weights, fine-tune all layers with a fresh
    Adam optimizer (lr 1e-4, batch 16, no early stopping), evaluate."""
    model.set_weights(weights)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.fit(x_ft, y_ft.astype("float32"), epochs=finetune_epochs, batch_size=16, verbose=2,
              class_weight=class_weight)
    return evaluate_binary(y_eval, model.predict(x_eval, verbose=0))


def run(root, held_out, epochs, finetune_epochs, finetune_fraction, out_dir, max_samples_per_hurricane=None,
        seeds=(42,), collapse_check=True):
    """For each seed: train on the three source hurricanes (Adam lr 1e-4,
    batch 32, loss weighted by inverse class frequency, a random 10% of source
    buildings held out for validation, early stopping on validation loss with
    patience 3 and the best weights restored), evaluate
    zero-shot on every building of the held-out hurricane, then split the
    held-out hurricane into a random finetune_fraction slice and the
    remaining evaluation buildings. From the same source-trained weights, two
    fine-tuning variants run on the slice: plain, and class-weighted (loss
    weighted by inverse class frequency in the slice). Both are evaluated on
    the evaluation buildings, which neither saw. Images are loaded once and
    shared across seeds."""
    by_disaster = load_xbd_samples_by_disaster(root)
    for h, samples in by_disaster.items():
        print(f"{h}: {len(samples)} samples")

    rng = np.random.RandomState(0)
    train_hurricanes = [h for h in HURRICANES if h != held_out]
    train_samples = []
    for h in train_hurricanes:
        s = by_disaster[h]
        if max_samples_per_hurricane and len(s) > max_samples_per_hurricane:
            s = [s[i] for i in sorted(rng.choice(len(s), max_samples_per_hurricane, replace=False))]
        train_samples.extend(s)
    held_out_samples = by_disaster[held_out]
    if max_samples_per_hurricane and len(held_out_samples) > max_samples_per_hurricane:
        held_out_samples = [held_out_samples[i] for i in
                            sorted(rng.choice(len(held_out_samples), max_samples_per_hurricane, replace=False))]

    print(f"train hurricanes: {train_hurricanes} ({len(train_samples)} samples)")
    print(f"held-out hurricane: {held_out} ({len(held_out_samples)} samples)")

    t0 = time.time()
    train_images, train_geos, train_labels = samples_to_arrays(train_samples, num_classes=1)
    held_images, held_geos, held_labels = samples_to_arrays(held_out_samples, num_classes=1)
    print(f"loaded {len(train_samples) + len(held_out_samples)} images in {time.time() - t0:.0f}s", flush=True)
    # geo statistics from the source hurricanes only; the held-out event is
    # scaled with them, never with its own statistics
    geo_mean, geo_std = fit_geo_norm(train_geos)
    train_geos = (train_geos - geo_mean) / geo_std
    held_geos = (held_geos - geo_mean) / geo_std

    os.makedirs(out_dir, exist_ok=True)
    results = []
    for seed in seeds:
        np.random.seed(seed)
        tf.random.set_seed(seed)
        # random validation slice: Keras validation_split would take the tail
        # of the path-sorted array, i.e. part of a single source hurricane
        perm_src = np.random.RandomState(seed).permutation(len(train_images))
        n_val = int(0.1 * len(perm_src))
        va, tr = np.sort(perm_src[:n_val]), np.sort(perm_src[n_val:])
        source_cw = inverse_freq_weights(train_labels[tr])
        model = build_full_model(num_classes=1, use_residual=True)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss="binary_crossentropy",
                      metrics=["accuracy"])
        history = model.fit(
            [train_images[tr], train_geos[tr]], train_labels[tr].astype("float32"),
            validation_data=([train_images[va], train_geos[va]], train_labels[va].astype("float32")),
            epochs=epochs, batch_size=32, verbose=2, class_weight=source_cw,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        )
        source_weights = model.get_weights()
        source_val_prob = model.predict([train_images[va], train_geos[va]], verbose=0)
        source_val = evaluate_binary(train_labels[va], source_val_prob)
        source_val["positive_rate"] = (assert_not_collapsed(source_val_prob, f"seed {seed} source model")
                                       if collapse_check else float((source_val_prob >= 0.5).mean()))
        print(f"[seed {seed}] source validation: {source_val}", flush=True)

        zero_shot_metrics = evaluate_binary(held_labels, model.predict([held_images, held_geos], verbose=0))
        print(f"[seed {seed}] zero-shot on {held_out}: {zero_shot_metrics}", flush=True)

        perm = np.random.RandomState(seed).permutation(len(held_images))
        ft_split = int(len(held_images) * finetune_fraction)
        ft_idx, eval_idx = np.sort(perm[:ft_split]), np.sort(perm[ft_split:])
        ft_counts = np.bincount(held_labels[ft_idx], minlength=2)
        eval_counts = np.bincount(held_labels[eval_idx], minlength=2)
        print(f"[seed {seed}] fine-tune slice class counts {ft_counts.tolist()}, "
              f"evaluation class counts {eval_counts.tolist()}", flush=True)
        assert (ft_counts > 0).all() and (eval_counts > 0).all(), "fine-tune or evaluation slice is missing a class"

        x_ft = [held_images[ft_idx], held_geos[ft_idx]]
        x_eval = [held_images[eval_idx], held_geos[eval_idx]]
        class_weight = inverse_freq_weights(held_labels[ft_idx])
        plain = _finetune(model, source_weights, x_ft, held_labels[ft_idx], x_eval, held_labels[eval_idx],
                          finetune_epochs, None)
        weighted = _finetune(model, source_weights, x_ft, held_labels[ft_idx], x_eval, held_labels[eval_idx],
                             finetune_epochs, class_weight)
        print(f"[seed {seed}] fine-tuned plain: {plain}\n[seed {seed}] fine-tuned class-weighted: {weighted}",
              flush=True)

        result = {
            "held_out_hurricane": held_out,
            "train_hurricanes": train_hurricanes,
            "seed": seed,
            "n_train": len(train_samples),
            "n_held_out": len(held_out_samples),
            "n_finetune": len(ft_idx),
            "n_finetune_eval": len(eval_idx),
            "finetune_class_counts": ft_counts.tolist(),
            "eval_class_counts": eval_counts.tolist(),
            "epochs": epochs,
            "epochs_run": len(history.history["loss"]),
            "learning_rate": LR,
            "source_class_weight": source_cw,
            "source_val_metrics": source_val,
            "finetune_epochs": finetune_epochs,
            "finetune_fraction": finetune_fraction,
            "class_weight": class_weight,
            "zero_shot_metrics": zero_shot_metrics,
            "finetuned_metrics": plain,
            "finetuned_class_weighted_metrics": weighted,
        }
        with open(os.path.join(out_dir, f"results_{held_out}_s{seed}.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2), flush=True)
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--held-out", required=True, choices=HURRICANES)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--finetune-fraction", type=float, default=0.2)
    parser.add_argument("--max-samples-per-hurricane", type=int, default=None)
    parser.add_argument("--out-dir", default="/kaggle/working/cross_hurricane")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--no-collapse-check", action="store_true",
                        help="skip the one-class check (quick pipeline checks only)")
    args = parser.parse_args()

    run(args.root, args.held_out, args.epochs, args.finetune_epochs,
        args.finetune_fraction, args.out_dir, args.max_samples_per_hurricane, seeds=args.seeds,
        collapse_check=not args.no_collapse_check)
