"""
Image-only transfer-learning baselines on the Harvey dataset: VGG16,
MobileNetV2, DenseNet121 (the three Kaur et al. [12] compare). The vision
transformer baseline is in vit_baseline.py (PyTorch/timm).

Uses the same split code, seed, and sample order as train.py, so every
baseline is evaluated on exactly the proposed model's validation and test
samples (test_split_hash in each results.json must match train.py's).

freeze_base=True (default) trains a linear head on frozen ImageNet features,
the protocol of the original comparison; --fine-tune unfreezes the backbone
(Adam 1e-5) for the stronger, fully fine-tuned variant.

Run inside a Kaggle kernel with GPU enabled and
dataset_sources: ["kmader/satellite-images-of-hurricane-damage"].
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import IMAGE_SIZE
import splits as splitlib
from train import (load_harvey_samples, samples_to_arrays, evaluate_binary, compute_flops, measure_latency,
                   split_groups, HARVEY_OFFICIAL_TEST_SPLITS)

ARCHITECTURES = {
    "VGG16": tf.keras.applications.VGG16,
    "MobileNetV2": tf.keras.applications.MobileNetV2,
    "DenseNet121": tf.keras.applications.DenseNet121,
}


def build_baseline(arch_name, image_size=IMAGE_SIZE, freeze_base=True):
    base_cls = ARCHITECTURES[arch_name]
    base = base_cls(include_top=False, weights="imagenet", input_shape=image_size, pooling="avg")
    base.trainable = not freeze_base
    inputs = layers.Input(shape=image_size)
    x = base(inputs, training=not freeze_base)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs, outputs, name=f"{arch_name}_baseline")


def run_one(arch_name, images, labels, train_idx, val_idx, test_idx, epochs, out_dir, fine_tune, official_sets):
    model = build_baseline(arch_name, freeze_base=not fine_tune)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5 if fine_tune else 1e-3)
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(
        images[train_idx], labels[train_idx].astype("float32"),
        validation_data=(images[val_idx], labels[val_idx].astype("float32")),
        epochs=epochs, batch_size=32, verbose=2, callbacks=[early_stopping],
    )
    val_prob = model.predict(images[val_idx], verbose=0).ravel()
    test_prob = model.predict(images[test_idx], verbose=0).ravel()
    metrics = evaluate_binary(labels[test_idx], test_prob)

    official = {}
    official_probs = {}
    for split_name, (off_images, off_labels) in official_sets.items():
        prob = model.predict(off_images, verbose=0).ravel()
        official_probs[split_name] = prob
        official[split_name] = {"n": len(off_labels), "metrics": evaluate_binary(off_labels, prob)}

    result = {
        "architecture": arch_name,
        "fine_tune": fine_tune,
        "metrics": metrics,
        "official_test": official,
        "n_params": int(model.count_params()),
        "flops": compute_flops(model),
        "latency_ms_per_image": measure_latency(model, images[test_idx][:1]) * 1000,
    }
    arch_dir = os.path.join(out_dir, arch_name)
    os.makedirs(arch_dir, exist_ok=True)
    with open(os.path.join(arch_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result, val_prob, test_prob, official_probs


def save_combined_predictions(path, sample_paths, true_labels, all_probs, arch_names):
    """One predictions file across all baselines, keyed by source image path
    so it can be joined with train.py's predictions.csv for paired tests
    (McNemar's) and bootstrap intervals on the identical samples."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true_label"] + [f"{a}_prob" for a in arch_names])
        for i, p in enumerate(sample_paths):
            writer.writerow([p, int(true_labels[i])] + [float(all_probs[a][i]) for a in arch_names])


def run(root, epochs, out_dir, max_samples=None, seed=42, split_mode="random", block_deg=0.05,
        fine_tune=False, eval_official=False, archs=None):
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    archs = archs or list(ARCHITECTURES)

    samples = load_harvey_samples(root)
    if max_samples:
        idx = np.random.choice(len(samples), size=min(max_samples, len(samples)), replace=False)
        samples = [samples[i] for i in sorted(idx)]
    print(f"loaded {len(samples)} Harvey samples for baseline comparison")

    images, _, labels = samples_to_arrays(samples, num_classes=1)
    groups = split_groups("harvey", samples, split_mode, block_deg)
    train_idx, val_idx, test_idx = splitlib.make_split(len(samples), seed, mode=split_mode, groups=groups)
    splitlib.check_split(labels, train_idx, val_idx, test_idx, num_classes=2, groups=groups, name=split_mode)
    keys = [os.path.basename(s[0]) for s in samples]

    official_sets, official_samples = {}, {}
    if eval_official:
        for split_name in HARVEY_OFFICIAL_TEST_SPLITS:
            off = load_harvey_samples(root, splits=(split_name,))
            if off:
                off_images, _, off_labels = samples_to_arrays(off, num_classes=1)
                official_sets[split_name] = (off_images, off_labels)
                official_samples[split_name] = off

    all_results, val_probs, test_probs = {}, {}, {}
    off_probs = {s: {} for s in official_sets}
    for arch_name in archs:
        print(f"=== training baseline: {arch_name} (fine_tune={fine_tune}) ===")
        res, vp, tp, op = run_one(arch_name, images, labels, train_idx, val_idx, test_idx, epochs, out_dir,
                                  fine_tune, official_sets)
        res.update({"seed": seed, "split_mode": split_mode, "test_split_hash": splitlib.split_hash(keys, test_idx)})
        all_results[arch_name], val_probs[arch_name], test_probs[arch_name] = res, vp, tp
        for s in op:
            off_probs[s][arch_name] = op[s]

    with open(os.path.join(out_dir, "all_baselines.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    save_combined_predictions(os.path.join(out_dir, "predictions_val.csv"),
                              [samples[i][0] for i in val_idx], labels[val_idx], val_probs, archs)
    save_combined_predictions(os.path.join(out_dir, "predictions.csv"),
                              [samples[i][0] for i in test_idx], labels[test_idx], test_probs, archs)
    for s, (_, off_labels) in official_sets.items():
        save_combined_predictions(os.path.join(out_dir, f"predictions_{s}.csv"),
                                  [x[0] for x in official_samples[s]], off_labels, off_probs[s], archs)
    return all_results


def _self_test():
    import tempfile

    paths = ["/fake/img1.png", "/fake/img3.png", "/fake/img5.png"]
    all_probs = {
        "VGG16": np.array([0.9, 0.2, 0.6]),
        "MobileNetV2": np.array([0.8, 0.3, 0.5]),
        "DenseNet121": np.array([0.7, 0.4, 0.4]),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "predictions.csv")
        save_combined_predictions(path, paths, [1, 1, 1], all_probs, list(ARCHITECTURES))
        with open(path) as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["path", "true_label", "VGG16_prob", "MobileNetV2_prob", "DenseNet121_prob"]
        assert rows[1] == ["/fake/img1.png", "1", "0.9", "0.8", "0.7"]
        assert len(rows) == 4
    print("self-test OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out-dir", default="/kaggle/working/baselines")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["random", "block"], default="random")
    parser.add_argument("--block-deg", type=float, default=0.05)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--eval-official", action="store_true")
    parser.add_argument("--archs", nargs="*", choices=list(ARCHITECTURES), default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
    else:
        if not args.root:
            parser.error("--root is required unless --self-test is passed")
        run(args.root, args.epochs, args.out_dir, args.max_samples, seed=args.seed, split_mode=args.split,
            block_deg=args.block_deg, fine_tune=args.fine_tune, eval_official=args.eval_official, archs=args.archs)
