"""
Train code/model.py's reconstructed architecture on either the Harvey
dataset (binary, Exp C groundwork) or the pooled xBD hurricane patches
(binary or severity, Exp A/B groundwork).

Reports accuracy/precision/recall/F1 (or per-class for severity), parameter
count, best-effort FLOPs, and mean single-image inference latency -- the
Exp C efficiency-table columns -- alongside the trained model.

Run inside a Kaggle kernel with GPU enabled. For --dataset harvey:
  dataset_sources: ["kmader/satellite-images-of-hurricane-damage"]
For --dataset xbd:
  kernel_sources: ["amanjolly1994/xbd-hurricane-preprocess"]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_full_model, build_autoencoder, IMAGE_SIZE

import harvey_preprocess
import splits as splitlib

# Harvey: train_another (10,000) + validation_another (2,000) is the 12,000-image
# pool every Harvey experiment splits; test_another and test are never used for
# training or model selection, so they serve as untouched official test sets.
HARVEY_POOL_SPLITS = ("train_another", "validation_another")
HARVEY_OFFICIAL_TEST_SPLITS = ("test_another", "test")


def load_harvey_samples(root, splits=HARVEY_POOL_SPLITS):
    """Sorted by path, so every script that loads Harvey gets the same order
    and therefore, for the same seed, the identical split."""
    samples = []
    for split, label_name, fname, full_path in harvey_preprocess.iter_images(root):
        if split not in splits:
            continue
        parsed = harvey_preprocess.parse_lon_lat_from_filename(fname)
        if parsed is None:
            continue
        lat, lon = parsed
        label = harvey_preprocess.LABEL_MAP[label_name]
        samples.append((full_path, lat, lon, label, label))  # (path, lat, lon, binary, severity=binary placeholder)
    return sorted(samples)


def xbd_tile_of(path):
    """Source tile id of an xBD patch: patch files are named
    '<tile>_<building uid>.png' (xbd_preprocess.py), and uids contain no '_'."""
    return os.path.basename(path).rsplit("_", 1)[0]


def split_groups(dataset, samples, split_mode, block_deg):
    """Group id per sample for a grouped split (None for random)."""
    if split_mode == "random":
        return None
    if split_mode == "tile":
        if dataset != "xbd":
            raise ValueError("tile split needs xBD tile ids; use --split block for Harvey")
        return np.array([xbd_tile_of(s[0]) for s in samples])
    if split_mode == "block":
        return splitlib.block_groups([s[1] for s in samples], [s[2] for s in samples], block_deg)
    raise ValueError(split_mode)


def fit_geo_norm(geos):
    """Geo normalization statistics, fitted on training samples only."""
    return geos.mean(axis=0, keepdims=True), geos.std(axis=0, keepdims=True) + 1e-8


def load_xbd_samples(root):
    """root = the mounted preprocessing-kernel output dir containing
    metadata.csv and patches/."""
    metadata_path = os.path.join(root, "metadata.csv")
    patches_dir = os.path.join(root, "patches")
    samples = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            full_path = os.path.join(patches_dir, row["patch_filename"])
            if not os.path.exists(full_path):
                continue
            samples.append((
                full_path,
                float(row["lat"]),
                float(row["lon"]),
                int(row["binary_label"]),
                int(row["severity_label"]),
            ))
    return sorted(samples)


def samples_to_arrays(samples, num_classes, image_size=IMAGE_SIZE):
    images = np.zeros((len(samples), *image_size), dtype="float32")
    geos = np.zeros((len(samples), 2), dtype="float32")
    labels = np.zeros((len(samples),), dtype="int64")
    for i, (path, lat, lon, binary_label, severity_label) in enumerate(samples):
        img = Image.open(path).convert("RGB").resize(image_size[:2], Image.BILINEAR)
        images[i] = np.asarray(img, dtype="float32") / 255.0
        geos[i] = [lat, lon]
        labels[i] = severity_label if num_classes == 4 else binary_label
    return images, geos, labels


def sparse_categorical_focal_loss(gamma=2.0):
    """Focal loss (Lin et al. 2017) for sparse integer labels, manually
    implemented to avoid an extra pip dependency. Down-weights easy/majority
    examples so the loss doesn't stay dominated by the classes the model
    already gets right -- the standard fix for the exact collapse observed
    in Exp B's plain-cross-entropy baseline (model never predicts the two
    minority severity classes)."""
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        probs = tf.gather(y_pred, y_true, batch_dims=1)
        focal_weight = tf.pow(1.0 - probs, gamma)
        ce = -tf.math.log(probs)
        return focal_weight * ce
    return loss_fn


def normalize_geo(geos):
    mean = geos.mean(axis=0, keepdims=True)
    std = geos.std(axis=0, keepdims=True) + 1e-8
    return (geos - mean) / std


def compute_flops(model):
    """Best-effort FLOPs count via keras-flops; None if unavailable or if the
    package's TF op-statistics registration collides with this kernel's TF
    version (observed: KeyError on 'AddV2,flops' double-registration) --
    never let a FLOPs failure lose an already-trained model's real results."""
    try:
        try:
            from keras_flops import get_flops
        except ImportError:
            import subprocess
            subprocess.run(["pip", "install", "-q", "keras-flops"], check=False)
            from keras_flops import get_flops
        return get_flops(model, batch_size=1)
    except Exception as e:
        print(f"FLOPs computation unavailable ({e}); skipping.")
        return None


def measure_latency(model, sample_inputs, n_runs=50):
    # warmup
    for _ in range(5):
        model.predict(sample_inputs, verbose=0)
    start = time.perf_counter()
    for _ in range(n_runs):
        model.predict(sample_inputs, verbose=0)
    elapsed = time.perf_counter() - start
    return elapsed / n_runs


def model_inputs(images, geos, use_geo):
    return [images, geos] if use_geo else images


def save_predictions(path, samples, test_idx, y_test, y_pred_prob):
    """Per-sample predicted probabilities on the test split, keyed by the
    sample's source image path so predictions from separate training runs
    (this model vs. the baselines in baseline_train.py) can be joined later
    for a paired test (McNemar's) or a threshold sweep -- neither of which
    is possible from aggregate accuracy alone."""
    probs = np.asarray(y_pred_prob)
    if probs.ndim == 1:  # binary probabilities given as a flat (n,) array
        probs = probs[:, None]
    if probs.shape[1] == 1:
        probs = probs.ravel()
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "true_label", "pred_prob"])
            for i, idx in enumerate(test_idx):
                writer.writerow([samples[idx][0], int(y_test[i]), float(probs[i])])
    else:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "true_label"] + [f"pred_prob_{c}" for c in range(probs.shape[1])])
            for i, idx in enumerate(test_idx):
                writer.writerow([samples[idx][0], int(y_test[i])] + [float(p) for p in probs[i]])


def evaluate_binary(y_true, y_pred_prob):
    y_pred = (y_pred_prob.ravel() >= 0.5).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1,
            "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


def evaluate_severity(y_true, y_pred_prob, num_classes=4):
    y_pred = y_pred_prob.argmax(axis=1)
    acc = float((y_pred == y_true).mean())
    per_class = {}
    for c in range(num_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-8, precision + recall)
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1, "support": int((y_true == c).sum())}
    confusion = [[int(((y_true == i) & (y_pred == j)).sum()) for j in range(num_classes)] for i in range(num_classes)]
    return {"accuracy": acc, "per_class": per_class, "confusion_matrix": confusion}


def transfer_encoder_weights(encoder, model):
    """Copy the pretrained encoder's three convolutions into the classifier
    model. build_full_model places exactly these three Conv2D layers at its
    top level (the classifier path and head are nested sub-models)."""
    src = [l for l in encoder.layers if isinstance(l, tf.keras.layers.Conv2D)]
    dst = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    assert len(src) == len(dst) == 3, f"expected 3 encoder convolutions, got {len(src)} and {len(dst)}"
    for s, d in zip(src, dst):
        d.set_weights(s.get_weights())
    for s, d in zip(src, dst):
        assert all(np.array_equal(a, b) for a, b in zip(s.get_weights(), d.get_weights()))


def pretrain_encoder(model, train_images, val_images, epochs):
    """Reconstruction pretraining: train encoder + mirrored decoder to
    reconstruct the training images (MSE, Adam 1e-3, batch 32, early stopping
    on validation reconstruction loss, patience 3), then copy the encoder
    weights into the classifier, which is afterwards trained end to end."""
    autoencoder, encoder = build_autoencoder()
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    hist = autoencoder.fit(
        train_images, train_images, validation_data=(val_images, val_images), epochs=epochs, batch_size=32,
        verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                               restore_best_weights=True)],
    )
    transfer_encoder_weights(encoder, model)
    return {"epochs_run": len(hist.history["loss"]), "best_val_mse": float(min(hist.history["val_loss"]))}


def inverse_frequency_weights(labels, num_classes):
    """Keras class_weight {c: n / (C * n_c)} from the training labels."""
    counts = np.bincount(labels, minlength=num_classes)
    assert (counts > 0).all(), f"a class is missing from the training labels: {counts}"
    return {c: float(len(labels) / (num_classes * counts[c])) for c in range(num_classes)}


def run(dataset, root, num_classes, epochs, out_dir, max_samples=None, seed=42, use_focal_loss=False,
        split_mode="random", block_deg=0.05, use_geo=True, eval_official=False, ae_pretrain_epochs=0,
        class_weighted=False):
    """split_mode: random | tile (xBD) | block (lat/lon grid, block_deg degrees).
    use_geo=False trains the image-only ablation. ae_pretrain_epochs > 0 first
    pretrains the image encoder as an autoencoder on the training images
    (reconstruction pretraining ablation); 0 (default) trains end to end. eval_official=True (Harvey
    only) also evaluates on the untouched test_another and test sets.
    Validation and test predictions are both saved: thresholds and other
    operating choices are fitted on validation and only reported on test."""
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    if dataset == "harvey":
        samples = load_harvey_samples(root)
    elif dataset == "xbd":
        samples = load_xbd_samples(root)
    else:
        raise ValueError(dataset)

    if max_samples:
        idx = np.random.choice(len(samples), size=min(max_samples, len(samples)), replace=False)
        samples = [samples[i] for i in sorted(idx)]

    print(f"loaded {len(samples)} samples for dataset={dataset}, num_classes={num_classes}")

    images, geos_raw, labels = samples_to_arrays(samples, num_classes)
    n = len(images)
    groups = split_groups(dataset, samples, split_mode, block_deg)
    train_idx, val_idx, test_idx = splitlib.make_split(n, seed, mode=split_mode, groups=groups)
    split_counts = splitlib.check_split(labels, train_idx, val_idx, test_idx,
                                        num_classes=max(2, num_classes), groups=groups, name=split_mode)
    keys = [os.path.basename(s[0]) for s in samples]
    splitlib.save_split_ids(os.path.join(out_dir, "split_ids.json"), keys, train_idx, val_idx, test_idx)

    geo_mean, geo_std = fit_geo_norm(geos_raw[train_idx])
    geos = (geos_raw - geo_mean) / geo_std

    model = build_full_model(num_classes=num_classes, use_residual=True, use_geo=use_geo)
    ae_history = None
    if ae_pretrain_epochs:
        ae_history = pretrain_encoder(model, images[train_idx], images[val_idx], ae_pretrain_epochs)
    if num_classes == 1:
        loss = "binary_crossentropy"
    elif use_focal_loss:
        loss = sparse_categorical_focal_loss(gamma=2.0)
    else:
        loss = "sparse_categorical_crossentropy"
    # Adam lr=1e-3: lr=1e-2 produced a flat, non-learning loss from epoch 1
    # on this architecture family. Decay to 80% every 3 epochs, early
    # stopping on validation loss (patience 6, best weights restored).
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    lr_schedule = tf.keras.callbacks.LearningRateScheduler(
        lambda epoch, lr: lr * 0.8 if epoch > 0 and epoch % 3 == 0 else lr
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])

    as_target = (lambda y: y.astype("float32")) if num_classes == 1 else (lambda y: y)
    class_weight = inverse_frequency_weights(labels[train_idx], max(2, num_classes)) if class_weighted else None
    if class_weight:
        print(f"class weights (training labels): {class_weight}", flush=True)
    history = model.fit(
        model_inputs(images[train_idx], geos[train_idx], use_geo), as_target(labels[train_idx]),
        validation_data=(model_inputs(images[val_idx], geos[val_idx], use_geo), as_target(labels[val_idx])),
        epochs=epochs, batch_size=32, verbose=2,
        callbacks=[lr_schedule, early_stopping],
        class_weight=class_weight,
    )

    evaluate = evaluate_binary if num_classes == 1 else (lambda y, p: evaluate_severity(y, p, num_classes))
    y_val_prob = model.predict(model_inputs(images[val_idx], geos[val_idx], use_geo), verbose=0)
    y_pred_prob = model.predict(model_inputs(images[test_idx], geos[test_idx], use_geo), verbose=0)
    y_test = labels[test_idx]
    metrics = evaluate(y_test, y_pred_prob)

    save_predictions(os.path.join(out_dir, "predictions_val.csv"), samples, val_idx, labels[val_idx], y_val_prob)
    save_predictions(os.path.join(out_dir, "predictions.csv"), samples, test_idx, y_test, y_pred_prob)

    official = {}
    if eval_official:
        if dataset != "harvey":
            raise ValueError("eval_official applies to Harvey only")
        train_blocks = set(splitlib.block_groups(geos_raw[train_idx][:, 0], geos_raw[train_idx][:, 1], block_deg))
        for split_name in HARVEY_OFFICIAL_TEST_SPLITS:
            off_samples = load_harvey_samples(root, splits=(split_name,))
            if not off_samples:
                print(f"official split {split_name}: no samples found, skipped")
                continue
            off_images, off_geos_raw, off_labels = samples_to_arrays(off_samples, num_classes)
            off_geos = (off_geos_raw - geo_mean) / geo_std
            off_prob = model.predict(model_inputs(off_images, off_geos, use_geo), verbose=0)
            off_blocks = splitlib.block_groups(off_geos_raw[:, 0], off_geos_raw[:, 1], block_deg)
            all_idx = list(range(len(off_samples)))
            save_predictions(os.path.join(out_dir, f"predictions_{split_name}.csv"),
                             off_samples, all_idx, off_labels, off_prob)
            official[split_name] = {
                "n": len(off_samples),
                "class_counts": [int(x) for x in np.bincount(off_labels, minlength=2)],
                "metrics": evaluate(off_labels, off_prob),
                "frac_in_training_blocks": float(np.mean([b in train_blocks for b in off_blocks])),
            }
            print(f"official {split_name}: {official[split_name]}")

    n_params = model.count_params()
    flops = compute_flops(model)
    sample_inputs = model_inputs(images[test_idx][:1], geos[test_idx][:1], use_geo)
    latency_s = measure_latency(model, sample_inputs)

    result = {
        "dataset": dataset,
        "num_classes": num_classes,
        "loss_type": "focal" if (num_classes > 1 and use_focal_loss) else ("binary_ce" if num_classes == 1 else "categorical_ce"),
        "seed": seed,
        "split_mode": split_mode,
        "block_deg": block_deg if split_mode == "block" else None,
        "use_geo": use_geo,
        "ae_pretrain": ae_history,
        "class_weight": class_weight,
        "split_counts": split_counts,
        "test_split_hash": splitlib.split_hash(keys, test_idx),
        "n_samples": n,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "epochs": epochs,
        "epochs_run": len(history.history["loss"]),
        "metrics": metrics,
        "official_test": official,
        "n_params": int(n_params),
        "flops": flops,
        "latency_ms_per_image": latency_s * 1000,
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    model.save(os.path.join(out_dir, "model.keras"))

    print(json.dumps(result, indent=2))
    return result


def _self_test():
    import tempfile

    # save_predictions: binary case (scalar prob column) and multi-class
    # case (one prob column per class), keyed by path so a separate script's
    # predictions.csv on the same test_idx can be joined by that key.
    samples = [(f"/fake/img{i}.png", 0.0, 0.0, i % 2, i % 4) for i in range(6)]
    test_idx = [1, 3, 5]
    y_test = [1, 1, 1]
    with tempfile.TemporaryDirectory() as tmp:
        binary_path = os.path.join(tmp, "binary_predictions.csv")
        save_predictions(binary_path, samples, test_idx, y_test, np.array([[0.9], [0.2], [0.6]]))
        with open(binary_path) as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["path", "true_label", "pred_prob"]
        assert rows[1] == ["/fake/img1.png", "1", "0.9"]
        assert len(rows) == 4

        # flat (n,) binary probabilities, as vit_baseline.py and baseline_train.py produce
        flat_path = os.path.join(tmp, "flat_predictions.csv")
        save_predictions(flat_path, samples, test_idx, y_test, np.array([0.9, 0.2, 0.6]))
        with open(flat_path) as f:
            assert list(csv.reader(f))[2] == ["/fake/img3.png", "1", "0.2"]

        multi_path = os.path.join(tmp, "multi_predictions.csv")
        save_predictions(multi_path, samples, test_idx, y_test, np.array([[0.1, 0.2, 0.3, 0.4]] * 3))
        with open(multi_path) as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["path", "true_label", "pred_prob_0", "pred_prob_1", "pred_prob_2", "pred_prob_3"]
        assert rows[1][2:] == ["0.1", "0.2", "0.3", "0.4"]

    # reconstruction pretraining must land in the classifier's encoder
    model = build_full_model(num_classes=1)
    _, encoder = build_autoencoder()
    transfer_encoder_weights(encoder, model)
    w = inverse_frequency_weights(np.array([0, 0, 0, 1, 2, 2, 3, 3]), 4)
    assert abs(w[0] - 8 / 12) < 1e-12 and abs(w[1] - 2.0) < 1e-12 and abs(w[2] - 1.0) < 1e-12
    print("self-test OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["harvey", "xbd"])
    parser.add_argument("--root")
    parser.add_argument("--num-classes", type=int, choices=[1, 4], default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out-dir", default="/kaggle/working/train_output")
    parser.add_argument("--use-focal-loss", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["random", "tile", "block"], default="random")
    parser.add_argument("--block-deg", type=float, default=0.05)
    parser.add_argument("--no-geo", action="store_true", help="Image-only ablation (no geolocation branch).")
    parser.add_argument("--eval-official", action="store_true",
                        help="Harvey only: also evaluate on the untouched test_another and test sets.")
    parser.add_argument("--ae-pretrain-epochs", type=int, default=0,
                        help="Reconstruction-pretrain the image encoder for up to this many epochs first.")
    parser.add_argument("--class-weighted", action="store_true",
                        help="Weight the loss of each class by n / (C * n_c) from the training labels.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
    else:
        if not args.dataset or not args.root:
            parser.error("--dataset and --root are required unless --self-test is passed")
        run(args.dataset, args.root, args.num_classes, args.epochs, args.out_dir, args.max_samples,
            seed=args.seed, use_focal_loss=args.use_focal_loss, split_mode=args.split,
            block_deg=args.block_deg, use_geo=not args.no_geo, eval_official=args.eval_official,
            ae_pretrain_epochs=args.ae_pretrain_epochs, class_weighted=args.class_weighted)
