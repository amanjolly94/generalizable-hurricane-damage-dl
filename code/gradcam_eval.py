"""
Grad-CAM attention maps for a trained binary single-image model, scored with
the pointing game.

Target layer: the encoder's spatial feature map ("image_latent_map",
32x32x128 for a 128x128 input), the last layer with spatial resolution
before the MobileNetV2-inspired path pools it.

Each map explains the model's predicted class (the damage score for images
predicted as damaged, its complement otherwise). Pointing game: a map scores
a hit when its maximum lies in the central region spanning the middle half
of the crop in each dimension (25% of the crop's area). Every crop is
centered on one building, so this region is a coarse location target; a map
with no localization hits it 25% of the time. The hit rate is compared with
0.25 by an exact binomial test.

Images: every test building of the training run whose model is evaluated
(read from that run's split_ids.json); geolocation is standardized with the
statistics of that run's training buildings, as in training.

    python gradcam_eval.py --run-dir <train.py output dir> --data-root <Harvey root> --out-dir <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import tensorflow as tf
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_harvey_samples, samples_to_arrays, fit_geo_norm, split_groups
import splits as splitlib

TARGET_LAYER = "image_latent_map"


def build_gradcam_model(model, target_layer_name=TARGET_LAYER):
    """Same inputs as `model`; outputs the target activation and the input of the final sigmoid layer.

    Grad-CAM uses the class score before the output activation (Selvaraju et al., 2017): gradients of a
    saturated sigmoid probability vanish and give empty maps for confident predictions."""
    def find(m, name):                                # the output layer sits inside the nested classifier_head model
        for layer in m.layers:
            if layer.name == name:
                return layer
            if hasattr(layer, "layers"):
                hit = find(layer, name)
                if hit is not None:
                    return hit
        return None

    head = find(model, "binary_output")              # output layer name set in model.py
    assert head is not None, [layer.name for layer in model.layers]
    assert getattr(head.activation, "__name__", "") == "sigmoid", head.activation
    head.activation = tf.keras.activations.linear   # the functional graph re-runs the layer, so the output becomes the logit
    return tf.keras.Model(inputs=model.inputs, outputs=[model.get_layer(target_layer_name).output, model.output])


def compute_gradcam_batch(grad_model, inputs):
    """(N, H, W) heatmaps in [0, 1] for the predicted class, P(damage), and whether each raw map is empty."""
    with tf.GradientTape() as tape:
        latent_map, logits = grad_model(inputs)
        logit = logits[:, 0]
        p = tf.sigmoid(logit)
        score = tf.where(p >= 0.5, logit, -logit)  # predicted-class score before the sigmoid
    grads = tape.gradient(score, latent_map)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heatmaps = tf.nn.relu(tf.reduce_sum(latent_map * weights, axis=-1))
    peak = tf.reduce_max(heatmaps, axis=(1, 2))
    heatmaps = heatmaps / (peak[:, None, None] + 1e-8)
    return heatmaps.numpy(), p.numpy(), (peak.numpy() <= 0)


def pointing_game_hit(heatmap, center_fraction=0.5):
    """True if the heatmap's maximum lies in the central center_fraction x
    center_fraction region (pixel centers inside [lo, hi))."""
    h, w = heatmap.shape
    y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    lo_y, hi_y = h * (1 - center_fraction) / 2, h * (1 + center_fraction) / 2
    lo_x, hi_x = w * (1 - center_fraction) / 2, w * (1 + center_fraction) / 2
    return bool(lo_y <= y + 0.5 < hi_y and lo_x <= x + 0.5 < hi_x)


def run(run_dir, data_root, out_dir, batch_size=32, examples=0):
    model = tf.keras.models.load_model(os.path.join(run_dir, "model.keras"), compile=False)
    grad_model = build_gradcam_model(model)
    split = json.load(open(os.path.join(run_dir, "split_ids.json"), encoding="utf-8"))

    # rebuild the run's partition with the same function and seed (file names can repeat
    # across label folders, so ids alone are ambiguous), then check it against split_ids.json
    cfg = json.load(open(os.path.join(run_dir, "results.json"), encoding="utf-8"))
    samples = load_harvey_samples(data_root)
    groups = split_groups("harvey", samples, cfg["split_mode"], cfg["block_deg"] or 0.05)
    train_idx, _, test_idx = splitlib.make_split(len(samples), cfg["seed"], mode=cfg["split_mode"], groups=groups)
    names = [os.path.basename(s[0]) for s in samples]
    for part, idx in (("train", train_idx), ("test", test_idx)):
        assert sorted(names[i] for i in idx) == split[part], f"rebuilt {part} set differs from split_ids.json"

    _, train_geos, _ = samples_to_arrays([samples[i] for i in train_idx], num_classes=1)
    geo_mean, geo_std = fit_geo_norm(train_geos)
    images, geos, labels = samples_to_arrays([samples[i] for i in test_idx], num_classes=1)
    geos = (geos - geo_mean) / geo_std
    use_geo = len(model.inputs) == 2

    hits, probs, all_maps, empty = [], [], [], []
    for start in range(0, len(images), batch_size):
        sl = slice(start, start + batch_size)
        inputs = [images[sl], geos[sl]] if use_geo else images[sl]
        maps, p, e = compute_gradcam_batch(grad_model, inputs)
        hits.extend(pointing_game_hit(m) for m in maps)
        probs.extend(p)
        empty.extend(e)
        if examples:
            all_maps.extend(maps.astype("float16"))
    hits, probs, empty = np.array(hits), np.array(probs), np.array(empty)
    pred = (probs >= 0.5).astype(int)
    assert abs((pred == labels).mean() - cfg["metrics"]["accuracy"]) < 1e-6, "predictions differ from the training run"

    if examples:  # random correctly classified examples per class, drawn with the run seed
        rng = np.random.default_rng(cfg["seed"])
        pick = np.concatenate([rng.choice(np.flatnonzero((labels == c) & (pred == c)), examples, replace=False)
                               for c in (1, 0)])
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "gradcam_examples.npz"), images=images[pick],
                            maps=np.array(all_maps)[pick].astype("float32"), labels=labels[pick],
                            probs=probs[pick], hits=hits[pick])

    def summary(mask):
        k, n = int(hits[mask].sum()), int(mask.sum())
        return {"n": n, "hits": k, "pointing_game_accuracy": k / max(1, n),
                "p_vs_chance": float(binomtest(k, n, 0.25).pvalue) if n else None,
                "empty_maps": int(empty[mask].sum())}

    result = {
        "run_dir": run_dir, "target_layer": TARGET_LAYER, "score": "pre-sigmoid logit of the predicted class",
        "map_size": list(model.get_layer(TARGET_LAYER).output.shape[1:3]),
        "test_accuracy": float((pred == labels).mean()),
        "all": summary(np.ones(len(hits), bool)),
        "true_damage": summary(labels == 1), "true_no_damage": summary(labels == 0),
        "correct": summary(pred == labels), "incorrect": summary(pred != labels),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "gradcam_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


def _self_test():
    m = np.zeros((32, 32))
    m[16, 16] = 1
    assert pointing_game_hit(m)
    m[16, 16], m[0, 0] = 0, 1
    assert not pointing_game_hit(m)
    # central region of a 32x32 map = rows/cols 8..23 -> exactly 25% of pixels
    hits = sum(pointing_game_hit(np.eye(1, 1024, i).reshape(32, 32)) for i in range(1024))
    assert hits == 256, hits
    print("self-test OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir")
    parser.add_argument("--data-root")
    parser.add_argument("--out-dir", default="/kaggle/working/gradcam")
    parser.add_argument("--examples", type=int, default=0,
                        help="Also save this many random correctly classified examples per class with their maps.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        run(args.run_dir, args.data_root, args.out_dir, examples=args.examples)
