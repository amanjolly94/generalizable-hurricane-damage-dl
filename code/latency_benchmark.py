"""
Inference latency of every model in the paper on one GPU, one image at a time.

Latency does not depend on the trained weights, so each network is built with
its architecture only (random weights) at the input size used in the paper.
Protocol: batch size 1, float32, 20 warm-up passes, then 200 timed forward
passes, each waited on until the GPU finishes; median and mean in ms.
TensorFlow and PyTorch models run in separate processes (--framework), since
the two libraries cannot share GPU memory comfortably in one process.

    python latency_benchmark.py --framework tf    --out-dir <dir>
    python latency_benchmark.py --framework torch --out-dir <dir>
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WARMUP, RUNS = 20, 200


def timed(fn, n_warmup=WARMUP, n_runs=RUNS):
    """fn() runs one forward pass and returns only after the GPU has finished."""
    for _ in range(n_warmup):
        fn()
    t = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1000
    return {"median_ms": float(np.median(t)), "mean_ms": float(t.mean()), "p90_ms": float(np.percentile(t, 90))}


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"


def bench_tf():
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from model import build_full_model, build_full_model_bitemporal, build_full_model_bitemporal_pretrained
    from baseline_train import build_baseline, ARCHITECTURES

    rng = np.random.default_rng(0)
    img = lambda s: tf.constant(rng.random((1, s, s, 3), dtype=np.float32))
    geo = tf.constant(rng.standard_normal((1, 2)).astype("float32"))
    models = {
        "Single-image (binary)": (build_full_model(num_classes=1), [img(128), geo]),
        "Single-image (binary), image only": (build_full_model(num_classes=1, use_geo=False), img(128)),
        "Single-image (four-class)": (build_full_model(num_classes=4), [img(128), geo]),
        "Bitemporal lightweight": (build_full_model_bitemporal(num_classes=4, share_encoder=False),
                                   [img(128), img(128), geo]),
        "Bitemporal multi-stage": (build_full_model_bitemporal_pretrained(
            image_size=(224, 224, 3), num_classes=4, fine_tune_backbone=True, pretrained=False),
            [img(224), img(224), geo]),
    }
    for a in ARCHITECTURES:
        models[a] = (build_baseline(a), img(128))
    out = {}
    for name, (m, x) in models.items():
        f = tf.function(lambda x, m=m: m(x, training=False))
        out[name] = {"params": int(m.count_params()), **timed(lambda: f(x).numpy())}
        print(name, out[name], flush=True)
    return out


def bench_torch():
    import torch
    import timm
    from eq_vis_fuse_hv import Fuse_HV
    from train_fuse_hv import FUSE_METHODS, INPUT_SIZE

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    x = lambda s: torch.rand(1, 3, s, s, device=dev)
    models = {
        "Fuse_HV": (Fuse_HV(input_size=[INPUT_SIZE, INPUT_SIZE, 3], output_size=4, fuse_methods=FUSE_METHODS),
                    (x(INPUT_SIZE), x(INPUT_SIZE))),
        "ViT-B/16": (timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=1), (x(224),)),
    }
    out = {}
    for name, (m, inp) in models.items():
        m = m.to(dev).eval()

        def fwd(m=m, inp=inp):
            with torch.no_grad():
                m(*inp)
            sync()
        out[name] = {"params": int(sum(p.numel() for p in m.parameters())), **timed(fwd)}
        print(name, out[name], flush=True)
    return out


def _self_test():
    r = timed(lambda: time.sleep(0.002), n_warmup=1, n_runs=5)
    assert 1.5 < r["median_ms"] < 50, r
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["tf", "torch"])
    ap.add_argument("--out-dir", default="/kaggle/working/latency")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        sys.exit()
    res = bench_tf() if args.framework == "tf" else bench_torch()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"latency_{args.framework}.json"), "w") as f:
        json.dump({"gpu": gpu_name(), "batch_size": 1, "warmup": WARMUP, "runs": RUNS, "models": res}, f, indent=2)
