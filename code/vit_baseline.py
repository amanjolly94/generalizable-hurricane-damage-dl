"""
Vision transformer baseline on the Harvey dataset (image-only), fine-tuned
end to end from ImageNet weights (timm ViT-B/16, 224x224 input; the 128x128
Harvey images are resized up). Same sample order, seed, and split code as
train.py / baseline_train.py, so it is evaluated on the identical validation
and test samples; predictions are saved in the same keyed CSV format.

Run inside a Kaggle kernel with GPU and internet (timm downloads weights).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensorflow as tf  # imported by train.py; keep it off the GPU so PyTorch owns it
tf.config.set_visible_devices([], "GPU")
import torch
import timm
from PIL import Image

import splits as splitlib
from train import load_harvey_samples, split_groups, evaluate_binary, save_predictions, HARVEY_OFFICIAL_TEST_SPLITS

IMAGENET_MEAN = np.array([0.5, 0.5, 0.5], dtype="float32")  # timm vit_base_patch16_224 uses 0.5/0.5
IMAGENET_STD = np.array([0.5, 0.5, 0.5], dtype="float32")


def load_images(samples, size):
    out = np.zeros((len(samples), 3, size, size), dtype="float32")
    for i, s in enumerate(samples):
        img = np.asarray(Image.open(s[0]).convert("RGB").resize((size, size), Image.BICUBIC), dtype="float32") / 255.0
        out[i] = ((img - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    return out


def predict(model, images, device, batch_size=64):
    model.eval()
    probs = []
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(images[i:i + batch_size]).to(device)
            probs.append(torch.sigmoid(model(x).float().squeeze(1)).cpu().numpy())
    return np.concatenate(probs)


def run(root, epochs, out_dir, max_samples=None, seed=42, split_mode="random", block_deg=0.05,
        eval_official=False, model_name="vit_base_patch16_224", lr=2e-5, batch_size=32, patience=3, size=224):
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = load_harvey_samples(root)
    if max_samples:
        idx = np.random.choice(len(samples), size=min(max_samples, len(samples)), replace=False)
        samples = [samples[i] for i in sorted(idx)]
    labels = np.array([s[3] for s in samples], dtype="int64")
    groups = split_groups("harvey", samples, split_mode, block_deg)
    train_idx, val_idx, test_idx = splitlib.make_split(len(samples), seed, mode=split_mode, groups=groups)
    splitlib.check_split(labels, train_idx, val_idx, test_idx, num_classes=2, groups=groups, name=split_mode)
    keys = [os.path.basename(s[0]) for s in samples]

    images = load_images(samples, size)
    model = timm.create_model(model_name, pretrained=True, num_classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_val, best_state, bad_epochs, epochs_run = float("inf"), None, 0, 0
    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(train_idx)
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            x = torch.from_numpy(images[b]).to(device)
            if np.random.rand() < 0.5:
                x = torch.flip(x, dims=[3])
            y = torch.from_numpy(labels[b].astype("float32")).to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).squeeze(1).float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        val_prob = predict(model, images[val_idx], device)
        eps = 1e-7
        y_val = labels[val_idx]
        val_loss = float(-np.mean(y_val * np.log(val_prob + eps) + (1 - y_val) * np.log(1 - val_prob + eps)))
        epochs_run = epoch + 1
        print(f"epoch {epochs_run}: val_loss={val_loss:.4f} val_acc={np.mean((val_prob >= 0.5) == y_val):.4f}", flush=True)
        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)

    val_prob = predict(model, images[val_idx], device)
    test_prob = predict(model, images[test_idx], device)
    metrics = evaluate_binary(labels[test_idx], test_prob)
    save_predictions(os.path.join(out_dir, "predictions_val.csv"), samples, val_idx, labels[val_idx], val_prob)
    save_predictions(os.path.join(out_dir, "predictions.csv"), samples, test_idx, labels[test_idx], test_prob)

    official = {}
    if eval_official:
        for split_name in HARVEY_OFFICIAL_TEST_SPLITS:
            off = load_harvey_samples(root, splits=(split_name,))
            if not off:
                continue
            off_labels = np.array([s[3] for s in off], dtype="int64")
            off_prob = predict(model, load_images(off, size), device)
            save_predictions(os.path.join(out_dir, f"predictions_{split_name}.csv"), off,
                             list(range(len(off))), off_labels, off_prob)
            official[split_name] = {"n": len(off), "metrics": evaluate_binary(off_labels, off_prob)}

    model.eval()
    x1 = torch.from_numpy(images[test_idx][:1]).to(device)
    with torch.no_grad():
        for _ in range(5):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(50):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) / 50 * 1000

    result = {
        "architecture": model_name, "framework": "pytorch/timm", "fine_tune": True,
        "seed": seed, "split_mode": split_mode, "test_split_hash": splitlib.split_hash(keys, test_idx),
        "lr": lr, "batch_size": batch_size, "input_size": size, "epochs": epochs, "epochs_run": epochs_run,
        "metrics": metrics, "official_test": official,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "latency_ms_per_image": latency_ms,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out-dir", default="/kaggle/working/vit_baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["random", "block"], default="random")
    parser.add_argument("--block-deg", type=float, default=0.05)
    parser.add_argument("--eval-official", action="store_true")
    args = parser.parse_args()
    run(args.root, args.epochs, args.out_dir, args.max_samples, seed=args.seed, split_mode=args.split,
        block_deg=args.block_deg, eval_official=args.eval_official)
