"""
Controlled comparison: retrain the comparator's own Fuse_HV network
(Zarski & Miszczak 2024; official code vendored unchanged in
eq_vis_fuse_hv.py) on exactly the buildings, split, and
evaluation code used for this paper's bitemporal model
(train_bitemporal_xview2.py: same loader, same sorted order, same
bitemporal_split(), same evaluate_severity()).

Training recipe follows their released code (main.py, cfgs/default.py):
MSE loss on one-hot targets, prediction = argmax(sigmoid(logits)), Adam
lr 1e-4 with weight_decay = lr / epochs, ReduceLROnPlateau (patience 2,
factor 0.7) on validation loss, batch 16, 60 epochs, per-image min-max
normalization to [0, 1], 224x224 input (the paper's crop size). Choices
that differ from the release, and why:
  - max_train_batches=None trains on the full training split each epoch.
    The release caps every epoch at 100 batches (Lightning
    limit_train_batches=100); pass --max-train-batches 100 to reproduce that.
  - validation is a separate split (the release validates on its test
    split); the reported test metrics use the checkpoint with the lowest
    validation loss.
  - our building patches are axis-aligned crops saved at 128x128
    (xbd_preprocess.py), upsampled to 224x224 (bicubic), the same input this
    paper's 224-pixel bitemporal variant receives; their preprocessing warps
    a rotated minimum-area rectangle to 224x224.
  - mixed precision (--amp, default on) for speed on Kaggle GPUs.
  - time_budget_h stops training cleanly inside Kaggle's session limit and
    evaluates the best checkpoint so far; epochs_run is recorded.

Run inside a Kaggle kernel with GPU, same kernel_sources as the bitemporal
experiment (the four xbd_bitemporal_shard* outputs).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensorflow as tf  # pulled in by train*.py imports; keep it off the GPU
tf.config.set_visible_devices([], "GPU")
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import splits as splitlib
from train import evaluate_severity
from train_bitemporal_xview2 import load_bitemporal_xbd_samples, bitemporal_split, save_bitemporal_predictions
from eq_vis_fuse_hv import Fuse_HV

# Paper Table VII Fuse_HV (H11, V8) -> 0-based indices of the released fuse_fts
FUSE_METHODS = {"H": 10, "V": 7}
INPUT_SIZE = 224


def _load_minmax(path, size):
    """RGB patch resized to size x size (bicubic), min-max normalized to
    [0, 1] over the whole image, as cv2.normalize(NORM_MINMAX) in the release."""
    img = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC), dtype="float32")
    lo, hi = img.min(), img.max()
    img = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    return torch.from_numpy(img).permute(2, 0, 1)


class PairData(Dataset):
    def __init__(self, samples, idx, size=INPUT_SIZE):
        self.samples, self.idx, self.size = samples, list(idx), size

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        s = self.samples[self.idx[k]]
        onehot = torch.zeros(4)
        onehot[s[4]] = 1.0
        return _load_minmax(s[0], self.size), _load_minmax(s[1], self.size), onehot


def predict(model, loader, device, amp):
    model.eval()
    probs, losses = [], []
    mse = torch.nn.MSELoss()
    with torch.no_grad():
        for a, b, y in loader:
            a, b, y = a.to(device), b.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(a, b).float()
            losses.append(mse(logits, y).item() * len(y))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs), sum(losses) / max(1, len(loader.dataset))


def run(root, out_dir, epochs=60, batch_size=16, lr=1e-4, seed=42, split_mode="tile", max_samples=None,
        max_train_batches=None, amp=True, time_budget_h=11.0, num_workers=4, resume=None, epochs_before=0):
    """resume: path of a fuse_hv_best.pt from an earlier run on the same seed
    and split. Training continues from those weights with a fresh optimizer
    (Adam at lr, which should be the lr the earlier run had reached); the
    resumed weights are scored on validation first and count as the best
    checkpoint so far. epochs_before numbers the new epochs after the earlier ones."""
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = amp and device.type == "cuda"

    samples = load_bitemporal_xbd_samples(root)
    if max_samples:
        idx = np.random.choice(len(samples), size=min(max_samples, len(samples)), replace=False)
        samples = [samples[i] for i in sorted(idx)]
    train_idx, val_idx, test_idx = bitemporal_split(samples, seed, split_mode)
    labels = np.array([s[4] for s in samples], dtype="int64")
    tiles = np.array([s[6] for s in samples])
    split_counts = splitlib.check_split(labels, train_idx, val_idx, test_idx, num_classes=4,
                                        groups=tiles if split_mode == "tile" else None, name=split_mode)
    keys = [os.path.basename(s[1]) for s in samples]

    mk = lambda idx, shuffle: DataLoader(PairData(samples, idx), batch_size=batch_size, shuffle=shuffle,
                                         num_workers=num_workers, pin_memory=device.type == "cuda")
    train_loader, val_loader, test_loader = mk(train_idx, True), mk(val_idx, False), mk(test_idx, False)

    model = Fuse_HV(input_size=[INPUT_SIZE, INPUT_SIZE, 3], output_size=4, fuse_methods=FUSE_METHODS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Fuse_HV params: {n_params:,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=lr / epochs)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.7)
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = torch.nn.MSELoss()

    best_val, best_state, epochs_run, history = float("inf"), None, 0, []
    if resume:
        model.load_state_dict(torch.load(resume, map_location=device))
        val_prob, best_val = predict(model, val_loader, device, amp)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        resumed_val_acc = float((val_prob.argmax(1) == labels[val_idx]).mean())
        print(f"resumed from {resume}: val_loss={best_val:.5f} val_acc={resumed_val_acc:.4f}", flush=True)
    budget_s = time_budget_h * 3600
    for epoch in range(epochs):
        t_epoch = time.time()
        model.train()
        for step, (a, b, y) in enumerate(train_loader):
            if max_train_batches and step >= max_train_batches:
                break
            a, b, y = a.to(device), b.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = loss_fn(model(a, b).float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        val_prob, val_loss = predict(model, val_loader, device, amp)
        val_acc = float((val_prob.argmax(1) == labels[val_idx]).mean())
        scheduler.step(val_loss)
        epochs_run = epoch + 1
        history.append({"epoch": epochs_before + epochs_run, "val_loss": val_loss, "val_acc": val_acc,
                        "lr": optimizer.param_groups[0]["lr"]})
        print(f"epoch {epochs_before + epochs_run}: val_loss={val_loss:.5f} val_acc={val_acc:.4f} "
              f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.time() - t_epoch:.0f}s)", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(out_dir, "fuse_hv_best.pt"))
        epoch_s = time.time() - t_epoch
        if time.time() - t_start + 1.5 * epoch_s > budget_s:
            print(f"time budget reached after {epochs_run} epochs; evaluating best checkpoint", flush=True)
            break

    model.load_state_dict(best_state)
    val_prob, _ = predict(model, val_loader, device, amp)
    test_prob, _ = predict(model, test_loader, device, amp)
    metrics = evaluate_severity(labels[test_idx], test_prob, num_classes=4)
    macro_f1 = float(np.mean([metrics["per_class"][c]["f1"] for c in range(4)]))
    save_bitemporal_predictions(os.path.join(out_dir, "predictions_val.csv"), samples, val_idx, labels[val_idx], val_prob)
    save_bitemporal_predictions(os.path.join(out_dir, "predictions.csv"), samples, test_idx, labels[test_idx], test_prob)

    result = {
        "experiment": "fuse_hv_retrained", "model": "Fuse_HV (H11, V8), official code",
        "seed": seed, "split_mode": split_mode, "split_counts": split_counts,
        "test_split_hash": splitlib.split_hash(keys, test_idx),
        "n_samples": len(samples), "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "epochs": epochs, "epochs_run": epochs_run, "max_train_batches": max_train_batches,
        "batch_size": batch_size, "lr": lr, "loss": "MSE on one-hot", "amp": amp, "input_size": INPUT_SIZE,
        "metrics": metrics, "macro_f1": macro_f1, "n_params": int(n_params), "history": history,
        "resumed_from": resume, "epochs_before": epochs_before,
        "resumed_val_acc": resumed_val_acc if resume else None,
        # the resumed checkpoint counts as best only if no new epoch reached its validation loss
        "best_epoch": None if best_state is None else min(
            [h["epoch"] for h in history if h["val_loss"] <= best_val] or [epochs_before]),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return result


def _self_test():
    import csv
    import tempfile

    model = Fuse_HV(input_size=[INPUT_SIZE, INPUT_SIZE, 3], output_size=4, fuse_methods=FUSE_METHODS)
    n_params = sum(p.numel() for p in model.parameters())
    # paper Table VII: 8.15 M parameters
    assert abs(n_params / 1e6 - 8.15) < 0.05, f"Fuse_HV param count {n_params:,} does not match the paper's 8.15M"
    out = model(torch.rand(2, 3, INPUT_SIZE, INPUT_SIZE), torch.rand(2, 3, INPUT_SIZE, INPUT_SIZE))
    assert out.shape == (2, 4)

    with tempfile.TemporaryDirectory() as tmp:
        patches = os.path.join(tmp, "patches")
        os.makedirs(patches)
        rows = []
        for i in range(200):
            for kind in ("pre", "post"):
                Image.new("RGB", (32, 32), color=(i % 255, 50, 0)).save(os.path.join(patches, f"t{i // 4}_{i}_{kind}.png"))
            rows.append({"patch_filename": f"t{i // 4}_{i}_post.png", "pre_patch_filename": f"t{i // 4}_{i}_pre.png",
                         "lat": 30.0, "lon": -90.0, "severity_label": i % 4, "disaster": "d", "source_image": f"t{i // 4}"})
        with open(os.path.join(tmp, "metadata.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        res = run([tmp], os.path.join(tmp, "out"), epochs=1, batch_size=8, max_train_batches=2, num_workers=0)
        assert res["n_train"] + res["n_val"] + res["n_test"] == 200
        assert os.path.exists(os.path.join(tmp, "out", "predictions.csv"))
        # resume: continue from the saved checkpoint; epochs numbered after the earlier run
        ckpt = os.path.join(tmp, "out", "fuse_hv_best.pt")
        res2 = run([tmp], os.path.join(tmp, "out2"), epochs=1, batch_size=8, max_train_batches=2, num_workers=0,
                   resume=ckpt, epochs_before=res["epochs_run"])
        assert res2["epochs_before"] == 1 and res2["history"][0]["epoch"] == 2 and res2["resumed_from"] == ckpt
        assert res2["best_epoch"] in (1, 2)
    print(f"self-test OK -- Fuse_HV params {n_params:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append")
    parser.add_argument("--out-dir", default="/kaggle/working/fuse_hv")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["random", "tile"], default="tile")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--time-budget-h", type=float, default=11.0)
    parser.add_argument("--resume", default=None, help="fuse_hv_best.pt of an earlier run (same seed/split)")
    parser.add_argument("--epochs-before", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        if not args.root:
            parser.error("--root is required unless --self-test is passed")
        run(args.root, args.out_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            split_mode=args.split, max_samples=args.max_samples, max_train_batches=args.max_train_batches,
            amp=not args.no_amp, time_budget_h=args.time_budget_h, resume=args.resume,
            epochs_before=args.epochs_before)
