"""
Train/val/test splitting shared by every training script, so the proposed
model, the baselines, and the retrained comparator see identical samples.

Three modes:
  random  building-level random split (the original protocol).
  tile    grouped by source satellite tile: no tile contributes buildings to
          more than one split (xBD/xView2; a tile = one pre/post image pair).
  block   grouped by a square lat/lon grid cell of side block_deg degrees
          (Harvey, which has no tile ids; coordinates come from filenames).

Grouped splits assign whole groups, in shuffled order, to test until it
holds test_frac of the samples, then to val, then the rest to train, so the
fractions are approximate. Every split must contain every class; a split
that silently drops a class is a bug, not a result.
"""
import hashlib
import json

import numpy as np


def block_groups(lats, lons, block_deg):
    """Group id per sample: the lat/lon grid cell it falls in."""
    lats = np.asarray(lats, dtype="float64")
    lons = np.asarray(lons, dtype="float64")
    return np.array([f"{int(np.floor(a / block_deg))}_{int(np.floor(o / block_deg))}"
                     for a, o in zip(lats, lons)])


def make_split(n, seed, mode="random", groups=None, test_frac=0.2, val_frac=0.1):
    """Return (train_idx, val_idx, test_idx), sorted int arrays.
    val_frac is a fraction of the non-test samples, matching the earlier
    protocol (80/20 train/test, then 10% of train held out for validation)."""
    rng = np.random.RandomState(seed)
    if mode == "random":
        perm = rng.permutation(n)
        n_test = int(round(n * test_frac))
        test, rest = perm[:n_test], perm[n_test:]
        n_val = int(round(len(rest) * val_frac))
        val, train = rest[:n_val], rest[n_val:]
        return np.sort(train), np.sort(val), np.sort(test)

    if groups is None or len(groups) != n:
        raise ValueError(f"mode={mode!r} needs one group id per sample")
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng.shuffle(unique)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in unique}

    test, val, train = [], [], []
    n_test_target = n * test_frac
    n_val_target = (n - n_test_target) * val_frac
    n_test = n_val = 0
    for g in unique:
        members = idx_by_group[g]
        if n_test < n_test_target:
            test.append(members)
            n_test += len(members)
        elif n_val < n_val_target:
            val.append(members)
            n_val += len(members)
        else:
            train.append(members)
    cat = lambda parts: np.sort(np.concatenate(parts)) if parts else np.array([], dtype=int)
    return cat(train), cat(val), cat(test)


def check_split(labels, train_idx, val_idx, test_idx, num_classes, groups=None, name=""):
    """Print per-split class counts; assert full coverage, no overlap, every
    class present in every split, and (if groups given) no shared group."""
    labels = np.asarray(labels)
    n = len(labels)
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(all_idx) == n and len(np.unique(all_idx)) == n, "splits must partition the samples exactly"
    counts = {}
    for split_name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        c = np.bincount(labels[idx], minlength=num_classes)[:num_classes]
        counts[split_name] = [int(x) for x in c]
        print(f"[split {name}] {split_name}: n={len(idx)} class_counts={counts[split_name]}")
        assert (c > 0).all(), f"{split_name} split is missing a class: {counts[split_name]}"
    if groups is not None:
        groups = np.asarray(groups)
        g_tr, g_va, g_te = (set(groups[i]) for i in (train_idx, val_idx, test_idx))
        assert not (g_tr & g_te) and not (g_tr & g_va) and not (g_va & g_te), "a group appears in two splits"
    return counts


def split_hash(keys, idx):
    """Short hash of the sample keys (e.g. image paths' basenames) in a split,
    recorded in results.json so runs from different scripts can be checked to
    have used the identical test set."""
    h = hashlib.sha1("\n".join(sorted(str(keys[i]) for i in idx)).encode("utf-8"))
    return h.hexdigest()[:12]


def save_split_ids(path, keys, train_idx, val_idx, test_idx):
    """Write the split membership (sample keys, not indices) for publication."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({name: sorted(str(keys[i]) for i in idx)
                   for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx))}, f)


def _self_test():
    n = 1000
    rng = np.random.RandomState(0)
    labels = rng.randint(0, 4, size=n)
    tiles = np.array([f"tile{i // 10}" for i in range(n)])  # 100 tiles x 10 buildings

    tr, va, te = make_split(n, seed=1, mode="random")
    check_split(labels, tr, va, te, 4, name="random")
    assert abs(len(te) - 200) <= 1 and abs(len(va) - 80) <= 1

    tr2, va2, te2 = make_split(n, seed=1, mode="random")
    assert np.array_equal(te, te2), "same seed must give the same split"

    tr, va, te = make_split(n, seed=1, mode="tile", groups=tiles)
    check_split(labels, tr, va, te, 4, groups=tiles, name="tile")
    assert 180 <= len(te) <= 220, f"tile test fraction off: {len(te)}"

    lats = rng.uniform(29.0, 30.0, size=n)
    lons = rng.uniform(-96.0, -95.0, size=n)
    blocks = block_groups(lats, lons, 0.1)
    tr, va, te = make_split(n, seed=1, mode="block", groups=blocks)
    check_split(labels, tr, va, te, 4, groups=blocks, name="block")

    # a split missing a class must fail loudly
    bad_labels = labels.copy()
    bad_labels[te] = 0
    try:
        check_split(bad_labels, tr, va, te, 4, name="bad")
        raise AssertionError("check_split should reject a test split with missing classes")
    except AssertionError as e:
        assert "missing a class" in str(e)

    keys = [f"p{i}.png" for i in range(n)]
    assert split_hash(keys, te) == split_hash(keys, te[::-1]), "hash must not depend on index order"
    print("splits self-test OK")


if __name__ == "__main__":
    _self_test()
