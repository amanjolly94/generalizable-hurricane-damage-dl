# Leakage-aware evaluation of building damage assessment models

Code for "Leakage-aware controlled evaluation of geolocation, pretraining and multi-stage fusion for satellite-based building damage assessment" (Jolly, Sharma, Pandey, Shinde, Raghtate, Singh, Chakraborty).

**Status**: major revision for Scientific Reports (submission c05a0f09), December 2026.

The paper evaluates a lightweight multimodal damage classifier and two bitemporal extensions under a controlled protocol: every model compared in a table is trained and evaluated on identical buildings, partitions and evaluation code; spatially grouped partitions (by satellite tile or by geographic block) are reported next to random partitions; ablations isolate geolocation, ImageNet pretraining and reconstruction pretraining; and the Fuse_HV network of Żarski and Miszczak (IEEE Access, 2024) is retrained on the same partitions. Every configuration is run with seeds 42, 43 and 44.

## Models

- **Single-image model** (`code/model.py`, `build_full_model`): convolutional encoder (32, 64, 128 filters; 32×32×128 map), a MobileNetV2-inspired path with a residual depthwise block, a 4-unit (binary) or 16-unit (four-class) image summary, and a 4-unit geolocation embedding from standardized latitude and longitude. 1.29 M parameters.
- **Bitemporal lightweight variant** (`build_full_model_bitemporal`): two encoders for the pre- and post-disaster crops, concatenated before the same path. 1.53 M parameters.
- **Bitemporal multi-stage variant** (`build_full_model_bitemporal_pretrained`): two MobileNetV2 backbones (ImageNet or random initialization), fused at five depths. 4.81 M parameters.
- **Fuse_HV** (`code/eq_vis_fuse_hv.py`, vendored unchanged from the authors' MIT-licensed release, commit 4639841; training in `code/train_fuse_hv.py`). 8.15 M parameters.
- **Baselines**: VGG16, MobileNetV2, DenseNet121 (frozen or fine-tuned, `code/baseline_train.py`) and ViT-B/16 (`code/vit_baseline.py`).

Every builder takes `use_geo=False` for the image-only ablation.

## Data

Not included in this repository.

- **Hurricane Harvey benchmark**: Kaggle dataset `kmader/satellite-images-of-hurricane-damage`. The two balanced training parts (10,000 + 2,000 images) form the 12,000-image pool that is partitioned; the two official test parts (9,000 and 2,000 images) are extra held-out test sets.
- **xBD four-hurricane subset** (Harvey, Florence, Matthew, Michael; 41,406 buildings): cross-hurricane and severity experiments. Crops from `code/xbd_preprocess.py`.
- **xBD/xView2 bitemporal set** (106,987 building pairs from ten events): `code/xbd_preprocess.py --all-disasters --include-pre-disaster`.

xBD is available from https://xview2.org after registration (our runs read it from a Kaggle mirror).

## Partitions

`results/revision/splits/` holds the training, validation and test membership of every partition used in the paper (one gzipped JSON per dataset, scheme and seed), and `index.csv` maps every run to its partition and test-set hash. See the README in that folder. `code/splits.py` builds the partitions: tile-grouped (xBD, by source tile), block-grouped (Harvey, 0.05° cells) and random, with every class present in every set.

## Reproducing the experiments

All runs were made on Kaggle GPUs (Tesla P100 and T4). Library versions are in `requirements.txt`. Each command below is run once per seed with `--seed 42`, `43` and `44` and `--out-dir <dir>`; `<harvey>`, `<hur>` and `<bt>` are the Harvey data, the xBD hurricane crops and the bitemporal crops.

| Experiment | Command (`code/`) |
|---|---|
| Harvey, proposed model, block split | `train.py --dataset harvey --root <harvey> --epochs 30 --block-deg 0.05 --split block --eval-official` (add `--no-geo` for image-only, `--ae-pretrain-epochs 20` for reconstruction pretraining, `--split random` for the random partition) |
| Harvey baselines | `baseline_train.py --root <harvey> --block-deg 0.05 --split block --epochs 8 --eval-official` (frozen) or `--epochs 15 --fine-tune` |
| Harvey ViT-B/16 | `vit_baseline.py --root <harvey> --split block --block-deg 0.05 --epochs 10 --eval-official` |
| Multi-stage, pretrained | `train_bitemporal_xview2.py --root <bt> --epochs 30 --model-variant pretrained --fine-tune-backbone --image-size 224 --augment --split tile --learning-rate 1e-5` (add `--no-geo`; `--split random` for the leakage comparison) |
| Multi-stage, random initialization | same, with `--learning-rate 1e-3 --no-pretrain` |
| Lightweight bitemporal | `train_bitemporal_xview2.py --root <bt> --epochs 30 --no-share-encoder --augment --split tile` (add `--no-geo`) |
| Fuse_HV, full schedule | `train_fuse_hv.py --root <bt> --split tile --time-budget-h 11`, then `--resume <checkpoint> --epochs-before <n> --lr <lr reached>` for the second 11 h |
| Fuse_HV, release schedule | `train_fuse_hv.py --root <bt> --split tile --max-train-batches 100 --epochs 60` |
| Cross-hurricane | `train_cross_hurricane.py --root <hur> --held-out hurricane-<name> --epochs 10 --finetune-epochs 5 --seeds 42 43 44` |
| Severity | `train.py --dataset xbd --root <hur> --num-classes 4 --use-focal-loss --split tile --epochs 30` (add `--class-weighted`) |
| Grad-CAM pointing game | `gradcam_eval.py --run-dir <Harvey block-split output> --data-root <harvey>` |
| Latency | `latency_benchmark.py --framework tf` and `--framework torch` |

Each run writes `results.json`, `split_ids.json` and per-sample `predictions.csv`. `code/analyze_revision.py` collects all runs and writes the tables, paired McNemar tests, bootstrap intervals and threshold sweeps to `results/revision/`.

`kernels/schedule_rev.py` and `kernels/fetch_rev_outputs.py` are the scripts used to queue the runs on several Kaggle accounts and collect their outputs; the older folders under `kernels/` are the experiments of the first submission.

## Repository layout

```
code/            models, training, baselines, Fuse_HV, partitions, Grad-CAM, latency, analysis
kernels/         Kaggle push configurations (first submission) and the revision scheduler
results/revision/splits/   partition membership of every run
requirements.txt library versions of the Kaggle image used for the runs
```
