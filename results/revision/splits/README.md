# Partition membership

One gzipped JSON file per partition, `{"train": [...], "val": [...], "test": [...]}`. Each list holds
sample identifiers:

| File | Data | Identifier |
|---|---|---|
| `harvey_block_s{seed}` | Harvey 12,000-image pool, 0.05 degree block-grouped | image file name |
| `harvey_random_s{seed}` | Harvey pool, random | image file name |
| `xview2_bitemporal_tile_s{seed}` | xBD/xView2 bitemporal pairs, tile-grouped | crop file name `{event}_{tile}_{building uid}.png` |
| `xview2_bitemporal_random_s{seed}` | xBD/xView2 bitemporal pairs, random | crop file name |
| `xbd_hurricanes_tile_s{seed}` | xBD four-hurricane subset, tile-grouped (severity runs) | crop file name |

`index.csv` maps every run to its partition file and to the `test_split_hash` recorded in its
`results.json`. Runs that share a dataset, scheme and seed share one partition; the baselines, ViT-B/16
and Fuse_HV runs use the partition of the proposed model of the same seed (same test hash).

The cross-hurricane runs hold out whole hurricanes. Their 20% fine-tuning slice of the held-out hurricane
is a permutation drawn by `code/train_cross_hurricane.py` with `numpy.random.RandomState(seed)`, so it is
reproduced from the seed.

Load with:

```python
import gzip, json
split = json.load(gzip.open("harvey_block_s42.json.gz", "rt"))
```
