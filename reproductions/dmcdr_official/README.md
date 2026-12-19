# Official DMCDR code on PTUPCDR's split

Runs the authors' DMCDR code (https://github.com/lxd0622/DMCDR, commit c774615) on the same split as the other reproductions in chapter 3.

Files:
- `add_positionwise_feed_forward.patch`: adds the class that is missing in their code (DreamRec's version). Needed to run, the layer is never called.
- `evaluate_without_padding.patch`: MAE and RMSE only on real ratings. Their evaluation also counts the padding, where the rating is 0.
- `convert_ptupcdr_split.py`: writes PTUPCDR's `train_meta.csv` and `test.csv` as DMCDR's `train_users.csv` and `test_users.csv`.

## Steps

```
git clone https://github.com/lxd0622/DMCDR dmcdr-official
cd dmcdr-official
git checkout c774615
git apply ../add_positionwise_feed_forward.patch
python ../convert_ptupcdr_split.py --ptupcdr-ready <PTUPCDR repo>/data/ready --output-ready data/ready
```

For the run without padding, also apply `evaluate_without_padding.patch`.

One run per task, ratio and seed, 45 in total:

```
python -u entry.py --task 1 --ratio 0.8 0.2 --seed 2020
```

Tasks 1-3, ratios `0.8 0.2`, `0.5 0.5` and `0.2 0.8`, seeds 2020-2024. Each run prints the lowest test MAE and RMSE over the 10 epochs as `{'dcdr_mae': ..., 'dcdr_rmse': ...}`.

Their code needs tensorflow, pandas and ordered_set besides torch.
