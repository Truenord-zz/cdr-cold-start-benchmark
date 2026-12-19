# External code
We use RecBole, PTUPCDR's official code and DMCDR's official code.

Clone them with `clone_external_code.sh`. It checks out the same commits as in the thesis.

## Setup
From the repo root:
```
pip install -r requirements.txt
pip install recbole==1.0.1 --no-deps
bash clone_external_code.sh
```

NEVER change anything in `external/`.

If something has to work differently, it is changed in our own code.
See what `SparseLightGCN` in `train_baselines.py` does with RecBole's LightGCN.
