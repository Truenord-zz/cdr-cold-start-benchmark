# External code
We use recbole and PTUPCDRs official codebase.

use this shell to clone it `clone_external_code.sh`

## Setup
From the repo root:
```
pip install -r requirements.txt
pip install recbole==1.0.1 --no-deps
bash clone_external_code.sh
```

NEVER change anything in `external/`.

If something has to work differently, its changed in our own code.
See what `SparseLightGCN` in `train_baselines.py` does with RecBole's LightGCN.
