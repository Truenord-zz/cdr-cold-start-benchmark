# Cross-domain recommendation for cold-start users

Code for my MSc thesis, DIKU 2026, supervised by Maria Maistro.

1. Reproductions of TMCDR, PTUPCDR, DMCDR and SetCDR on Amazon 2014.
2. Baselines and CDR models on Amazon 2023 with a global time split, ranked against the full catalogue. Test users are split into cold, sparse and warm.

## Setup

Python 3.10.

```
pip install -r requirements.txt
pip install recbole==1.0.1 --no-deps
bash clone_external_code.sh
```

On Hendrix:

```
module load anaconda3
conda create -n recbole python=3.10 -y
source activate recbole
pip install -r requirements.txt
pip install recbole==1.0.1 --no-deps
bash clone_external_code.sh
```

`data/`, `results/` and `checkpoints/` are not in git. Results are on Hendrix.

## Folders

| Folder | Content |
|---|---|
| `preprocessing/` | Download and task folders, see `preprocessing/README.md` |
| `cdr/` | Config, evaluator, CDR runner, one file per model in `cdr/models/` |
| `amazon2023_experiments/train/` | Training and selection of the best setting |
| `amazon2023_experiments/analysis/` | Notebooks for tables and figures, figures in `figures/` |
| `rating_reproduction/` | Rating reproductions on Amazon 2014 |
| `reproductions/` | Reproduction tables, official DMCDR run |
| `jobs/` | Slurm job files, one run per line |
| `tests/` | Test of sampled evaluation, before/after comparison |
| `external/` | Cloned code, never changed |

## Data

The thesis tasks `data/data_amazon2023_test1/` were made with the legacy script, not `2_preprocessing.py`:

```
python preprocessing/legacy/2_preprocessing_window.py --years 10 --test-months 1
python preprocessing/4_adapt_old_tasks.py --old-folder data/legacy/data_amazon2023_test1 --data data_amazon2023_test1
```

Amazon 2014 is PTUPCDR's own preprocessing in `external/WSDM2022-PTUPCDR/`, copied to `data/amazon2014_ptupcdr/ready/`.

## Cluster

Run from the repo root. One line per array task:

```
mkdir -p logs
sbatch --array=1-174%8 jobs/array.sh jobs/jobs_amazon2023_10y_rerun_independent.txt
```

`_rerun_methods.txt` needs the MF checkpoints from `_rerun_shared.txt`:

```
first=$(sbatch --parsable --array=1-6 jobs/array.sh jobs/jobs_amazon2023_10y_rerun_shared.txt)
sbatch --dependency=afterany:$first --array=1-42%8 jobs/array.sh jobs/jobs_amazon2023_10y_rerun_methods.txt
```

## Results

Notebooks run from their own folder. Job files are in `jobs/`, result folders in `results/`.

### Amazon 2023

| Result | Job files | Notebook |
|---|---|---|
| Main tables, coverage, overlap with TopPop | `jobs_amazon2023_10y_rerun_{shared,methods,independent,itemknn}.txt`, `jobs_amazon2023_10y_setcdr_both.txt` | `results.ipynb` |
| Tukey HSD | same | `run_tukey_test.ipynb` |
| Users with nDCG@10 = 0 | same | `0-nDCG-Analysis.ipynb` |
| Shuffle | `jobs_amazon2023_10y_shuffle.txt` | `shuffle-experiment.ipynb` |
| Bridge ablation | `jobs_amazon2023_10y_bridge_ablation.txt`, then `_methods.txt` | `kvalitet-af-overlap.ipynb` |
| DMCDR official code | `jobs_amazon2023_10y_dmcdr_official.txt` | |
| Dataset statistics | | `dataset_statistics.ipynb` (raw files) |

Best setting: `select_best_setting.py` for ItemKNN, BPR and LightGCN, `select_setcdr_learning_rate.py` for SSCDR and SetCDR (`--set-domains both` for SetCDR).

Tukey figures in Overleaf: `tukey_all.png` = `tukeyplotall.png`, `tukey_cold.png` = `coldtukeyplot.png`, `tukey_sparse.png` = `tukeyappendicesparse.png`, `tukey_warm.png` = `warmtukey.png`.

### Amazon 2014

| Result | Job files | Notebook |
|---|---|---|
| TMCDR, ranking | `jobs_shared_per_learning_rate.txt`, then `jobs_methods_per_learning_rate.txt` | `tmcdr_reproduction_table.ipynb` |
| 99/499/999 negatives | `jobs_sampled_negatives.txt` | `sampled_negatives_table.py` |
| PTUPCDR and SSCDR | `jobs_ptupcdr_rerun_{base,sscdr}.txt` with `ptupcdr_array.sh` | `ptupcdr_rerun_table.ipynb` |
| DMCDR | `jobs_rating_reproduction{,_seeds}.txt`, `reproductions/dmcdr_official/` | `dmcdr_reproduction_table.ipynb` |
| SetCDR | `jobs_rating_reproduction_setboth{,_seeds}.txt` | `setcdr_reproduction_table.ipynb` |

## Notes

- nDCG uses Järvelin's discount, 1 / max(1, log2(rank)), also for early stopping.
- CDR models use dot product, SSCDR uses cosine.
- Bridge ablation arms use the old nDCG, so compare them with each other, not with "all".
- `jobs_amazon2023_10y.txt`, `_dmcdr`, `_setcdr`, `_sscdr*`, `jobs_shared.txt` and `jobs_methods.txt` are older runs, not in the thesis.
