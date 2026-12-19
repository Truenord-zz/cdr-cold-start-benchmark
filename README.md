# Cross-domain recommendation for cold-start users

Code for my MSc thesis at DIKU (University of Copenhagen, 2026), supervised by Maria Maistro.

The thesis has two parts. First I reproduce four CDR papers on the Amazon 2014 data they used (TMCDR, PTUPCDR, DMCDR and SetCDR). Then I train single-domain baselines and CDR models on Amazon Reviews 2023 with a global time split, and rank every test user against the full target catalogue. Test users are split into cold, sparse and warm by how many target ratings they have.

Everything in the thesis can be made again from this repo. The table at the bottom says which job file, script and notebook gives each result.

## Setup

Python 3.10. From the repo root:

```
pip install -r requirements.txt
pip install recbole==1.0.1 --no-deps
bash clone_external_code.sh
```

`clone_external_code.sh` clones PTUPCDR's and DMCDR's official code into `external/` at fixed commits. Never change anything in `external/`, see `external/README.md`.

On Hendrix:

```
module load anaconda3
conda create -n recbole python=3.10 -y
source activate recbole
pip install -r requirements.txt
pip install recbole==1.0.1 --no-deps
bash clone_external_code.sh
```

## Folders

| Folder | What is in it |
|---|---|
| `preprocessing/` | Download of Amazon 2023 and the scripts that make the task folders. See `preprocessing/README.md`. |
| `cdr/` | Shared code: settings and folders (`config.py`), the evaluator (`evaluation.py`), the CDR runner (`ranking_runner.py`) and one file per CDR model in `cdr/models/`. A new CDR model is one new file and one line in `cdr/models/__init__.py`. |
| `amazon2023_experiments/train/` | Training of all models on the Amazon 2023 tasks, and the scripts that pick the best setting on validation. |
| `amazon2023_experiments/analysis/` | Notebooks for the tables and figures of the Amazon 2023 experiment. Figures are saved in `figures/`. |
| `amazon2023_experiments/tools/` | Small tools for the cluster. |
| `rating_reproduction/` | The rating versions of the reproductions on Amazon 2014 (MAE and RMSE). |
| `reproductions/` | Notebooks for the reproduction tables, and the run of DMCDR's official code (`dmcdr_official/`). |
| `jobs/` | Slurm job files. Each line is one run, and `jobs/array.sh` runs one line per array task. |
| `tests/` | A unit test of the sampled evaluation, and scripts that compare results before and after a change to the code. |
| `external/` | Code from other repos, cloned by `clone_external_code.sh`. Not in git. |

Data goes in `data/`, results in `results/` and RecBole's checkpoints in `checkpoints/`. None of the three are in git. The results are on Hendrix and on my Mac. Ask me or Maria for a copy.

## Data

The Amazon 2023 data is downloaded and checked with `preprocessing/1_download.py`.

**Important:** the tasks every Amazon 2023 number is made on, `data/data_amazon2023_test1/`, were not made by the current `2_preprocessing.py`. They were made by the first preprocessing of the project, `preprocessing/legacy/2_preprocessing_window.py`, and then filtered with `preprocessing/4_adapt_old_tasks.py`, so the evaluator gets the same users and items:

```
python preprocessing/legacy/2_preprocessing_window.py --years 10 --test-months 1
python preprocessing/4_adapt_old_tasks.py --old-folder data/legacy/data_amazon2023_test1 --data data_amazon2023_test1
```

The current `2_preprocessing.py` should give the same users and ratings, but it has not been checked file by file. The task folder that was used is also on Hendrix (`~/tmcdr-reproduktion/data/data_amazon2023_test1/`). More in `preprocessing/README.md`.

The Amazon 2014 data for the reproductions is PTUPCDR's own preprocessing, run inside `external/WSDM2022-PTUPCDR/` as their README says. `run_ptupcdr_cell_cluster.py` reads it from there. The other reproduction scripts read the same files from `data/amazon2014_ptupcdr/ready/`, and `preprocessing/3_convert_ptupcdr_2014.py` turns them into a task folder for the ranking reproduction of TMCDR.

## Running on the cluster

All scripts are run from the repo root. On Hendrix one job file is sent as an array:

```
mkdir -p logs
sbatch --array=1-174%8 jobs/array.sh jobs/jobs_amazon2023_10y_rerun_independent.txt
```

Check a line first with `sed -n '<line>p' <job file>`. A job that is sent again skips results that already exist, and RecBole jobs continue from their last checkpoint.

Scripts that share the source and target MF have to wait for the job that trains them:

```
first=$(sbatch --parsable --array=1-6 jobs/array.sh jobs/jobs_amazon2023_10y_rerun_shared.txt)
sbatch --dependency=afterany:$first --array=1-42%8 jobs/array.sh jobs/jobs_amazon2023_10y_rerun_methods.txt
```

## Where each result comes from

Notebooks are run from their own folder. The `results/...` paths are inside `results/`.

### Amazon 2023 experiment

| Result | Job files | Picked with | Notebook | Results |
|---|---|---|---|---|
| Main tables (all, cold, sparse, warm), other metrics, coverage and overlap with TopPop | `jobs_amazon2023_10y_rerun_shared.txt`, `jobs_amazon2023_10y_rerun_methods.txt`, `jobs_amazon2023_10y_rerun_independent.txt`, `jobs_amazon2023_10y_rerun_itemknn.txt`, `jobs_amazon2023_10y_setcdr_both.txt` | `select_best_setting.py` for ItemKNN, BPR and LightGCN, `select_setcdr_learning_rate.py` for SSCDR and SetCDR | `analysis/results.ipynb` | `data_amazon2023_test1/` |
| Tukey HSD figures | same | | `analysis/run_tukey_test.ipynb` | same |
| Users with nDCG@10 = 0 | same | | `analysis/0-nDCG-Analysis.ipynb` | same |
| Shuffle experiment | `jobs_amazon2023_10y_shuffle.txt` | | `analysis/shuffle-experiment.ipynb` | `data_amazon2023_test1/shuffle1-4/` |
| Ablation of the bridge users | `jobs_amazon2023_10y_bridge_ablation.txt`, then `jobs_amazon2023_10y_bridge_ablation_methods.txt` | | `analysis/kvalitet-af-overlap.ipynb` | `data_amazon2023_test1/embedding32/bridge_ablation_min{3,5,10}/` |
| Dataset statistics | | | `analysis/dataset_statistics.ipynb` (needs the raw files) | |
| Permutation test | | | `python amazon2023_experiments/analysis/permutation_test.py` | `data_amazon2023_test1/permutation/` |

DMCDR with the official model on the 10 year tasks (one sentence in the thesis) is `jobs_amazon2023_10y_dmcdr_official.txt`.

The Tukey figures are saved as `figures/tukey_all.png`, `tukey_cold.png`, `tukey_sparse.png` and `tukey_warm.png`. In Overleaf they are called `tukeyplotall.png`, `coldtukeyplot.png`, `tukeyappendicesparse.png` and `warmtukey.png`.

SetCDR is run with both domains in the set (`--setcdr-set-domains both`), which is the version in the thesis. Its runs get `__setboth` in the file names. Each learning rate is its own job, and the best one is picked with
```
python amazon2023_experiments/train/select_setcdr_learning_rate.py --data data_amazon2023_test1 --embedding-size 32 --task <task> --seed 0 --method SetCDR-A --set-domains both
```

### Reproductions on Amazon 2014

| Result | Job files | Script | Notebook | Results |
|---|---|---|---|---|
| TMCDR, ranking with 99 sampled negatives and the full catalogue | `jobs_shared_per_learning_rate.txt`, then `jobs_methods_per_learning_rate.txt` | `train_cdr_models.py`, `select_reproduction_learning_rate.py` | `reproductions/tmcdr_reproduction_table.ipynb` | `data_amazon2014_ptupcdr_8_2/` |
| 99, 499 and 999 sampled negatives | `jobs_sampled_negatives.txt` | `train_cdr_models.py` | `python amazon2023_experiments/analysis/sampled_negatives_table.py` | same |
| PTUPCDR with the authors' code, and SSCDR | `jobs_ptupcdr_rerun_base.txt`, `jobs_ptupcdr_rerun_sscdr.txt`, sent with `jobs/ptupcdr_array.sh` | `rating_reproduction/run_ptupcdr_cell_cluster.py` | `reproductions/ptupcdr_rerun_table.ipynb` | `ptupcdr_rerun/` |
| DMCDR, our implementation | `jobs_rating_reproduction.txt`, `jobs_rating_reproduction_seeds.txt` | `rating_reproduction/train_dmcdr.py` | `reproductions/dmcdr_reproduction_table.ipynb` | `rating_reproduction/` |
| DMCDR, official code | | `reproductions/dmcdr_official/run_official.sh` | same | `dmcdr-official/` |
| SetCDR | `jobs_rating_reproduction_setboth.txt`, `jobs_rating_reproduction_setboth_seeds.txt` | `rating_reproduction/train_setcdr.py --set-domains both` | `reproductions/setcdr_reproduction_table.ipynb` | `rating_reproduction_setcdr_begge/` |

`jobs_shared.txt` and `jobs_methods.txt` are the first version of the TMCDR reproduction, with all learning rates in one job. They are kept so the history is there, but the thesis uses the per learning rate files.

## Things to know

- All models are scored by `cdr/evaluation.py`. Every user is ranked against the target items with a positive training rating, minus the items the user already rated. The evaluator removes nothing, all filters are in preprocessing.
- nDCG uses Järvelin's discount, 1 / max(1, log2(rank)), everywhere. This includes early stopping in RecBole, see `train_baselines.py`.
- The CDR models are scored with dot product, except SSCDR, which maps to the unit ball and uses cosine.
- The bridge ablation arms (min 3, 5 and 10) were run before the switch to Järvelin's nDCG, while "all" is the main run. The arms can be compared with each other, but not directly with "all".
- `dataset_statistics.ipynb` reads the raw Amazon files (several GB). It runs on the cluster, not on a laptop.
- `jobs_amazon2023_10y.txt`, `_dmcdr.txt`, `_setcdr.txt` and `_sscdr*.txt` are from the first 10 year run with MSE and the old nDCG. The `_rerun_` files are the ones behind the numbers.
