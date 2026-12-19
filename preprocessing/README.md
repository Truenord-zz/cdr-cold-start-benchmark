See https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

# download
```
python preprocessing/1_download.py
```
# check sums 
You can check if you have the right data downloaded with 
```
sha256sum -c preprocessing/amazon2023_checksums.txt
```

Clothing_Shoes_and_Jewelry.csv has `dd1ea1d6cbdf4c061067648fb978fd4412eded0d59b48232e5db7b1057da7a12`
Electronics.csv has `70bc096a7c908c90b1da5b8ab9d880f0ed9590fb1b523d10374b977cd1996257`
and Home_and_Kitchen.csv has `455f85aac9d8e3eb2892fca2fe370696b89ffba5f118e4d83bb21a3e0e0f448d`

# preprocess
```
python preprocessing/2_preprocessing.py --years 10 --test-months 1
```
This writes the 6 tasks to `data/data_amazon2023_test1/`, with `split_summary.csv` and `preprocessing_steps.csv`, which count what every filter removed.

# the tasks used in the thesis
The 10 year tasks in the thesis were made before `2_preprocessing.py` existed, with `legacy/2_preprocessing_window.py` from the first version of the project. The evaluator later expected preprocessing to remove ratings on items the user already rated and items outside the catalogue, so `4_adapt_old_tasks.py` does that to the old task files:
```
python preprocessing/legacy/2_preprocessing_window.py --years 10 --test-months 1
python preprocessing/4_adapt_old_tasks.py --old-folder data/legacy/data_amazon2023_test1 --data data_amazon2023_test1
```
`2_preprocessing.py` should give the same users and ratings, but this has not been checked file by file. To get exactly the numbers in the thesis, use the legacy commands above or the task folder from Hendrix.

The `split_summary.csv` from the legacy script has other columns than the one from `2_preprocessing.py`, for example no "test users removed: nothing left". `0-nDCG-Analysis.ipynb` handles both.

# 0-core
For the sensitivity check without the 5-core filter, `run_0core.sh` downloads the 0-core files and makes the tasks in `data/data_amazon2023_test1_0core/`. The checksums are in `amazon2023_0core_checksums.txt`.

# amazon 2014
`3_convert_ptupcdr_2014.py` turns PTUPCDR's preprocessed Amazon 2014 data into a task folder, so the ranking scripts can run the TMCDR reproduction on it.
