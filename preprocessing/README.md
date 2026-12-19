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
`2_preprocessing.py` gives the same users, train files and positive validation and test ratings as the tasks in the thesis (checked from a fresh clone on Hendrix, 19 Dec 2026). Only some negative validation and test ratings differ, and they are not used.

The thesis tasks were made before `2_preprocessing.py` existed. To get them byte for byte:
```
python preprocessing/legacy/2_preprocessing_window.py --years 10 --test-months 1
python preprocessing/4_adapt_old_tasks.py --old-folder data/legacy/data_amazon2023_test1 --data data_amazon2023_test1
```

# amazon 2014
`3_convert_ptupcdr_2014.py` turns PTUPCDR's preprocessed Amazon 2014 data into a task folder, so the ranking scripts can run the TMCDR reproduction on it.
