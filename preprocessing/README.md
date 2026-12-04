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