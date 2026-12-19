#!/bin/bash
#SBATCH --job-name=preprocess_0core
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=logs/preprocess_0core_%j.log

# Downloads the 0-core files and makes the 10 year tasks with 5-core run inside the window. From the repository root:
#   mkdir -p logs
#   sbatch preprocessing/run_0core.sh
# The tasks are written to data/data_amazon2023_test1_0core/, next to the normal tasks.

module load anaconda3
source activate recbole

python -u preprocessing/1_download.py --zero-core
python -u preprocessing/2_preprocessing.py --years 10 --test-months 1 --zero-core
