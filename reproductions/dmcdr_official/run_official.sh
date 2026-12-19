#!/bin/bash
#SBATCH --job-name=dmcdr-off
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/dmcdr_official_%j.log

module load anaconda3
source activate dmcdr-official
cd ~/dmcdr-official
python -u entry.py "$@"
