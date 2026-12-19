#!/bin/bash
#SBATCH --job-name=cdr
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/cdr_%a_%j.log

# Runs one line of a job file per array task. From the repository root:
#   mkdir -p logs
#   first=$(sbatch --parsable --array=1-18%8 jobs/array.sh jobs/jobs_shared.txt)
#   sbatch --dependency=afterok:$first --array=1-36%8 jobs/array.sh jobs/jobs_methods.txt
# The first file trains the target MF, the source MF and EMCDR once per task and seed, plus Random and TopPop.
# The second file waits for it and loads them from the checkpoints, so every model uses the same embeddings.

module load anaconda3
source activate recbole

job_file=$1
command=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$job_file")
echo "$command"
eval "$command"
