#!/bin/bash
#SBATCH --job-name=ptupcdr
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/ptupcdr_%a_%j.log

# Usage, from the repository root:
#   sbatch --array=1-57%8 jobs/ptupcdr_array.sh jobs/jobs_ptupcdr_rerun_base.txt
#   sbatch --array=1-225%8 jobs/ptupcdr_array.sh jobs/jobs_ptupcdr_rerun_sscdr.txt
# Each array task runs 4 lines of the job file side by side, each on one CPU thread.

module load anaconda3
source activate recbole
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

job_file=$1
runs_per_array_task=4
first_line=$(( (SLURM_ARRAY_TASK_ID - 1) * runs_per_array_task + 1 ))
last_line=$(( first_line + runs_per_array_task - 1 ))

for line_number in $(seq $first_line $last_line); do
    command=$(sed -n "${line_number}p" "$job_file")
    if [ -z "$command" ]; then
        continue
    fi
    echo "line $line_number: $command"
    eval "$command" > logs/ptupcdr_line${line_number}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
