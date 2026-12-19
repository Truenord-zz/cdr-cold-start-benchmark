"""Table of nDCG@10 on Movies to Music for 99, 499 and 999 sampled negatives and for the full catalogue.

Reads the results of jobs/jobs_sampled_negatives.txt and the full catalogue and 99 negatives results
from the TMCDR reproduction. Run from the repo root:
    python amazon2023_experiments/analysis/sampled_negatives_table.py
"""
import os

import pandas as pd

task_name = "tgt_CDs_and_Vinyl_src_Movies_and_TV"
seeds = [1, 2, 3]
negative_counts = [99, 499, 999]
baseline_folder = "results/data_amazon2014_ptupcdr_8_2"
cdr_folder = os.path.join(baseline_folder, "embedding256")

# the learning rate with the best validation NDCG@10, from select_reproduction_learning_rate.py
chosen_learning_rate = {
    "EMCDR": {1: 0.005, 2: 0.005, 3: 0.005},
    "SSCDR-naive": {1: 0.01, 2: 0.01, 3: 0.01},
    "SSCDR": {1: 0.01, 2: 0.01, 3: 0.005},
    "TMCDR": {1: 0.01, 2: 0.01, 3: 0.01},
}


def result_file(method, seed, negatives):
    sampled_suffix = "" if negatives is None else f"__sampled{negatives}"
    if method == "TopPop":
        file_name = f"{task_name}__TopPop__target__seed{seed}{sampled_suffix}.csv"
        return os.path.join(baseline_folder, file_name)
    learning_rate = chosen_learning_rate[method][seed]
    file_name = f"{task_name}__{method}__cross__seed{seed}__lr{learning_rate}{sampled_suffix}.csv"
    return os.path.join(cdr_folder, file_name)


def mean_ndcg_over_seeds(method, negatives):
    ndcg_per_seed = []
    for seed in seeds:
        per_user_metrics = pd.read_csv(result_file(method, seed, negatives))
        ndcg_per_seed.append(per_user_metrics["NDCG@10"].mean())
    return sum(ndcg_per_seed) / len(ndcg_per_seed)


def main():
    methods = ["TopPop", "EMCDR", "SSCDR-naive", "SSCDR", "TMCDR"]
    columns = negative_counts + [None]
    rows = []
    for method in methods:
        row = {"Model": method}
        for negatives in columns:
            column_name = "Full" if negatives is None else str(negatives)
            row[column_name] = mean_ndcg_over_seeds(method, negatives)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("Model")
    print(table.round(4))
    print()
    print("Rank of each model per column, 1 is best:")
    print(table.rank(ascending=False).astype(int))
    print()
    for method, row in table.iterrows():
        cells = " & ".join(f"{value:.4f}" for value in row)
        print(f"{method} & {cells} \\\\")


if __name__ == "__main__":
    main()
