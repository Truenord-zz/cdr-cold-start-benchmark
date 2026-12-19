"""
python select_setcdr_learning_rate.py 
                    --data data_amazon2023_test1 
                    --embedding-size 32 
                    --task tgt_Electronics_src_Home_and_Kitchen 
                    --seed 0 
                    --method SetCDR-P
"""
# virker også for sscdr
import argparse
import glob
import os
import shutil
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import result_directory

# same shared learning rate grid
default_learning_rates = [0.001, 0.005, 0.01, 0.05]

def validation_score(result_folder, task_name, method, seed, learning_rate, set_suffix):
    settings_path = os.path.join(result_folder, "tuning",
                                 f"{task_name}__CDR__{method}__seed{seed}{set_suffix}__lr{learning_rate}__settings.csv")
    if not os.path.exists(settings_path):
        return None
    setting_table = pd.read_csv(settings_path)
    is_model_row = setting_table["stage"].str.endswith(f"lr{learning_rate}")
    return setting_table.loc[is_model_row, "validation NDCG@10"].max()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--embedding-size", type=int, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=default_learning_rates) # so the reproduction can also run without tuning
    # SetCDR runs with both domains in the set have __setboth before the learning rate in their file names
    parser.add_argument("--set-domains", choices=["source", "both"], default="source")
    arguments = parser.parse_args()

    result_folder = result_directory(arguments.data, arguments.embedding_size)
    set_suffix = "__setboth" if arguments.set_domains == "both" else ""
    name = f"{arguments.task}__{arguments.method}__cross__seed{arguments.seed}{set_suffix}"

    scores = {}
    for learning_rate in arguments.learning_rates:
        score = validation_score(result_folder, arguments.task, arguments.method, arguments.seed, learning_rate,
                                 set_suffix)
        if score is None:
            raise FileNotFoundError(f"learning rate {learning_rate} of {name} is not done")
        scores[learning_rate] = score
        print(f"{name} learning rate {learning_rate}: validation NDCG@10 {score:.4f}")

    best_learning_rate = max(scores, key=scores.get)
    print(f"{name}: chose learning rate {best_learning_rate}")

    chosen_files = glob.glob(os.path.join(result_folder, f"{name}__lr{best_learning_rate}*.csv"))
    for chosen_file in chosen_files:
        final_file = chosen_file.replace(f"__lr{best_learning_rate}", "")
        shutil.copyfile(chosen_file, final_file)
        print(f"copied to {os.path.basename(final_file)}")

if __name__ == "__main__":
    main()