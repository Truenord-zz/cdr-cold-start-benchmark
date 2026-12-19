"""Run after tuning: picks the setting with the best validation NDCG@10 and copies its test file."""
import argparse
import os
import shutil
import sys
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import result_directory

def select_best(result_folder, task_name, model_name, domains, seed, number_of_settings):
    tuning_folder = os.path.join(result_folder, "tuning")
    name = f"{task_name}__{model_name}__{domains}__seed{seed}"

    setting_tables = []
    for setting_number in range(number_of_settings):
        path = os.path.join(tuning_folder, f"{name}__setting{setting_number}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"setting {setting_number} of {name} is not done")
        setting_tables.append(pd.read_csv(path))

    setting_table = pd.concat(setting_tables, ignore_index=True)
    best_row = setting_table["validation NDCG@10"].idxmax()
    best_setting_number = setting_table.loc[best_row, "setting"]
    setting_table["chosen"] = setting_table["setting"] == best_setting_number
    setting_table.to_csv(os.path.join(tuning_folder, f"{name}__settings.csv"), index=False)

    best_test_path = os.path.join(tuning_folder, f"{name}__setting{best_setting_number}_test.csv")
    os.makedirs(result_folder, exist_ok=True)
    shutil.copyfile(best_test_path, os.path.join(result_folder, f"{name}.csv"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--domains", required=True)
    parser.add_argument("--seed", type=int, required=True) # til senere kørsel
    parser.add_argument("--settings", type=int, required=True)
    parser.add_argument("--data", required=True) 
    parser.add_argument("--embedding-size", type=int) # til tuning
    arguments = parser.parse_args()

    result_folder = result_directory(arguments.data, arguments.embedding_size)
    select_best(result_folder, arguments.task, arguments.model, arguments.domains, arguments.seed, arguments.settings)

if __name__ == "__main__":
    main()
