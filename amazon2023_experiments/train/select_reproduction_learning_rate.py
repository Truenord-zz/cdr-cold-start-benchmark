import argparse
import glob
import os
import shutil
import sys
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import result_directory

# hvad der skrives i loggen når vi gemmer navnet
stage_name_per_method = {
    "MF-BCE": "EMCDR mapping",
    "EMCDR": "EMCDR mapping",
    "PTUPCDR": "PTUPCDR meta network",
    "SSCDR-naive": "SSCDR-naive mapping",
    "SSCDR": "SSCDR mapping",
    "SetCDR-P": "SetCDR-P network",
    "SetCDR-A": "SetCDR-A network",
    "TMCDR": "TMCDR meta network",
}

# lr i tmcdr paper reproduction
default_learning_rates = [0.001, 0.002, 0.005, 0.01]

def validation_score(result_folder, task_name, method, seed, learning_rate):
    stage_name = stage_name_per_method[method]
    settings_paths = glob.glob(os.path.join(result_folder, "tuning", f"{task_name}__CDR__*__seed{seed}__lr{learning_rate}__settings.csv"))
    best_score = None
    for settings_path in settings_paths:
        setting_table = pd.read_csv(settings_path)
        stage_rows = setting_table[setting_table["stage"] == stage_name]
        if len(stage_rows) == 0:
            continue
        score = stage_rows["validation NDCG@10"].max()
        if best_score is None or score > best_score:
            best_score = score
    return best_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--embedding-size", type=int, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=default_learning_rates)
    arguments = parser.parse_args()

    result_folder = result_directory(arguments.data, arguments.embedding_size)
    domains = "target" if arguments.method == "MF-BCE" else "cross" # todo tilføj single comain kategori 
    name = f"{arguments.task}__{arguments.method}__{domains}__seed{arguments.seed}"

    scores = {}
    for learning_rate in arguments.learning_rates:
        score = validation_score(result_folder, arguments.task, arguments.method, arguments.seed, learning_rate)
        if score is None:
            raise FileNotFoundError(f"learning rate {learning_rate} of {name} is not done")
        scores[learning_rate] = score
        print(f"{name} learning rate {learning_rate}: validation NDCG@10 {score:.4f}")

    best_learning_rate = max(scores, key=scores.get)
    print(f"{name}: chose learning rate {best_learning_rate}")

    # efter selection vælger vi den bedste på val set
    chosen_files = glob.glob(os.path.join(result_folder, f"{name}__lr{best_learning_rate}*.csv"))
    for chosen_file in chosen_files:
        final_file = chosen_file.replace(f"__lr{best_learning_rate}", "")
        shutil.copyfile(chosen_file, final_file)
        print(f"copied to {os.path.basename(final_file)}")


if __name__ == "__main__":
    main()
