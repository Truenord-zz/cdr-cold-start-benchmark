"""Turns the best checkpoint a killed train_baselines.py job left behind into files the new code resumes from.

Usage, from the repo root, only for jobs that are no longer running:
    python amazon2023_experiments/tools/prepare_resume.py my_jobs.txt 98 102 103

my_jobs.txt is the job file the Slurm array ran, with one command per line. The numbers are line numbers in it
(the Slurm array index).
"""
import argparse
import glob
import os
import shlex
import shutil
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import RECBOLE_CHECKPOINT_DIRECTORY

# the same grid as in train_baselines.py
lightgcn_settings = [
    {"learning_rate": 0.001, "n_layers": 3},
    {"learning_rate": 0.005, "n_layers": 3},
    {"learning_rate": 0.01, "n_layers": 3},
    {"learning_rate": 0.05, "n_layers": 3},
]


def arguments_of_job_line(job_line):
    words = shlex.split(job_line)
    arguments = {}
    for position, word in enumerate(words):
        if word.startswith("--"):
            arguments[word[2:]] = words[position + 1]
    return arguments


def checkpoint_folder_name(arguments):
    # rebuilds dataset_name from run_settings in train_baselines.py
    data_name = arguments["data"]
    result_folder_name = data_name
    if "embedding-size" in arguments:
        result_folder_name = f"embedding{arguments['embedding-size']}"
    if "shuffle-seed" in arguments and "embedding-size" not in arguments:
        result_folder_name = f"shuffle{arguments['shuffle-seed']}"

    run_name = f"{arguments['task']}__{arguments['model']}__{arguments['domains']}__seed{arguments['seed']}"
    folder_name = f"{data_name}__{result_folder_name}__{run_name}__settings{arguments['setting']}"
    if "shuffle-seed" in arguments:
        folder_name = f"{folder_name}__shuffle{arguments['shuffle-seed']}"
    return folder_name


def prepare_folder(arguments):
    folder = os.path.join(RECBOLE_CHECKPOINT_DIRECTORY, checkpoint_folder_name(arguments))
    if not os.path.isdir(folder):
        print(f"no checkpoint folder, the job starts from scratch: {folder}")
        return

    setting = lightgcn_settings[int(arguments["setting"])]
    setting_label = "_".join(f"{name}{value}" for name, value in setting.items())
    best_checkpoint_file = os.path.join(folder, f"best__{setting_label}.pth")
    latest_checkpoint_file = os.path.join(folder, f"latest__{setting_label}.pth")
    latest_epochs_file = os.path.join(folder, f"latest__{setting_label}_epochs.csv")

    if os.path.exists(latest_checkpoint_file):
        print(f"already resumable: {folder}")
        return

    old_checkpoints = glob.glob(os.path.join(folder, "LightGCN-*.pth"))
    if len(old_checkpoints) != 1:
        print(f"expected one LightGCN-*.pth, found {len(old_checkpoints)}: {folder}")
        return

    shutil.copyfile(old_checkpoints[0], best_checkpoint_file)
    shutil.copyfile(old_checkpoints[0], latest_checkpoint_file)
    with open(latest_epochs_file, "w") as epochs_file:
        epochs_file.write("epoch,RecBole validation NDCG@10\n")
    os.remove(old_checkpoints[0])
    print(f"ready to resume: {folder}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job_file")
    parser.add_argument("line_numbers", type=int, nargs="+")
    command_line = parser.parse_args()

    with open(command_line.job_file) as job_file:
        job_lines = job_file.read().splitlines()

    for line_number in command_line.line_numbers:
        arguments = arguments_of_job_line(job_lines[line_number - 1])
        if arguments.get("model") != "LightGCN":
            print(f"line {line_number} is not a LightGCN job, skipped")
            continue
        prepare_folder(arguments)


if __name__ == "__main__":
    main()
