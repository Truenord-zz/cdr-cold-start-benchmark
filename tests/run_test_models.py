"""Runs the training scripts on the small test task, with few epochs.

Run it before and after a change to the code, then compare the two result folders with compare_results.py.
Everything is written to the result folder, nothing inside the repo is changed.

Example, from the repo root:
    python tests/run_test_models.py --repo . --task-folder data/data_amazon2023_test_task --results test_results_new
"""
import argparse
import importlib.util
import os
import shutil

TASK_NAME = "tgt_Home_and_Kitchen_src_Electronics"
SEED = 0


def load_script(repo_root, script_path):
    module_name = os.path.splitext(os.path.basename(script_path))[0]
    module_spec = importlib.util.spec_from_file_location(module_name, os.path.join(repo_root, script_path))
    script_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(script_module)
    return script_module


def run_cdr_models(repo_root, cdr_script_path, task_folder, result_folder):
    cdr_script = load_script(repo_root, cdr_script_path)
    cdr_script.device = "cpu"
    settings = dict(cdr_script.default_settings)
    settings["embedding_size"] = 8
    settings["meta_dim"] = 16
    settings["learning_rates"] = [0.01]
    settings["unsupervised_weights"] = [0.5]
    settings["neighbourhood_hops"] = [1, 2]
    settings["max_epochs"] = 3
    settings["patience"] = 2
    cdr_result_folder = os.path.join(result_folder, "cdr")
    cdr_script.run_task(task_folder, cdr_result_folder, TASK_NAME, SEED, cdr_script.METHODS, settings)

    # second run: the per-user results are moved away, so the runner starts again and loads every stage from its checkpoint
    first_run_folder = os.path.join(result_folder, "cdr_first_run")
    os.makedirs(first_run_folder, exist_ok=True)
    for file_name in os.listdir(cdr_result_folder):
        if file_name.endswith(".csv"):
            shutil.move(os.path.join(cdr_result_folder, file_name), os.path.join(first_run_folder, file_name))
    shutil.rmtree(os.path.join(cdr_result_folder, "tuning"))
    cdr_script.run_task(task_folder, cdr_result_folder, TASK_NAME, SEED, cdr_script.METHODS, settings)
    shutil.rmtree(os.path.join(cdr_result_folder, "checkpoints"))


def run_bpr(repo_root, baselines_script_path, task_folder, result_folder):
    baselines_script = load_script(repo_root, baselines_script_path)
    baselines_script.device = "cpu"
    baseline_result_folder = os.path.join(result_folder, "baselines")
    folders = {
        "tasks": task_folder,
        "results": baseline_result_folder,
        "tuning": os.path.join(baseline_result_folder, "tuning"),
        "recbole dataset": os.path.join(result_folder, "recbole_dataset"),
        "recbole checkpoints": os.path.join(result_folder, "recbole_saved"),
    }
    model_settings = {"BPR": {"epochs": 2, "embedding_size": 8, "device": "cpu"}}
    baselines_script.run_settings(TASK_NAME, "BPR", "target", [0], SEED, folders, model_settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--task-folder", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--cdr-script", default="amazon2023_experiments/train/train_cdr_models.py")
    parser.add_argument("--baselines-script", default="amazon2023_experiments/train/train_baselines.py")
    parser.add_argument("--only", choices=["cdr", "bpr"])
    arguments = parser.parse_args()

    repo_root = os.path.abspath(arguments.repo)
    task_folder = os.path.abspath(arguments.task_folder)
    result_folder = os.path.abspath(arguments.results)
    os.makedirs(result_folder, exist_ok=True)

    if arguments.only in [None, "cdr"]:
        run_cdr_models(repo_root, arguments.cdr_script, task_folder, result_folder)
    if arguments.only in [None, "bpr"]:
        run_bpr(repo_root, arguments.baselines_script, task_folder, result_folder)


if __name__ == "__main__":
    main()
