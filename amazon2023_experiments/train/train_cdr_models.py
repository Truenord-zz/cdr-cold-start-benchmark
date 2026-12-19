import argparse
import glob
import os
import random
import shutil
import sys
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import result_directory, task_directory
from cdr.evaluation import evaluate, evaluation_set, load_task, sampled_evaluate
from cdr.models import CDR_MODELS
from cdr.ranking_runner import METHODS, RankingRun

device = "cuda" if torch.cuda.is_available() else "cpu"

default_settings = {
    "scoring": "dot",
    "mapping": "mlp",
    "embedding_size": 64,
    "meta_dim": 50,
    "learning_rates": [0.001, 0.005, 0.01, 0.05],
    "negatives_per_positive": 4,
    "unsupervised_weights": [0.25, 0.5, 0.75, 1.0],
    "neighbourhood_hops": [1, 2, 3, 4],
    "triplet_margin": 1.0,
    "batchsize_src": 2048,
    "batchsize_tgt": 2048,
    "batchsize_meta": 128,
    "batchsize_map": 64,
    "max_epochs": 100,
    "patience": 10,
    "minimum_loss_improvement": 0.01,
}

def result_path(result_folder, task_name, method, seed, suffix=""):
    domains = "target" if method == "MF-BCE" else "cross"
    return os.path.join(result_folder, f"{task_name}__{method}__{domains}__seed{seed}{suffix}.csv")

def sampled_result_path(result_folder, task_name, method, seed, sampled_negatives, suffix=""):
    domains = "target" if method == "MF-BCE" else "cross"
    return os.path.join(result_folder, f"{task_name}__{method}__{domains}__seed{seed}{suffix}__sampled{sampled_negatives}.csv")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def keep_active_bridge_users(task, minimum_bridge_ratings): 
    """
    removies inactive overlapping users, its experiement code, not cannon runs
    """
    source_ratings_per_user = task["train_src"].groupby("uid").size()
    target_ratings_per_user = task["train_tgt"].groupby("uid").size()
    bridge_user_ids = task["train_meta"]["uid"].unique()
    source_ratings_of_bridge_users = source_ratings_per_user.reindex(bridge_user_ids, fill_value=0)
    target_ratings_of_bridge_users = target_ratings_per_user.reindex(bridge_user_ids, fill_value=0)

    has_enough_source_ratings = source_ratings_of_bridge_users.values >= minimum_bridge_ratings
    has_enough_target_ratings = target_ratings_of_bridge_users.values >= minimum_bridge_ratings
    active_bridge_user_ids = bridge_user_ids[has_enough_source_ratings & has_enough_target_ratings]

    task["train_meta"] = task["train_meta"][task["train_meta"]["uid"].isin(active_bridge_user_ids)]
    print(f"bridge users with at least {minimum_bridge_ratings} ratings in both domains: "
          f"{len(active_bridge_user_ids)} of {len(bridge_user_ids)}")

# også eksperiement base kode,
def copy_shared_checkpoints(shared_checkpoint_folder, checkpoint_folder):
    os.makedirs(checkpoint_folder, exist_ok=True)
    for file_name in ["target_MF.pt", "source_MF.pt"]:
        shared_checkpoint_path = os.path.join(shared_checkpoint_folder, file_name)
        checkpoint_path = os.path.join(checkpoint_folder, file_name)
        if os.path.exists(shared_checkpoint_path) and not os.path.exists(checkpoint_path):
            shutil.copyfile(shared_checkpoint_path, checkpoint_path)

# setcdr
def stage_name_of(method):
    model_factory = CDR_MODELS[method]
    model_class = getattr(model_factory, "__self__", model_factory)
    return model_class.stage_name

def settings_chosen_by_main_run(shared_result_folder, task_name, seed, methods):
    setting_files = glob.glob(os.path.join(shared_result_folder, "tuning", f"{task_name}__CDR__*__seed{seed}*__settings.csv"))
    if len(setting_files) == 0:
        raise ValueError(f"no tuning files for {task_name} in {shared_result_folder}, run the main experiment first")
    setting_table = pd.concat([pd.read_csv(setting_file) for setting_file in setting_files], ignore_index=True)
    setting_table = setting_table.dropna(subset=["validation NDCG@10"])

    chosen_settings = {}
    for method in ["EMCDR"] + [method for method in methods if method != "EMCDR"]:
        stage_name = stage_name_of(method)
        is_chosen_row = (setting_table["stage"] == stage_name) & (setting_table["chosen"] == True)
        chosen_rows = setting_table[is_chosen_row]
        
        rows_with_one_learning_rate = setting_table[setting_table["stage"].str.startswith(stage_name + " lr")]
        if len(chosen_rows) > 0:
            best_row = chosen_rows.loc[chosen_rows["validation NDCG@10"].idxmax()]
        elif len(rows_with_one_learning_rate) > 0:
            best_row = rows_with_one_learning_rate.loc[rows_with_one_learning_rate["validation NDCG@10"].idxmax()]
        else:
            raise ValueError(f"the main run of {task_name} has no tuning rows for {method}")

        setting = {"learning_rate": float(best_row["learning_rate"])}
        if "unsupervised_weight" in best_row and pd.notna(best_row["unsupervised_weight"]):
            setting["unsupervised_weight"] = float(best_row["unsupervised_weight"])
        if "neighbourhood_hops" in best_row and pd.notna(best_row["neighbourhood_hops"]):
            setting["neighbourhood_hops"] = int(best_row["neighbourhood_hops"])
        chosen_settings[method] = setting
        print(f"{method}: setting chosen by the main run {setting}")
    return chosen_settings

def run_task(task_folder, result_folder, task_name, seed, methods, settings, shuffle_seed=None, sampled_negatives=None,
             minimum_bridge_ratings=None, shared_result_folder=None):
    # SetCDR with one lr get its own file, so does sscdr because too slow
    result_suffix = ""
    if settings.get("setcdr_learning_rate") is not None:
        result_suffix = f"__lr{settings['setcdr_learning_rate']}"
    # SetCDR with both domains in the set writes beside the source-only results instead of over them
    if settings.get("setcdr_set_domains") == "both":
        result_suffix = f"__setboth{result_suffix}"
    if settings.get("sscdr_learning_rate") is not None:
        result_suffix = f"__lr{settings['sscdr_learning_rate']}"
    # a reproduction run uses one learning rate for everything, so each learning rate gets its own files and checkpoints
    if settings.get("pretraining_epochs") is not None:
        result_suffix = f"__lr{settings['learning_rates'][0]}"

    def results_exist(method):
        if not os.path.exists(result_path(result_folder, task_name, method, seed, result_suffix)):
            return False
        if sampled_negatives is None:
            return True
        return os.path.exists(sampled_result_path(result_folder, task_name, method, seed, sampled_negatives, result_suffix))

    if all(results_exist(method) for method in methods):
        return

    tuning_folder = os.path.join(result_folder, "tuning")
    set_seed(seed)
    task = load_task(os.path.join(task_folder, task_name))
    if shuffle_seed is not None:
        task["train_tgt"] = task["train_tgt"].sample(frac=1, random_state=shuffle_seed)
    if minimum_bridge_ratings is not None:
        keep_active_bridge_users(task, minimum_bridge_ratings)
        settings = dict(settings)
        settings["fixed_settings"] = settings_chosen_by_main_run(shared_result_folder, task_name, seed, methods)
    evaluation = evaluation_set(task, "test")
    os.makedirs(result_folder, exist_ok=True)
    os.makedirs(tuning_folder, exist_ok=True)

    runner = RankingRun(task, settings, device)
    methods_label = "_".join(methods)
    runner.log_prefix = os.path.join(tuning_folder, f"{task_name}__CDR__{methods_label}__seed{seed}{result_suffix}")
    # target MF, source MF and the EMCDR mapping are shared
    checkpoint_suffix = result_suffix
    if settings.get("sscdr_learning_rate") is not None:
        checkpoint_suffix = ""
    runner.checkpoint_folder = os.path.join(result_folder, "checkpoints", f"{task_name}__seed{seed}{checkpoint_suffix}")
    if minimum_bridge_ratings is not None:
        shared_checkpoint_folder = os.path.join(shared_result_folder, "checkpoints", f"{task_name}__seed{seed}{checkpoint_suffix}")
        copy_shared_checkpoints(shared_checkpoint_folder, runner.checkpoint_folder)

    def save_result(method):
        # a rerun with 499 or 999 sampled negatives keeps the full catalogue result that is already there
        full_result_path = result_path(result_folder, task_name, method, seed, result_suffix)
        if not os.path.exists(full_result_path):
            per_user_metrics = evaluate(runner.score_function(method, evaluation["catalogue_item_ids"]), evaluation)
            per_user_metrics.to_csv(full_result_path, index=False)
            print(f"{method} saved, test NDCG@10 {per_user_metrics['NDCG@10'].mean():.4f}")

        if sampled_negatives is not None: # eksperieemnt til reproduktion
            score_users = runner.score_function(method, evaluation["catalogue_item_ids"])
            sampled_metrics = sampled_evaluate(score_users, evaluation, sampled_negatives, seed)
            sampled_metrics.to_csv(sampled_result_path(result_folder, task_name, method, seed, sampled_negatives, result_suffix),
                                   index=False)
            print(f"{method} sampled with {sampled_negatives} negatives, test NDCG@10 {sampled_metrics['NDCG@10'].mean():.4f}")
    # metode slut, træn nu
    runner.train(methods, save_result)

def settings_from_arguments(arguments):
    settings = dict(default_settings)
    settings["embedding_size"] = arguments.embedding_size
    settings["scoring"] = arguments.scoring
    settings["mapping"] = arguments.mapping
    settings["batchsize_src"] = arguments.batch_size
    settings["batchsize_tgt"] = arguments.batch_size
    if arguments.learning_rates is not None:
        settings["learning_rates"] = arguments.learning_rates
    settings["meta_dim"] = 2 * arguments.embedding_size # same as paper does but in the code they hardcode it to 50
    if arguments.setcdr_learning_rate is not None:
        settings["setcdr_learning_rate"] = arguments.setcdr_learning_rate
    if arguments.setcdr_set_domains == "both":
        if not set(arguments.methods) <= {"SetCDR-P", "SetCDR-A"}:
            raise ValueError("--setcdr-set-domains both only works with --methods SetCDR-P and/or SetCDR-A")
        settings["setcdr_set_domains"] = "both"
    if arguments.sscdr_learning_rate is not None:
        if arguments.methods != ["SSCDR"]:
            raise ValueError("--sscdr-learning-rate only works with --methods SSCDR")
        settings["sscdr_learning_rate"] = arguments.sscdr_learning_rate
    if arguments.pretraining_epochs is not None:
        if len(settings["learning_rates"]) != 1:
            raise ValueError("--pretraining-epochs runs one learning rate per job, give exactly one with --learning-rates")
        settings["pretraining_epochs"] = arguments.pretraining_epochs
    return settings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--learning-rates", type=float, nargs="+")
    parser.add_argument("--scoring", choices=["dot", "cosine"], default="dot")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--mapping", choices=["mlp", "linear"], default="mlp")
    # eksperiement args
    parser.add_argument("--shuffle-seed", type=int)
    parser.add_argument("--sampled-negatives", type=int)
    # SetCDR is slow select_setcdr_learning_rate.py picks the best
    parser.add_argument("--setcdr-learning-rate", type=float)
    # "both" also puts the user's target history in the set, like in the paper
    parser.add_argument("--setcdr-set-domains", choices=["source", "both"], default="source")
    parser.add_argument("--sscdr-learning-rate", type=float)
    parser.add_argument("--pretraining-epochs", type=int)
    parser.add_argument("--minimum-bridge-ratings", type=int)
    arguments = parser.parse_args()

    settings = settings_from_arguments(arguments)
    task_folder = task_directory(arguments.data)
    # shuffled experiement
    result_folder = result_directory(arguments.data, arguments.embedding_size, arguments.shuffle_seed)
    if arguments.scoring == "cosine":
        result_folder = result_folder + "_cosine"
    # quality of overlapping user experiement
    shared_result_folder = result_folder
    if arguments.minimum_bridge_ratings is not None:
        result_folder = os.path.join(result_folder, f"bridge_ablation_min{arguments.minimum_bridge_ratings}")
    # main run
    run_task(task_folder, result_folder, arguments.task, arguments.seed, arguments.methods, settings, arguments.shuffle_seed,
             arguments.sampled_negatives, arguments.minimum_bridge_ratings, shared_result_folder)

if __name__ == "__main__":
    main()