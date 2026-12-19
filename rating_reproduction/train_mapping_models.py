"""
EMCDR and SSCDR with mlp mapping, trained with MSE on ratings and evaluated with MAE and RMSE.
Same setup as table 2 in the DMCDR paper, which uses the PTUPCDR data and code.

PTUPCDR code only has a linear EMCDR, so we use our own EMCDR and SSCDR from cdr/models/ with the mlp mapping.
Rating is the dot product between mapped user and target item, like EMCDR in the PTUPCDR code.
(SSCDR uses cosine in the ranking experiments, but cosine can't give a rating from 1 to 5)
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr import external_code
from cdr.config import DATA_DIRECTORY, RESULT_ROOT
from cdr.models.emcdr import EmcdrModel
from cdr.models.sscdr import SscdrModel, sscdr_mapping_epoch
from cdr.ranking_runner import RankingRun

external_code.add_ptupcdr()
from models import MFBasedModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# folder names in the PTUPCDR data, test share -> folder
RATIO_FOLDERS = {0.2: "_8_2", 0.5: "_5_5", 0.8: "_2_8"}

# same sscdr grid as the ranking experiments, 0 hops = sscdr without neighbourhood
UNSUPERVISED_WEIGHTS = [0.25, 0.5, 0.75, 1.0]
NEIGHBOURHOOD_HOPS = [0, 1, 2, 3, 4]
TRIPLET_MARGIN = 1.0


class PtupcdrDataRunner:
    """Fake runner so EmcdrModel and SscdrModel can be used without RankingRun"""
    # these 3 are copied from RankingRun so the code is the same
    build_mapping = RankingRun.build_mapping
    batches = RankingRun.batches
    source_items_per_user = RankingRun.source_items_per_user

    def __init__(self, model, source_ratings, bridge_users, number_of_users, number_of_source_items, settings):
        self.model = model
        self.device = device
        self.settings = settings
        self.embedding_size = settings["embedding_size"]
        self.number_of_users = number_of_users
        self.number_of_source_items = number_of_source_items
        self.source_ratings = source_ratings
        self.bridge_users = bridge_users
        self.source_items_by_user, self.first_source_item, self.source_item_count = self.source_items_per_user()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def read_task_information(task_number):
    # user and item counts and batch sizes come from the PTUPCDR config
    config_path = os.path.join(external_code.PTUPCDR_DIRECTORY, "config.json")
    with open(config_path) as config_file:
        config = json.load(config_file)
    task_information = config["src_tgt_pairs"][task_number]
    task_information["emb_dim"] = config["emb_dim"]
    task_information["meta_dim"] = config["meta_dim"]
    task_information["wd"] = config["wd"]
    return task_information


def read_ratings(task_folder, file_name):
    # meta and test also have the source history as 4th column, we dont need it here
    ratings = pd.read_csv(os.path.join(task_folder, file_name), header=None, usecols=[0, 1, 2])
    ratings.columns = ["uid", "iid", "y"]
    return ratings


def as_long_tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.long, device=device)


def train_matrix_factorisation(model, ratings, stage, batch_size, settings):
    # same as Run.train in the PTUPCDR run.py, fixed number of epochs with MSE
    if stage == "train_tgt":
        trained_module = model.tgt_model
    else:
        trained_module = model.src_model
    optimizer = torch.optim.Adam(trained_module.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])

    user_item_pairs = as_long_tensor(ratings[["uid", "iid"]].values)
    true_ratings = torch.as_tensor(ratings["y"].values, dtype=torch.float, device=device)
    for epoch in range(settings["epochs"]):
        shuffled_order = torch.randperm(len(user_item_pairs), device=device)
        for start in range(0, len(shuffled_order), batch_size):
            batch_rows = shuffled_order[start:start + batch_size]
            predicted_ratings = model(user_item_pairs[batch_rows], stage)
            loss = F.mse_loss(predicted_ratings, true_ratings[batch_rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def rating_errors(model, user_vectors_for, test_ratings, batch_size):
    # MAE and RMSE over all test ratings, like eval_mae in the PTUPCDR run.py
    users = as_long_tensor(test_ratings["uid"].values)
    items = as_long_tensor(test_ratings["iid"].values)
    true_ratings = torch.as_tensor(test_ratings["y"].values, dtype=torch.float, device=device)

    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start:start + batch_size]
            batch_items = items[start:start + batch_size]
            mapped_user_vectors = user_vectors_for(batch_users)
            item_vectors = model.tgt_model.iid_embedding(batch_items)
            predicted_ratings = (mapped_user_vectors * item_vectors).sum(dim=1)

            errors = predicted_ratings - true_ratings[start:start + batch_size]
            absolute_error_sum += errors.abs().sum().item()
            squared_error_sum += (errors ** 2).sum().item()

    number_of_ratings = len(users)
    mean_absolute_error = absolute_error_sum / number_of_ratings
    root_mean_squared_error = math.sqrt(squared_error_sum / number_of_ratings)
    return mean_absolute_error, root_mean_squared_error


def train_mapping(mapping, train_one_epoch, user_vectors_for, model, test_ratings, batch_size, settings):
    # test after every epoch, like the PTUPCDR code does
    optimizer = torch.optim.Adam(mapping.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    epoch_rows = []
    for epoch in range(settings["epochs"]):
        train_one_epoch(optimizer)
        mean_absolute_error, root_mean_squared_error = rating_errors(model, user_vectors_for, test_ratings, batch_size)
        epoch_rows.append({"epoch": epoch + 1, "MAE": mean_absolute_error, "RMSE": root_mean_squared_error})
    return epoch_rows


def train_emcdr(runner, test_ratings, batch_size, settings):
    # EmcdrModel replaces the linear mapping in the PTUPCDR model with our mlp
    emcdr = EmcdrModel(runner)
    epoch_rows = train_mapping(emcdr.trainable_module(), emcdr.mapping_epoch, emcdr.user_vectors, runner.model,
                               test_ratings, batch_size, settings)
    for row in epoch_rows:
        row["model"] = "EMCDR-MLP"
    return epoch_rows


def train_sscdr(runner, test_ratings, batch_size, settings):
    all_epoch_rows = []
    for hops in NEIGHBOURHOOD_HOPS:
        # one model per hops so the neighbourhood vectors only get computed once
        sscdr = SscdrModel(runner)
        sscdr.hops = hops
        for unsupervised_weight in UNSUPERVISED_WEIGHTS:
            # new mapping for every setting
            sscdr.mapping = runner.build_mapping()

            def one_epoch(optimizer):
                return sscdr_mapping_epoch(runner, sscdr.mapping, optimizer, unsupervised_weight)

            epoch_rows = train_mapping(sscdr.mapping, one_epoch, sscdr.user_vectors, runner.model, test_ratings,
                                       batch_size, settings)
            for row in epoch_rows:
                row["model"] = "SSCDR"
                row["unsupervised_weight"] = unsupervised_weight
                row["neighbourhood_hops"] = hops
            all_epoch_rows.extend(epoch_rows)
    return all_epoch_rows


def best_results(result_table):
    # PTUPCDR and DMCDR code keep lowest MAE and lowest RMSE over the epochs (separately),
    # DMCDR paper picks the setting by MAE so we do that too
    setting_columns = ["model", "unsupervised_weight", "neighbourhood_hops"]
    grouped_by_setting = result_table.groupby(setting_columns, dropna=False)
    lowest_per_setting = grouped_by_setting[["MAE", "RMSE"]].min().reset_index()

    best_rows = []
    for model_name, model_rows in lowest_per_setting.groupby("model"):
        best_row_position = model_rows["MAE"].idxmin()
        best_rows.append(lowest_per_setting.loc[best_row_position])
    return pd.DataFrame(best_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["1", "2", "3"], required=True)
    parser.add_argument("--test-share", type=float, choices=list(RATIO_FOLDERS), required=True)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--data", default="amazon2014_ptupcdr")
    # defaults from the PTUPCDR entry.py
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    arguments = parser.parse_args()

    set_seed(arguments.seed)
    task_information = read_task_information(arguments.task)
    task_name = f"tgt_{task_information['tgt']}_src_{task_information['src']}"
    ratio_folder = RATIO_FOLDERS[arguments.test_share]
    task_folder = os.path.join(DATA_DIRECTORY, arguments.data, "ready", ratio_folder, task_name)

    settings = {
        "embedding_size": task_information["emb_dim"],
        "mapping": "mlp",
        "batchsize_map": task_information["batchsize_map"],
        "triplet_margin": TRIPLET_MARGIN,
        "epochs": arguments.epochs,
        "learning_rate": arguments.learning_rate,
        "weight_decay": task_information["wd"],
    }

    source_ratings = read_ratings(task_folder, "train_src.csv")
    target_ratings = read_ratings(task_folder, "train_tgt.csv")
    meta_ratings = read_ratings(task_folder, "train_meta.csv")
    test_ratings = read_ratings(task_folder, "test.csv")

    model = MFBasedModel(task_information["uid"], task_information["iid"], 2, settings["embedding_size"],
                         task_information["meta_dim"])
    model = model.to(device)
    train_matrix_factorisation(model, target_ratings, "train_tgt", task_information["batchsize_tgt"], settings)
    train_matrix_factorisation(model, source_ratings, "train_src", task_information["batchsize_src"], settings)

    # in the PTUPCDR preprocessing source items start at 0 and target items come after
    number_of_source_items = source_ratings["iid"].max() + 1
    # bridge users = overlapping users that are not test users
    bridge_users = torch.unique(as_long_tensor(meta_ratings["uid"].values))
    source_user_item_pairs = as_long_tensor(source_ratings[["uid", "iid"]].values)
    runner = PtupcdrDataRunner(model, source_user_item_pairs, bridge_users, task_information["uid"],
                               number_of_source_items, settings)

    test_batch_size = task_information["batchsize_test"]
    epoch_rows = train_emcdr(runner, test_ratings, test_batch_size, settings)
    epoch_rows += train_sscdr(runner, test_ratings, test_batch_size, settings)

    result_table = pd.DataFrame(epoch_rows)
    result_folder = os.path.join(RESULT_ROOT, "rating_reproduction", arguments.data, ratio_folder)
    os.makedirs(result_folder, exist_ok=True)
    result_path = os.path.join(result_folder, f"{task_name}__seed{arguments.seed}.csv")
    result_table.to_csv(result_path, index=False)
    print(best_results(result_table).to_string(index=False))


if __name__ == "__main__":
    main()
