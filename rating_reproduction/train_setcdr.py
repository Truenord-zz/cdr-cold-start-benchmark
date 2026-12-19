"""
SetCDR-P and SetCDR-A trained with MSE on ratings and evaluated with MAE and RMSE.
Same setup as table 2 in the SetCDR paper, which uses the PTUPCDR split of the overlapping users.

The models are from cdr/models/, only the training loop is new because the one there adds negatives for BCE.
Paper uses Adam with lr 0.001 for 60 epochs, those are the defaults.
Paper doesnt say which epoch they report, so we keep the lowest test MAE and RMSE like the PTUPCDR code.

By default the set only has the source ratings (like in the ranking experiments).
With --set-domains both the training users also get their target history from train_tgt in the set, as in eq 3
of the paper. Test users are cold and have no rows in train_tgt, so their sets are the same in both cases.
"""
import argparse
import math
import os
import sys

import pandas as pd
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr.config import DATA_DIRECTORY, HISTORY_LENGTH, RESULT_ROOT
from cdr.models.setcdr_a import SetCDRModelA
from cdr.models.setcdr_p import SetCDRModelP
from rating_reproduction.train_mapping_models import (RATIO_FOLDERS, as_long_tensor, read_ratings,
                                                      read_task_information, set_seed)

device = "cuda" if torch.cuda.is_available() else "cpu"

SETCDR_MODELS = {"SetCDR-P": SetCDRModelP, "SetCDR-A": SetCDRModelA}


class SourceSetRunner:
    """Fake runner with the things FromRunner and build_set_tables need"""

    def __init__(self, source_ratings, target_ratings, number_of_users, number_of_items, settings):
        self.device = device
        self.settings = settings
        self.embedding_size = settings["embedding_size"]
        self.number_of_users = number_of_users
        self.number_of_items = number_of_items
        self.task = {"train_src": source_ratings, "train_tgt": target_ratings}


def train_one_epoch(setcdr, training_rows, true_ratings, optimizer, batch_size):
    setcdr.train()
    shuffled_order = torch.randperm(len(training_rows), device=device)
    for start in range(0, len(shuffled_order), batch_size):
        batch_rows = shuffled_order[start:start + batch_size]
        batch_users = training_rows[batch_rows, 0]
        batch_items = training_rows[batch_rows, 1]

        # the predicted item is in train_tgt too, so it is taken out of the user's own set
        items, ratings, domains = setcdr.set_inputs(batch_users, predicted_items=batch_items)
        predicted_ratings = setcdr.forward(items, ratings, domains, batch_items)
        loss = setcdr.loss(predicted_ratings, true_ratings[batch_rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def rating_errors(setcdr, test_rows, true_ratings, batch_size):
    setcdr.eval()
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(test_rows), batch_size):
            batch_users = test_rows[start:start + batch_size, 0]
            batch_items = test_rows[start:start + batch_size, 1]

            items, ratings, domains = setcdr.set_inputs(batch_users)
            predicted_ratings = setcdr.forward(items, ratings, domains, batch_items)

            errors = predicted_ratings - true_ratings[start:start + batch_size]
            absolute_error_sum += errors.abs().sum().item()
            squared_error_sum += (errors ** 2).sum().item()

    number_of_ratings = len(test_rows)
    mean_absolute_error = absolute_error_sum / number_of_ratings
    root_mean_squared_error = math.sqrt(squared_error_sum / number_of_ratings)
    return mean_absolute_error, root_mean_squared_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["1", "2", "3"], required=True)
    parser.add_argument("--test-share", type=float, choices=list(RATIO_FOLDERS), required=True)
    parser.add_argument("--model", choices=list(SETCDR_MODELS), required=True)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--data", default="amazon2014_ptupcdr")
    # paper tunes it between 8 and 128, we use 32 like the ranking experiments
    parser.add_argument("--embedding-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--set-domains", choices=["source", "both"], default="source")
    arguments = parser.parse_args()

    set_seed(arguments.seed)
    task_information = read_task_information(arguments.task)
    task_name = f"tgt_{task_information['tgt']}_src_{task_information['src']}"
    ratio_folder = RATIO_FOLDERS[arguments.test_share]
    task_folder = os.path.join(DATA_DIRECTORY, arguments.data, "ready", ratio_folder, task_name)

    # rest of the setcdr settings are the FromRunner defaults
    settings = {
        "embedding_size": arguments.embedding_size,
        "setcdr_loss": "mse",
        "setcdr_set_size": HISTORY_LENGTH,
        "setcdr_set_domains": arguments.set_domains,
    }

    source_ratings = read_ratings(task_folder, "train_src.csv")
    target_ratings = read_ratings(task_folder, "train_tgt.csv")
    meta_ratings = read_ratings(task_folder, "train_meta.csv")
    test_ratings = read_ratings(task_folder, "test.csv")

    runner = SourceSetRunner(source_ratings, target_ratings, task_information["uid"], task_information["iid"], settings)
    setcdr = SETCDR_MODELS[arguments.model].FromRunner(runner)
    setcdr.build_set_tables()

    # train on the overlapping users that are not test users (train_meta)
    training_rows = as_long_tensor(meta_ratings[["uid", "iid"]].values)
    training_ratings = torch.as_tensor(meta_ratings["y"].values, dtype=torch.float, device=device)
    test_rows = as_long_tensor(test_ratings[["uid", "iid"]].values)
    test_true_ratings = torch.as_tensor(test_ratings["y"].values, dtype=torch.float, device=device)

    training_batch_size = task_information["batchsize_meta"]
    test_batch_size = task_information["batchsize_test"]
    optimizer = torch.optim.Adam(setcdr.parameters(), lr=arguments.learning_rate)

    epoch_rows = []
    for epoch in range(arguments.epochs):
        train_one_epoch(setcdr, training_rows, training_ratings, optimizer, training_batch_size)
        mean_absolute_error, root_mean_squared_error = rating_errors(setcdr, test_rows, test_true_ratings,
                                                                     test_batch_size)
        epoch_rows.append({"model": arguments.model, "epoch": epoch + 1, "MAE": mean_absolute_error,
                           "RMSE": root_mean_squared_error})

    result_table = pd.DataFrame(epoch_rows)
    result_folder = os.path.join(RESULT_ROOT, "rating_reproduction", arguments.data, ratio_folder)
    os.makedirs(result_folder, exist_ok=True)
    set_suffix = "__setboth" if arguments.set_domains == "both" else ""
    result_path = os.path.join(result_folder, f"{task_name}__{arguments.model}__seed{arguments.seed}{set_suffix}.csv")
    result_table.to_csv(result_path, index=False)

    lowest_mae = result_table["MAE"].min()
    lowest_rmse = result_table["RMSE"].min()
    print(f"{arguments.model}: lowest MAE {lowest_mae:.4f}, lowest RMSE {lowest_rmse:.4f}")


if __name__ == "__main__":
    main()
