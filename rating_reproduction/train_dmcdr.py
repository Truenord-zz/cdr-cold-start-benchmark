"""
Our DMCDR trained with MSE on ratings and evaluated with MAE and RMSE.
Same setup as table 2 in the DMCDR paper (PTUPCDR data and split).

The model is from cdr/models/dmcdr.py with dmcdr_loss = "mse". Only the training loop is new,
because the one in dmcdr.py adds random negatives with label 0 (for BCE).
Here the predicted user vector is scored against the real target ratings of the user instead.

Like in the ranking experiments the user and item vectors come from our MF models (here trained with MSE),
the official code uses random embeddings that are never trained.
Paper: embedding size 64, lr 0.01, batch 128 users, 10 epochs, T = 200. Those are the defaults.
Paper/official code report the lowest test MAE and RMSE over the epochs, so we do the same.
"""
import argparse
import math
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr import external_code
from cdr.config import DATA_DIRECTORY, RESULT_ROOT
from cdr.models.dmcdr import DMCDRModel
from cdr.ranking_runner import RankingRun
from rating_reproduction.train_mapping_models import (RATIO_FOLDERS, as_long_tensor, read_ratings,
                                                      read_task_information, set_seed,
                                                      train_matrix_factorisation)

external_code.add_ptupcdr()
from models import MFBasedModel

device = "cuda" if torch.cuda.is_available() else "cpu"


class DmcdrDataRunner:
    """Fake runner with the things DMCDRModel needs"""
    # copied from RankingRun so the history table is made the same way
    build_history_table = RankingRun.build_history_table
    parse_history = staticmethod(RankingRun.parse_history)
    batches = RankingRun.batches

    def __init__(self, model, task, bridge_users, number_of_users, settings):
        self.model = model
        self.task = task
        self.device = device
        self.settings = settings
        self.embedding_size = settings["embedding_size"]
        self.number_of_users = number_of_users
        self.bridge_users = bridge_users
        self.history_table = self.build_history_table()


def read_histories(task_folder, file_name):
    # 4th column is the source history (pos_seq), only uid and pos_seq are needed for the history table
    histories = pd.read_csv(os.path.join(task_folder, file_name), header=None, usecols=[0, 3])
    histories.columns = ["uid", "pos_seq"]
    return histories


def target_rows_for_users(users, target_rows, target_ratings, number_of_users):
    # same as positive_rows_for_users in dmcdr.py, but also returns the ratings
    is_row_of_these_users = torch.isin(target_rows[:, 0], users)
    row_users = target_rows[is_row_of_these_users, 0]
    row_items = target_rows[is_row_of_these_users, 1]
    row_ratings = target_ratings[is_row_of_these_users]

    position_in_batch = torch.full((number_of_users,), -1, dtype=torch.long, device=device)
    position_in_batch[users] = torch.arange(len(users), device=device)
    row_positions = position_in_batch[row_users]
    return row_positions, row_items, row_ratings


def train_one_epoch(dmcdr, runner, target_rows, target_ratings, optimizer):
    # same steps as train_one_epoch in dmcdr.py, only the scores and labels part is different
    dmcdr.train()
    for users in runner.batches(runner.bridge_users, dmcdr.users_per_batch):
        with torch.no_grad():
            clean_user_vectors = runner.model.tgt_model.uid_embedding(users)

        guidance = dmcdr.guidance_vectors(users, replace_some_with_null_token=True)
        steps = torch.randint(0, dmcdr.number_of_diffusion_steps, (len(users),), device=device)
        noisy_user_vectors = dmcdr.add_noise(clean_user_vectors, steps)
        predicted_user_vectors = dmcdr.predict_clean_user_vectors(noisy_user_vectors, guidance, steps)
        diffusion_loss = F.mse_loss(predicted_user_vectors, clean_user_vectors)

        row_positions, row_items, row_ratings = target_rows_for_users(users, target_rows, target_ratings,
                                                                      runner.number_of_users)
        row_user_vectors = predicted_user_vectors[row_positions]
        with torch.no_grad():
            # MF item vectors are frozen like in the ranking version
            row_item_vectors = runner.model.tgt_model.iid_embedding(row_items)
        predicted_ratings = (row_user_vectors * row_item_vectors).sum(dim=1)
        recommendation_loss = dmcdr.recommendation_loss(predicted_ratings, row_ratings)

        loss = recommendation_loss + dmcdr.diffusion_loss_weight * diffusion_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def rating_errors(dmcdr, runner, test_rows, true_ratings, batch_size):
    dmcdr.eval()
    with torch.no_grad():
        # the reverse process is slow, so every test user gets their vector once and then all their ratings use it
        test_users = torch.unique(test_rows[:, 0])
        user_vector_batches = []
        for start in range(0, len(test_users), dmcdr.users_per_batch):
            batch_users = test_users[start:start + dmcdr.users_per_batch]
            user_vector_batches.append(dmcdr.user_vectors(batch_users))
        test_user_vectors = torch.cat(user_vector_batches)

        position_of_user = torch.full((runner.number_of_users,), -1, dtype=torch.long, device=device)
        position_of_user[test_users] = torch.arange(len(test_users), device=device)

        absolute_error_sum = 0.0
        squared_error_sum = 0.0
        for start in range(0, len(test_rows), batch_size):
            batch_users = test_rows[start:start + batch_size, 0]
            batch_items = test_rows[start:start + batch_size, 1]
            user_vectors = test_user_vectors[position_of_user[batch_users]]
            item_vectors = runner.model.tgt_model.iid_embedding(batch_items)
            predicted_ratings = (user_vectors * item_vectors).sum(dim=1)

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
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--data", default="amazon2014_ptupcdr")
    # paper uses 64, also the transformer has 8 heads so the size has to be divisible by 8
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    arguments = parser.parse_args()

    set_seed(arguments.seed)
    task_information = read_task_information(arguments.task)
    task_name = f"tgt_{task_information['tgt']}_src_{task_information['src']}"
    ratio_folder = RATIO_FOLDERS[arguments.test_share]
    task_folder = os.path.join(DATA_DIRECTORY, arguments.data, "ready", ratio_folder, task_name)

    # rest of the dmcdr settings are the defaults in dmcdr.py (T = 200, guidance 2, 6 encoder layers)
    settings = {
        "embedding_size": arguments.embedding_size,
        "dmcdr_loss": "mse",
        "epochs": arguments.epochs,
        "learning_rate": arguments.learning_rate,
        "weight_decay": task_information["wd"],
    }

    source_ratings = read_ratings(task_folder, "train_src.csv")
    target_ratings = read_ratings(task_folder, "train_tgt.csv")
    meta_ratings = read_ratings(task_folder, "train_meta.csv")
    test_ratings = read_ratings(task_folder, "test.csv")

    # the history table wants a validation table too, PTUPCDR data has none so it is empty
    meta_histories = read_histories(task_folder, "train_meta.csv")
    test_histories = read_histories(task_folder, "test.csv")
    empty_validation = test_histories.iloc[0:0]
    task = {"train_meta": meta_histories, "validation": empty_validation, "test": test_histories}

    model = MFBasedModel(task_information["uid"], task_information["iid"], 2, settings["embedding_size"],
                         task_information["meta_dim"])
    model = model.to(device)
    train_matrix_factorisation(model, target_ratings, "train_tgt", task_information["batchsize_tgt"], settings)
    train_matrix_factorisation(model, source_ratings, "train_src", task_information["batchsize_src"], settings)

    # bridge users = overlapping users that are not test users
    bridge_users = torch.unique(as_long_tensor(meta_ratings["uid"].values))
    runner = DmcdrDataRunner(model, task, bridge_users, task_information["uid"], settings)
    dmcdr = DMCDRModel(runner)

    target_rows = as_long_tensor(meta_ratings[["uid", "iid"]].values)
    target_true_ratings = torch.as_tensor(meta_ratings["y"].values, dtype=torch.float, device=device)
    test_rows = as_long_tensor(test_ratings[["uid", "iid"]].values)
    test_true_ratings = torch.as_tensor(test_ratings["y"].values, dtype=torch.float, device=device)

    optimizer = torch.optim.Adam(dmcdr.parameters(), lr=arguments.learning_rate)
    test_batch_size = task_information["batchsize_test"]

    epoch_rows = []
    for epoch in range(arguments.epochs):
        train_one_epoch(dmcdr, runner, target_rows, target_true_ratings, optimizer)
        mean_absolute_error, root_mean_squared_error = rating_errors(dmcdr, runner, test_rows, test_true_ratings,
                                                                     test_batch_size)
        epoch_rows.append({"model": "DMCDR", "epoch": epoch + 1, "MAE": mean_absolute_error,
                           "RMSE": root_mean_squared_error})

    result_table = pd.DataFrame(epoch_rows)
    result_folder = os.path.join(RESULT_ROOT, "rating_reproduction", arguments.data, ratio_folder)
    os.makedirs(result_folder, exist_ok=True)
    result_path = os.path.join(result_folder, f"{task_name}__DMCDR__seed{arguments.seed}.csv")
    result_table.to_csv(result_path, index=False)

    lowest_mae = result_table["MAE"].min()
    lowest_rmse = result_table["RMSE"].min()
    print(f"DMCDR: lowest MAE {lowest_mae:.4f}, lowest RMSE {lowest_rmse:.4f}")


if __name__ == "__main__":
    main()
