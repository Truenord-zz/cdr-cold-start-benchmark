"""
Essential file that makes PTUPCDR files into same format as 2_preprocessing.py 
It makes the Amazon 2014 tasks work with my runners.

Run from the repo root:
    python preprocessing/3_convert_ptupcdr_2014.py --ratio-folder _8_2
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr.config import DATA_DIRECTORY, task_directory

PTUPCDR_READY_DIRECTORY = os.path.join(DATA_DIRECTORY, "amazon2014_ptupcdr", "ready")

# TMCDR scenario 3 and 4, which are PTUPCDR task 1 and 2
task_names = ["tgt_CDs_and_Vinyl_src_Movies_and_TV", "tgt_Movies_and_TV_src_Books"]
seed = 747
validation_share = 0.1
chunk_size = 500_000

rating_columns = ["uid", "iid", "y"]
history_columns = ["uid", "iid", "y", "pos_seq"]

def read_table(path, columns):
    table = pd.read_csv(path, header=None, names=columns)
    table["y"] = 1
    return table

def write_table(table, path, append=False):
    mode = "a" if append else "w"
    table.to_csv(path, header=False, index=False, mode=mode)

def label_cold_users(ratings, source_train):
    # every validation and test user is cold, they have no target training ratings
    source_count_per_user = source_train.groupby("uid").size()
    users = pd.DataFrame({"uid": ratings["uid"].unique()})
    users["source_train_count"] = users["uid"].map(source_count_per_user).fillna(0).astype(int)
    users["target_train_count"] = 0
    users["segment"] = "cold"
    users["has_source"] = users["source_train_count"] > 0
    return users

def keep_catalogue_items(ratings, catalogue):
    # the std setting
    # like 2_preprocessing.py without --keep-new-items: ratings on items without target training ratings are dropped
    kept_ratings = ratings[ratings["iid"].isin(catalogue)]
    dropped_rating_count = len(ratings) - len(kept_ratings)
    return kept_ratings, dropped_rating_count

def convert_task(input_folder, output_folder, task_name):
    os.makedirs(output_folder, exist_ok=True)
    random_generator = np.random.default_rng(seed)

    source_train = read_table(os.path.join(input_folder, "train_src.csv"), rating_columns)
    target_train = read_table(os.path.join(input_folder, "train_tgt.csv"), rating_columns)

    # the overlap users are the users in train_meta
    meta_path = os.path.join(input_folder, "train_meta.csv") 
    meta_user_ids = pd.read_csv(meta_path, header=None, usecols=[0])[0]
    bridge_users = np.sort(meta_user_ids.unique())
    validation_user_count = int(round(validation_share * len(bridge_users)))
    validation_users = set(random_generator.choice(bridge_users, size=validation_user_count, replace=False))

    target_train = target_train[~target_train["uid"].isin(validation_users)]
    catalogue = set(target_train["iid"])

    # train_meta is streamed because it is enormous
    validation_chunks = []
    meta_output_path = os.path.join(output_folder, "train_meta.csv")
    first_chunk = True
    for chunk in pd.read_csv(meta_path, header=None, names=history_columns, chunksize=chunk_size):
        chunk["y"] = 1
        is_validation_row = chunk["uid"].isin(validation_users)
        validation_chunks.append(chunk[is_validation_row])
        write_table(chunk[~is_validation_row], meta_output_path, append=not first_chunk)
        first_chunk = False

    validation = pd.concat(validation_chunks, ignore_index=True)
    validation, dropped_validation_ratings = keep_catalogue_items(validation, catalogue)
    test = read_table(os.path.join(input_folder, "test.csv"), history_columns)
    test, dropped_test_ratings = keep_catalogue_items(test, catalogue)

    # build the files
    write_table(source_train, os.path.join(output_folder, "train_src.csv"))
    write_table(target_train, os.path.join(output_folder, "train_tgt.csv"))
    write_table(validation, os.path.join(output_folder, "validation.csv"))
    write_table(test, os.path.join(output_folder, "test.csv"))
    label_cold_users(validation, source_train).to_csv(os.path.join(output_folder, "validation_users.csv"), index=False)
    label_cold_users(test, source_train).to_csv(os.path.join(output_folder, "test_users.csv"), index=False)

    target_name, source_name = task_name.removeprefix("tgt_").split("_src_")
    largest_user_id = max(source_train["uid"].max(), target_train["uid"].max(), test["uid"].max(), validation["uid"].max())
    number_of_source_items = int(source_train["iid"].max()) + 1
    largest_target_item = max(target_train["iid"].max(), test["iid"].max(), validation["iid"].max())
    task_information = {
        "source": source_name,
        "target": target_name,
        "origin": "PTUPCDR ready folder, random cold test users",
        "validation share of bridge users": validation_share,
        "seed": seed,
        "positive threshold": None,
        "only users with source": True,
        "keep new items": False,
        "uid": int(largest_user_id) + 1,
        "iid": int(largest_target_item) + 1,
        "source items": number_of_source_items,
    }
    with open(os.path.join(output_folder, "task.json"), "w") as task_file:
        json.dump(task_information, task_file, indent=2)

    return {
        "task": task_name,
        "bridge users": len(bridge_users) - validation_user_count,
        "validation users": validation["uid"].nunique(),
        "test users": test["uid"].nunique(),
        "target items": len(catalogue),
        "dropped validation ratings": dropped_validation_ratings,
        "dropped test ratings": dropped_test_ratings,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratio-folder", default="_8_2", help="_8_2 is beta 20 percent, as in TMCDR")
    parser.add_argument("--tasks", nargs="+", default=task_names)
    arguments = parser.parse_args()

    output_root = task_directory("data_amazon2014_ptupcdr" + arguments.ratio_folder)
    summary_rows = []
    for task_name in arguments.tasks:
        input_folder = os.path.join(PTUPCDR_READY_DIRECTORY, arguments.ratio_folder, task_name)
        summary_row = convert_task(input_folder, os.path.join(output_root, task_name), task_name)
        print(summary_row)
        summary_rows.append(summary_row)
    pd.DataFrame(summary_rows).to_csv(os.path.join(output_root, "split_summary.csv"), index=False)

if __name__ == "__main__":
    main()