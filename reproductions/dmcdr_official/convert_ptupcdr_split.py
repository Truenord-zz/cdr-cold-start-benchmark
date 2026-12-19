"""
Writes PTUPCDR's split in the format of the official DMCDR code, so DMCDR runs on the same
train and test users as the other reproductions.

PTUPCDR has one row per target rating (train_meta.csv, test.csv).
DMCDR has one row per user (train_users.csv, test_users.csv) with:
uid, source items, their ratings, target items, their ratings.
The source items are PTUPCDR's pos_seq, which is the same rule as DMCDR (rating > 3).

Usage:
    python convert_ptupcdr_split.py --ptupcdr-ready <PTUPCDR data/ready> --output-ready <DMCDR data/ready>
"""
import argparse
import os

import pandas as pd

RATIO_FOLDERS = ["_8_2", "_5_5", "_2_8"]
TASK_FOLDERS = ["tgt_CDs_and_Vinyl_src_Movies_and_TV", "tgt_Movies_and_TV_src_Books", "tgt_CDs_and_Vinyl_src_Books"]
# PTUPCDR file -> DMCDR file
FILE_NAMES = [("train_meta.csv", "train_users.csv"), ("test.csv", "test_users.csv")]


def parse_item_list(pos_seq):
    text = pos_seq.strip("[]")
    if text == "":
        return []
    return [int(item) for item in text.split(", ")]


def convert_file(source_ratings, input_path, output_path):
    target_rows = pd.read_csv(input_path, header=None, names=["uid", "iid", "y", "pos_seq"])
    users = target_rows["uid"].unique()

    # DMCDR's file has the rating next to each source item
    source_ratings_of_users = source_ratings[source_ratings["uid"].isin(users)]
    user_item_pairs = zip(source_ratings_of_users["uid"], source_ratings_of_users["iid"])
    source_rating_lookup = dict(zip(user_item_pairs, source_ratings_of_users["y"]))

    output_rows = []
    for user_id, user_rows in target_rows.groupby("uid", sort=False):
        source_items = parse_item_list(user_rows["pos_seq"].iloc[0])
        source_item_ratings = [source_rating_lookup[(user_id, item)] for item in source_items]
        target_items = user_rows["iid"].tolist()
        target_ratings = user_rows["y"].tolist()
        output_rows.append([user_id, source_items, source_item_ratings, target_items, target_ratings])

    pd.DataFrame(output_rows).to_csv(output_path, header=None, index=False)
    return len(output_rows), len(target_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptupcdr-ready", required=True)
    parser.add_argument("--output-ready", required=True)
    arguments = parser.parse_args()

    for ratio_folder in RATIO_FOLDERS:
        for task_folder in TASK_FOLDERS:
            input_folder = os.path.join(arguments.ptupcdr_ready, ratio_folder, task_folder)
            output_folder = os.path.join(arguments.output_ready, ratio_folder, task_folder)
            os.makedirs(output_folder, exist_ok=True)

            source_ratings_path = os.path.join(input_folder, "train_src.csv")
            source_ratings = pd.read_csv(source_ratings_path, header=None, names=["uid", "iid", "y"])

            for input_name, output_name in FILE_NAMES:
                input_path = os.path.join(input_folder, input_name)
                output_path = os.path.join(output_folder, output_name)
                number_of_users, number_of_ratings = convert_file(source_ratings, input_path, output_path)
                print(f"{ratio_folder} {task_folder} {output_name}: {number_of_users} users, "
                      f"{number_of_ratings} target ratings")


if __name__ == "__main__":
    main()
