"""Makes tasks from the old main branch layout usable with the current evaluation.

On main, cdr/full_catalogue_evaluation.py with new_items="drop" removed test items the user had already rated and
items without target training ratings, and skipped users with nothing left. The current evaluation expects
2_preprocessing.py to have done that already. This script applies the same filter to validation.csv and test.csv
and links the training files, so new models are scored on exactly the users and items the old results were.

Run from the repo root:
    python preprocessing/4_adapt_old_tasks.py --old-folder ~/cross-domain-recommender-systems/data_amazon2023_test1 --data data_amazon2023_test1
"""
import argparse
import json
import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr.config import task_directory

linked_files = ["train_src.csv", "train_tgt.csv", "train_meta.csv"]
rating_columns = ["uid", "iid", "y"]
history_columns = ["uid", "iid", "y", "pos_seq"]


def filter_split(ratings, catalogue, seen_items_per_user):
    # the same filter as new_items="drop" on main: only positive ratings on unseen catalogue items count
    is_positive = ratings["y"] == 1
    is_catalogue_item = ratings["iid"].isin(catalogue)
    was_seen = []
    for user_id, item_id in zip(ratings["uid"], ratings["iid"]):
        was_seen.append(item_id in seen_items_per_user.get(user_id, set()))
    was_seen = pd.Series(was_seen, index=ratings.index)

    is_kept_positive = is_positive & is_catalogue_item & ~was_seen
    users_with_positives_left = set(ratings.loc[is_kept_positive, "uid"])
    # negative rows of the remaining users are kept, they are not used by the evaluation
    is_kept_negative = ~is_positive & ratings["uid"].isin(users_with_positives_left)
    return ratings[is_kept_positive | is_kept_negative], users_with_positives_left


def adapt_task(old_task_folder, new_task_folder):
    os.makedirs(new_task_folder, exist_ok=True)
    for file_name in linked_files:
        link_path = os.path.join(new_task_folder, file_name)
        if not os.path.exists(link_path):
            os.symlink(os.path.abspath(os.path.join(old_task_folder, file_name)), link_path)

    target_train = pd.read_csv(os.path.join(old_task_folder, "train_tgt.csv"), header=None, names=rating_columns)
    catalogue = set(target_train.loc[target_train["y"] == 1, "iid"])
    # on main every target training rating counts as seen, positive or negative
    seen_ratings = target_train[target_train["iid"].isin(catalogue)]
    seen_items_per_user = seen_ratings.groupby("uid")["iid"].apply(set).to_dict()

    summary = {"task": os.path.basename(old_task_folder)}
    for split in ["validation", "test"]:
        ratings = pd.read_csv(os.path.join(old_task_folder, f"{split}.csv"), header=None, names=history_columns)
        kept_ratings, kept_users = filter_split(ratings, catalogue, seen_items_per_user)
        kept_ratings.to_csv(os.path.join(new_task_folder, f"{split}.csv"), header=False, index=False)

        users = pd.read_csv(os.path.join(old_task_folder, f"{split}_users.csv"))
        users[users["uid"].isin(kept_users)].to_csv(os.path.join(new_task_folder, f"{split}_users.csv"), index=False)

        summary[f"{split} users"] = len(kept_users)
        summary[f"{split} positive ratings removed"] = int((ratings["y"] == 1).sum() - (kept_ratings["y"] == 1).sum())

    with open(os.path.join(old_task_folder, "task.json")) as task_file:
        task_information = json.load(task_file)
    task_information["keep new items"] = False
    task_information["adapted from the old layout"] = True
    with open(os.path.join(new_task_folder, "task.json"), "w") as task_file:
        json.dump(task_information, task_file, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-folder", required=True)
    parser.add_argument("--data", required=True)
    arguments = parser.parse_args()

    old_folder = os.path.expanduser(arguments.old_folder)
    new_folder = task_directory(arguments.data)
    if os.path.islink(new_folder):
        raise ValueError(f"{new_folder} is a link to the old folder, remove the link first")

    for task_name in sorted(os.listdir(old_folder)):
        if not task_name.startswith("tgt_"):
            continue
        summary = adapt_task(os.path.join(old_folder, task_name), os.path.join(new_folder, task_name))
        print(summary)


if __name__ == "__main__":
    main()
