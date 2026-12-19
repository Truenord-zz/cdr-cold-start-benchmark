"""The first preprocessing of the project, from the old repo (main, commit 2eff0b5).
The 10 year tasks that every Amazon 2023 number is made on were made with this file and then filtered
with preprocessing/4_adapt_old_tasks.py. Only the two folders at the top are changed, so it reads data/raw/amazon2023
and writes to data/legacy/.
"""
import json
import os

import numpy as np
import pandas as pd

import argparse

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AMAZON_DIRECTORY = os.path.join(REPO_ROOT, "data", "raw", "amazon2023")
OUTPUT_DIRECTORY = os.path.join(REPO_ROOT, "data", "legacy", "data_amazon2023")

data_end = "2023-01-01"
train_years = 10
validation_months = 1
test_months = 1
minimum_interactions = 5 # sample settings 
history_length = 20
seed = 747
chunk_size = 2_000_000 # memory, loading into gpu but actually maybe on cluster it does not matter?
positive_threshold = 3

only_users_with_source = True

# none is keeping all users, can be exhcnaged with number for random sampling of dataset, useful for local runs
domain_pairs = [
    ("Clothing_Shoes_and_Jewelry", "Electronics", None),
    ("Clothing_Shoes_and_Jewelry", "Home_and_Kitchen", None),
    ("Electronics", "Home_and_Kitchen", None),
    ]


def category_path(category):
    return os.path.join(AMAZON_DIRECTORY, f"{category}.csv")

def read_user_ids(category):
    user_ids = set()
    for chunk in pd.read_csv(category_path(category), usecols=["user_id"], chunksize=chunk_size):
        user_ids.update(chunk["user_id"])
    return user_ids

def sample_users(first_category, second_category, number_of_users):
    all_user_ids = sorted(read_user_ids(first_category) | read_user_ids(second_category))
    random_generator = np.random.default_rng(seed)
    sampled_user_ids = random_generator.choice(all_user_ids, size=number_of_users, replace=False)
    return set(sampled_user_ids)

def load_category(category, users_to_keep):
    kept_chunks = []
    columns = ["user_id", "parent_asin", "rating", "timestamp"]
    for chunk in pd.read_csv(category_path(category), usecols=columns, chunksize=chunk_size):
        if users_to_keep is not None:
            chunk = chunk[chunk["user_id"].isin(users_to_keep)]
        kept_chunks.append(chunk)
    return pd.concat(kept_chunks)

def five_core(ratings):
    # drop users and items with less than 5 ratings
    while True:
        user_counts = ratings.groupby("user_id")["user_id"].transform("size")
        item_counts = ratings.groupby("parent_asin")["parent_asin"].transform("size")
        keep = (user_counts >= minimum_interactions) & (item_counts >= minimum_interactions)
        if keep.all():
            return ratings
        ratings = ratings[keep]


def milliseconds(date):
    return int(date.timestamp() * 1000)

def window_cuts():
    end = pd.Timestamp(data_end)
    validation_end = end - pd.DateOffset(months=test_months)
    train_end = validation_end - pd.DateOffset(months=validation_months)
    start = train_end - pd.DateOffset(years=train_years)
    return milliseconds(start), milliseconds(train_end), milliseconds(validation_end), milliseconds(end)

def inside_window(ratings, start, end):
    in_window = (ratings["timestamp"] >= start) & (ratings["timestamp"] < end)
    return ratings[in_window]

def split_by_cut(ratings, train_end, validation_end):
    train = ratings[ratings["timestamp"] < train_end]
    validation = ratings[(ratings["timestamp"] >= train_end) & (ratings["timestamp"] < validation_end)]
    test = ratings[ratings["timestamp"] >= validation_end]
    return train, validation, test


def binary_label(ratings):
    is_positive = ratings >= positive_threshold
    return is_positive.astype(int)

def positives(ratings):
    return ratings[ratings["y"] == 1]

def ratings_counted_for_segments(ratings):
    return positives(ratings)

def map_ids(source_ratings, target_ratings):
    user_ids = sorted(set(source_ratings["user_id"]) | set(target_ratings["user_id"]))
    source_item_ids = sorted(set(source_ratings["parent_asin"]))
    target_item_ids = sorted(set(target_ratings["parent_asin"]))

    user_map = {user_id: index for index, user_id in enumerate(user_ids)}
    source_item_map = {item_id: index for index, item_id in enumerate(source_item_ids)}
    target_item_map = {item_id: len(source_item_ids) + index for index, item_id in enumerate(target_item_ids)}

    source = pd.DataFrame({
        "uid": source_ratings["user_id"].map(user_map),
        "iid": source_ratings["parent_asin"].map(source_item_map),
        "y": binary_label(source_ratings["rating"]),
        "timestamp": source_ratings["timestamp"],
    })
    target = pd.DataFrame({
        "uid": target_ratings["user_id"].map(user_map),
        "iid": target_ratings["parent_asin"].map(target_item_map),
        "y": binary_label(target_ratings["rating"]),
        "timestamp": target_ratings["timestamp"],
    })
    return source, target

def segment_of(target_train_count):
    if target_train_count == 0:
        return "cold"
    if target_train_count < minimum_interactions:
        return "sparse"
    return "warm"

def label_users(ratings, source_train, target_train):
    counted_source_train = ratings_counted_for_segments(source_train)
    counted_target_train = ratings_counted_for_segments(target_train)
    users = pd.DataFrame({"uid": ratings["uid"].unique()})
    users["source_train_count"] = users["uid"].map(counted_source_train.groupby("uid").size()).fillna(0).astype(int)
    users["target_train_count"] = users["uid"].map(counted_target_train.groupby("uid").size()).fillna(0).astype(int)
    users["segment"] = users["target_train_count"].map(segment_of)
    users["has_source"] = users["source_train_count"] > 0
    return users

def recent_source_items(source_train):
    source_history = source_train.sort_values("timestamp").groupby("uid")["iid"].apply(list)
    return source_history.map(lambda items: str(items[-history_length:]))

def with_source_history(ratings, source_history):
    ratings = ratings.copy()
    ratings["pos_seq"] = ratings["uid"].map(source_history).fillna("[]")
    return ratings[["uid", "iid", "y", "pos_seq"]]


def readable(category):
    return category.replace("_", " ")

def summary_row(source_category, target_category, task_information, target_train, target_test, bridge_users, test_users, kept_test_users):
    seen_items = set(target_train["iid"])
    is_cold = test_users["segment"] == "cold"
    is_sparse = test_users["segment"] == "sparse"
    is_warm = test_users["segment"] == "warm"

    return {
        "task": f"{readable(source_category)} to {readable(target_category)}",
        "train end": task_information["train end"],
        "validation end": task_information["validation end"],
        "users": task_information["uid"],
        "target items": task_information["iid"] - task_information["source items"],
        "target train ratings": len(target_train),
        "target train positive %": round(100 * target_train["y"].mean(), 1),
        "target test ratings": len(target_test),
        "test ratings with seen item %": round(100 * target_test["iid"].isin(seen_items).mean(), 1),
        "mapping users": len(bridge_users),
        "cold test users": is_cold.sum(),
        "cold with source": (is_cold & test_users["has_source"]).sum(),
        "sparse test users": is_sparse.sum(),
        "sparse with source": (is_sparse & test_users["has_source"]).sum(),
        "warm test users": is_warm.sum(),
        "kept test users": len(kept_test_users),
    }

def make_task(source_category, target_category, source_ratings, target_ratings, start, train_end, validation_end, end):
    source, target = map_ids(source_ratings, target_ratings)
    source_train, _, _ = split_by_cut(source, train_end, validation_end)
    target_train, target_validation, target_test = split_by_cut(target, train_end, validation_end)

    source_users = set(positives(source_train)["uid"])
    bridge_users = source_users & set(positives(target_train)["uid"])
    train_meta = target_train[target_train["uid"].isin(bridge_users)]

    all_test_users = label_users(positives(target_test), source_train, target_train)
    if only_users_with_source:
        target_validation = target_validation[target_validation["uid"].isin(source_users)]
        target_test = target_test[target_test["uid"].isin(source_users)]
    test_users = label_users(positives(target_test), source_train, target_train)
    source_history = recent_source_items(positives(source_train))

    files = {
        "train_src.csv": source_train[["uid", "iid", "y"]],
        "train_tgt.csv": target_train[["uid", "iid", "y"]],
        "train_meta.csv": with_source_history(train_meta, source_history),
        "validation.csv": with_source_history(target_validation, source_history),
        "test.csv": with_source_history(target_test, source_history),
    }
    folder = os.path.join(OUTPUT_DIRECTORY, f"tgt_{target_category}_src_{source_category}")
    os.makedirs(folder, exist_ok=True)
    for file_name, table in files.items():
        table.to_csv(os.path.join(folder, file_name), header=False, index=False)

    label_users(positives(target_validation), source_train, target_train).to_csv(os.path.join(folder, "validation_users.csv"), index=False)
    test_users.to_csv(os.path.join(folder, "test_users.csv"), index=False)

    number_of_source_items = source["iid"].nunique()
    task_information = {
        "source": source_category,
        "target": target_category,
        "data start": str(pd.to_datetime(start, unit="ms").date()),
        "train end": str(pd.to_datetime(train_end, unit="ms").date()),
        "validation end": str(pd.to_datetime(validation_end, unit="ms").date()),
        "data end": str(pd.to_datetime(end, unit="ms").date()),
        "train end timestamp": train_end,
        "validation end timestamp": validation_end,
        "positive threshold": positive_threshold,
        "uid": pd.concat([source["uid"], target["uid"]]).nunique(),
        "iid": number_of_source_items + target["iid"].nunique(),
        "source items": number_of_source_items,
    }
    with open(os.path.join(folder, "task.json"), "w") as task_file:
        json.dump(task_information, task_file, indent=2)

    return summary_row(source_category, target_category, task_information, target_train, target_test, bridge_users, all_test_users, test_users)


def main():
    summary_rows = []
    start, train_end, validation_end, end = window_cuts()

    for first_category, second_category, number_of_users in domain_pairs:
        users_to_keep = None
        if number_of_users is not None:
            users_to_keep = sample_users(first_category, second_category, number_of_users)

        first_ratings = inside_window(load_category(first_category, users_to_keep), start, end)
        second_ratings = inside_window(load_category(second_category, users_to_keep), start, end)
        if number_of_users is not None:
            first_ratings = five_core(first_ratings)
            second_ratings = five_core(second_ratings)

        summary_rows.append(make_task(first_category, second_category, first_ratings, second_ratings, start, train_end, validation_end, end))
        summary_rows.append(make_task(second_category, first_category, second_ratings, first_ratings, start, train_end, validation_end, end))

    split_summary = pd.DataFrame(summary_rows).set_index("task")
    split_summary.to_csv(os.path.join(OUTPUT_DIRECTORY, "split_summary.csv"))
    return split_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-months", type=int, default=1)
    parser.add_argument("--years", type=int, default=10)
    arguments = parser.parse_args()
    test_months = arguments.test_months
    train_years = arguments.years
    data_name = f"data_amazon2023_test{test_months}"
    if train_years != 10:
        data_name = f"data_amazon2023_{train_years}y_test{test_months}"
    OUTPUT_DIRECTORY = os.path.join(REPO_ROOT, "data", "legacy", data_name)
    print(main().to_string())
