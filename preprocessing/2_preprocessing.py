"""Turns the raw Amazon 2023 files into the task folders.
A lot of the file only supports smaller local runs, such as sampling users and running the five core filter again."""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr.config import HISTORY_LENGTH, RAW_AMAZON_DIRECTORY, task_directory

AMAZON_DIRECTORY = RAW_AMAZON_DIRECTORY
OUTPUT_DIRECTORY = task_directory("data_amazon2023")


# configuration
data_end = "2023-01-01"
train_years = 10
validation_months = 1
test_months = 1
minimum_interactions = 5 # used to determine if user is sparse or warm
seed = 747
chunk_size = 2_000_000 # memory, its a gpu setting for loading csv files not crashing on clusters
positive_threshold = 3

only_users_with_source = True # do we filter away users in val and test that is not in training
keep_new_items = False # do we keep items not in train but in test for eval
zero_core = False # only for experiement

domain_pairs = [
    ("Clothing_Shoes_and_Jewelry", "Electronics", None),
    ("Clothing_Shoes_and_Jewelry", "Home_and_Kitchen", None),
    ("Electronics", "Home_and_Kitchen", None),
    ]

def category_path(category):
    return os.path.join(AMAZON_DIRECTORY, f"{category}.csv")

# for running local experiements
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

def five_core(ratings):
    # five core filter as done in mcauley lab
    while True:
        user_counts = ratings.groupby("user_id")["user_id"].transform("size")
        item_counts = ratings.groupby("parent_asin")["parent_asin"].transform("size")
        keep = (user_counts >= minimum_interactions) & (item_counts >= minimum_interactions)
        if keep.all():
            return ratings
        ratings = ratings[keep]
# disregard above

def load_category(category, users_to_keep):
    kept_chunks = []
    columns = ["user_id", "parent_asin", "rating", "timestamp"]
    for chunk in pd.read_csv(category_path(category), usecols=columns, chunksize=chunk_size):
        if users_to_keep is not None:
            chunk = chunk[chunk["user_id"].isin(users_to_keep)]
        kept_chunks.append(chunk)
    return pd.concat(kept_chunks)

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

def step_statistics(task, step, ratings, user_column, item_column, is_positive):
    positive_ratings = ratings[is_positive.values == 1]
    number_of_users = ratings[user_column].nunique()
    number_of_users_with_positive = positive_ratings[user_column].nunique()
    number_of_items = ratings[item_column].nunique()
    number_of_ratings = len(ratings)
    number_of_positive_ratings = len(positive_ratings)
    return {
        "task": task,
        "step": step,
        "users": number_of_users,
        "users with positive": number_of_users_with_positive,
        "items": number_of_items,
        "ratings": number_of_ratings,
        "positive ratings": number_of_positive_ratings,
    }

def raw_step_statistics(category, step, ratings):
    is_positive = binary_label(ratings["rating"])
    return step_statistics(readable(category), step, ratings, "user_id", "parent_asin", is_positive)

def mapped_step_statistics(task, step, ratings):
    return step_statistics(task, step, ratings, "uid", "iid", ratings["y"])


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
    return source_history.map(lambda items: str(items[-HISTORY_LENGTH:]))

def with_source_history(ratings, source_history):
    ratings = ratings.copy()
    ratings["pos_seq"] = ratings["uid"].map(source_history).fillna("[]")
    return ratings[["uid", "iid", "y", "pos_seq"]]


def ratings_that_count(ratings, target_train):
    """
    the method that applies all the preprocessing steps
    removing ratings that users saw in training
    removing items only in test or val set
    removing users with nothing left after these steps
    """
    catalogue_items = set(positives(target_train)["iid"])
    rated_in_train = target_train[["uid", "iid"]].drop_duplicates()
    rated_in_train = rated_in_train[rated_in_train["iid"].isin(catalogue_items)]
    rated_in_train = rated_in_train.assign(rated_in_train=True)

    marked = ratings.merge(rated_in_train, on=["uid", "iid"], how="left")
    is_rated_in_train = marked["rated_in_train"].fillna(False).astype(bool).values
    is_new_item = ~ratings["iid"].isin(catalogue_items).values

    counts = {
        "positive ratings on items rated in train": int((is_rated_in_train & (ratings["y"].values == 1)).sum()),
        "positive ratings on new items": int((is_new_item & ~is_rated_in_train & (ratings["y"].values == 1)).sum()),
    }

    keep = ~is_rated_in_train
    ratings_after_each_removal = {"remove items rated in train": ratings[keep]}
    if not keep_new_items:
        keep = keep & ~is_new_item
        ratings_after_each_removal["remove new items"] = ratings[keep]
    kept_ratings = ratings[keep]

    users_before = set(positives(ratings)["uid"])
    users_with_positives_left = set(positives(kept_ratings)["uid"])
    counts["users with nothing left"] = len(users_before - users_with_positives_left)
    kept_ratings = kept_ratings[kept_ratings["uid"].isin(users_with_positives_left)]
    ratings_after_each_removal["remove users with nothing left"] = kept_ratings
    return kept_ratings, counts, ratings_after_each_removal

def readable(category):
    return category.replace("_", " ")

def summary_row(source_category, target_category, task_information, target_train, target_test, bridge_users, test_users, kept_test_users, removed_counts):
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
        "test users removed: no source": removed_counts["users without source"],
        "test ratings removed: item rated in train": removed_counts["positive ratings on items rated in train"],
        "test ratings removed: new item": removed_counts["positive ratings on new items"],
        "test users removed: nothing left": removed_counts["users with nothing left"],
        "kept test users": len(kept_test_users),
    }

# trim this long method, coould easily be a whole class 
def make_task(source_category, target_category, source_ratings, target_ratings, start, train_end, validation_end, end):
    task_name = f"{readable(source_category)} to {readable(target_category)}"
    step_rows = []
    source, target = map_ids(source_ratings, target_ratings)
    source_train, _, _ = split_by_cut(source, train_end, validation_end)
    target_train, target_validation, target_test = split_by_cut(target, train_end, validation_end)
    step_rows.append(mapped_step_statistics(task_name, "source train", source_train))
    step_rows.append(mapped_step_statistics(task_name, "target train", target_train))
    step_rows.append(mapped_step_statistics(task_name, "validation: split", target_validation))
    step_rows.append(mapped_step_statistics(task_name, "test: split", target_test))

    source_users = set(positives(source_train)["uid"])
    bridge_users = source_users & set(positives(target_train)["uid"])
    train_meta = target_train[target_train["uid"].isin(bridge_users)]

    all_test_users = label_users(positives(target_test), source_train, target_train)
    test_users_before_filters = set(positives(target_test)["uid"])
    if only_users_with_source:
        target_validation = target_validation[target_validation["uid"].isin(source_users)]
        target_test = target_test[target_test["uid"].isin(source_users)]
        step_rows.append(mapped_step_statistics(task_name, "test: only users with source", target_test))
    users_without_source = len(test_users_before_filters - set(positives(target_test)["uid"]))

    # the summary describes the test month before the ratings that can not be ranked are removed
    target_test_with_all_items = target_test
    target_validation, _, _ = ratings_that_count(target_validation, target_train)
    target_test, removed_counts, test_after_each_removal = ratings_that_count(target_test, target_train)
    for removal, ratings_left in test_after_each_removal.items():
        step_rows.append(mapped_step_statistics(task_name, f"test: {removal}", ratings_left))
    step_rows.append(mapped_step_statistics(task_name, "validation: all filters", target_validation))
    removed_counts["users without source"] = users_without_source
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
        "only users with source": only_users_with_source,
        "keep new items": keep_new_items,
        "uid": pd.concat([source["uid"], target["uid"]]).nunique(),
        "iid": number_of_source_items + target["iid"].nunique(),
        "source items": number_of_source_items,
    }
    with open(os.path.join(folder, "task.json"), "w") as task_file:
        json.dump(task_information, task_file, indent=2)

    task_summary = summary_row(source_category, target_category, task_information, target_train, target_test_with_all_items, bridge_users, all_test_users, test_users, removed_counts)
    return task_summary, step_rows

# produces several csv files we need for tables in thesis
# pre processing effectiveness and dataset statistics
def main():
    summary_rows = []
    step_rows = []
    start, train_end, validation_end, end = window_cuts()

    for first_category, second_category, number_of_users in domain_pairs:
        users_to_keep = None
        if number_of_users is not None:
            users_to_keep = sample_users(first_category, second_category, number_of_users)

        first_ratings = load_category(first_category, users_to_keep)
        second_ratings = load_category(second_category, users_to_keep)
        file_name = "0-core file" if zero_core else "5-core file"
        step_rows.append(raw_step_statistics(first_category, file_name, first_ratings))
        step_rows.append(raw_step_statistics(second_category, file_name, second_ratings))

        first_ratings = inside_window(first_ratings, start, end)
        second_ratings = inside_window(second_ratings, start, end)
        step_rows.append(raw_step_statistics(first_category, "time window", first_ratings))
        step_rows.append(raw_step_statistics(second_category, "time window", second_ratings))

        if number_of_users is not None or zero_core:
            first_ratings = five_core(first_ratings)
            second_ratings = five_core(second_ratings)
            step_rows.append(raw_step_statistics(first_category, "5-core inside window", first_ratings))
            step_rows.append(raw_step_statistics(second_category, "5-core inside window", second_ratings))

        for source_category, target_category, source_ratings, target_ratings in [
            (first_category, second_category, first_ratings, second_ratings),
            (second_category, first_category, second_ratings, first_ratings),
        ]:
            task_summary, task_step_rows = make_task(source_category, target_category, source_ratings, target_ratings, start, train_end, validation_end, end)
            summary_rows.append(task_summary)
            step_rows.extend(task_step_rows)

    split_summary = pd.DataFrame(summary_rows).set_index("task")
    split_summary.to_csv(os.path.join(OUTPUT_DIRECTORY, "split_summary.csv"))

    # each category are atleast in two pairs, so each tasks rows before the tasks appear twice
    preprocessing_steps = pd.DataFrame(step_rows).drop_duplicates()
    preprocessing_steps.to_csv(os.path.join(OUTPUT_DIRECTORY, "preprocessing_steps.csv"), index=False)
    print(preprocessing_steps.to_string(index=False))
    return split_summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-months", type=int, default=1)
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--keep-users-without-source", action="store_true")
    parser.add_argument("--keep-new-items", action="store_true")
    parser.add_argument("--zero-core", action="store_true")
    arguments = parser.parse_args()
    test_months = arguments.test_months
    train_years = arguments.years
    only_users_with_source = not arguments.keep_users_without_source
    keep_new_items = arguments.keep_new_items
    zero_core = arguments.zero_core
    if zero_core:
        AMAZON_DIRECTORY = RAW_AMAZON_DIRECTORY + "_0core"
    # DATA SET NAMING
    data_name = f"data_amazon2023_test{test_months}"
    if train_years != 10:
        data_name = f"data_amazon2023_{train_years}y_test{test_months}"
    if arguments.keep_users_without_source:
        data_name = data_name + "_all_users"
    if arguments.keep_new_items:
        data_name = data_name + "_new_items"
    if zero_core: # not relevant
        data_name = data_name + "_0core"
    OUTPUT_DIRECTORY = task_directory(data_name)
    print(main().to_string())
