"""
shuffle test items to see if single domain actually can predict cold users especially since lightgcn got very nice scores(it learns pop).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import result_directory, task_directory
from cdr.evaluation import evaluation_set, load_task

number_of_shuffles = 5
top_k = 10
POSITION_DISCOUNTS = 1 / np.maximum(1, np.log2(np.arange(1, top_k + 1)))

def ndcg_from_top_items(top_items, relevant_items):
    discounted_hits = 0.0
    for position, item_id in enumerate(top_items):
        if item_id in relevant_items:
            discounted_hits += POSITION_DISCOUNTS[position]
    number_in_ideal_list = min(len(relevant_items), top_k)
    ideal_discounted_hits = POSITION_DISCOUNTS[:number_in_ideal_list].sum()
    return discounted_hits / ideal_discounted_hits

def segment_per_user(test):
    users = test["users"]
    return dict(zip(users["uid"], users["segment"]))

def shuffled_relevant_items(test, segments, seed):
    # numpy rand
    generator = np.random.default_rng(seed)
    relevant_items_per_user = test["relevant_items_per_user"]
    shuffled_items_per_user = {}
    items_moved = 0
    items_dropped = 0

    for segment in sorted(set(segments.values())):
        user_ids = sorted(user_id for user_id in relevant_items_per_user if segments.get(user_id) == segment)
        baskets = [relevant_items_per_user[user_id] for user_id in user_ids]
        new_order = generator.permutation(len(user_ids))

        for user_id, basket_index in zip(user_ids, new_order):
            basket = baskets[basket_index]
            # ikke vis sete items
            seen_items = test["seen_items_per_user"].get(user_id, set())
            kept_items = basket - seen_items
            items_moved += len(basket)
            items_dropped += len(basket) - len(kept_items)
            if len(kept_items) > 0:
                shuffled_items_per_user[user_id] = kept_items

    return shuffled_items_per_user, items_dropped / items_moved

def result_files(result_folder, task_name):
    paths = []
    for folder in [result_folder, os.path.join(result_folder, "embedding32")]:
        for path in sorted(glob.glob(os.path.join(folder, f"{task_name}__*.csv"))):
            if len(os.path.basename(path).split("__")) == 4:
                paths.append(path)
    return paths

#måske lav en metode og træk ud i cdr pakken? todo
def mean_ndcg_per_segment(top_items_per_user, relevant_items_per_user, segments):
    scores_per_segment = {}
    for user_id, relevant_items in relevant_items_per_user.items():
        if user_id not in top_items_per_user:
            continue
        score = ndcg_from_top_items(top_items_per_user[user_id], relevant_items)
        for segment in [segments[user_id], "all"]:
            scores_per_segment.setdefault(segment, []).append(score)

    means = {}
    for segment, scores in scores_per_segment.items():
        means[segment] = np.mean(scores)
    return means

def run_task(data_name, task_name):
    result_folder = result_directory(data_name)
    output_directory = os.path.join(result_folder, "permutation")
    os.makedirs(output_directory, exist_ok=True)

    task = load_task(os.path.join(task_directory(data_name), task_name))
    test = evaluation_set(task, "test")
    segments = segment_per_user(test)

    shuffles = []
    for shuffle_seed in range(number_of_shuffles):
        shuffles.append(shuffled_relevant_items(test, segments, shuffle_seed))

    rows = []
    for path in result_files(result_folder, task_name):
        _, model_name, domains, seed = os.path.basename(path)[:-4].split("__")
        per_user_metrics = pd.read_csv(path, usecols=["uid", "NDCG@10", "top_items"])
        top_items_per_user = {}
        for user_id, top_items_text in zip(per_user_metrics["uid"], per_user_metrics["top_items"]):
            top_items_per_user[user_id] = [int(item_id) for item_id in top_items_text.split()]

        real_means = mean_ndcg_per_segment(top_items_per_user, test["relevant_items_per_user"], segments)
        shuffled_means_per_shuffle = []
        for shuffled_items_per_user, _ in shuffles:
            shuffled_means_per_shuffle.append(mean_ndcg_per_segment(top_items_per_user, shuffled_items_per_user, segments))

        for segment, real_mean in real_means.items():
            shuffled_values = [shuffled_means[segment] for shuffled_means in shuffled_means_per_shuffle]
            rows.append({
                "task": task_name,
                "model": model_name,
                "domains": domains,
                "seed": seed,
                "segment": segment,
                "real NDCG@10": real_mean,
                "shuffled NDCG@10": np.mean(shuffled_values),
                "shuffled sd": np.std(shuffled_values, ddof=1),
                "shuffled share of real": np.mean(shuffled_values) / real_mean if real_mean > 0 else np.nan,
            })
        print(f"{model_name} {domains} {seed} done")

    summary = pd.DataFrame(rows)
    summary["test items dropped by shuffle %"] = 100 * np.mean([dropped_share for _, dropped_share in shuffles])
    summary.to_csv(os.path.join(output_directory, f"{task_name}.csv"), index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--data", required=True)
    arguments = parser.parse_args()
    run_task(arguments.data, arguments.task)

if __name__ == "__main__":
    main()
