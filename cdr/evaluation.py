import json
import os
import numpy as np
import pandas as pd
import torch

# reads a cross domain task from the PTUPCDR codebase setup
def load_task(task_folder):
    rating_columns = ["uid", "iid", "y"]
    history_columns = ["uid", "iid", "y", "pos_seq"]

    def read(file_name, columns):
        return pd.read_csv(os.path.join(task_folder, file_name), header=None, names=columns)

    with open(os.path.join(task_folder, "task.json")) as task_file:
        task_information = json.load(task_file)

    task = {"information": task_information}
    task["train_src"] = read("train_src.csv", rating_columns)
    task["train_tgt"] = read("train_tgt.csv", rating_columns)
    task["train_meta"] = read("train_meta.csv", history_columns)
    task["validation"] = read("validation.csv", history_columns)
    task["test"] = read("test.csv", history_columns)
    task["validation_users"] = pd.read_csv(os.path.join(task_folder, "validation_users.csv"))
    task["test_users"] = pd.read_csv(os.path.join(task_folder, "test_users.csv"))

    task["negatives"] = {} #used to mark items that users have already seen in training
    for table_name in ["train_src", "train_tgt", "train_meta", "validation", "test"]:
        ratings = task[table_name]
        # check to know if we binarised it
        if not ratings["y"].isin([0, 1]).all():
            raise ValueError(f"{table_name} in {task_folder} is not binary, run preprocessing again") 
        task[table_name] = ratings[ratings["y"] == 1]
        task["negatives"][table_name] = ratings[ratings["y"] == 0]
    return task

# after running 2_preprocessing.py on the task files
def evaluation_set(task, split):
    catalogue_item_ids = np.sort(task["train_tgt"]["iid"].unique())
    catalogue = set(catalogue_item_ids)
    seen_ratings = pd.concat([task["train_tgt"], task["negatives"]["train_tgt"]])
    seen_ratings = seen_ratings[seen_ratings["iid"].isin(catalogue)]
    seen_items_per_user = seen_ratings.groupby("uid")["iid"].apply(set)

    relevant_items_per_user = {}
    new_items_per_user = {}
    for user_id, items in task[split].groupby("uid")["iid"]:
        items = set(items)
        if len(items & seen_items_per_user.get(user_id, set())) > 0:
            raise ValueError(f"user {user_id} has a {split} item that was rated in training, run preprocessing again")
        relevant_items_per_user[user_id] = items & catalogue
        new_items_per_user[user_id] = len(items - catalogue)

    ratings_on_catalogue_items = task[split]["iid"].isin(catalogue)
    return {
        "catalogue_item_ids": catalogue_item_ids,
        "seen_items_per_user": seen_items_per_user,
        "relevant_items_per_user": relevant_items_per_user,
        "new_items_per_user": new_items_per_user,
        "users": task[f"{split}_users"],
        "new item rating share": 1 - ratings_on_catalogue_items.mean(),
    }

# ranked metrics
def ranks_of_relevant_items(scores, relevant_positions, seen_positions, top_k):
    rank_rows = []
    top_position_rows = []
    for row in range(len(scores)):
        user_scores = scores[row].clone()
        user_scores[seen_positions[row]] = float("-inf")

        relevant_scores = user_scores[relevant_positions[row]].unsqueeze(1)
        number_higher = (user_scores > relevant_scores).sum(dim=1)
        number_equal = (user_scores == relevant_scores).sum(dim=1) - 1
        ranks = 1 + number_higher + 0.5 * number_equal

        rank_rows.append(np.sort(ranks.cpu().numpy()))
        top_positions = torch.topk(user_scores, top_k).indices
        top_position_rows.append(top_positions.cpu().numpy())
    return rank_rows, top_position_rows

def ndcg_at(ranks, number_of_relevant, cutoff):
    in_cutoff = ranks <= cutoff
    dcg = np.sum(1 / np.maximum(1, np.log2(ranks[in_cutoff])))
    ideal_positions = np.arange(1, min(number_of_relevant, cutoff) + 1)
    ideal_dcg = np.sum(1 / np.maximum(1, np.log2(ideal_positions)))
    return dcg / ideal_dcg

def recall_at(ranks, number_of_relevant, cutoff):
    in_cutoff = ranks <= cutoff
    return in_cutoff.sum() / number_of_relevant

def average_precision_at(ranks, number_of_relevant, cutoff):
    in_cutoff = ranks <= cutoff
    relevant_items_so_far = np.arange(1, in_cutoff.sum() + 1)
    precision_at_each_hit = relevant_items_so_far / ranks[in_cutoff]
    return precision_at_each_hit.sum() / min(number_of_relevant, cutoff)

def metrics_from_ranks(ranks, number_of_candidates, number_of_new_items, top_k):
    number_of_reachable = len(ranks)
    number_of_relevant = number_of_reachable + number_of_new_items
    number_of_negatives = number_of_candidates - number_of_reachable
    in_top_k = ranks <= top_k

    ndcg = ndcg_at(ranks, number_of_relevant, top_k)
    recall = recall_at(ranks, number_of_relevant, top_k)
    precision = in_top_k.sum() / top_k
    hit = float(in_top_k.any())

    reciprocal_rank = 0.0
    if number_of_reachable > 0 and ranks[0] <= top_k:
        reciprocal_rank = 1 / ranks[0]

    relevant_items_above = np.arange(number_of_reachable)
    negatives_above = ranks - 1 - relevant_items_above
    negatives_below = number_of_negatives - negatives_above
    auc = np.sum(negatives_below / number_of_negatives) / number_of_relevant

    return {
        f"NDCG@{top_k}": ndcg,
        f"Recall@{top_k}": recall,
        f"Precision@{top_k}": precision,
        f"HR@{top_k}": hit,
        f"MRR@{top_k}": reciprocal_rank,
        f"MAP@{top_k}": average_precision_at(ranks, number_of_relevant, top_k),
        "MAP": average_precision_at(ranks, number_of_relevant, np.inf),
        "AUC": auc,
        # additional analysis
        "NDCG@100": ndcg_at(ranks, number_of_relevant, 100),
        #retrieval analysis
        "Recall@100": recall_at(ranks, number_of_relevant, 100),
        "Recall@1000": recall_at(ranks, number_of_relevant, 1000),
        "NDCG": ndcg_at(ranks, number_of_relevant, number_of_candidates),
    }

def evaluate(score_users, evaluation, top_k=10, user_batch_size=128):
    catalogue_item_ids = evaluation["catalogue_item_ids"]
    user_ids = sorted(evaluation["relevant_items_per_user"])

    per_user_rows = []
    for start in range(0, len(user_ids), user_batch_size):
        batch_user_ids = user_ids[start:start + user_batch_size]
        scores = score_users(batch_user_ids)

        relevant_positions = []
        seen_positions = []
        for user_id in batch_user_ids:
            relevant_items = list(evaluation["relevant_items_per_user"][user_id])
            seen_items = list(evaluation["seen_items_per_user"].get(user_id, set()))
            relevant_item_positions = np.searchsorted(catalogue_item_ids, relevant_items)
            seen_item_positions = np.searchsorted(catalogue_item_ids, seen_items)
            relevant_positions.append(torch.tensor(relevant_item_positions, dtype=torch.long, device=scores.device))
            seen_positions.append(torch.tensor(seen_item_positions, dtype=torch.long, device=scores.device))

        rank_rows, top_position_rows = ranks_of_relevant_items(scores, relevant_positions, seen_positions, top_k)

        for index, user_id in enumerate(batch_user_ids):
            number_of_candidates = len(catalogue_item_ids) - len(seen_positions[index])
            number_of_new_items = evaluation["new_items_per_user"][user_id]
            row = {"uid": user_id}
            row.update(metrics_from_ranks(rank_rows[index], number_of_candidates, number_of_new_items, top_k))
            top_item_ids = catalogue_item_ids[top_position_rows[index]]
            row["top_items"] = " ".join(str(item_id) for item_id in top_item_ids)
            per_user_rows.append(row)

    per_user_metrics = pd.DataFrame(per_user_rows)
    return per_user_metrics.merge(evaluation["users"], on="uid")

def sampled_evaluate(score_users, evaluation, negatives_per_user, seed, top_k=10, user_batch_size=128):
    """
    Capability for sampled evaluation, inspired from recbole library
    """
    catalogue_item_ids = evaluation["catalogue_item_ids"]
    all_positions = np.arange(len(catalogue_item_ids))
    random_generator = np.random.default_rng(seed)
    user_ids = sorted(evaluation["relevant_items_per_user"])

    per_user_rows = []
    for start in range(0, len(user_ids), user_batch_size):
        batch_user_ids = user_ids[start:start + user_batch_size]
        scores = score_users(batch_user_ids)

        for index, user_id in enumerate(batch_user_ids):
            relevant_items = list(evaluation["relevant_items_per_user"][user_id])
            seen_items = list(evaluation["seen_items_per_user"].get(user_id, set()))
            relevant_positions = np.searchsorted(catalogue_item_ids, relevant_items)
            seen_positions = np.searchsorted(catalogue_item_ids, seen_items)

            # negatives are drawn from the items the user has not rated, neither in training nor in this split
            excluded_positions = np.concatenate([relevant_positions, seen_positions])
            allowed_positions = np.setdiff1d(all_positions, excluded_positions)
            negative_positions = random_generator.choice(allowed_positions, size=negatives_per_user, replace=False)

            user_scores = scores[index]
            relevant_scores = user_scores[torch.as_tensor(relevant_positions, device=scores.device)]
            negative_scores = user_scores[torch.as_tensor(negative_positions, device=scores.device)]
            candidate_scores = torch.cat([relevant_scores, negative_scores])

            number_higher = (candidate_scores > relevant_scores.unsqueeze(1)).sum(dim=1)
            number_equal = (candidate_scores == relevant_scores.unsqueeze(1)).sum(dim=1) - 1
            ranks = 1 + number_higher + 0.5 * number_equal
            sorted_ranks = np.sort(ranks.cpu().numpy())

            number_of_candidates = len(relevant_positions) + negatives_per_user
            number_of_new_items = evaluation["new_items_per_user"][user_id]
            row = {"uid": user_id}
            row.update(metrics_from_ranks(sorted_ranks, number_of_candidates, number_of_new_items, top_k))
            per_user_rows.append(row)

    per_user_metrics = pd.DataFrame(per_user_rows)
    return per_user_metrics.merge(evaluation["users"], on="uid")

# helpful for a table i make
def summarise(per_user_metrics):
    metric_columns = []
    for column in per_user_metrics.columns:
        if "@" in column or column in ["MAP", "AUC", "NDCG"]:
            metric_columns.append(column)

    summary = per_user_metrics.groupby("segment")[metric_columns].mean()
    summary.loc["all"] = per_user_metrics[metric_columns].mean()

    users_per_segment = per_user_metrics.groupby("segment").size()
    users_per_segment["all"] = len(per_user_metrics)
    summary["users"] = users_per_segment
    return summary

# for experiementing on single domain models and cold users, it goes to appendix
def random_scores(evaluation, seed, device):
    # every user gets its own random order of the catalogue, the seed makes it the same each run
    number_of_items = len(evaluation["catalogue_item_ids"])
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    def score_users(user_ids):
        return torch.rand(len(user_ids), number_of_items, generator=generator, device=device)

    return score_users

# back bone! of both toppop and valpop
def popularity_scores(ratings, evaluation, device):
    ratings_per_item = ratings["iid"].value_counts()
    catalogue_popularity = ratings_per_item.reindex(evaluation["catalogue_item_ids"], fill_value=0).values
    popularity_row = torch.tensor(catalogue_popularity, dtype=torch.float, device=device)

    # trick is to compute popularity one time, and then copy it for every single user
    def score_users(user_ids):
        return popularity_row.repeat(len(user_ids), 1)

    return score_users # similar to c# Func<int[], Tensor>, one call per batch of users


def catalogue_coverage(recommended_items_per_user, catalogue_size):
    recommended_items = set()
    for items in recommended_items_per_user.values():
        recommended_items.update(items.tolist())
    return len(recommended_items) / catalogue_size
