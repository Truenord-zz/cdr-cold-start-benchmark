"""Checks sampled_evaluate on a made-up task: a perfect model gets NDCG@10 and AUC of 1, a random model gets
an AUC near 0.5, and the same seed gives the same result twice. Run from the repo root:
    python tests/test_sampled_evaluate.py
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr.evaluation import sampled_evaluate

number_of_users = 200
number_of_items = 1000
relevant_items_per_user = {}
random_generator = np.random.default_rng(0)
for user_id in range(number_of_users):
    relevant_items_per_user[user_id] = set(random_generator.choice(number_of_items, size=5, replace=False))

evaluation = {
    "catalogue_item_ids": np.arange(number_of_items),
    "seen_items_per_user": {},
    "relevant_items_per_user": relevant_items_per_user,
    "new_items_per_user": {user_id: 0 for user_id in range(number_of_users)},
    "users": pd.DataFrame({"uid": range(number_of_users), "segment": "cold"}),
}


def perfect_scores(user_ids):
    scores = torch.zeros(len(user_ids), number_of_items)
    for row, user_id in enumerate(user_ids):
        # different scores for the relevant items, because tied items share their average rank
        relevant_items = list(relevant_items_per_user[user_id])
        scores[row, relevant_items] = 1.0 + torch.arange(len(relevant_items)) / 10
    return scores


def random_scores(user_ids):
    return torch.rand(len(user_ids), number_of_items)


perfect_metrics = sampled_evaluate(perfect_scores, evaluation, negatives_per_user=99, seed=1)
assert np.isclose(perfect_metrics["NDCG@10"].mean(), 1.0)
assert np.isclose(perfect_metrics["AUC"].mean(), 1.0)

torch.manual_seed(0)
random_metrics = sampled_evaluate(random_scores, evaluation, negatives_per_user=99, seed=1)
assert abs(random_metrics["AUC"].mean() - 0.5) < 0.05

torch.manual_seed(0)
first_run = sampled_evaluate(random_scores, evaluation, negatives_per_user=99, seed=1)
torch.manual_seed(0)
second_run = sampled_evaluate(random_scores, evaluation, negatives_per_user=99, seed=1)
assert first_run["NDCG@10"].equals(second_run["NDCG@10"])

print(f"perfect: NDCG@10 {perfect_metrics['NDCG@10'].mean():.3f}, AUC {perfect_metrics['AUC'].mean():.3f}")
print(f"random:  NDCG@10 {random_metrics['NDCG@10'].mean():.3f}, AUC {random_metrics['AUC'].mean():.3f}")
print("sampled_evaluate works")
