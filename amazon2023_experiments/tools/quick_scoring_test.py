import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import task_directory
from cdr.evaluation import evaluate, load_task, popularity_scores
from cdr.ranking_runner import RankingRun

device = "cuda" if torch.cuda.is_available() else "cpu"


def target_scores(runner, catalogue_item_ids, use_cosine):
    catalogue = torch.as_tensor(catalogue_item_ids, dtype=torch.long, device=device)

    def score_users(user_ids):
        with torch.no_grad():
            item_vectors = runner.model.tgt_model.iid_embedding(catalogue)
            user_vectors = runner.user_vectors("MF-BCE", user_ids)
            if use_cosine:
                item_vectors = F.normalize(item_vectors, dim=1)
                user_vectors = F.normalize(user_vectors, dim=1)
            return user_vectors @ item_vectors.T

    return score_users


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="tgt_Clothing_Shoes_and_Jewelry_src_Electronics")
    parser.add_argument("--data", required=True)
    parser.add_argument("--embedding-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    arguments = parser.parse_args()

    settings = {
        "embedding_size": arguments.embedding_size,
        "meta_dim": 2 * arguments.embedding_size,
        "negatives_per_positive": 4,
    }

    task = load_task(os.path.join(task_directory(arguments.data), arguments.task))
    runner = RankingRun(task, settings, device)
    validation = runner.validation_for_target

    top_pop_ndcg = evaluate(popularity_scores(task["train_tgt"], validation, device), validation)["NDCG@10"].mean()
    print(f"TopPop validation NDCG@10 {top_pop_ndcg:.4f}")

    print(f"learning rate {arguments.learning_rate}, weight decay {arguments.weight_decay}")
    optimizer = torch.optim.Adam(runner.model.tgt_model.parameters(), lr=arguments.learning_rate,
                                 weight_decay=arguments.weight_decay)
    for epoch in range(1, arguments.epochs + 1):
        training_start = time.time()
        loss = runner.binary_cross_entropy_epoch(runner.target_ratings, arguments.batch_size, optimizer, "train_tgt",
                                                 runner.number_of_source_items, runner.number_of_items)
        training_minutes = (time.time() - training_start) / 60

        evaluation_start = time.time()
        runner.model.eval()
        dot_ndcg = evaluate(target_scores(runner, validation["catalogue_item_ids"], False), validation)["NDCG@10"].mean()
        cosine_ndcg = evaluate(target_scores(runner, validation["catalogue_item_ids"], True), validation)["NDCG@10"].mean()
        runner.model.train()
        evaluation_minutes = (time.time() - evaluation_start) / 60

        print(f"epoch {epoch}: loss {loss:.4f}, dot {dot_ndcg:.4f}, cosine {cosine_ndcg:.4f}, "
              f"training {training_minutes:.1f} min, evaluation {evaluation_minutes:.1f} min")


if __name__ == "__main__":
    main()
