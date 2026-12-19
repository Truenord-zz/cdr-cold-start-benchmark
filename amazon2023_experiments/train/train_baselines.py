import argparse
import logging
import os
import shutil
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

# recbole repo
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.evaluator.metrics import NDCG
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.general_recommender import BPR, ItemKNN, LightGCN
from recbole.model.general_recommender.itemknn import ComputeSimilarity
from recbole.utils import get_trainer, init_seed

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO_ROOT)

from cdr.config import RECBOLE_CHECKPOINT_DIRECTORY, RECBOLE_DATASET_DIRECTORY, result_directory, task_directory
from cdr.evaluation import evaluate, evaluation_set, load_task, popularity_scores, random_scores, sampled_evaluate

device = "cuda" if torch.cuda.is_available() else "cpu" # cluster

# model
models = [
    ("Random", "target"),
    ("TopPop", "target"),
    ("ValPop", "target"),
    ("ItemKNN", "target"),
    ("ItemKNN", "combined"),
    ("BPR", "target"),
    ("BPR", "combined"),
    ("LightGCN", "target"),
    ("LightGCN", "combined"),
]

# settings foreach model
tuning_grids = {
    "ItemKNN": [{"k": 10}, {"k": 50}, {"k": 100}, {"k": 200}],
    "BPR": [{"learning_rate": 0.001}, {"learning_rate": 0.005}, {"learning_rate": 0.01}, {"learning_rate": 0.05}],
    # 0.001  maybe more?
    "LightGCN": [
        {"learning_rate": 0.001, "n_layers": 3},
        {"learning_rate": 0.005, "n_layers": 3},
        {"learning_rate": 0.01, "n_layers": 3},
        {"learning_rate": 0.05, "n_layers": 3},
    ],
}

# LightGCN runs the whole graph, so larger batch is faster, remember
default_model_settings = {"LightGCN": {"train_batch_size": 8192}}

logging.basicConfig(level=logging.INFO, format="%(message)s") # isntead of tail on notebook


# Copy of NDCG.metric_info from RecBole 1.0.1.
# necesary to make sure we use the SAME nDCG with discount of 2 in all evaluation
def jarvelin_ndcg_metric_info(self, pos_index, pos_len):
    len_rank = np.full_like(pos_len, pos_index.shape[1])
    idcg_len = np.where(pos_len > len_rank, len_rank, pos_len)

    iranks = np.zeros_like(pos_index, dtype=float)
    iranks[:, :] = np.arange(1, pos_index.shape[1] + 1)
    idcg = np.cumsum(1.0 / np.maximum(1, np.log2(iranks)), axis=1)
    for row, idx in enumerate(idcg_len):
        idcg[row, idx:] = idcg[row, idx - 1]

    ranks = np.zeros_like(pos_index, dtype=float)
    ranks[:, :] = np.arange(1, pos_index.shape[1] + 1)
    dcg = 1.0 / np.maximum(1, np.log2(ranks))
    dcg = np.cumsum(np.where(pos_index, dcg, 0), axis=1)

    result = dcg / idcg
    return result

# overwrite recbole library
NDCG.metric_info = jarvelin_ndcg_metric_info

# nødvendigt fordi vi ellers får OOM på clusteret
class BatchedItemKNN(ItemKNN):
    def __init__(self, config, dataset):
        GeneralRecommender.__init__(self, config, dataset)
        self.interaction_matrix = dataset.inter_matrix(form="csr").astype(np.float32)
        similarity = ComputeSimilarity(self.interaction_matrix, topk=config["k"], shrink=config["shrink"])
        _, self.w = similarity.compute_similarity("item")
        self.fake_loss = torch.nn.Parameter(torch.zeros(1))

    def full_sort_predict(self, interaction):
        users = interaction[self.USER_ID].cpu().numpy()
        user_rows = self.interaction_matrix[users]
        scores = user_rows.dot(self.w).toarray()
        return torch.from_numpy(scores.flatten()).to(self.device)

def keep_strongest_neighbours(similarity, k):
    similarity = similarity.tocsc()
    kept_rows = []
    kept_columns = []
    kept_values = []
    for column in range(similarity.shape[1]):
        start = similarity.indptr[column]
        end = similarity.indptr[column + 1]
        values = similarity.data[start:end]
        rows = similarity.indices[start:end]

        strongest = np.argsort(-values)[:k]
        kept_rows.append(rows[strongest])
        kept_values.append(values[strongest])
        kept_columns.append(np.full(len(strongest), column))

    rows = np.concatenate(kept_rows)
    columns = np.concatenate(kept_columns)
    values = np.concatenate(kept_values)
    return sp.csc_matrix((values, (rows, columns)), shape=similarity.shape)

# normal lightgcn også oom, fix med linje 141
class SparseLightGCN(LightGCN):
    def get_norm_adj_mat(self):
        number_of_nodes = self.n_users + self.n_items
        users = self.interaction_matrix.row
        items = self.interaction_matrix.col + self.n_users
        rows = np.concatenate([users, items])
        columns = np.concatenate([items, users])
        ones = np.ones(len(rows), dtype=np.float32)

        adjacency = sp.csr_matrix((ones, (rows, columns)), shape=(number_of_nodes, number_of_nodes))
        # doesnt even matter, but we remove duplicates, there is no duplicatres because of preprocess
        adjacency.data[:] = 1

        degree = np.asarray(adjacency.sum(axis=1)).flatten() + 1e-7
        inverse_square_root_degree = sp.diags(np.power(degree, -0.5))
        normalised = inverse_square_root_degree @ adjacency @ inverse_square_root_degree
        normalised = normalised.tocoo()

        indices = torch.LongTensor(np.vstack([normalised.row, normalised.col]))
        values = torch.FloatTensor(normalised.data)
        return torch.sparse_coo_tensor(indices, values, normalised.shape).coalesce()

model_classes = {"ItemKNN": BatchedItemKNN, "BPR": BPR, "LightGCN": SparseLightGCN}

def training_ratings(task, domains):
    if domains == "combined":
        return pd.concat([task["train_src"], task["train_tgt"]])
    return task["train_tgt"]

# recbole
def write_atomic_file(ratings, file_path):
    atomic_ratings = pd.DataFrame({"user_id:token": ratings["uid"], "item_id:token": ratings["iid"]})
    atomic_ratings.to_csv(file_path, sep="\t", index=False)

def write_recbole_dataset(task, domains, dataset_name, folders, shuffle_seed):
    folder = os.path.join(folders["recbole dataset"], dataset_name)
    os.makedirs(folder, exist_ok=True)

    train = training_ratings(task, domains)
    if shuffle_seed is not None:
        train = train.sample(frac=1, random_state=shuffle_seed)
    validation = task["validation"][task["validation"]["uid"].isin(train["uid"])]
    # RecBole never scores this file its only to get the id
    everyone_evaluated = pd.concat([task["validation"], task["test"]])

    write_atomic_file(train, os.path.join(folder, f"{dataset_name}.train.inter"))
    write_atomic_file(validation, os.path.join(folder, f"{dataset_name}.valid.inter"))
    write_atomic_file(everyone_evaluated, os.path.join(folder, f"{dataset_name}.test.inter"))
    return folder

def build_config(model_name, dataset_name, task, setting, seed, folders, model_settings):
    number_of_items = task["information"]["iid"]
    config_dict = {
        "data_path": folders["recbole dataset"],
        "checkpoint_dir": os.path.join(folders["recbole checkpoints"], dataset_name),
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {"inter": ["user_id", "item_id"]},
        "metrics": ["NDCG"],
        "valid_metric": "NDCG@10",
        "epochs": 100,
        # RecBole puts eval_batch_size // number of items users per validation batch
        "eval_batch_size": 64 * number_of_items,
        "seed": seed,
    }
    config_dict.update(model_settings.get(model_name, {}))
    config_dict.update(setting)
    return Config(model=model_name, dataset=dataset_name, config_dict=config_dict)

def load_dataset(config):
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, validation_data, _ = data_preparation(config, dataset)
    return dataset, train_data, validation_data

def item_knn_models(dataset_name, task, settings, seed, folders, model_settings):
    largest_k = max(setting["k"] for setting in settings)
    config = build_config("ItemKNN", dataset_name, task, {"k": largest_k}, seed, folders, model_settings)
    dataset, train_data, _ = load_dataset(config)
    model = BatchedItemKNN(config, train_data.dataset)
    all_neighbours = model.w

    for setting in settings:
        model.w = keep_strongest_neighbours(all_neighbours, setting["k"])
        yield setting, model, dataset, []

def trained_models(model_name, dataset_name, task, settings, seed, folders, model_settings):
    for setting in settings:
        config = build_config(model_name, dataset_name, task, setting, seed, folders, model_settings)
        dataset, train_data, validation_data = load_dataset(config)
        model = model_classes[model_name](config, train_data.dataset).to(config["device"])

        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

        # vigtigt! gør så checkpoints virker, nødvendigt med 48timer time limit
        setting_label = "_".join(f"{name}{value}" for name, value in setting.items())
        best_checkpoint_file = os.path.join(config["checkpoint_dir"], f"best__{setting_label}.pth")
        latest_checkpoint_file = os.path.join(config["checkpoint_dir"], f"latest__{setting_label}.pth")
        latest_epochs_file = os.path.join(config["checkpoint_dir"], f"latest__{setting_label}_epochs.csv")

        epoch_scores = []
        if os.path.exists(latest_checkpoint_file):
            trainer.resume_checkpoint(latest_checkpoint_file)
            epoch_scores = pd.read_csv(latest_epochs_file).to_dict("records")
        trainer.saved_model_file = best_checkpoint_file

        def remember_score(epoch_index, validation_score):
            epoch_scores.append({"epoch": epoch_index + 1, "RecBole validation NDCG@10": validation_score})
            # hvis vi crasher inden vi skriver checkpoint ud? hvad så? så altid skriv temp fil
            trainer._save_checkpoint(epoch_index, verbose=False, saved_model_file=latest_checkpoint_file + ".tmp")
            pd.DataFrame(epoch_scores).to_csv(latest_epochs_file + ".tmp", index=False)
            os.replace(latest_checkpoint_file + ".tmp", latest_checkpoint_file)
            os.replace(latest_epochs_file + ".tmp", latest_epochs_file)

        # RecBole overwrites
        if trainer.start_epoch < config["epochs"]: # trænings loop skal ændres
            trainer.fit(train_data, validation_data, callback_fn=remember_score)

        # best epoch
        checkpoint = torch.load(trainer.saved_model_file, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.load_other_parameter(checkpoint.get("other_parameter"))
        model.eval()
        # clean memory fix
        os.remove(best_checkpoint_file)
        if os.path.exists(latest_checkpoint_file):
            os.remove(latest_checkpoint_file)
            os.remove(latest_epochs_file)

        yield setting, model, dataset, epoch_scores

        del model, trainer
        torch.cuda.empty_cache()

def recbole_scores(model, dataset, evaluation):
    catalogue_tokens = [str(item_id) for item_id in evaluation["catalogue_item_ids"]]
    catalogue_positions = torch.as_tensor(dataset.token2id(dataset.iid_field, catalogue_tokens), device=model.device)

    def score_users(user_ids):
        user_tokens = [str(user_id) for user_id in user_ids]
        recbole_user_ids = torch.as_tensor(dataset.token2id(dataset.uid_field, user_tokens), device=model.device)
        interaction = Interaction({dataset.uid_field: recbole_user_ids})
        with torch.no_grad():
            scores = model.full_sort_predict(interaction).view(len(user_ids), -1)
        return scores[:, catalogue_positions].float()

    return score_users

def run_name(task_name, model_name, domains, seed):
    return f"{task_name}__{model_name}__{domains}__seed{seed}"

def result_path(folders, name):
    return os.path.join(folders["results"], f"{name}.csv")

def save_sampled_result(score_users, test, folders, name, sampled_negatives, seed):
    sampled_metrics = sampled_evaluate(score_users, test, sampled_negatives, seed)
    sampled_metrics.to_csv(os.path.join(folders["results"], f"{name}__sampled{sampled_negatives}.csv"), index=False)

def setting_path(folders, name, setting_number, kind):
    return os.path.join(folders["tuning"], f"{name}__setting{setting_number}{kind}.csv")

def run_settings(task_name, model_name, domains, setting_numbers, seed, folders, model_settings, shuffle_seed=None,
                 sampled_negatives=None):
    """shuffle experiement"""
    name = run_name(task_name, model_name, domains, seed)
    task = load_task(os.path.join(folders["tasks"], task_name))
    validation = evaluation_set(task, "validation")
    test = evaluation_set(task, "test")

    if model_name == "Random":
        scores = random_scores(test, seed, device)
        os.makedirs(folders["results"], exist_ok=True)
        evaluate(scores, test).to_csv(result_path(folders, name), index=False)
        if sampled_negatives is not None:
            save_sampled_result(random_scores(test, seed, device), test, folders, name, sampled_negatives, seed)
        return

    popularity_tables = {"TopPop": task["train_tgt"], "ValPop": task["validation"]}
    if model_name in popularity_tables:
        scores = popularity_scores(popularity_tables[model_name], test, device)
        os.makedirs(folders["results"], exist_ok=True)
        evaluate(scores, test).to_csv(result_path(folders, name), index=False)
        if sampled_negatives is not None:
            save_sampled_result(scores, test, folders, name, sampled_negatives, seed)
        return

    remaining_setting_numbers = []
    for setting_number in setting_numbers:
        if not os.path.exists(setting_path(folders, name, setting_number, "")):
            remaining_setting_numbers.append(setting_number)
    if len(remaining_setting_numbers) == 0:
        return

    remaining_settings = [tuning_grids[model_name][setting_number] for setting_number in remaining_setting_numbers]
    setting_label = "_".join(str(setting_number) for setting_number in remaining_setting_numbers)
    # tools/prepare_resume.py builds the same name
    dataset_name = f"{os.path.basename(folders['tasks'])}__{os.path.basename(folders['results'])}__{name}__settings{setting_label}"
    if shuffle_seed is not None:
        dataset_name = f"{dataset_name}__shuffle{shuffle_seed}"
    dataset_folder = write_recbole_dataset(task, domains, dataset_name, folders, shuffle_seed)

    if model_name == "ItemKNN":
        models_per_setting = item_knn_models(dataset_name, task, remaining_settings, seed, folders, model_settings)
    else:
        models_per_setting = trained_models(model_name, dataset_name, task, remaining_settings, seed, folders, model_settings)

    os.makedirs(folders["tuning"], exist_ok=True)
    for setting_number, (setting, model, dataset, epoch_scores) in zip(remaining_setting_numbers, models_per_setting):
        validation_metrics = evaluate(recbole_scores(model, dataset, validation), validation)
        validation_ndcg = validation_metrics["NDCG@10"].mean()
        print(f"{model_name} {domains} {setting}: validation NDCG@10 {validation_ndcg:.4f}")

        test_metrics = evaluate(recbole_scores(model, dataset, test), test)
        test_metrics.to_csv(setting_path(folders, name, setting_number, "_test"), index=False)

        epoch_rows = []
        for epoch_score in epoch_scores:
            epoch_row = {"setting": setting_number}
            epoch_row.update(setting)
            epoch_row.update(epoch_score)
            epoch_rows.append(epoch_row)
        if epoch_rows:
            pd.DataFrame(epoch_rows).to_csv(setting_path(folders, name, setting_number, "_epochs"), index=False)

        setting_row = {"setting": setting_number}
        setting_row.update(setting)
        setting_row["validation NDCG@10"] = validation_ndcg
        pd.DataFrame([setting_row]).to_csv(setting_path(folders, name, setting_number, ""), index=False)
        del model

    shutil.rmtree(dataset_folder)
    shutil.rmtree(os.path.join(folders["recbole checkpoints"], dataset_name), ignore_errors=True)

def model_settings_from_arguments(arguments):
    model_settings = {}
    for model_name, settings in default_model_settings.items():
        model_settings[model_name] = dict(settings)
    if arguments.embedding_size is not None:
        for model_name in ["BPR", "LightGCN"]:
            if model_name not in model_settings:
                model_settings[model_name] = {}
            model_settings[model_name]["embedding_size"] = arguments.embedding_size
    return model_settings

def folders_from_arguments(arguments): # gør vi at vi IKKE overwriter resultater uden mv kommando
    result_folder = result_directory(arguments.data, arguments.embedding_size, arguments.shuffle_seed)
    return {
        "tasks": task_directory(arguments.data),
        "results": result_folder,
        "tuning": os.path.join(result_folder, "tuning"),
        "recbole dataset": RECBOLE_DATASET_DIRECTORY,
        "recbole checkpoints": RECBOLE_CHECKPOINT_DIRECTORY,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--domains", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--setting", type=int)
    parser.add_argument("--data", required=True)
    parser.add_argument("--embedding-size", type=int)
    parser.add_argument("--shuffle-seed", type=int) # shuffles the target training data first, for the shuffle experiment
    parser.add_argument("--sampled-negatives", type=int)
    arguments = parser.parse_args()

    if (arguments.model, arguments.domains) not in models:
        raise ValueError(f"unknown model {arguments.model} {arguments.domains}")
    if arguments.model in ["BPR", "LightGCN"] and arguments.embedding_size is None:
        raise ValueError(f"{arguments.model} needs --embedding-size")

    if arguments.setting is not None:
        setting_numbers = [arguments.setting]
    else:
        number_of_settings = len(tuning_grids.get(arguments.model, []))
        setting_numbers = list(range(number_of_settings))

    run_settings(arguments.task, arguments.model, arguments.domains, setting_numbers, arguments.seed,
                 folders_from_arguments(arguments), model_settings_from_arguments(arguments), arguments.shuffle_seed,
                 arguments.sampled_negatives)

if __name__ == "__main__":
    main()