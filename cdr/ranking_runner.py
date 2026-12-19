"""
uses PTUPCDR's MFBasedModel
MF is trained with BCE, 1 positive to 4 negatives
"""
import copy
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cdr import external_code
from cdr.config import HISTORY_LENGTH
from cdr.evaluation import evaluate, evaluation_set
from cdr.models import CDR_MODELS
# ptupcdr
external_code.add_ptupcdr()
from models import MFBasedModel

METHODS = ["MF-BCE"] + list(CDR_MODELS)

class RankingRun:
    def __init__(self, task, settings, device):
        self.task = task
        self.settings = settings
        self.device = device
        self.embedding_size = settings["embedding_size"]
        self.number_of_users = task["information"]["uid"]
        self.number_of_items = task["information"]["iid"]
        self.number_of_source_items = task["information"]["source items"]

        self.model = MFBasedModel(self.number_of_users, self.number_of_items, 2, self.embedding_size, settings["meta_dim"])
        self.model = self.model.to(device)
        # each model learns their mapping here
        self.cdr_models = {}
        for model_name, model_class in CDR_MODELS.items():
            self.cdr_models[model_name] = model_class(self)

        self.source_ratings = self.as_tensor(task["train_src"][["uid", "iid"]].values)
        self.source_items_by_user, self.first_source_item, self.source_item_count = self.source_items_per_user()
        self.target_ratings = self.as_tensor(task["train_tgt"][["uid", "iid"]].values)

        # PTUPCDR meta stage needs each rating and eachusers source history
        self.history_table = self.build_history_table()
        meta_users = self.as_tensor(task["train_meta"]["uid"].values)
        meta_ratings = self.as_tensor(task["train_meta"][["uid", "iid"]].values)
        self.meta_ratings = torch.cat([meta_ratings, self.history_table[meta_users]], dim=1)
        self.bridge_users = torch.unique(meta_users)

        self.validation_for_target = self.validation_subset(only_users_with_target=True)
        self.validation_for_bridge = self.validation_subset(only_users_with_target=False)

        self.chosen_settings = {}
        self.setting_log = []
        self.epoch_log = []

        # write logs and checkpoints while training, good for crashing on cluster and restarting
        self.log_prefix = None
        self.checkpoint_folder = None

    def build_mapping(self):
        if self.settings.get("mapping", "linear") == "linear":
            mapping = torch.nn.Linear(self.embedding_size, self.embedding_size, bias=False)
            return mapping.to(self.device)

        hidden_size = 2 * self.embedding_size
        mapping = torch.nn.Sequential(
            torch.nn.Linear(self.embedding_size, hidden_size),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_size, self.embedding_size),
        )
        return mapping.to(self.device)

    def as_tensor(self, values):
        return torch.as_tensor(np.asarray(values), dtype=torch.long, device=self.device)

    @staticmethod
    def parse_history(pos_seq):
        text = pos_seq.strip("[]")
        if text == "":
            return []
        items = [int(item) for item in text.split(", ")]
        return items[-HISTORY_LENGTH:]

    def source_items_per_user(self):
        users = self.source_ratings[:, 0]
        items = self.source_ratings[:, 1]
        order = torch.argsort(users, stable=True)
        items_by_user = items[order]

        item_count = torch.bincount(users, minlength=self.number_of_users)
        first_item = torch.cumsum(item_count, dim=0) - item_count
        return items_by_user, first_item, item_count

    def build_history_table(self):
        # one row per user of their last source items
        # padded with 0 at the endl ike PTUPCDR
        history_table = np.zeros((self.number_of_users, HISTORY_LENGTH), dtype=np.int64)
        for table_name in ["train_meta", "validation", "test"]:
            first_row_per_user = self.task[table_name].drop_duplicates("uid")
            for user_id, pos_seq in zip(first_row_per_user["uid"], first_row_per_user["pos_seq"]):
                items = self.parse_history(pos_seq)
                history_table[user_id, :len(items)] = items
        return torch.as_tensor(history_table, device=self.device)

    def validation_subset(self, only_users_with_target):
        evaluation = evaluation_set(self.task, "validation")
        if not only_users_with_target:
            return evaluation

        users = evaluation["users"]
        users_with_target = set(users.loc[users["target_train_count"] > 0, "uid"])
        relevant_items_per_user = {}
        for user_id, relevant_items in evaluation["relevant_items_per_user"].items():
            if user_id in users_with_target:
                relevant_items_per_user[user_id] = relevant_items
        evaluation["relevant_items_per_user"] = relevant_items_per_user
        return evaluation

    def batches(self, rows, batch_size):
        shuffled_order = torch.randperm(len(rows), device=self.device)
        for start in range(0, len(rows), batch_size):
            yield rows[shuffled_order[start:start + batch_size]]

    def user_vectors(self, method, user_ids):
        users = torch.as_tensor(user_ids, dtype=torch.long, device=self.device)
        if method == "MF-BCE":
            return self.model.tgt_model.uid_embedding(users)
        if method in self.cdr_models:
            return self.cdr_models[method].user_vectors(users)
        raise ValueError(f"unknown method {method}")

    def score_function(self, method, catalogue_item_ids):
        catalogue = torch.as_tensor(catalogue_item_ids, dtype=torch.long, device=self.device)

        # each model is scored the way it is trained
        use_cosine = self.settings.get("scoring", "cosine") == "cosine"
        if method in self.cdr_models and self.cdr_models[method].always_cosine:
            use_cosine = True

        if method in self.cdr_models and hasattr(self.cdr_models[method], "score_items"):
            cdr_model = self.cdr_models[method]

            def score_users_with_model(user_ids):
                with torch.no_grad():
                    users = torch.as_tensor(user_ids, dtype=torch.long, device=self.device)
                    return cdr_model.score_items(users, catalogue)

            return score_users_with_model

        def score_users(user_ids):
            with torch.no_grad():
                item_vectors = self.model.tgt_model.iid_embedding(catalogue)
                user_vectors = self.user_vectors(method, user_ids)
                if use_cosine:
                    item_vectors = F.normalize(item_vectors, dim=1)
                    user_vectors = F.normalize(user_vectors, dim=1)
                return user_vectors @ item_vectors.T

        return score_users

    def validation_ndcg(self, method, evaluation):
        self.model.eval()
        per_user_metrics = evaluate(self.score_function(method, evaluation["catalogue_item_ids"]), evaluation)
        self.model.train()
        return per_user_metrics["NDCG@10"].mean()

    def binary_cross_entropy_epoch(self, rows, batch_size, optimizer, stage, lowest_item, highest_item):
        negatives_per_positive = self.settings["negatives_per_positive"]
        losses = []
        for positive_rows in self.batches(rows, batch_size):
            # same users as the real ratings
            negative_rows = positive_rows.repeat_interleave(negatives_per_positive, dim=0)
            random_items = torch.randint(lowest_item, highest_item, (len(negative_rows),), device=self.device)
            negative_rows[:, 1] = random_items

            batch_rows = torch.cat([positive_rows, negative_rows])
            positive_labels = torch.ones(len(positive_rows), device=self.device)
            negative_labels = torch.zeros(len(negative_rows), device=self.device)
            labels = torch.cat([positive_labels, negative_labels])

            predictions = self.model(batch_rows, stage)
            loss = F.binary_cross_entropy_with_logits(predictions, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    @staticmethod
    def reset_parameters(module):
        for layer in module.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def train_with_early_stopping(self, stage_name, setting, train_one_epoch, method, evaluation, module):
        """Returns the best validation NDCG@10."""
        optimizer = torch.optim.Adam(module.parameters(), lr=setting["learning_rate"])
        best_score = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(module.state_dict())

        for epoch in range(1, self.settings["max_epochs"] + 1):
            loss = train_one_epoch(optimizer, setting)
            score = self.validation_ndcg(method, evaluation)
            print(f"{stage_name} {setting} epoch {epoch}: loss {loss:.4f}, validation NDCG@10 {score:.4f}")

            epoch_row = {"stage": stage_name, "epoch": epoch, "loss": loss, "validation NDCG@10": score}
            epoch_row.update(setting)
            self.epoch_log.append(epoch_row)
            self.save_logs()

            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(module.state_dict())
            elif epoch - best_epoch >= self.settings["patience"]:
                break

        module.load_state_dict(best_state)

        setting_row = {"stage": stage_name, "best epoch": best_epoch, "epochs run": epoch, "validation NDCG@10": best_score}
        setting_row.update(setting)
        self.setting_log.append(setting_row)
        self.save_logs()
        return best_score

    def tune_stage(self, stage_name, settings, train_one_epoch, method, evaluation, module):
        fixed_settings = self.settings.get("fixed_settings", {})
        if method in fixed_settings:
            settings = [fixed_settings[method]]
        best_score = -1.0
        for setting in settings:
            self.reset_parameters(module)
            score = self.train_with_early_stopping(stage_name, setting, train_one_epoch, method, evaluation, module)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(module.state_dict())
                self.chosen_settings[stage_name] = setting
        module.load_state_dict(best_state)
        self.save_logs()

    def learning_rate_settings(self):
        settings = []
        for learning_rate in self.settings["learning_rates"]:
            settings.append({"learning_rate": learning_rate})
        return settings

    def train_target_model(self):
        def one_epoch(optimizer, setting):
            return self.binary_cross_entropy_epoch(self.target_ratings, self.settings["batchsize_tgt"], optimizer,
                                                   "train_tgt", self.number_of_source_items, self.number_of_items)

        if self.settings.get("pretraining_epochs") is not None:
            self.train_for_fixed_epochs("target MF", self.model.tgt_model, one_epoch)
            return
        self.tune_stage("target MF", self.learning_rate_settings(), one_epoch,
                        "MF-BCE", self.validation_for_target, self.model.tgt_model)

    def train_for_fixed_epochs(self, stage_name, module, train_one_epoch):
        """
        used in ptupcdr reproduicton, as all validaiton users are cold so target mf has nothing to learn on
        """
        setting = {"learning_rate": self.settings["learning_rates"][0]}
        optimizer = torch.optim.Adam(module.parameters(), lr=setting["learning_rate"])
        number_of_epochs = self.settings["pretraining_epochs"]

        for epoch in range(1, number_of_epochs + 1):
            loss = train_one_epoch(optimizer, setting)
            print(f"{stage_name} {setting} epoch {epoch}: loss {loss:.4f}")

            epoch_row = {"stage": stage_name, "epoch": epoch, "loss": loss, "validation NDCG@10": np.nan}
            epoch_row.update(setting)
            self.epoch_log.append(epoch_row)
            self.save_logs()

        setting_row = {"stage": stage_name, "best epoch": number_of_epochs, "epochs run": number_of_epochs,
                       "validation NDCG@10": np.nan}
        setting_row.update(setting)
        self.setting_log.append(setting_row)
        self.chosen_settings[stage_name] = setting
        self.save_logs()

    def train_source_model(self):
        if self.settings.get("pretraining_epochs") is not None:
            def one_epoch(optimizer, setting):
                return self.binary_cross_entropy_epoch(self.source_ratings, self.settings["batchsize_src"], optimizer,
                                                       "train_src", 0, self.number_of_source_items)

            self.train_for_fixed_epochs("source MF", self.model.src_model, one_epoch)
            return

        setting = self.chosen_settings["target MF"]
        optimizer = torch.optim.Adam(self.model.src_model.parameters(), lr=setting["learning_rate"])
        previous_loss = float("inf")

        for epoch in range(1, self.settings["max_epochs"] + 1):
            loss = self.binary_cross_entropy_epoch(self.source_ratings, self.settings["batchsize_src"], optimizer,
                                                   "train_src", 0, self.number_of_source_items)
            print(f"source MF {setting} epoch {epoch}: loss {loss:.4f}")

            epoch_row = {"stage": "source MF", "epoch": epoch, "loss": loss, "validation NDCG@10": np.nan}
            epoch_row.update(setting)
            self.epoch_log.append(epoch_row)
            self.save_logs()

            required_loss = previous_loss * (1 - self.settings["minimum_loss_improvement"])
            if loss > required_loss:
                break
            previous_loss = loss

        setting_row = {"stage": "source MF", "best epoch": epoch, "epochs run": epoch, "validation NDCG@10": np.nan}
        setting_row.update(setting)
        self.setting_log.append(setting_row)
        self.chosen_settings["source MF"] = setting
        self.save_logs()

    def setting_table(self):
        setting_table = pd.DataFrame(self.setting_log)
        setting_table["chosen"] = False
        for stage_name, chosen_setting in self.chosen_settings.items():
            is_chosen = setting_table["stage"] == stage_name
            for name, value in chosen_setting.items():
                is_chosen = is_chosen & (setting_table[name] == value)
            setting_table.loc[is_chosen, "chosen"] = True
        return setting_table

    def save_logs(self):
        if self.log_prefix is None:
            return
        pd.DataFrame(self.epoch_log).to_csv(f"{self.log_prefix}__epochs.csv", index=False)
        if len(self.setting_log) > 0:
            self.setting_table().to_csv(f"{self.log_prefix}__settings.csv", index=False)

    def checkpoint_settings(self, stage_name):
        names = ["scoring", "embedding_size", "meta_dim", "learning_rates", "negatives_per_positive", "unsupervised_weights",
                 "triplet_margin", "batchsize_src", "batchsize_tgt", "batchsize_meta", "batchsize_map",
                 "max_epochs", "patience", "minimum_loss_improvement"]

        if self.settings.get("pretraining_epochs") is not None:
            names.append("pretraining_epochs")
        # only stages that actually depend on these settings check them, so checkpoints of the other stages are still valid 
        for cdr_model in self.cdr_models.values():
            if cdr_model.stage_name == stage_name:
                names.extend(cdr_model.extra_checkpoint_setting_names)
        return {name: self.settings.get(name) for name in names}

    def run_stage(self, stage_name, module, train_stage):
        """load if already did it, otherwise we train"""
        checkpoint_path = None
        if self.checkpoint_folder is not None:
            checkpoint_path = os.path.join(self.checkpoint_folder, stage_name.replace(" ", "_") + ".pt")

        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            if checkpoint["settings"] != self.checkpoint_settings(stage_name): # IMPORTANT
                raise ValueError(f"{checkpoint_path} was trained with other settings, delete it to train again") 
            module.load_state_dict(checkpoint["state"])
            self.chosen_settings[stage_name] = checkpoint["chosen_setting"]
            self.setting_log.extend(checkpoint["setting_rows"])
            self.save_logs()
            print(f"{stage_name}: loaded from {checkpoint_path}")
            return

        rows_before = len(self.setting_log)
        train_stage()
        if checkpoint_path is None:
            return

        checkpoint = {
            "settings": self.checkpoint_settings(stage_name),
            "state": module.state_dict(),
            "chosen_setting": self.chosen_settings[stage_name],
            "setting_rows": self.setting_log[rows_before:],
        }
        os.makedirs(self.checkpoint_folder, exist_ok=True)
        # temp files so if we crash we continue
        temporary_path = checkpoint_path + ".tmp"
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, checkpoint_path)

    def train(self, methods=METHODS, when_method_is_ready=None):
        """when_method_is_ready(method) is called as soon as a method is trained and saved."""
        def methods_ready(*finished_methods):
            if when_method_is_ready is None:
                return
            self.model.eval()
            for method in finished_methods:
                if method in methods:
                    when_method_is_ready(method)
            self.model.train()

        self.run_stage("target MF", self.model.tgt_model, self.train_target_model)
        methods_ready("MF-BCE")
        if set(methods) == {"MF-BCE"}:
            # MF-BCE only needs the target MF, so the source MF and the mappings are skipped
            self.model.eval()
            return self.setting_table(), pd.DataFrame(self.epoch_log)
        self.run_stage("source MF", self.model.src_model, self.train_source_model)
        # EMCDR is always trained, because the SSCDR methods use the learning rate it chose
        for model_name, cdr_model in self.cdr_models.items():
            if model_name != "EMCDR" and model_name not in methods:
                continue
            self.run_stage(cdr_model.stage_name, cdr_model.trainable_module(), cdr_model.train_stage)
            cdr_model.after_stage()
            methods_ready(model_name)
        self.model.eval()

        epoch_table = pd.DataFrame(self.epoch_log)
        return self.setting_table(), epoch_table
