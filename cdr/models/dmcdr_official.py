"""
DMCDR with the official code from https://github.com/lxd0622/DMCDR (commit c774615).
Tenc, diffusion, uidEmbedding and iidEmbedding are imported from their diffusion_model.py.
Their embeddings are random and not trained, only Tenc is trained, like in their run.py.

Changes:
- PositionwiseFeedForward is missing in their code, we add DreamRec's version (it is never called)
- embedding size is ours (32) and not 64, so forward_uncon is copied with self.hidden_size instead of 64
- BCE with negatives like our other models, they use MSE on ratings
- lr and epoch chosen on validation like our other models
"""
import importlib.util
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cdr import external_code

# from their config.json and run.py
DIFFUSION_STEPS = 200
BETA_START = 0.0001
BETA_END = 0.02
DROPOUT = 0.1
DIFFUSER_TYPE = "mlp1"
GUIDANCE_STRENGTH = 2
HISTORY_LENGTH = 20
USERS_PER_BATCH = 128
DIFFUSION_LOSS_WEIGHT = 0.02  # eta in run.py

OFFICIAL_MODULE_NAME = "dmcdr_official_diffusion_model"


class PositionwiseFeedForward(nn.Module):
    # from DreamRec, missing in their code

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        hidden = x.transpose(1, 2)
        hidden = self.w_2(F.relu(self.w_1(hidden)))
        hidden = hidden.transpose(1, 2)
        hidden = self.dropout(hidden)
        return self.layer_norm(hidden + residual)


def load_file_as_module(module_name, file_path):
    specification = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def tenc_class_for_any_embedding_size(official_module):
    class TencForAnyEmbeddingSize(official_module.Tenc):
        def forward_uncon(self, x, step):
            # same as theirs but they have 64 hardcoded
            h = self.none_embedding(torch.tensor([0]).to(self.device))
            h = torch.cat([h.view(1, self.hidden_size)] * x.shape[0], dim=0)

            t = self.step_mlp(step)

            if self.diffuser_type == 'mlp1':
                res = self.diffuser(torch.cat((x, h, t), dim=1))
            elif self.diffuser_type == 'mlp2':
                res = self.diffuser(torch.cat((x, h, t), dim=1))

            return res

    return TencForAnyEmbeddingSize


def load_official_diffusion_module():
    if OFFICIAL_MODULE_NAME in sys.modules:
        return sys.modules[OFFICIAL_MODULE_NAME]

    official_folder = external_code.DMCDR_DIRECTORY
    if not os.path.isdir(official_folder):
        raise FileNotFoundError(f"{official_folder} does not exist, run clone_external_code.sh first")

    # their utils.py imports tensorflow, which we dont need, so a fake one is used if its not installed
    previous_utils_module = sys.modules.get("utils")
    tensorflow_is_installed = importlib.util.find_spec("tensorflow") is not None
    if not tensorflow_is_installed:
        placeholder_tensorflow = types.ModuleType("tensorflow")
        placeholder_tensorflow.keras = None
        sys.modules["tensorflow"] = placeholder_tensorflow

    try:
        utils_path = os.path.join(official_folder, "utils.py")
        sys.modules["utils"] = load_file_as_module("utils", utils_path)
        diffusion_model_path = os.path.join(official_folder, "diffusion_model.py")
        official_module = load_file_as_module(OFFICIAL_MODULE_NAME, diffusion_model_path)
    finally:
        # clean up so other code is not affected
        if previous_utils_module is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils_module
        if not tensorflow_is_installed:
            sys.modules.pop("tensorflow", None)

    official_module.PositionwiseFeedForward = PositionwiseFeedForward
    sys.modules[OFFICIAL_MODULE_NAME] = official_module
    return official_module


class DMCDROfficialModel(nn.Module):
    model_name = "DMCDR-official"
    stage_name = "DMCDR official diffusion"
    always_cosine = False
    extra_checkpoint_setting_names = []

    def __init__(self, runner):
        super().__init__()
        self.runner = runner
        self.is_built = False

    def build(self):
        # only load their code when this model is used
        if self.is_built:
            return
        official_module = load_official_diffusion_module()
        runner = self.runner
        device = runner.device
        embedding_size = runner.embedding_size

        tenc_class = tenc_class_for_any_embedding_size(official_module)
        self.guided = tenc_class(embedding_size, embedding_size, DROPOUT, DIFFUSER_TYPE, HISTORY_LENGTH, device)
        self.diffusion_process = official_module.diffusion(DIFFUSION_STEPS, BETA_START, BETA_END, GUIDANCE_STRENGTH,
                                                           device)
        self.user_embedding = official_module.uidEmbedding(runner.number_of_users, embedding_size)
        self.item_embedding = official_module.iidEmbedding(runner.number_of_items, embedding_size)

        # only Tenc is trained like in their run.py
        for parameter in self.user_embedding.parameters():
            parameter.requires_grad_(False)
        for parameter in self.item_embedding.parameters():
            parameter.requires_grad_(False)

        self.to(device)
        # so runner.model.eval() also hits this
        runner.model.dmcdr_official = self
        self.is_built = True

    def reset_parameters(self):
        # attention layers only have _reset_parameters
        for layer in self.modules():
            is_attention_layer = isinstance(layer, nn.MultiheadAttention)
            if is_attention_layer:
                layer._reset_parameters()

    def trainable_module(self):
        self.build()
        return self

    def positive_rows_for_users(self, users):
        is_row_of_these_users = torch.isin(self.target_positive_rows[:, 0], users)
        rows = self.target_positive_rows[is_row_of_these_users]
        row_users = rows[:, 0]
        row_items = rows[:, 1]

        position_in_batch = torch.full((self.runner.number_of_users,), -1, dtype=torch.long, device=users.device)
        position_in_batch[users] = torch.arange(len(users), device=users.device)
        row_positions = position_in_batch[row_users]
        return row_positions, row_items

    def scores_and_labels(self, predicted_user_vectors, users):
        runner = self.runner
        positive_positions, positive_items = self.positive_rows_for_users(users)
        positive_labels = torch.ones(len(positive_positions), device=users.device)

        # negatives like our other models
        negatives_per_positive = runner.settings["negatives_per_positive"]
        negative_positions = positive_positions.repeat_interleave(negatives_per_positive)
        number_of_negatives = len(negative_positions)
        negative_items = torch.randint(runner.number_of_source_items, runner.number_of_items,
                                       (number_of_negatives,), device=users.device)
        negative_labels = torch.zeros(number_of_negatives, device=users.device)

        row_positions = torch.cat([positive_positions, negative_positions])
        row_items = torch.cat([positive_items, negative_items])
        labels = torch.cat([positive_labels, negative_labels])

        row_user_vectors = predicted_user_vectors[row_positions]
        row_item_vectors = self.item_embedding(row_items)
        scores = (row_user_vectors * row_item_vectors).sum(dim=1)
        return scores, labels

    def train_one_epoch(self, optimizer):
        runner = self.runner
        losses = []
        for users in runner.batches(runner.bridge_users, USERS_PER_BATCH):
            # same as train in their DiffBaseModel.forward, but with BCE
            clean_user_vectors = self.user_embedding(users)
            histories = runner.history_table[users]
            history_item_vectors = self.item_embedding(histories)
            guidance = self.guided.cacu_h(history_item_vectors, histories)

            steps = torch.randint(0, DIFFUSION_STEPS, (len(users),), device=users.device).long()
            predicted_user_vectors, diffusion_loss = self.diffusion_process.p_losses(
                self.guided, clean_user_vectors, guidance, steps, loss_type="l2")

            scores, labels = self.scores_and_labels(predicted_user_vectors, users)
            recommendation_loss = F.binary_cross_entropy_with_logits(scores, labels)

            loss = DIFFUSION_LOSS_WEIGHT * diffusion_loss + recommendation_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    def user_vectors(self, users):
        # batches of 128 like theirs, because their attention goes across the users in the batch
        vector_batches = []
        for start in range(0, len(users), USERS_PER_BATCH):
            batch_users = users[start:start + USERS_PER_BATCH]
            start_vectors = self.user_embedding(batch_users)
            histories = self.runner.history_table[batch_users]
            history_item_vectors = self.item_embedding(histories)
            batch_vectors = self.guided.predict(history_item_vectors, histories, self.diffusion_process,
                                                start_vectors)
            vector_batches.append(batch_vectors)
        return torch.cat(vector_batches)

    def score_items(self, users, catalogue):
        # their item embeddings, not our MF
        user_vectors = self.user_vectors(users)
        item_vectors = self.item_embedding(catalogue)
        return user_vectors @ item_vectors.T

    def train_stage(self):
        runner = self.runner
        training_table = runner.task["train_meta"]
        self.target_positive_rows = runner.as_tensor(training_table[["uid", "iid"]].values)

        def one_epoch(optimizer, setting):
            return self.train_one_epoch(optimizer)

        runner.tune_stage(self.stage_name, runner.learning_rate_settings(), one_epoch,
                          self.model_name, runner.validation_for_bridge, self)

    def after_stage(self):
        pass
