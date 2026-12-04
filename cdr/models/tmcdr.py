import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

class TmcdrModel:
    # almost identical to emcdr
    model_name = "TMCDR"
    stage_name = "TMCDR meta network"
    always_cosine = False
    extra_checkpoint_setting_names = ["mapping", "tmcdr_users_per_group", "tmcdr_groups_per_batch"]

    def __init__(self, runner):
        self.runner = runner
        
        self.meta_network = runner.build_mapping()
        self.inner_learning_rate = 0.005
        self.users_per_group = runner.settings.get("tmcdr_users_per_group", 32)
        self.groups_per_batch = runner.settings.get("tmcdr_groups_per_batch", 8)
        
    # different from ptupcdr bevause in their file we point to MFBasedModel that we get from their repo
    def trainable_module(self):
        return self.meta_network

    def user_vectors(self, users):
        source_user_vectors = self.runner.model.src_model.uid_embedding(users)
        return self.meta_network(source_user_vectors)

    def meta_epoch(self, optimizer):
        losses = []
        users_per_batch = self.users_per_group * self.groups_per_batch
        for users in self.runner.batches(self.runner.bridge_users, users_per_batch):
            groups = torch.split(users, self.users_per_group)
            optimizer.zero_grad()
            batch_loss = 0.0
            for group in groups:
                if len(group) < 2:
                    continue
                batch_loss = batch_loss + self.query_loss_for_group(group)
            batch_loss.backward()
            optimizer.step()
            losses.append(batch_loss.item())
        return np.mean(losses)

    def query_loss_for_group(self, group):
        half = len(group) // 2
        support_users = group[:half]
        query_users = group[half:]

        # learning phase eq 2
        parameters = dict(self.meta_network.named_parameters())
        adapted_parameters = self.one_step_on_support_users(parameters, support_users)

        # cold start phase equation 3
        query_loss = self.loss_for_users(adapted_parameters, query_users)
        return query_loss

    def one_step_on_support_users(self, parameters, support_users):
        support_loss = self.loss_for_users(parameters, support_users)
        parameter_names = list(parameters.keys())
        parameter_values = list(parameters.values())
        gradients = torch.autograd.grad(support_loss, parameter_values, create_graph=True)

        adapted_parameters = {}
        for index in range(len(parameter_names)):
            name = parameter_names[index]
            step = self.inner_learning_rate * gradients[index]
            adapted_parameters[name] = parameter_values[index] - step
        return adapted_parameters

    def loss_for_users(self, parameters, users):
        user_ids, item_ids, labels = self.target_rows_for_users(users)
        model = self.runner.model

        source_user_vectors = model.src_model.uid_embedding(user_ids)
        mapped_user_vectors = functional_call(self.meta_network, parameters, (source_user_vectors,))
        target_item_vectors = model.tgt_model.iid_embedding(item_ids)

        scores = (mapped_user_vectors * target_item_vectors).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        return loss

    def target_rows_for_users(self, users):
        runner = self.runner
        meta_ratings = runner.meta_ratings
        device = meta_ratings.device

        is_row_of_these_users = torch.isin(meta_ratings[:, 0], users)
        positive_users = meta_ratings[is_row_of_these_users, 0]
        positive_items = meta_ratings[is_row_of_these_users, 1]
        positive_labels = torch.ones(len(positive_users), device=device)

        negative_users = positive_users.repeat_interleave(runner.settings["negatives_per_positive"])
        number_of_negatives = len(negative_users)
        negative_items = torch.randint(runner.number_of_source_items, runner.number_of_items,
                                       (number_of_negatives,), device=device)
        negative_labels = torch.zeros(number_of_negatives, device=device)

        user_ids = torch.cat([positive_users, negative_users])
        item_ids = torch.cat([positive_items, negative_items])
        labels = torch.cat([positive_labels, negative_labels])
        return user_ids, item_ids, labels

    def train_stage(self):
        def one_epoch(optimizer, setting):
            return self.meta_epoch(optimizer)

        self.runner.tune_stage(self.stage_name, self.runner.learning_rate_settings(), one_epoch,
                               self.model_name, self.runner.validation_for_bridge, self.trainable_module())

    def after_stage(self):
        pass