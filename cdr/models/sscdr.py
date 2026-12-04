import numpy as np
import torch
import torch.nn.functional as F

def project_to_unit_ball(vectors):
    lengths = vectors.norm(dim=1, keepdim=True)
    divisors = torch.where(lengths > 1, lengths, torch.ones_like(lengths))
    return vectors / divisors

def sample_source_items(runner, users):
    # one random item among all of the user's source items as positive, one random source item as negative
    item_counts = runner.source_item_count[users]
    if (item_counts == 0).any():
        raise ValueError("a bridge user has no source training items")
    random_offsets = (torch.rand(len(users), device=runner.device) * item_counts).long()
    positions = runner.first_source_item[users] + random_offsets
    positive_items = runner.source_items_by_user[positions]
    # a negative that happens to be in the user's history is not resampled, it is rare
    negative_items = torch.randint(0, runner.number_of_source_items, (len(users),), device=runner.device)
    return positive_items, negative_items

def sscdr_mapping_epoch(runner, mapping, optimizer, unsupervised_weight):
    triplet_loss = torch.nn.TripletMarginLoss(margin=runner.settings["triplet_margin"])
    model = runner.model
    losses = []
    for users in runner.batches(runner.bridge_users, runner.settings["batchsize_map"]):
        # the embeddings are fixed, only the mapping is trained
        with torch.no_grad():
            source_users = model.src_model.uid_embedding(users)
            target_users = model.tgt_model.uid_embedding(users)
        supervised_loss = F.mse_loss(mapping(source_users), target_users)

        positive_items, negative_items = sample_source_items(runner, users)
        with torch.no_grad():
            positive_item_vectors = model.src_model.iid_embedding(positive_items)
            negative_item_vectors = model.src_model.iid_embedding(negative_items)
        anchors = project_to_unit_ball(target_users)
        positives = project_to_unit_ball(mapping(positive_item_vectors))
        negatives = project_to_unit_ball(mapping(negative_item_vectors))
        unsupervised_loss = triplet_loss(anchors, positives, negatives)

        loss = supervised_loss + unsupervised_weight * unsupervised_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return np.mean(losses)

# when H is 0
class SscdrNaiveModel:
    """SSCDR mapping use the source user vector  directly"""
    model_name = "SSCDR-naive"
    stage_name = "SSCDR-naive mapping"
    # SSCDR maps to the unit ball, so always scored with cosine
    always_cosine = True
    extra_checkpoint_setting_names = ["mapping"]

    def __init__(self, runner):
        self.runner = runner
        self.mapping = runner.build_mapping()

    def trainable_module(self):
        return self.mapping

    def user_vectors(self, users):
        source_user_vectors = self.runner.model.src_model.uid_embedding(users)
        return self.mapping(source_user_vectors)

    def train_stage(self):
        # the learning rate is tuned together with the loss weight, over the same learning rates as the other models
        settings = []
        for learning_rate in self.runner.settings["learning_rates"]:
            for unsupervised_weight in self.runner.settings["unsupervised_weights"]:
                settings.append({"learning_rate": learning_rate, "unsupervised_weight": unsupervised_weight})

        def one_epoch(optimizer, setting):
            return sscdr_mapping_epoch(self.runner, self.mapping, optimizer, setting["unsupervised_weight"])

        self.runner.tune_stage(self.stage_name, settings, one_epoch, self.model_name,
                               self.runner.validation_for_bridge, self.mapping)

    def after_stage(self):
        pass

class SscdrModel: # uses neighborhood aggregatin, with multihop where h 1 to 4
    """users in the source domain use H-hop over theirneighbourhood and are then mapped."""
    model_name = "SSCDR"
    stage_name = "SSCDR mapping"
    always_cosine = True
    extra_checkpoint_setting_names = ["mapping", "neighbourhood_hops"]

    def __init__(self, runner):
        self.runner = runner
        self.mapping = runner.build_mapping()
        # number of hops, for tuning
        self.hops = None
        self.neighbourhood_user_tables = {}
        # its for tuning little by little, otherwise runs get too slow, because grid is too big
        self.chosen_learning_rate = runner.settings.get("sscdr_learning_rate")
        if self.chosen_learning_rate is not None:
            self.stage_name = f"{self.stage_name} lr{self.chosen_learning_rate}"

    def trainable_module(self):
        return self.mapping

    def source_adjacency(self, size):
        # users x items matrix of the source training ratings, duplicate ratings count 1 time
        users = self.runner.source_ratings[:, 0]
        items = self.runner.source_ratings[:, 1]
        indices = torch.stack([users, items])
        values = torch.ones(len(users), device=self.runner.device)
        adjacency = torch.sparse_coo_tensor(indices, values, size).coalesce()
        ones = torch.ones_like(adjacency.values())
        return torch.sparse_coo_tensor(adjacency.indices(), ones, size).coalesce()

    def neighbourhood_user_vectors(self, hops):
        """
        equations 6 and 7 in the paper
        """
        if hops in self.neighbourhood_user_tables:
            return self.neighbourhood_user_tables[hops]

        with torch.no_grad():
            user_vectors = self.runner.model.src_model.uid_embedding.weight.detach()
            item_vectors = self.runner.model.src_model.iid_embedding.weight.detach()

            adjacency = self.source_adjacency((len(user_vectors), len(item_vectors)))
            adjacency_transposed = adjacency.t().coalesce()
            items_per_user = torch.sparse.sum(adjacency, dim=1).to_dense().unsqueeze(1)
            users_per_item = torch.sparse.sum(adjacency, dim=0).to_dense().unsqueeze(1)
            for hop in range(hops):
                summed_item_vectors = torch.sparse.mm(adjacency, item_vectors)
                summed_user_vectors = torch.sparse.mm(adjacency_transposed, user_vectors)
                next_user_vectors = (user_vectors + summed_item_vectors) / (items_per_user + 1)
                next_item_vectors = (item_vectors + summed_user_vectors) / (users_per_item + 1)
                user_vectors = next_user_vectors
                item_vectors = next_item_vectors

        self.neighbourhood_user_tables[hops] = user_vectors
        return user_vectors

    def user_vectors(self, users):
        aggregated_user_vectors = self.neighbourhood_user_vectors(self.hops)[users]
        return self.mapping(aggregated_user_vectors)

    def train_stage(self):
        # the loss weight and the number of hops are tuned together, like in the paper
        learning_rates = self.runner.settings["learning_rates"]
        if self.chosen_learning_rate is not None:
            learning_rates = [self.chosen_learning_rate]
        settings = []
        for learning_rate in learning_rates:
            for unsupervised_weight in self.runner.settings["unsupervised_weights"]:
                for hops in self.runner.settings["neighbourhood_hops"]:
                    settings.append({"learning_rate": learning_rate, "unsupervised_weight": unsupervised_weight,
                                     "neighbourhood_hops": hops})

        def one_epoch(optimizer, setting):
            # the hops are only used when the validation users are inferred after the epoch
            self.hops = setting["neighbourhood_hops"]
            return sscdr_mapping_epoch(self.runner, self.mapping, optimizer, setting["unsupervised_weight"])

        self.runner.tune_stage(self.stage_name, settings, one_epoch, self.model_name,
                               self.runner.validation_for_bridge, self.mapping)

    def after_stage(self):
        self.hops = self.runner.chosen_settings[self.stage_name]["neighbourhood_hops"]