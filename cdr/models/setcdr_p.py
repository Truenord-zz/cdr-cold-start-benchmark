import numpy as np
import torch
from torch import nn

from cdr.config import HISTORY_LENGTH

class SetCDRModelP(nn.Module):
    """set cdr model P"""
    stage_name = "SetCDR-P network"
    model_name = "SetCDR-P"
    always_cosine = False
    extra_checkpoint_setting_names = ["setcdr_hidden_size", "setcdr_set_size", "setcdr_loss", "setcdr_negatives_per_positive",
                                      "setcdr_learning_rate"]
    source_domain = 0
    target_domain = 1

    def __init__(self, number_of_items, embedding_size, hidden_size, loss_name="mse"):
        super(SetCDRModelP, self).__init__()
        self.loss_name = loss_name  # "mse" or "bce"
        # Embed(i, r, d)  section 3.2.1
        self.padding_index = number_of_items
        self.padding_rating = 0
        self.item_embedding = nn.Embedding(number_of_items + 1, embedding_size, padding_idx=self.padding_index)
        
        self.rating_embedding = nn.Embedding(6, embedding_size, padding_idx=self.padding_rating)  # ratings 1 to 5 , 0 indexed so what is 0?
        self.domain_embedding = nn.Embedding(2, embedding_size) # 0 = source, 1 = target, used for domain indicator: 'd_i' in equation 3

        self.interaction_size = embedding_size * 3 # item, ratings and domain indication concatenated
        
        # phi teta eq 5
        # simple mlp with 2 layers, relu activation
        self.phi = nn.Sequential(
            nn.Linear(self.interaction_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # rho teta eq 5
        self.rho = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, embedding_size) # should embedding size be hidden size instead ? 
        )

        # 1) takes user representation from eq 5 setCDR-p or eq 6 for setCDR-A  
        # 2) takes target item embeddings = e_i 
        # then prediction is: r_estimate(u,i) = f_params (user_representation, target_item_embedding) 
        self.predictor = nn.Sequential(
            nn.Linear(embedding_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

        ## properties neccesary to use the harness and in run in the runners:
        # done
        self.runner = None
        self.set_items_per_user = None
        self.set_ratings_per_user = None
        self.set_domains_per_user = None

    def forward(self, items, ratings, domains, target_items):
        user_embeddings = self.UserRepresentation(items, ratings, domains)

        #  fix dimensions
        target_item_embeddings = self.item_embedding(target_items)
        num_target_items = len(target_items)
        user_embeddings = user_embeddings.expand(num_target_items, -1) # same z_u for all items in target domain 
        input = torch.cat([user_embeddings, target_item_embeddings], dim=1) # concatenated along the embedding dimension

        predicted_rating = self.predictor(input) 
        return predicted_rating.squeeze(1) # (m, 1) --> (m,)

    def loss(self, predicted_rating, true_rating):
        if self.loss_name == "mse":
            return nn.MSELoss()(predicted_rating, true_rating)
        if self.loss_name == "bce":
            if true_rating.max() > 1: 
                raise ValueError(f"bce uses binary labels and you didnt inside {self.model_name} ")
            return nn.BCEWithLogitsLoss()(predicted_rating, true_rating)
        raise ValueError(f"You didnt set a loss inside {self.model_name}") 

    def UserRepresentation(self, items, ratings, domains):
        """eq 5 """

        # get X_u from eq 4
        user_item_embeddings = self.EmbedInteractions(items, ratings, domains)  # (n, embedding_size * 3)
        #  element wise and pool
        encoded_interactions = self.phi(user_item_embeddings) # (n, hidden_size)
        is_real_item = (items != self.padding_index).unsqueeze(-1)
        encoded_interactions = encoded_interactions * is_real_item
        pooled_interactions = encoded_interactions.sum(dim=-2) # -2 here makes takes the sum of the second last here, i.e. the items! 
        user_representation = self.rho(pooled_interactions)

        return user_representation
    
    def EmbedInteractions(self, items, ratings, domains):
        """eq 4"""
        item_embeddings = self.item_embedding(items) # (n, embeddingsize) 
        rating_embeddings = self.rating_embedding(ratings) #  (n, embddingsize)
        domain_embeddings = self.domain_embedding(domains) # (n, embeddingsize)

        # X_u , dim 1 is colloumn wise concat , X_u is one user and all their interactions
        user_item_embeddings = torch.cat([item_embeddings, rating_embeddings, domain_embeddings], dim=-1)  # (n, embedding_size * 3)

        return user_item_embeddings

    # ---------------- harness ----------------
    # not logic from the paper but something that needs to be here for it to actually work

    def trainable_module(self):
        return self

    def set_inputs(self, users, predicted_items=None):
        items = self.set_items_per_user[users]
        ratings = self.set_ratings_per_user[users]
        domains = self.set_domains_per_user[users]

        # in training the predicted target item is also in train_tgt, so it is removed from the user's own set
        if predicted_items is not None:
            is_predicted_item = items == predicted_items.unsqueeze(1)
            items = items.masked_fill(is_predicted_item, self.padding_index)
            ratings = ratings.masked_fill(is_predicted_item, self.padding_rating)
            domains = domains.masked_fill(is_predicted_item, self.source_domain)
        return items, ratings, domains

    def uses_both_domains(self):
        return self.runner.settings.get("setcdr_set_domains", "source") == "both"

    def user_vectors(self, users):
        items, ratings, domains = self.set_inputs(users)
        return self.UserRepresentation(items, ratings, domains)

    def score_items(self, users, catalogue):
        # catalogue split in batches because we dont want memory crashes
        items_per_chunk = self.runner.settings.get("setcdr_items_per_chunk", 4096)
        user_representations = self.user_vectors(users)
        user_count = len(user_representations)

        score_chunks = []
        # collect scores in batches and concat it in the end
        for start in range(0, len(catalogue), items_per_chunk):
            chunk_items = catalogue[start:start + items_per_chunk]
            chunk_item_vectors = self.item_embedding(chunk_items)
            item_count = len(chunk_items)

            # python version for gpu of 
            #foreach (var user in users)
            #   foreach (var item in items)
            #       pairs.Add((user, item));
            user_rows = user_representations.repeat_interleave(item_count, dim=0) # user rows copied for each item
            # above have multiple rows for each user, so for each put a chunk of items
            item_rows = chunk_item_vectors.repeat(user_count, 1)

            predictor_input = torch.cat([user_rows, item_rows], dim=1)
            pair_scores = self.predictor(predictor_input)
            chunk_scores = pair_scores.view(user_count, item_count)
            score_chunks.append(chunk_scores)
        return torch.cat(score_chunks, dim=1) # item-user interactions are all concated onto same user

    def build_domain_set(self, rating_table, set_size, domain):
        runner = self.runner

        # error if input is malformed, 0 or 6 should not exist
        if rating_table["y"].min() < 1 or rating_table["y"].max() > 5:
            raise ValueError("SetCDR expects ratings between 1 and 5")

        # make arrays and pad
        set_items = np.full((runner.number_of_users, set_size), self.padding_index, dtype=np.int64)
        set_ratings = np.full((runner.number_of_users, set_size), self.padding_rating, dtype=np.int64)
        set_domains = np.full((runner.number_of_users, set_size), domain, dtype=np.int64)

        # group by uid, take last set, rememember unordered
        last_rows_per_user = rating_table.groupby("uid").tail(set_size)
        for user_id, user_rows in last_rows_per_user.groupby("uid"):
            number_of_items = len(user_rows)
            set_items[user_id, :number_of_items] = user_rows["iid"].values
            set_ratings[user_id, :number_of_items] = user_rows["y"].values
        return set_items, set_ratings, set_domains

    def build_set_tables(self):
        runner = self.runner
        set_size = runner.settings.get("setcdr_set_size", HISTORY_LENGTH)
        domain_sets = [self.build_domain_set(runner.task["train_src"], set_size, self.source_domain)]

        # with both domains the set gets up to set_size target items more, the paper's eq 3 has both domains
        if self.uses_both_domains():
            domain_sets.append(self.build_domain_set(runner.task["train_tgt"], set_size, self.target_domain))

        set_items = np.concatenate([items for items, ratings, domains in domain_sets], axis=1)
        set_ratings = np.concatenate([ratings for items, ratings, domains in domain_sets], axis=1)
        set_domains = np.concatenate([domains for items, ratings, domains in domain_sets], axis=1)

        self.set_items_per_user = torch.as_tensor(set_items, device=runner.device)
        self.set_ratings_per_user = torch.as_tensor(set_ratings, device=runner.device)
        self.set_domains_per_user = torch.as_tensor(set_domains, device=runner.device)

    def train_one_epoch(self, rows, optimizer):
        runner = self.runner
        negatives_per_positive = runner.settings.get("setcdr_negatives_per_positive",
                                                     runner.settings["negatives_per_positive"])
        losses = []
        # meta is overlapping users, its ptupcdr skeleton phrasing
        for positive_rows in runner.batches(rows, runner.settings["batchsize_meta"]):
            positive_users = positive_rows[:, 0]
            positive_items = positive_rows[:, 1]
            positive_labels = positive_rows[:, 2].float()

            # bce specific
            negative_users = positive_users.repeat_interleave(negatives_per_positive)
            negative_items = torch.randint(runner.number_of_source_items, runner.number_of_items,
                                           (len(negative_users),), device=runner.device)
            negative_labels = torch.zeros(len(negative_users), device=runner.device)

            batch_users = torch.cat([positive_users, negative_users])
            batch_items = torch.cat([positive_items, negative_items])
            labels = torch.cat([positive_labels, negative_labels])

            items, ratings, domains = self.set_inputs(batch_users, predicted_items=batch_items)

            # magic happens here
            predictions = self.forward(items, ratings, domains, batch_items)
            loss = self.loss(predictions, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    def train_stage(self):
        runner = self.runner
        self.build_set_tables()

        training_table = runner.task["train_meta"]
        user_item_rating_rows = runner.as_tensor(training_table[["uid", "iid", "y"]].values)

        def one_epoch(optimizer, setting):
            return self.train_one_epoch(user_item_rating_rows, optimizer)

        # with setcdr_learning_rate the job trains one learning rate of the grid, the jobs together cover the whole grid
        chosen_learning_rate = runner.settings.get("setcdr_learning_rate")
        if chosen_learning_rate is None:
            learning_rate_settings = runner.learning_rate_settings()
        else:
            learning_rate_settings = [{"learning_rate": chosen_learning_rate}]

        runner.tune_stage(self.stage_name, learning_rate_settings, one_epoch,
                          self.model_name, runner.validation_for_bridge, self)

    def after_stage(self):
        if self.set_items_per_user is None:
            # checkpoint
            self.build_set_tables()

    # static factory method
    @classmethod
    def FromRunner(cls, runner):
        hidden_size = runner.settings.get("setcdr_hidden_size", 2 * runner.embedding_size)
        loss_name = runner.settings.setdefault("setcdr_loss", "bce")
        model = cls(runner.number_of_items, runner.embedding_size, hidden_size, loss_name)
        model.runner = runner
        model.stage_name = cls.checkpoint_stage_name(runner.settings)
        return model.to(runner.device)

    @classmethod
    def checkpoint_stage_name(cls, settings):
        stage_name = cls.stage_name
        # sets with both domains get their own checkpoint, so the source-only checkpoints stay valid
        if settings.get("setcdr_set_domains", "source") == "both":
            stage_name = f"{stage_name} both domains"
        # one checkpoint per learning rate, so jobs with different learning rates do not share a checkpoint file
        chosen_learning_rate = settings.get("setcdr_learning_rate")
        if chosen_learning_rate is not None:
            stage_name = f"{stage_name} lr{chosen_learning_rate}"
        return stage_name