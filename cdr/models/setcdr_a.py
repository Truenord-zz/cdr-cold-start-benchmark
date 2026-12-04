import math

import torch
from torch import nn

from cdr.models.setcdr_p import SetCDRModelP
"""used guide: https://medium.com/@wangdk93/multihead-attention-from-scratch-6fd6f99b9651 to build this"""
"""Paper says they build set cdr A like modules, so we build small classes with similar modules"""

class MultiHeadAttention(nn.Module):
    """MHA (Q, K, V) section 2.2"""
    def __init__(self, set_size, number_of_heads, dropout):
        super().__init__()
        assert set_size % number_of_heads == 0, "set size should be divisible by number of heads"

        self.number_of_heads = number_of_heads
        self.head_size = set_size // number_of_heads

        self.W_q = nn.Linear(set_size, set_size)
        self.W_k = nn.Linear(set_size, set_size)
        self.W_v = nn.Linear(set_size, set_size)
        self.W_o = nn.Linear(set_size, set_size)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, vectors):
        user_count, element_count, set_size = vectors.shape
        split_vectors = vectors.view(user_count, element_count, self.number_of_heads, self.head_size)
        return split_vectors.transpose(1, 2)

    def combine_heads(self, vectors):
        user_count, number_of_heads, element_count, head_size = vectors.shape
        moved_vectors = vectors.transpose(1, 2).contiguous()
        return moved_vectors.view(user_count, element_count, number_of_heads * head_size)

    def scaled_dot_product_attention(self, Q, K, V, key_padding_mask=None):
        """Attn(Q, K, V) = Softmax(Q K^T / sqrt(d))V     section 2.2"""
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_size)

        if key_padding_mask is not None:
            padding_per_score = key_padding_mask[:, None, None, :]
            attention_scores = attention_scores.masked_fill(padding_per_score, -1e9)

        attention_probabilities = torch.softmax(attention_scores, dim=-1)
        attention_probabilities = self.dropout(attention_probabilities)
        output = torch.matmul(attention_probabilities, V)
        return output

    def forward(self, Q, K, V, key_padding_mask=None):
        """MHA(Q, K, V) = Concat(Attn(Q*W_Q, K*W_K, V*W_V) but done for all heads in H, and then  * W_O""" 

        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        attended = self.scaled_dot_product_attention(Q, K, V, key_padding_mask)

        return self.W_o(self.combine_heads(attended))

class MultiheadAttentionBlock(nn.Module):
    """MAB(X, Y) is in section 2.2

       H = LayerNorm(X + MHA(X, Y, Y))
       MAB(X, Y) = LayerNorm(H + rFF(H))
       """

    def __init__(self, set_size, hidden_size, number_of_heads, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(set_size, number_of_heads, dropout)
        self.attention_norm = nn.LayerNorm(set_size)
        self.feedforward = nn.Sequential(
            nn.Linear(set_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, set_size)
        )
        self.feedforward_norm = nn.LayerNorm(set_size)

    def forward(self, X, Y, key_padding_mask=None):
        attended = self.attention(X, Y, Y, key_padding_mask=key_padding_mask)
        H = self.attention_norm(X + attended)
        feedforward_output = self.feedforward(H)
        return self.feedforward_norm(H + feedforward_output)


class SetCDRModelA(SetCDRModelP):
    """set cdr model A"""
    model_name = "SetCDR-A" # Attention based encoding with pooling
    stage_name = "SetCDR-A network"  # for checkopoint files
    variant = "a" # can also be "p"
    extra_checkpoint_setting_names = SetCDRModelP.extra_checkpoint_setting_names + ["setcdr_heads", 
                                                                                    "setcdr_inducing_points",
                                                                                    "setcdr_stacks",
                                                                                    "setcdr_dropout"]

    def __init__(self, number_of_items, embedding_size, hidden_size, number_of_heads, number_of_inducing_points, number_of_stacks, dropout, loss_name="mse"):
        super(SetCDRModelA, self).__init__(number_of_items, embedding_size, hidden_size, loss_name)
        set_size = self.interaction_size

        # ISAB eq 1
        self.inducing_points = nn.ParameterList()
        self.inducing_blocks = nn.ModuleList()
        self.set_blocks = nn. ModuleList()

        for stack in range(number_of_stacks):
            self.inducing_points.append(nn.Parameter(torch.empty(1, number_of_inducing_points, set_size)))
            self.inducing_blocks.append(MultiheadAttentionBlock(set_size, hidden_size, number_of_heads, dropout))
            self.set_blocks.append(MultiheadAttentionBlock(set_size, hidden_size, number_of_heads, dropout))

        # PMA with one learnable set of seed vector S , eq 2 and eq 6
        self.seed = nn.Parameter(torch.empty(1, 1, set_size))
        self.pooling_block = MultiheadAttentionBlock(set_size, hidden_size, number_of_heads, dropout)

        # 3.2.4 f(z_u , e_i)
        self.predictor = nn.Sequential(
            nn.Linear(set_size + embedding_size , hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        # phi and rho are in setcdr p, not needed here
        del self.phi
        del self.rho
        #important for rest params and paramlist!

        self.reset_parameters()

    def UserRepresentation(self, items, ratings, domains):
        """eq 6"""
        # get X_u from eq 4
        user_item_embeddings = self.EmbedInteractions(items, ratings, domains)
        padding_mask = items == self.padding_index
        user_count = len(user_item_embeddings)

        # Z_u = ISAB(X_u)
        # ISAB(X) = MAB(X, MAB(I, X))
        encoded_interactions = user_item_embeddings
        for stack in range(len(self.set_blocks)):
            inducing_points = self.inducing_points[stack].expand(user_count, -1, -1)
            inducing_summary = self.inducing_blocks[stack](inducing_points, encoded_interactions, key_padding_mask=padding_mask)
            encoded_interactions = self.set_blocks[stack](encoded_interactions, inducing_summary)

        # z_u = PMA(Z_u)
        # PMA(Z) = MAB(S, Z)
        seed = self.seed.expand(user_count, -1, -1)
        pooled_interactions = self.pooling_block(seed, encoded_interactions, key_padding_mask=padding_mask)
        user_representation = pooled_interactions.squeeze(1)

        return user_representation

    def reset_parameters(self):
        # external runner cant set seeds or inducing points
        for inducing_points in self.inducing_points:
            nn.init.xavier_uniform_(inducing_points)
        nn.init.xavier_uniform_(self.seed)

     #tatic factory method
    @classmethod
    def FromRunner(cls, runner):
        settings = runner.settings
        hidden_size = settings.get("setcdr_hidden_size", 2 * runner.embedding_size)
        model = cls(runner.number_of_items, runner.embedding_size, hidden_size,
                    settings.get("setcdr_heads", 4),
                    settings.get("setcdr_inducing_points", 4),
                    settings.get("setcdr_stacks", 1),
                    settings.get("setcdr_dropout", 0.0),
                    settings.setdefault("setcdr_loss", "bce"))
        model.runner = runner
        # one checkpoint per learning rate, so jobs with different learning rates do not share a checkpoint file
        chosen_learning_rate = settings.get("setcdr_learning_rate")
        if chosen_learning_rate is not None:
            model.stage_name = f"{cls.stage_name} lr{chosen_learning_rate}"
        return model.to(runner.device)