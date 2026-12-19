"""
DMCDR (Li et al., KDD 2025): a diffusion model makes the target user vector, guided by the user's source history.

fficial code at https://github.com/lxd0622/DMCDR (commit c774615) 
We use same settings as this commit

We use each users own history by setting batch_first=True
User and item embeddings come from our own MF based models, similar to other models, 
and the training loss is BCE instead of rating MSE, however using MSE instead should be easy.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class DMCDRModel(nn.Module):
    model_name = "DMCDR"
    stage_name = "DMCDR diffusion"
    always_cosine = False  # its dot product like emcdr
    extra_checkpoint_setting_names = ["dmcdr_diffusion_steps", "dmcdr_guidance_strength", "dmcdr_encoder_layers",
                                      "dmcdr_loss"]

    def __init__(self, runner):
        super().__init__()
        self.runner = runner
        embedding_size = runner.embedding_size
        settings = runner.settings

        # settings
        self.number_of_diffusion_steps = settings.get("dmcdr_diffusion_steps", 200) # paper tunes this {50,100,200,500,1000}
        self.guidance_strength = settings.get("dmcdr_guidance_strength", 2.0) # paper tunes, omega: {0,1,2,3,4,5}.
        number_of_encoder_layers = settings.get("dmcdr_encoder_layers", 6) # paper tunes {2,3,4,5,6},
        self.probability_of_unconditional_guidance = 0.1
        self.diffusion_loss_weight = 0.02 # paper says 0.01
        self.users_per_batch = 128 # same in paper and code
        self.target_items_per_user = 20 # from the official code, the paper does not say

        # "mse" is the loss of the paper, "bce" is the loss of our other models
        self.loss_name = settings.setdefault("dmcdr_loss", "bce")

        # noise schedule from official codebase
        beta_minimum = 0.1
        beta_maximum = 10.0
        beta_scale = 0.3 # paper tunes this {0.1, 0.3, 0.5, 0.7 and 0.9}

        number_of_steps = self.number_of_diffusion_steps
        step_positions = torch.linspace(1, 2 * number_of_steps + 1, number_of_steps)
        constant_part = beta_minimum / number_of_steps
        growing_part = step_positions * 0.5 * (beta_maximum - beta_minimum) / (number_of_steps * number_of_steps)
        exponent = -constant_part - growing_part
        betas = beta_scale * (1 - torch.exp(exponent))

        alphas = 1 - betas
        alphas_cumulative = torch.cumprod(alphas, dim=0)
        first_value = torch.ones(1)
        alphas_cumulative_previous = torch.cat([first_value, alphas_cumulative[:-1]])

        posterior_mean_coefficient_start = betas * torch.sqrt(alphas_cumulative_previous) / (1 - alphas_cumulative)
        posterior_mean_coefficient_current = (1 - alphas_cumulative_previous) * torch.sqrt(alphas) / (1 - alphas_cumulative)
        posterior_variance = betas * (1 - alphas_cumulative_previous) / (1 - alphas_cumulative)

        device = runner.device
        self.square_root_alphas_cumulative = torch.sqrt(alphas_cumulative).to(device)
        self.square_root_one_minus_alphas_cumulative = torch.sqrt(1 - alphas_cumulative).to(device)
        self.posterior_mean_coefficient_start = posterior_mean_coefficient_start.to(device)
        self.posterior_mean_coefficient_current = posterior_mean_coefficient_current.to(device)
        self.posterior_variance = posterior_variance.to(device)

        # preference encoder reads the user's last source items and gives one guidance vector
        self.history_dropout = nn.Dropout(0.1)
        self.norm_before_encoder = nn.LayerNorm(embedding_size)
        # settings taken from code
        # batch_first=True so attention runs over the user's own history as the paper describes,
        # they have batch first = False, it looks to me like unintentional neighbourhood aggegation, or something like it by aggregating the batch users
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_size, nhead=8, dropout=0.1, batch_first=True)
        self.preference_encoder = nn.TransformerEncoder(encoder_layer, num_layers=number_of_encoder_layers)
        self.norm_after_encoder = nn.LayerNorm(embedding_size)
        self.norm_after_mask = nn.LayerNorm(embedding_size)

        # instead of guidance vector for unguided prediction
        self.unconditional_guidance = nn.Embedding(1, embedding_size)

        # step number to a vector for the denoiser
        self.step_network = nn.Sequential(
            nn.Linear(embedding_size, 2 * embedding_size),
            nn.GELU(),
            nn.Linear(2 * embedding_size, embedding_size),
        )

        # [noisy user vector, guidance vector, step vector]
        denoiser_input_size = 3 * embedding_size
        self.denoiser = nn.Linear(denoiser_input_size, embedding_size)

        self.to(device)
        # attached to runner.model from rankiing runner
        runner.model.dmcdr = self

    def reset_parameters(self):
        # our runner calls reset_parameters() on every layer between learning rates,
        # attn layers only have _reset_parameters so that goes here
        for layer in self.modules():
            is_attention_layer = isinstance(layer, nn.MultiheadAttention)
            if is_attention_layer:
                layer._reset_parameters()

    def sinusoidal_step_embedding(self, steps):
        half_size = self.runner.embedding_size // 2
        frequency_numbers = torch.arange(half_size, device=steps.device)
        frequency_spacing = math.log(10000) / (half_size - 1)
        frequencies = torch.exp(-frequency_numbers * frequency_spacing)

        angles = steps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        sin_part = torch.sin(angles)
        cos_part = torch.cos(angles)
        return torch.cat([sin_part, cos_part], dim=1)

    def guidance_vectors(self, users, replace_some_with_null_token):
        # one guidance vector per user, made from the user's last source items
        histories = self.runner.history_table[users]
        source_model = self.runner.model.src_model
        history_item_vectors = source_model.iid_embedding(histories)
        history_item_vectors = self.history_dropout(history_item_vectors)

        # just like official code base, we use same padding
        is_real_item = (histories != 0).float().unsqueeze(2)
        history_item_vectors = history_item_vectors * is_real_item

        encoder_input = self.norm_before_encoder(history_item_vectors)
        encoded_history = self.preference_encoder(encoder_input)
        encoded_history = self.norm_after_encoder(encoded_history)
        encoded_history = encoded_history * is_real_item
        encoded_history = self.norm_after_mask(encoded_history)

        # mean is taken exactly like the official codebase
        guidance = encoded_history.mean(dim=1)

        if replace_some_with_null_token:
            # some users get null taken, forcing the model to also learn unguided prediction
            random_numbers = torch.rand(len(users), device=guidance.device)
            use_null_token = random_numbers < self.probability_of_unconditional_guidance
            null_guidance = self.null_guidance_vectors(len(users))
            guidance = guidance.clone()
            guidance[use_null_token] = null_guidance[use_null_token]

        return guidance

    def null_guidance_vectors(self, number_of_users):
        # the null token is row 0 of a one-row embedding, so every user looks up index 0
        zero_indices = torch.zeros(number_of_users, dtype=torch.long, device=self.runner.device)
        return self.unconditional_guidance(zero_indices)

    def recommendation_loss(self, scores, labels):
        # preprocessing expects bce to have binary and mse to have 1 to 5 or whatever
        if self.loss_name == "mse":
            return F.mse_loss(scores, labels)
        if self.loss_name == "bce":
            return F.binary_cross_entropy_with_logits(scores, labels)
        raise ValueError(f"dmcdr_loss must be 'mse' or 'bce', not {self.loss_name}")

    def predict_clean_user_vectors(self, noisy_user_vectors, guidance, steps):
        step_vectors = self.sinusoidal_step_embedding(steps)
        step_vectors = self.step_network(step_vectors)
        denoiser_input = torch.cat([noisy_user_vectors, guidance, step_vectors], dim=1)
        return self.denoiser(denoiser_input)

    def add_noise(self, clean_user_vectors, steps):
        #t = sqrt(alpha_cumulative) * clean + sqrt(1 - alpha_cumulative) * noise
        noise = torch.randn_like(clean_user_vectors)
        clean_part = self.square_root_alphas_cumulative[steps].unsqueeze(1) * clean_user_vectors
        noise_part = self.square_root_one_minus_alphas_cumulative[steps].unsqueeze(1) * noise
        return clean_part + noise_part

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

        # load_task keeps only the positive ratings, so random target items are added with label 0, like SetCDR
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
        with torch.no_grad():
            # the MF item vectors are frozen
            row_item_vectors = runner.model.tgt_model.iid_embedding(row_items)
        scores = (row_user_vectors * row_item_vectors).sum(dim=1)
        return scores, labels


    # negative sampling
    def train_one_epoch(self, optimizer):
        runner = self.runner
        losses = []
        for users in runner.batches(runner.bridge_users, self.users_per_batch):
            with torch.no_grad():
                # take embeddings from our MF models
                clean_user_vectors = runner.model.tgt_model.uid_embedding(users)

            guidance = self.guidance_vectors(users, replace_some_with_null_token=True)
            steps = torch.randint(0, self.number_of_diffusion_steps, (len(users),), device=users.device)
            noisy_user_vectors = self.add_noise(clean_user_vectors, steps)
            predicted_user_vectors = self.predict_clean_user_vectors(noisy_user_vectors, guidance, steps)

            # paper actually weights each step by alpha_cumulative_previous / (2 * variance)
            # here every step has the same weight
            diffusion_loss = F.mse_loss(predicted_user_vectors, clean_user_vectors)

            # the code uses at most 20 target ratings per user, we use all of them
            scores, labels = self.scores_and_labels(predicted_user_vectors, users)
            recommendation_loss = self.recommendation_loss(scores, labels)

            loss = recommendation_loss + self.diffusion_loss_weight * diffusion_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    def trainable_module(self):
        return self

    def denoise_one_step(self, current_user_vectors, guidance, null_guidance, step_number, noise_generator):
        number_of_users = len(current_user_vectors)
        device = current_user_vectors.device
        steps = torch.full((number_of_users,), step_number, dtype=torch.long, device=device)

        # classifier-free guidance (1 + w) * guided prediction - w * unguided prediction
        guided_prediction = self.predict_clean_user_vectors(current_user_vectors, guidance, steps)
        unguided_prediction = self.predict_clean_user_vectors(current_user_vectors, null_guidance, steps)
        guided_part = (1 + self.guidance_strength) * guided_prediction
        unguided_part = self.guidance_strength * unguided_prediction
        predicted_clean_user_vectors = guided_part - unguided_part

        start_part = self.posterior_mean_coefficient_start[step_number] * predicted_clean_user_vectors
        current_part = self.posterior_mean_coefficient_current[step_number] * current_user_vectors
        mean_of_previous_step = start_part + current_part

        # mean without noise like official codebase
        if step_number == 0:
            return mean_of_previous_step

        noise = torch.randn(current_user_vectors.shape, generator=noise_generator, device=device)
        standard_deviation = torch.sqrt(self.posterior_variance[step_number])
        return mean_of_previous_step + standard_deviation * noise

    def user_vectors(self, users):
        runner = self.runner

        current_user_vectors = runner.model.tgt_model.uid_embedding(users)

        guidance = self.guidance_vectors(users, replace_some_with_null_token=False)
        null_token = self.unconditional_guidance.weight[0]
        null_guidance = null_token.expand_as(guidance)

        # fixed seed meaning val and test will always have the same here!
        noise_generator = torch.Generator(device=users.device)
        noise_generator.manual_seed(0)

        last_step = self.number_of_diffusion_steps - 1
        for step_number in range(last_step, -1, -1):
            current_user_vectors = self.denoise_one_step(current_user_vectors, guidance, null_guidance,
                                                         step_number, noise_generator)
        return current_user_vectors

    def train_stage(self):
        runner = self.runner
        # meta is overlapping users
        training_table = runner.task["train_meta"]
        self.target_positive_rows = runner.as_tensor(training_table[["uid", "iid"]].values)

        def one_epoch(optimizer, setting):
            return self.train_one_epoch(optimizer)

        runner.tune_stage(self.stage_name, runner.learning_rate_settings(), one_epoch,
                          self.model_name, runner.validation_for_bridge, self)

    def after_stage(self):
        pass