import numpy as np
import torch.nn.functional as F

class EmcdrModel:
    model_name = "EMCDR"
    stage_name = "EMCDR mapping"
    always_cosine = False
    extra_checkpoint_setting_names = ["mapping"]

    def __init__(self, runner):
        self.runner = runner

        runner.model.mapping = runner.build_mapping()

    def trainable_module(self):
        return self.runner.model.mapping

    def user_vectors(self, users):
        source_user_vectors = self.runner.model.src_model.uid_embedding(users)
        return self.runner.model.mapping(source_user_vectors)

    def mapping_epoch(self, optimizer):
        losses = []
        for users in self.runner.batches(self.runner.bridge_users, self.runner.settings["batchsize_map"]):
            mapped_users, target_users = self.runner.model(users, "train_map")
            loss = F.mse_loss(mapped_users, target_users)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    def train_stage(self):
        def one_epoch(optimizer, setting):
            return self.mapping_epoch(optimizer)

        self.runner.tune_stage(self.stage_name, self.runner.learning_rate_settings(), one_epoch,
                               self.model_name, self.runner.validation_for_bridge, self.trainable_module())

    def after_stage(self):
        pass