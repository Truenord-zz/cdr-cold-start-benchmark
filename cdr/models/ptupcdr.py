import torch

class PtupcdrModel:
    """PTUPCDR"""
    model_name = "PTUPCDR"
    stage_name = "PTUPCDR meta network"
    always_cosine = False
    extra_checkpoint_setting_names = []

    def __init__(self, runner):
        # nothing is built here, its part of ptupcdrs own runner
        self.runner = runner

    def trainable_module(self):
        return self.runner.model.meta_net

    def user_vectors(self, users):
        model = self.runner.model
        source_user_vectors = model.src_model.uid_embedding(users)
        histories = self.runner.history_table[users]
        history_item_vectors = model.src_model.iid_embedding(histories)
        personal_mapping = model.meta_net(history_item_vectors, histories)
        personal_mapping = personal_mapping.view(-1, self.runner.embedding_size, self.runner.embedding_size)
        mapped_users = torch.bmm(source_user_vectors.unsqueeze(1), personal_mapping)
        return mapped_users.squeeze(1)

    def train_stage(self):
        runner = self.runner

        def one_epoch(optimizer, setting):
            return runner.binary_cross_entropy_epoch(runner.meta_ratings, runner.settings["batchsize_meta"], optimizer,
                                                     "train_meta", runner.number_of_source_items, runner.number_of_items)

        runner.tune_stage(self.stage_name, runner.learning_rate_settings(), one_epoch,
                          self.model_name, runner.validation_for_bridge, self.trainable_module())

    def after_stage(self):
        pass
