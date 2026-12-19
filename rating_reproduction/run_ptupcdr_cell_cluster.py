"""Runs one cell of the PTUPCDR reproduction (task, beta, seed, learning rate) with the authors' code.

--model base trains TGT, CMF, EMCDR and PTUPCDR in one run, like the authors' Run.main.
--model sscdr trains SSCDR's mapping with weight lambda and scores it without neighbourhood
aggregation (SSCDR-naive) and with 1 to 4 hops of aggregation (SSCDR).

MAE and RMSE are saved for every epoch, so the paper's numbers (lowest MAE and lowest RMSE over
the epochs, each on its own) and other choices can all be computed afterwards.
"""

import argparse
import json
import os
import random
import sys
import types

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import tqdm

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# the authors' code with their preprocessed data in data/ready, cloned by clone_external_code.sh
PTUPCDR_DIRECTORY = os.path.join(REPOSITORY_ROOT, 'external', 'WSDM2022-PTUPCDR')
RESULTS_DIRECTORY = os.path.join(REPOSITORY_ROOT, 'results', 'ptupcdr_rerun')

TRAIN_TEST_RATIO_FOR_BETA = {20: [0.8, 0.2], 50: [0.5, 0.5], 80: [0.2, 0.8]}
EPOCHS = 10
BASE_MODEL = 'MF'
TRIPLET_MARGIN = 1.0
NEIGHBOURHOOD_HOPS = [1, 2, 3, 4]


def pad_sequences(sequences, maxlen, padding='post'):
    # Same result as keras pad_sequences with its defaults truncating='pre' and value=0:
    # sequences longer than maxlen keep their last maxlen items.
    padded_sequences = np.zeros((len(sequences), maxlen), dtype='int32')

    for row, sequence in enumerate(sequences):
        kept_items = sequence[-maxlen:]
        number_of_kept_items = len(kept_items)
        if number_of_kept_items == 0:
            continue

        if padding == 'post':
            padded_sequences[row, :number_of_kept_items] = kept_items
        else:
            padded_sequences[row, -number_of_kept_items:] = kept_items

    return padded_sequences


# run.py only uses TensorFlow for keras.preprocessing.sequence.pad_sequences,
# so it gets the numpy version above instead of a TensorFlow install. The stand-in module
# is removed again right after the import, because torch looks for a real tensorflow.
sequence_module = types.SimpleNamespace(pad_sequences=pad_sequences)
preprocessing_module = types.SimpleNamespace(sequence=sequence_module)
tensorflow_module = types.ModuleType('tensorflow')
tensorflow_module.keras = types.SimpleNamespace(preprocessing=preprocessing_module)

sys.path.insert(0, PTUPCDR_DIRECTORY)
sys.modules['tensorflow'] = tensorflow_module
from run import Run  # noqa: E402
del sys.modules['tensorflow']


MODEL_AND_HOPS_FOR_PHASE = {
    'tgt': ('TGT', None),
    'aug': ('CMF', None),
    'emcdr': ('EMCDR', None),
    'ptupcdr': ('PTUPCDR', None),
    'naive': ('SSCDR-naive', 0),
}
for hops in NEIGHBOURHOOD_HOPS:
    MODEL_AND_HOPS_FOR_PHASE['hops' + str(hops)] = ('SSCDR', hops)


class EpochScoreLog:
    """Keeps every epoch's MAE and RMSE next to the authors' update_results."""

    def update_results(self, mae, rmse, phase):
        super().update_results(mae, rmse, phase)

        epoch_number = self.epochs_seen_per_phase.get(phase, 0) + 1
        self.epochs_seen_per_phase[phase] = epoch_number

        model_name, neighbourhood_hops = MODEL_AND_HOPS_FOR_PHASE[phase]
        self.epoch_scores.append({'model': model_name,
                                  'neighbourhood_hops': neighbourhood_hops,
                                  'epoch': epoch_number,
                                  'mae': mae,
                                  'rmse': rmse})


class BaseRun(EpochScoreLog, Run):
    def __init__(self, config):
        super().__init__(config)
        self.epoch_scores = []
        self.epochs_seen_per_phase = {}


class SSCDRRun(EpochScoreLog, Run):
    """SSCDR from run_grid.ipynb, with the multi-hop aggregation from cdr/ranking_runner.py."""

    def __init__(self, config):
        super().__init__(config)
        self.unsupervised_weight = config['unsupervised_weight']
        self.triplet_margin = config['triplet_margin']
        self.epoch_scores = []
        self.epochs_seen_per_phase = {}

        self.results = {'tgt_mae': 10, 'tgt_rmse': 10, 'naive_mae': 10, 'naive_rmse': 10}
        for hops in NEIGHBOURHOOD_HOPS:
            self.results['hops' + str(hops) + '_mae'] = 10
            self.results['hops' + str(hops) + '_rmse'] = 10

    def read_source_history(self):
        data = pd.read_csv(self.meta_path, header=None)
        data.columns = ['uid', 'iid', 'y', 'pos_seq']

        self.source_history = {}
        self.source_history_lookup = {}
        self.num_source_items = 0

        for uid, pos_seq in zip(data['uid'], data['pos_seq']):
            if uid in self.source_history:
                continue

            items = self.seq_extractor(pos_seq)
            items = items[items < self.iid_all]
            self.source_history[uid] = items
            self.source_history_lookup[uid] = set(items.tolist())

            if len(items):
                self.num_source_items = max(self.num_source_items, items.max() + 1)

    def sample_items(self, uids):
        positives = np.zeros(len(uids), dtype=np.int64)
        negatives = np.zeros(len(uids), dtype=np.int64)

        for row, uid in enumerate(uids.tolist()):
            interacted = self.source_history[uid]
            if len(interacted):
                positives[row] = np.random.choice(interacted)

            candidate = np.random.randint(self.num_source_items)
            while candidate in self.source_history_lookup[uid]:
                candidate = np.random.randint(self.num_source_items)
            negatives[row] = candidate

        return torch.from_numpy(positives), torch.from_numpy(negatives)

    @staticmethod
    def project_to_unit_ball(embeddings):
        squared_length = torch.sum(embeddings ** 2, dim=1, keepdim=True)
        divisor = torch.where(squared_length > 1, squared_length, torch.ones_like(squared_length))
        return embeddings / divisor

    def neighbourhood_user_tables(self, model):
        # SSCDR's multi-hop inference (equations 6 and 7): in every hop each user becomes the average of
        # itself and its source items, and each item the average of itself and its users.
        # The graph is all source training ratings; a rating given twice counts once.
        source_ratings = pd.read_csv(self.src_path, header=None)
        source_ratings.columns = ['uid', 'iid', 'y']

        with torch.no_grad():
            user_vectors = model.src_model.uid_embedding.weight.detach()
            item_vectors = model.src_model.iid_embedding.weight.detach()
            adjacency_size = (len(user_vectors), len(item_vectors))

            users = torch.tensor(source_ratings['uid'].values, dtype=torch.long)
            items = torch.tensor(source_ratings['iid'].values, dtype=torch.long)
            indices = torch.stack([users, items])
            counted_ratings = torch.sparse_coo_tensor(indices, torch.ones(len(users)), adjacency_size).coalesce()
            ones = torch.ones_like(counted_ratings.values())
            adjacency = torch.sparse_coo_tensor(counted_ratings.indices(), ones, adjacency_size).coalesce()
            adjacency_transposed = adjacency.t().coalesce()

            items_per_user = torch.sparse.sum(adjacency, dim=1).to_dense().unsqueeze(1)
            users_per_item = torch.sparse.sum(adjacency, dim=0).to_dense().unsqueeze(1)

            user_table_for_hops = {}
            for hop in range(1, max(NEIGHBOURHOOD_HOPS) + 1):
                summed_item_vectors = torch.sparse.mm(adjacency, item_vectors)
                summed_user_vectors = torch.sparse.mm(adjacency_transposed, user_vectors)
                next_user_vectors = (user_vectors + summed_item_vectors) / (items_per_user + 1)
                next_item_vectors = (item_vectors + summed_user_vectors) / (users_per_item + 1)
                user_vectors = next_user_vectors
                item_vectors = next_item_vectors
                user_table_for_hops[hop] = user_vectors

        return user_table_for_hops

    def train_bridge(self, model, data_map, optimizer, epoch):
        print(f'Training Epoch {epoch + 1}:')
        model.train()
        triplet_loss = torch.nn.TripletMarginLoss(margin=self.triplet_margin)

        for uids, _ in tqdm.tqdm(data_map, smoothing=0, mininterval=1.0):
            mapped_user, target_user = model(uids, 'train_map')
            supervised_loss = F.mse_loss(mapped_user, target_user)

            if self.unsupervised_weight == 0:
                loss = supervised_loss
            else:
                positive_items, negative_items = self.sample_items(uids)
                mapped_positive = model.mapping(model.src_model.iid_embedding(positive_items))
                mapped_negative = model.mapping(model.src_model.iid_embedding(negative_items))

                unsupervised_loss = triplet_loss(self.project_to_unit_ball(target_user),
                                                 self.project_to_unit_ball(mapped_positive),
                                                 self.project_to_unit_ball(mapped_negative))
                loss = supervised_loss + self.unsupervised_weight * unsupervised_loss

            model.zero_grad()
            loss.backward()
            optimizer.step()

    def eval_bridge(self, model, data_test, user_table_for_hops):
        print('Evaluating MAE:')
        model.eval()
        targets = []
        predictions_for_phase = {'naive': []}
        for hops in NEIGHBOURHOOD_HOPS:
            predictions_for_phase['hops' + str(hops)] = []

        with torch.no_grad():
            for X, y in tqdm.tqdm(data_test, smoothing=0, mininterval=1.0):
                user_ids = X[:, 0]
                item_vectors = model.tgt_model.iid_embedding(X[:, 1])

                naive_user_vectors = model.mapping(model.src_model.uid_embedding(user_ids))
                naive_predictions = torch.sum(naive_user_vectors * item_vectors, dim=1)
                predictions_for_phase['naive'].extend(naive_predictions.tolist())

                for hops in NEIGHBOURHOOD_HOPS:
                    aggregated_user_vectors = user_table_for_hops[hops][user_ids]
                    mapped_user_vectors = model.mapping(aggregated_user_vectors)
                    hop_predictions = torch.sum(mapped_user_vectors * item_vectors, dim=1)
                    predictions_for_phase['hops' + str(hops)].extend(hop_predictions.tolist())

                targets.extend(y.squeeze(1).tolist())

        targets = torch.tensor(targets).float()
        absolute_error = torch.nn.L1Loss()
        squared_error = torch.nn.MSELoss()

        mae_and_rmse_for_phase = {}
        for phase, predictions in predictions_for_phase.items():
            predictions = torch.tensor(predictions)
            mae = absolute_error(targets, predictions).item()
            rmse = torch.sqrt(squared_error(targets, predictions)).item()
            mae_and_rmse_for_phase[phase] = (mae, rmse)

        return mae_and_rmse_for_phase

    def main(self):
        model = self.get_model()
        data_src, data_tgt, _, data_map, _, data_test = self.get_data()
        optimizer_src, optimizer_tgt, _, _, optimizer_map = self.get_optimizer(model)
        criterion = torch.nn.MSELoss()
        self.read_source_history()

        self.TgtOnly(model, data_tgt, data_test, criterion, optimizer_tgt)

        print('=====CDR Pretraining=====')
        for epoch in range(self.epoch):
            self.train(data_src, model, criterion, optimizer_src, epoch, stage='train_src')

        # the source vectors are fixed from here on, so the aggregated users are computed once
        user_table_for_hops = self.neighbourhood_user_tables(model)

        print('==========SSCDR==========')
        for epoch in range(self.epoch):
            self.train_bridge(model, data_map, optimizer_map, epoch)
            mae_and_rmse_for_phase = self.eval_bridge(model, data_test, user_table_for_hops)

            for phase, (mae, rmse) in mae_and_rmse_for_phase.items():
                self.update_results(mae, rmse, phase)
                print(f'{phase:<6} MAE {mae:.4f}  RMSE {rmse:.4f}')


def result_file_path(arguments):
    file_name = f'{arguments.model}__task{arguments.task}__beta{arguments.beta}__seed{arguments.seed}__lr{arguments.learning_rate}'
    if arguments.model == 'sscdr':
        file_name += f'__lambda{arguments.unsupervised_weight}'
    return os.path.join(RESULTS_DIRECTORY, file_name + '.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True, choices=['1', '2', '3'])
    parser.add_argument('--beta', type=int, required=True, choices=[20, 50, 80])
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--learning-rate', type=float, required=True)
    parser.add_argument('--model', required=True, choices=['base', 'sscdr'])
    parser.add_argument('--unsupervised-weight', type=float)
    arguments = parser.parse_args()

    output_path = result_file_path(arguments)
    if os.path.exists(output_path):
        print('already done:', output_path)
        return

    # seeded the same way as the authors' entry.py
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    torch.cuda.manual_seed(arguments.seed)

    with open(os.path.join(PTUPCDR_DIRECTORY, 'config.json')) as config_file:
        config = json.load(config_file)
    config['base_model'] = BASE_MODEL
    config['task'] = arguments.task
    config['ratio'] = TRAIN_TEST_RATIO_FOR_BETA[arguments.beta]
    config['epoch'] = EPOCHS
    config['lr'] = arguments.learning_rate

    if arguments.model == 'sscdr':
        config['unsupervised_weight'] = arguments.unsupervised_weight
        config['triplet_margin'] = TRIPLET_MARGIN
        runner_class = SSCDRRun
    else:
        runner_class = BaseRun

    # config['root'] is './data/', so the run has to start from the PTUPCDR folder
    starting_directory = os.getcwd()
    os.chdir(PTUPCDR_DIRECTORY)
    try:
        runner = runner_class(config)
        runner.main()
    finally:
        os.chdir(starting_directory)

    epoch_scores = pd.DataFrame(runner.epoch_scores)
    epoch_scores.insert(0, 'task', 'task' + arguments.task)
    epoch_scores.insert(1, 'beta_pct', arguments.beta)
    epoch_scores.insert(2, 'seed', arguments.seed)
    epoch_scores.insert(3, 'lr', arguments.learning_rate)
    epoch_scores.insert(4, 'unsupervised_weight', arguments.unsupervised_weight)

    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)
    unfinished_path = output_path + '.unfinished'
    epoch_scores.to_csv(unfinished_path, index=False)
    os.replace(unfinished_path, output_path)
    print('saved', output_path)


if __name__ == '__main__':
    main()
