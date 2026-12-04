"""Basic configuration file for settings that is used in every script, model and notebook"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIRECTORY = os.path.join(REPO_ROOT, "data")
RAW_AMAZON_DIRECTORY = os.path.join(DATA_DIRECTORY, "raw", "amazon2023")
RESULT_ROOT = os.path.join(REPO_ROOT, "results")

# To get RecBole running, it needs folder with checkpoints and data for training 
RECBOLE_DATASET_DIRECTORY = os.path.join(DATA_DIRECTORY, "recbole")
RECBOLE_CHECKPOINT_DIRECTORY = os.path.join(REPO_ROOT, "checkpoints", "recbole")

# used by preprocessing and by PTUPCDR: its the number of most recent positive source items kept per user
HISTORY_LENGTH = 20

def task_directory(data_name):
    return os.path.join(DATA_DIRECTORY, data_name)

#function that help with structure across experiements
def result_directory(data_name, embedding_size=None, shuffle_seed=None):
    # results/<data>/ for results 
    # shuffle<N>/ for shuffled experiements
    # and embedding<size>/ to enable embedding tuning
    folder = os.path.join(RESULT_ROOT, data_name)
    if shuffle_seed is not None:
        folder = os.path.join(folder, f"shuffle{shuffle_seed}")
    if embedding_size is not None:
        folder = os.path.join(folder, f"embedding{embedding_size}")
    return folder