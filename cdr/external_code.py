"""Makes the code from the other repos importable.
Cloned into external folder by clone_external_code.sh"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL_DIRECTORY = os.path.join(REPO_ROOT, "external")
PTUPCDR_DIRECTORY = os.path.join(EXTERNAL_DIRECTORY, "WSDM2022-PTUPCDR")
DMCDR_DIRECTORY = os.path.join(EXTERNAL_DIRECTORY, "DMCDR")

# just error handling and adding folder to sys apth
def add_to_python_path(folder):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{folder} does not exist, run clone_external_code.sh first")
    if folder not in sys.path:
        sys.path.insert(0, folder)

def add_ptupcdr():
    add_to_python_path(PTUPCDR_DIRECTORY)