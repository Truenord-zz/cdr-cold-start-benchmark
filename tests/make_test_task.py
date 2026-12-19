"""Makes a small task from the raw Amazon 2023 files, so the old and the new code can be compared on CPU.

It loads the real preprocessing script and only changes its settings: one domain pair, a sample of users,
5 years of training data and 1 month of test. The preprocessing code itself is not changed.

Example, from the repo root:
    python tests/make_test_task.py --preprocessing preprocessing/2_preprocessing.py --raw-data data/raw/amazon2023 --output data/data_amazon2023_test_task
"""
import argparse
import importlib.util
import os


def load_preprocessing_module(preprocessing_path):
    module_spec = importlib.util.spec_from_file_location("preprocessing_under_test", preprocessing_path)
    preprocessing_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(preprocessing_module)
    return preprocessing_module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocessing", required=True)
    parser.add_argument("--raw-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--users", type=int, default=100000)
    arguments = parser.parse_args()

    preprocessing = load_preprocessing_module(arguments.preprocessing)
    preprocessing.AMAZON_DIRECTORY = os.path.abspath(arguments.raw_data)
    preprocessing.OUTPUT_DIRECTORY = os.path.abspath(arguments.output)
    preprocessing.train_years = 5
    preprocessing.test_months = 1
    preprocessing.domain_pairs = [("Electronics", "Home_and_Kitchen", arguments.users)]

    split_summary = preprocessing.main()
    print(split_summary.to_string())


if __name__ == "__main__":
    main()
