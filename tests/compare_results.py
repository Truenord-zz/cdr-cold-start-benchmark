"""Compares two result folders from run_test_models.py, file by file.

Every CSV file in the expected folder must exist in the other folder and be exactly the same. There is no
tolerance: the same code, seed and CPU must give the same numbers. Prints True if everything matches.

Example:
    python tests/compare_results.py test_results_old test_results_new
"""
import argparse
import os

import pandas as pd


def csv_files_in(folder):
    relative_paths = []
    for directory, _, file_names in os.walk(folder):
        for file_name in file_names:
            if file_name.endswith(".csv"):
                full_path = os.path.join(directory, file_name)
                relative_paths.append(os.path.relpath(full_path, folder))
    return sorted(relative_paths)


def read_table(file_path):
    # a run where every stage is loaded from a checkpoint writes an empty epoch log
    if os.path.getsize(file_path) <= 2:
        return pd.DataFrame()
    return pd.read_csv(file_path)


def compare_folders(expected_folder, actual_folder):
    expected_files = csv_files_in(expected_folder)
    actual_files = csv_files_in(actual_folder)
    everything_matches = True

    missing_files = sorted(set(expected_files) - set(actual_files))
    extra_files = sorted(set(actual_files) - set(expected_files))
    for missing_file in missing_files:
        print(f"missing: {missing_file}")
        everything_matches = False
    for extra_file in extra_files:
        print(f"extra: {extra_file}")
        everything_matches = False

    for relative_path in expected_files:
        if relative_path in missing_files:
            continue
        expected_table = read_table(os.path.join(expected_folder, relative_path))
        actual_table = read_table(os.path.join(actual_folder, relative_path))
        if expected_table.equals(actual_table):
            print(f"same: {relative_path}")
        else:
            print(f"DIFFERENT: {relative_path}")
            everything_matches = False

    return everything_matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("expected_folder")
    parser.add_argument("actual_folder")
    arguments = parser.parse_args()
    print(compare_folders(arguments.expected_folder, arguments.actual_folder))


if __name__ == "__main__":
    main()
