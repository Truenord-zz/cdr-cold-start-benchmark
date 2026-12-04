import argparse
import hashlib
import os
import sys
import urllib.request

"""This file downloads dataset and uses a checksum so you can reproduce it
    Its very useful for reproducability
"""
#absolute paths are neccesary for macbooks
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)

from cdr.config import RAW_AMAZON_DIRECTORY # global path we use

CHECKSUM_FILE = os.path.join(REPO_ROOT, "preprocessing", "amazon2023_checksums.txt")
ZERO_CORE_CHECKSUM_FILE = os.path.join(REPO_ROOT, "preprocessing", "amazon2023_0core_checksums.txt")

#actual download
huggingface_commit = "2aa726ef444e72c6a1364c4baa0bcdfb1de55db6"
core = "5core"
checksum_file = CHECKSUM_FILE
local_folder = RAW_AMAZON_DIRECTORY
categories = [
    "Clothing_Shoes_and_Jewelry",
    "Electronics",
    "Home_and_Kitchen",
]

#borrowed code that lets us hash a file
def read_expected_checksums():
    expected_checksums = {}
    with open(checksum_file) as opened_checksum_file:
        for line in opened_checksum_file:
            checksum, relative_path = line.split()
            expected_checksums[os.path.basename(relative_path)] = checksum
    return expected_checksums

def sha256_of_file(path):
    file_hash = hashlib.sha256()
    with open(path, "rb") as opened_file:
        for block in iter(lambda: opened_file.read(1024 * 1024), b""):
            file_hash.update(block)
    return file_hash.hexdigest()
# stops here

# begin dl
def main():
    base_url = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{huggingface_commit}/benchmark/{core}/rating_only"
    os.makedirs(local_folder, exist_ok=True)
    expected_checksums = read_expected_checksums()

    for category in categories:
        file_name = f"{category}.csv"
        local_path = os.path.join(local_folder, file_name)
        if not os.path.exists(local_path):
            print(f"downloading {file_name}")
            urllib.request.urlretrieve(f"{base_url}/{file_name}", local_path)

        checksum = sha256_of_file(local_path)
        if checksum != expected_checksums[file_name]:
            raise ValueError(f"{file_name} has sha256 {checksum}, expected {expected_checksums[file_name]}")
        print(f"{file_name} ok")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # disregard this, its for experiementing with 0 core.
    parser.add_argument("--zero-core", action="store_true")
    arguments = parser.parse_args()
    if arguments.zero_core:
        core = "0core"
        checksum_file = ZERO_CORE_CHECKSUM_FILE
        local_folder = RAW_AMAZON_DIRECTORY + "_0core"
    main()
