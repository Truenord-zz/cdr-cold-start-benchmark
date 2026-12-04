#!/bin/bash
# copys ptupcdr codebase into our codebase
# run from root of repo: bash clone_external_code.sh
set -e

clone_at_commit() {
    url=$1
    folder=$2
    commit=$3
    if [ ! -d "$folder/.git" ]; then
        git clone "$url" "$folder"
    fi
    git -C "$folder" fetch --quiet origin
    git -C "$folder" checkout --quiet "$commit"
    echo "$folder is at $(git -C "$folder" rev-parse HEAD)"
}

clone_at_commit https://github.com/easezyc/WSDM2022-PTUPCDR.git external/WSDM2022-PTUPCDR f096fdee8cbe5ecdd7820e44f757bf1f494f49b9