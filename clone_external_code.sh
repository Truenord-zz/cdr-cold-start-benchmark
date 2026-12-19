#!/bin/bash
# copys the ptupcdr and dmcdr codebases into our codebase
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
clone_at_commit https://github.com/lxd0622/DMCDR.git external/DMCDR c774615b7fc8b9c3701c632aa9b9a9a0f1cb8d94
