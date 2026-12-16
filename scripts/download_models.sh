#!/usr/bin/env bash
# Download the exported dinov2_final models from a GitHub release of this
# repository into models/TAG/, where src/predict_video.py reads them.
# With --app, also copy them into webapp/models/ for the phone app. With
# --run, also download the PyTorch run they were exported from (checkpoints,
# selection, and split) into results/, for re-exporting or final testing
# without retraining.
#
#   scripts/download_models.sh [--app] [--run] [TAG]
#
# Needs the GitHub CLI (gh) logged in with access to the repository.
set -euo pipefail

DEFAULT_TAG=via-video-quality-v1
RUN_ARCHIVE=dinov2_final_run.tar.gz

usage() {
    printf 'Usage: %s [--app] [--run] [TAG]\n' "$0" >&2
    exit 2
}

with_app=false
with_run=false
tag=$DEFAULT_TAG
for argument in "$@"; do
    case $argument in
        --app) with_app=true ;;
        --run) with_run=true ;;
        -*) usage ;;
        *) tag=$argument ;;
    esac
done

repository_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repository_root"

if ! command -v gh > /dev/null; then
    printf 'The GitHub CLI (gh) is required: https://cli.github.com\n' >&2
    exit 1
fi

model_dir=models/$tag
printf 'Downloading the models of release %s into %s/...\n' "$tag" "$model_dir"
mkdir -p -- "$model_dir"
gh release download "$tag" --dir "$model_dir" --clobber \
    --pattern '*.onnx' --pattern settings.json

if $with_app; then
    printf 'Copying them into webapp/models/ for the phone app...\n'
    cp -- "$model_dir"/*.onnx "$model_dir"/settings.json webapp/models/
fi

if $with_run; then
    printf 'Downloading the PyTorch run of release %s into results/...\n' "$tag"
    temporary="$(mktemp -d)"
    trap 'rm -rf -- "$temporary"' EXIT
    gh release download "$tag" --dir "$temporary" --pattern "$RUN_ARCHIVE"
    tar -xzf "$temporary/$RUN_ARCHIVE" -C "$repository_root"
    printf 'Run saved to %s\n' \
        "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_run"])' "$model_dir/settings.json")"
fi
printf 'Done.\n'
