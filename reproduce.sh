#!/usr/bin/env bash
# One command that reproduces every final TEST number from a fresh copy of the repository.
# Run from the project root:  bash reproduce.sh   (on Colab: !bash reproduce.sh, GPU runtime)
# Steps: install pinned packages -> download HAM10000 -> download the 3 final models from the
# "models" release -> evaluate them and both baselines once on the test set.
# Output: experiments/test_results.json and the figures in report/figures/.
set -euo pipefail
cd "$(dirname "$0")"

pip install -q -r requirements.txt
python data/download.py
python -m src.download_weights
python -m src.evaluate --models final_seed42 final_seed7 final_seed123
