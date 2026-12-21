#!/usr/bin/env bash
# One command that reproduces every final TEST number from a fresh copy of the repository.
# Run from the project root:  bash reproduce.sh   (on Colab: !bash reproduce.sh, GPU runtime)
# Steps: install the pinned packages (on Colab only the missing ones) -> download HAM10000 -> download the 3 final models from the
# "models" release -> evaluate them and both baselines once on the test set.
# Output: experiments/test_results.json and the figures in report/figures/.
set -euo pipefail
cd "$(dirname "$0")"

if python -c "import google.colab" 2>/dev/null; then
    # Colab already ships TensorFlow, NumPy, pandas, scikit-learn, Matplotlib and Pillow:
    # keep them (no downgrade, no restart) and install only what is missing.
    python -c "import kagglehub" 2>/dev/null || pip install -q --disable-pip-version-check kagglehub==0.3.12
else
    pip install -q --disable-pip-version-check -r requirements.txt
fi
python -c "import sys, tensorflow as tf; print('Python', sys.version.split()[0], '| TensorFlow', tf.__version__)"
python data/download.py
python -m src.download_weights
python -m src.evaluate --models final_seed42 final_seed7 final_seed123
