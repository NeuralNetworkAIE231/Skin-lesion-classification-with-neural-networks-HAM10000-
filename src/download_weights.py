"""Download the trained final models from the "models" GitHub release into models/.

The weight files are too big to keep in git, so they are attached to the "models" release.
This lets a fresh copy of the repository reproduce the test numbers without training again.

Usage (from the project root):
    python -m src.download_weights                      # final_seed42, final_seed7, final_seed123
    python -m src.download_weights --names final_seed42
"""
import argparse
import urllib.request

from src.config import ROOT

RELEASE_URL = ("https://github.com/NeuralNetworkAIE231/"
               "Skin-lesion-classification-with-neural-networks-HAM10000-/releases/download/models")
MODELS_DIR = ROOT / "models"
DEFAULT_NAMES = ["final_seed42", "final_seed7", "final_seed123"]


def download(name):
    """Fetch models/<name>.weights.h5 and models/<name>.yaml, skipping files already present."""
    MODELS_DIR.mkdir(exist_ok=True)
    for suffix in [".weights.h5", ".yaml"]:
        target = MODELS_DIR / f"{name}{suffix}"
        if target.exists():
            print("already here:", target.name)
            continue
        print("downloading", target.name)
        urllib.request.urlretrieve(f"{RELEASE_URL}/{name}{suffix}", target)


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=DEFAULT_NAMES)
    for name in ap.parse_args().names:
        download(name)


if __name__ == "__main__":
    main()
