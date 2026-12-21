"""Download the trained final models from the "models" GitHub release into models/.

The weight files are too big to keep in git, so they are attached to the "models" release
as one zip (HAM10000_final_models.zip). This lets a fresh copy of the repository reproduce
the test numbers without training again.

Usage (from the project root):
    python -m src.download_weights
"""
import urllib.request
import zipfile
from pathlib import Path

from src.config import ROOT

ZIP_URL = ("https://github.com/NeuralNetworkAIE231/"
           "Skin-lesion-classification-with-neural-networks-HAM10000-/releases/download/models/"
           "HAM10000_final_models.zip")
MODELS_DIR = ROOT / "models"
NAMES = ["final_seed42", "final_seed7", "final_seed123"]


def main():
    """Download the zip once and extract models/final_seed*.weights.h5 and .yaml into models/."""
    MODELS_DIR.mkdir(exist_ok=True)
    if all((MODELS_DIR / f"{n}.weights.h5").exists() for n in NAMES):
        print("final models already in", MODELS_DIR)
        return
    zip_path = MODELS_DIR / "HAM10000_final_models.zip"
    print("downloading", ZIP_URL)
    urllib.request.urlretrieve(ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            name = Path(member).name                  # the zip keeps a models/ folder inside
            if name.startswith("final_seed") and name.endswith((".weights.h5", ".yaml")):
                (MODELS_DIR / name).write_bytes(z.read(member))
                print("extracted", name)
    zip_path.unlink()


if __name__ == "__main__":
    main()
