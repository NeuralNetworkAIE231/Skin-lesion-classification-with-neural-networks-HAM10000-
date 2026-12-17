"""Publish the web app as a public Hugging Face Docker Space (bonus: deployed public demo).

What it does, in order:
  1. logs in with your Hugging Face token (a "write" token from https://huggingface.co/settings/tokens);
  2. creates the Space <your-username>/<space-name> with the Docker SDK (free CPU hardware);
  3. uploads ONLY what the app needs: Dockerfile, requirements.txt, app/, src/, configs/, the
     trained model files and the aggregate result files. Never raw images or the error-analysis CSV;
  4. writes a small Space README with the settings Hugging Face needs (sdk: docker, app_port: 7860).
Hugging Face then builds the Docker image (about 5-10 minutes) and the app is live at
https://huggingface.co/spaces/<your-username>/<space-name>.

Usage (from the project root, e.g. in notebooks/11_deploy_hf_space.ipynb):
    HF_TOKEN=hf_xxx python deploy/push_to_hf_space.py --space dermavision-ai
    python deploy/push_to_hf_space.py --space dermavision-ai --model final_seed42
Run it again after any change: it uploads the new files and Hugging Face rebuilds.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: DermaVision AI
emoji: 🔬
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-4.0
short_description: Student CNN project on HAM10000 skin-lesion images
---

# DermaVision AI

Neural-networks course project: a CNN trained on the HAM10000 dermoscopy dataset (7 classes),
with Grad-CAM explanations, held-out test metrics, a second-dataset generalization test and a
TensorFlow Lite size/speed benchmark.

Model: `{model}`.{repo}

**Educational use only. Not a medical device. Do not upload personal or private photos.**
HAM10000: Tschandl et al., Scientific Data (2018), CC BY-NC 4.0.
"""

ALWAYS = ["Dockerfile", ".dockerignore", "requirements.txt", "app/**", "src/**", "configs/**"]
RESULTS = ["experiments/test_results.json", "experiments/optimization.json",
           "experiments/generalization_*.json",
           "report/figures/test_confusion_matrix.png", "report/figures/test_roc.png"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="dermavision-ai", help="Space name (the part after your username)")
    ap.add_argument("--model", default="final_seed42", help="saved model in models/ to serve")
    ap.add_argument("--repo", default="", help="your GitHub repository link, shown on the Space page")
    a = ap.parse_args()

    for suffix in (".yaml", ".weights.h5"):
        f = ROOT / "models" / f"{a.model}{suffix}"
        assert f.is_file(), f"missing {f}: the demo must serve the TRAINED model (see GUIDE)"

    api = HfApi(token=os.environ.get("HF_TOKEN"))      # None -> uses `huggingface-cli login`
    user = api.whoami()["name"]
    repo_id = f"{user}/{a.space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    # The app reads the model name from this variable (app/web.py, DERMA_MODEL).
    api.add_space_variable(repo_id, "DERMA_MODEL", a.model)

    # README first: it holds the Docker settings (sdk, app_port) the build needs.
    repo_line = f" Code: {a.repo}" if a.repo else ""
    api.upload_file(repo_id=repo_id, repo_type="space", path_in_repo="README.md",
                    path_or_fileobj=SPACE_README.format(model=a.model, repo=repo_line).encode(),
                    commit_message="Space settings")
    patterns = ALWAYS + RESULTS + [f"models/{a.model}.yaml", f"models/{a.model}.weights.h5"]
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=ROOT, allow_patterns=patterns,
                      ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
                      commit_message=f"Deploy {a.model}")
    print("Uploaded. Build logs and app: https://huggingface.co/spaces/" + repo_id)
    print("When the status says Running, open the Space page above (or its 'Embed this Space' direct URL).")


if __name__ == "__main__":
    main()
