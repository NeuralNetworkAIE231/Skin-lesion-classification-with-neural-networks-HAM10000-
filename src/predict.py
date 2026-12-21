"""Single inference entry point (spec 3.7). Owner: Evaluation & Deployment Engineer.

Usage (from the project root, after the final model is saved by train.py --save-as):
    python -m src.predict path/to/image.jpg                       # uses models/final_seed42
    python -m src.predict path/to/image.jpg --model final_seed42
    python -m src.predict path/to/folder_of_jpgs --benchmark      # inference time + model size
"""
import argparse
import time
from pathlib import Path

import numpy as np

from src.config import ROOT, load_config
from src.data import load_image, preprocess_for_model
from src.models import build_model

MODELS_DIR = ROOT / "models"


def load_trained(name):
    """Load a model saved by train.py: rebuild the architecture from models/<name>.yaml,
    then load the trained weights from models/<name>.weights.h5.

    pretrained_weights is set to None because every weight (VGG16 ones too) comes from our
    own file: no ImageNet download is needed at inference time.
    Returns (model, cfg).
    """
    cfg = load_config(MODELS_DIR / f"{name}.yaml")
    cfg["model"]["pretrained_weights"] = None
    model = build_model(cfg, len(cfg["data"]["classes"]))
    model.load_weights(MODELS_DIR / f"{name}.weights.h5")
    return model, cfg


def predict_image(path, cfg, model):
    """Raw image file -> prediction, with exactly the training preprocessing.

    Same two functions as training: load_image (read, resize, scale to [0, 1]) and
    preprocess_for_model (VGG16 needs its ImageNet scaling). Nothing is copied or re-written.
    Returns (class name, confidence, {class: probability} for all 7 classes).
    """
    x = load_image(str(path), cfg["data"]["image_size"])[None, ...]   # add batch dimension
    x = preprocess_for_model(x, cfg)
    proba = model(x, training=False).numpy()[0]
    classes = cfg["data"]["classes"]
    i = int(np.argmax(proba))
    return classes[i], float(proba[i]), {c: float(p) for c, p in zip(classes, proba)}


def benchmark(name, image_paths, repeats=1):
    """Measure what spec 3.7 asks for: inference time per image and model size on disk.

    The first prediction is slower (TensorFlow builds the graph), so it is done once as a
    warm-up and not counted. Time includes reading and preprocessing the JPEG, like real use.
    """
    model, cfg = load_trained(name)
    predict_image(image_paths[0], cfg, model)                       # warm-up, not timed
    times = []
    for _ in range(repeats):
        for p in image_paths:
            start = time.perf_counter()
            predict_image(p, cfg, model)
            times.append(1000 * (time.perf_counter() - start))
    size_mb = (MODELS_DIR / f"{name}.weights.h5").stat().st_size / 1e6
    return {"model": name, "images": len(times), "ms_per_image_mean": round(float(np.mean(times)), 1),
            "ms_per_image_std": round(float(np.std(times)), 1), "size_mb": round(size_mb, 2),
            "params": model.count_params()}


def main():
    """CLI: print the prediction for one image, or benchmark a folder of images."""
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="an image file, or a folder of .jpg files with --benchmark")
    ap.add_argument("--model", default="final_seed42", help="name of the saved model in models/")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    path = Path(args.path)
    if args.benchmark:
        images = sorted(path.glob("*.jpg"))[:100] if path.is_dir() else [path]
        print(benchmark(args.model, images))
        return
    model, cfg = load_trained(args.model)
    start = time.perf_counter()
    label, conf, probs = predict_image(path, cfg, model)
    ms = 1000 * (time.perf_counter() - start)
    print(f"{label} ({conf:.1%}) in {ms:.0f} ms (first call, includes graph building)")
    for c, p in sorted(probs.items(), key=lambda kv: -kv[1])[:3]:
        print(f"  {c:6s} {p:.1%}")
    print("Course project, not a diagnostic tool.")


if __name__ == "__main__":
    main()
