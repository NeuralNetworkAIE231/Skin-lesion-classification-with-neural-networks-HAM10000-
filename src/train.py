"""Training entry point: runs one experiment from a config file. Owner: Tech Lead.

Usage (from the project root):
    python -m src.train --config configs/baseline_logreg.yaml --author <github-login>
    python -m src.train --config configs/model_a_cnn.yaml --author <github-login>
    python -m src.train --config configs/model_a_cnn.yaml --author <github-login> --seed 7
    python -m src.train --config configs/final.yaml --author <github-login> --seed 42 --save-as final_seed42
"""
import argparse
import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import recall_score
import yaml
from tensorflow import keras

from src import data as D
from src import models as M
from src.config import ROOT, load_config, set_seed
from src.evaluate import classification_metrics
from src.experiment_log import CURVES_DIR, log_run, save_curves


def run_baseline(cfg, splits):
    """Fit a baseline on train, score it on train and validation. Returns (model, train_m, val_m)."""
    classes = cfg["data"]["classes"]
    size = cfg["data"]["baseline_image_size"]
    X_tr, y_tr = D.load_flat_pixels(splits["train"], size)
    X_va, y_va = D.load_flat_pixels(splits["val"], size)
    model = M.build_baseline(cfg["model"]["name"], cfg).fit(X_tr, y_tr)
    train_m = classification_metrics(y_tr, model.predict(X_tr), classes)
    val_pred = model.predict(X_va)
    val_m = classification_metrics(y_va, val_pred, classes)
    # Per-class recall on validation: which classes the baseline finds and which it misses.
    recalls = recall_score(y_va, val_pred, labels=range(len(classes)), average=None, zero_division=0)
    print("val recall per class:", "  ".join(f"{c}={r:.2f}" for c, r in zip(classes, recalls)))
    return model, train_m, val_m


def keras_callbacks(cfg):
    """Early stopping on validation loss (spec 3.4): stop when val_loss has not improved for
    `patience` epochs and go back to the best weights, so we never keep an overfitted model."""
    return [keras.callbacks.EarlyStopping(monitor="val_loss",
                                          patience=cfg["train"]["early_stopping_patience"],
                                          restore_best_weights=True, verbose=1)]


def run_keras(cfg, splits):
    """Build, compile and fit a Keras model. Returns (model, history dict, val probabilities)."""
    n_classes = len(cfg["data"]["classes"])
    train_ds = D.make_dataset(splits["train"], cfg, training=True)
    val_ds = D.make_dataset(splits["val"], cfg, training=False)
    weights = D.class_weights(splits["train"], n_classes) if cfg["data"]["class_weights"] else None

    model = M.build_model(cfg, n_classes)
    model.compile(optimizer=M.build_optimizer(cfg), loss=M.build_loss(cfg), metrics=["accuracy"])
    hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg["train"]["epochs"],
                     class_weight=weights, callbacks=keras_callbacks(cfg), verbose=2).history

    if cfg["model"]["name"] == "vgg16_finetune":
        # Model C, phase 2 (defined in models.py by the Model Architect).
        hist2 = M.fine_tune(model, cfg, train_ds, val_ds, weights, keras_callbacks(cfg))
        hist = {k: hist[k] + hist2[k] for k in hist}      # one curve for both phases
        hist["phase2_starts_at_epoch"] = len(hist["loss"]) - len(hist2["loss"])

    val_proba = model.predict(val_ds, verbose=0)
    return model, hist, val_proba


def save_model(model, cfg, name):
    """Save the trained model as models/<name>.weights.h5 + models/<name>.yaml (spec 3.7).

    The YAML is the full config of the run: image size, class order and model type. It is the
    "preprocessing object" predict.py needs to treat a new image exactly like a training image.
    We save only the weights, not the optimizer state (Adam keeps 2 extra numbers per weight,
    which would double the file). To do that we copy the weights into a fresh, never-compiled
    model with the same architecture and save that copy. predict.py rebuilds the same
    architecture from the YAML and loads the weights into it.
    """
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    clean_cfg = {**cfg, "model": {**cfg["model"], "pretrained_weights": None}}  # no ImageNet download
    clean = M.build_model(clean_cfg, len(cfg["data"]["classes"]))
    clean.set_weights(model.get_weights())
    clean.save_weights(folder / f"{name}.weights.h5")
    (folder / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("saved", folder / f"{name}.weights.h5")


def run(cfg, config_path, save_as=None):
    """Run one configuration (baseline or Keras model), log it, optionally save the model."""
    set_seed(cfg["run"]["seed"])
    splits = D.prepare(cfg)
    classes = cfg["data"]["classes"]
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    start = time.time()
    if cfg["model"]["name"] in ("majority", "logreg"):
        _, train_m, val_m = run_baseline(cfg, splits)
        params, epochs = "", ""
    else:
        model, hist, val_proba = run_keras(cfg, splits)
        val_m = classification_metrics(splits["val"]["label"].to_numpy(),
                                       val_proba.argmax(axis=1), classes)
        best = int(np.argmin(hist["val_loss"]))
        train_m = {"balanced_accuracy": float("nan")}   # train curves are in the history file
        params, epochs = model.count_params(), len(hist["loss"])
        save_curves(run_id, hist, config=str(config_path), model=cfg["model"]["name"],
                    best_epoch=best)
        np.save(CURVES_DIR / f"{run_id}_val_proba.npy", val_proba)   # for the evaluation notebook
        if save_as:
            save_model(model, cfg, save_as)
            cfg["run"]["notes"] = f"{cfg['run'].get('notes', '')} | saved as {save_as}".strip(" |")
    log_run({
        "run_id": run_id, "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": cfg["run"]["author"], "config": str(config_path), "model": cfg["model"]["name"],
        "seed": cfg["run"]["seed"], "hyperparameters": json.dumps({**cfg["model"], **cfg["train"]}),
        "params": params, "train_time_s": round(time.time() - start, 1), "epochs_run": epochs,
        "train_balanced_accuracy": round(train_m["balanced_accuracy"], 4),
        "val_balanced_accuracy": round(val_m["balanced_accuracy"], 4),
        "val_macro_f1": round(val_m["macro_f1"], 4), "val_accuracy": round(val_m["accuracy"], 4),
        "val_recall_mel": round(val_m["recall_mel"], 4), "notes": cfg["run"].get("notes", ""),
    })
    print(f"[{run_id}] {cfg['model']['name']}  val: " +
          "  ".join(f"{k}={v:.3f}" for k, v in val_m.items()))
    return run_id, val_m


def main():
    """Command-line entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--author", help="your GitHub login, written in the experiment log")
    p.add_argument("--seed", type=int, help="override run.seed (for the 3-seed final run)")
    p.add_argument("--epochs", type=int, help="override train.epochs (e.g. a quick test run)")
    p.add_argument("--save-as", help="save the trained model as models/<name>.weights.h5 + .yaml")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.author:
        cfg["run"]["author"] = args.author
    if args.seed is not None:
        cfg["run"]["seed"] = args.seed
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    run(cfg, args.config, save_as=args.save_as)


if __name__ == "__main__":
    main()
