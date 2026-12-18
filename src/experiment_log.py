"""Experiment log and learning curves (spec 3.5). Owner: Experimentation Engineer.

Every run is one row in a CSV. Each member writes to their OWN file
(experiments/runs_<github-login>.csv), so two people never edit the same file and there
are no merge conflicts. `load_all_runs()` joins all the files into one experiment table.
Test-set metrics are NEVER logged here: model selection uses validation only.
"""
import csv
import json

import pandas as pd

from src.config import ROOT

EXP_DIR = ROOT / "experiments"
CURVES_DIR = EXP_DIR / "curves"
LOG_FIELDS = ["run_id", "date", "author", "config", "model", "seed", "hyperparameters", "params",
              "train_time_s", "epochs_run", "train_balanced_accuracy", "val_balanced_accuracy",
              "val_macro_f1", "val_accuracy", "val_recall_mel", "notes"]


def log_run(row):
    """Append one run to experiments/runs_<author>.csv (creates the file the first time)."""
    path = EXP_DIR / f"runs_{row['author']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def load_all_runs():
    """One table with every member's runs, newest last."""
    files = sorted(EXP_DIR.glob("runs_*.csv"))
    if not files:
        return pd.DataFrame(columns=LOG_FIELDS)
    return pd.concat([pd.read_csv(f) for f in files]).sort_values("date").reset_index(drop=True)


def save_curves(run_id, history, **extra):
    """Save the per-epoch history of a Keras run as experiments/curves/<run_id>.json."""
    CURVES_DIR.mkdir(parents=True, exist_ok=True)
    (CURVES_DIR / f"{run_id}.json").write_text(json.dumps({**extra, **history}))


def load_curves(run_id):
    """Read back a history saved by save_curves."""
    return json.loads((CURVES_DIR / f"{run_id}.json").read_text())


def plot_curves(run_ids, labels=None):
    """Training vs validation loss and accuracy for one or more runs, side by side.

    How to read it: if training loss keeps falling while validation loss rises, the model
    is OVERFITTING (memorising the training images). If both stay high, it is UNDERFITTING.
    A dotted line marks where Model C's fine-tuning phase starts.
    """
    import matplotlib.pyplot as plt
    labels = labels or run_ids
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for run_id, label in zip(run_ids, labels):
        h = load_curves(run_id)
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            line, = ax.plot(h[metric], label=f"{label} train")
            ax.plot(h[f"val_{metric}"], "--", color=line.get_color(), label=f"{label} val")
            if "phase2_starts_at_epoch" in h:
                ax.axvline(h["phase2_starts_at_epoch"], color=line.get_color(), linestyle=":")
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.set_xlabel("epoch"); ax.set_ylabel(metric); ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------- milestone 4: studies and seeds

def study_table(runs, configs, labels=None):
    """Compare runs that differ in ONE factor (a tuning study or an ablation).

    `configs` is a list of config paths, e.g. ["configs/lr_0.0001.yaml", "configs/model_a_cnn.yaml",
    "configs/lr_0.01.yaml"]. If a config was run more than once (several seeds or repeats), the
    validation metrics are averaged and `n_runs` says how many runs went into the mean.
    """
    labels = labels or configs
    rows = []
    for config, label in zip(configs, labels):
        r = runs[runs["config"] == config]
        rows.append({"setting": label, "config": config, "n_runs": len(r),
                     "epochs_run": r["epochs_run"].mean(), "train_time_s": r["train_time_s"].mean(),
                     "val_balanced_accuracy": r["val_balanced_accuracy"].mean(),
                     "val_macro_f1": r["val_macro_f1"].mean(),
                     "val_recall_mel": r["val_recall_mel"].mean()})
    return pd.DataFrame(rows).round(4)


def plot_study(table, title):
    """Bar chart of validation balanced accuracy (and melanoma recall) for one study table."""
    import matplotlib.pyplot as plt
    ax = table.set_index("setting")[["val_balanced_accuracy", "val_recall_mel"]].plot.bar(
        figsize=(7, 3.5), rot=0)
    ax.set_ylim(0, 1); ax.set_ylabel("validation score"); ax.set_title(title)
    plt.tight_layout()
    return ax.figure


def seed_summary(runs, config):
    """Mean ± standard deviation over the seeds of one config (spec 3.5: final run, >= 3 seeds).

    A single run can be lucky; the std shows how much the score moves just because of the
    random initialisation and shuffling. Returns a one-row-per-metric table with a 'mean ± std' text.
    """
    r = runs[runs["config"] == config]
    metrics = ["val_balanced_accuracy", "val_macro_f1", "val_accuracy", "val_recall_mel"]
    table = pd.DataFrame({"mean": r[metrics].mean(), "std": r[metrics].std(ddof=1)})
    table["mean ± std"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(table["mean"], table["std"])]
    table["seeds"] = ", ".join(str(s) for s in r["seed"])
    return table


def val_per_class_recall(run_ids, labels, y_val, classes):
    """Recall of every class on validation for some runs, read from the saved
    <run_id>_val_proba.npy files. Used to show the effect of the imbalance techniques
    (spec 3.2: "show the effect on per-class recall")."""
    import numpy as np
    from sklearn.metrics import recall_score
    rows = {}
    for run_id, label in zip(run_ids, labels):
        y_pred = np.load(CURVES_DIR / f"{run_id}_val_proba.npy").argmax(axis=1)
        rows[label] = recall_score(y_val, y_pred, labels=range(len(classes)), average=None,
                                   zero_division=0)
    return pd.DataFrame(rows, index=classes).T.round(3)


def latest_run(runs, config):
    """run_id of the most recent run of a config (for curves and saved predictions)."""
    r = runs[runs["config"] == config]
    return r["run_id"].iloc[-1] if len(r) else None
