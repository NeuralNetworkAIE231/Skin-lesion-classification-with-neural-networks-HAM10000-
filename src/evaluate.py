"""Metrics, confusion matrix, ROC and error analysis. Owner: Evaluation & Deployment Engineer.

Primary metric: balanced accuracy (= the average of the 7 per-class recalls).
Why: plain accuracy is misleading here, because predicting "nv" for everything already
gives about 67% accuracy. Balanced accuracy gives that useless model only 1/7 = 14.3%.
We also watch melanoma recall on its own, because a missed melanoma is the costliest error.
The test set is used ONCE, at the end, for the final model and the baselines (spec 3.6).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)


def classification_metrics(y_true, y_pred, classes, watch_class="mel"):
    """Metrics we log for every run on train and validation."""
    per_class_recall = recall_score(y_true, y_pred, labels=range(len(classes)),
                                    average=None, zero_division=0)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        f"recall_{watch_class}": float(per_class_recall[classes.index(watch_class)]),
    }


def full_report(y_true, proba, classes):
    """Final test report: per-class precision/recall/F1, confusion matrix, one-vs-rest ROC-AUC."""
    y_pred = proba.argmax(axis=1)
    return {
        **classification_metrics(y_true, y_pred, classes),
        "roc_auc_ovr": float(roc_auc_score(y_true, proba, multi_class="ovr",
                                           labels=range(len(classes)))),
        "per_class": classification_report(y_true, y_pred, labels=range(len(classes)),
                                            target_names=classes, output_dict=True,
                                            zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(classes))).tolist(),
    }


def worst_errors(df, proba, classes, n=20):
    """The n wrong predictions the model was MOST confident about (for spec 3.6 error analysis).

    The `failure_category` column of experiments/error_analysis_test.csv was then filled by hand
    (similar classes, poor image quality, rare class, label noise, unusual pattern).
    """
    y_true = df["label"].to_numpy()
    y_pred = proba.argmax(axis=1)
    wrong = np.where(y_pred != y_true)[0]
    worst = wrong[np.argsort(-proba[wrong].max(axis=1))][:n]
    out = df.iloc[worst][["image_id", "lesion_id", "dx", "path"]].copy()
    out["pred"] = [classes[i] for i in y_pred[worst]]
    out["confidence"] = proba[worst].max(axis=1).round(3)
    out["p_true_class"] = proba[worst, y_true[worst]].round(3)
    out["top3"] = [", ".join(f"{classes[j]} {proba[i, j]:.2f}" for j in np.argsort(-proba[i])[:3])
                   for i in worst]
    out["failure_category"] = ""          # filled in BY HAND after looking at each image
    return out


def plot_confusion_matrix(y_true, y_pred, classes, title=""):
    """Confusion matrix as a heat map. Rows = true class, columns = predicted class.

    normalize="true" divides each row by its total, so the diagonal is the recall of each
    class and big off-diagonal cells show which classes get confused with each other.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=range(len(classes)),
                                            display_labels=classes, normalize="true",
                                            values_format=".2f", cmap="Blues", ax=ax,
                                            colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------- milestone 4

FAILURE_CATEGORIES = ["similar classes", "poor image quality", "rare class", "label noise",
                      "unusual pattern"]


def plot_roc(y_true, proba, classes, title=""):
    """One-vs-rest ROC curve per class (spec 3.6), with its AUC in the legend.

    For class c we pretend the problem is "c vs everything else" and use proba[:, c] as the
    score. The ROC curve shows, for every threshold, the true-positive rate (recall of c)
    against the false-positive rate. AUC = 1 is perfect, 0.5 is random guessing.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, name in enumerate(classes):
        fpr, tpr, _ = roc_curve(np.asarray(y_true) == k, proba[:, k])
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k:", label="random")
    ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate (recall)")
    ax.set_title(title); ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def top_confusions(y_true, y_pred, classes, n=5):
    """The n most frequent (true class -> predicted class) mistakes, biggest first."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    np.fill_diagonal(cm, 0)                                  # keep only the mistakes
    order = np.argsort(-cm, axis=None)[:n]
    rows = [(classes[i], classes[j], int(cm[i, j])) for i, j in zip(*np.unravel_index(order, cm.shape))]
    return [r for r in rows if r[2] > 0]


def plot_errors(errors, n_cols=5):
    """Grid of misclassified images, with true class, prediction and top-3 probabilities."""
    import matplotlib.pyplot as plt
    from PIL import Image
    n_rows = int(np.ceil(len(errors) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.6 * n_rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (_, row) in zip(np.ravel(axes), errors.iterrows()):
        ax.imshow(Image.open(row["path"]))
        ax.set_title(f"{row['image_id']}\ntrue {row['dx']} | pred {row['pred']}\n{row['top3']}",
                     fontsize=7)
    plt.tight_layout()
    return fig


def tune_class_boost(y_val, proba_val, class_idx, factors=(1, 1.5, 2, 3, 4, 6)):
    """The "concrete fix" for the most common confusion (spec 3.6), chosen on VALIDATION.

    Multiply the probability of one class (e.g. mel, which the model too often calls nv) by
    a factor before taking the argmax. Factor 1 = no change. A bigger factor makes the model
    say "mel" more often: melanoma recall goes up, but some nv become false alarms.
    We keep the factor with the best validation balanced accuracy, then apply it ONCE on test.
    """
    rows = []
    for f in factors:
        y_pred = apply_class_boost(proba_val, class_idx, f)
        rows.append({"factor": f, "val_balanced_accuracy": balanced_accuracy_score(y_val, y_pred),
                     "val_recall_boosted_class": recall_score(y_val, y_pred, labels=[class_idx],
                                                              average=None, zero_division=0)[0]})
    table = pd.DataFrame(rows).round(4)
    best = float(table.loc[table["val_balanced_accuracy"].idxmax(), "factor"])
    return best, table


def apply_class_boost(proba, class_idx, factor):
    """Predicted labels after multiplying one class's probability by `factor`."""
    p = proba.copy()
    p[:, class_idx] *= factor
    return p.argmax(axis=1)


def failure_summary(path):
    """Count the hand-labelled failure categories in an error-analysis CSV."""
    errors = pd.read_csv(path)
    return errors["failure_category"].fillna("(not labelled yet)").value_counts()


# ---------------------------------------------------------------- one command for the test numbers

def evaluate_on_test(model_names, out_dir="experiments"):
    """Reproduce every final TEST number with one command (spec 6.1). Run it ONCE, at the end.

    1. Each saved final model (one per seed) predicts the test set -> mean ± std over seeds.
    2. Both baselines are refitted on train (deterministic) and scored on the same test set.
    3. For the first model: confusion matrix, ROC, top confusions, the 20+ worst errors,
       and the class-boost fix (factor chosen on validation, applied on test).
    Writes experiments/test_results.json, experiments/error_analysis_test.csv and figures in
    report/figures/.
    """
    import json
    import matplotlib
    matplotlib.use("Agg")
    from src import data as D
    from src.config import ROOT, load_config
    from src.models import build_baseline
    from src.predict import load_trained

    out_dir, fig_dir = ROOT / out_dir, ROOT / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = {"models": {}, "baselines": {}}
    probas = {}
    for name in model_names:
        model, cfg = load_trained(name)
        splits = D.prepare(cfg)                         # fixed split_seed -> same test set
        classes = cfg["data"]["classes"]
        proba = model.predict(D.make_dataset(splits["test"], cfg, training=False), verbose=0)
        probas[name] = (model, cfg, proba)
        results["models"][name] = full_report(splits["test"]["label"].to_numpy(), proba, classes)
        print(name, {k: round(v, 3) for k, v in results["models"][name].items() if isinstance(v, float)})

    keys = ["balanced_accuracy", "macro_f1", "accuracy", "recall_mel", "roc_auc_ovr"]
    vals = {k: [r[k] for r in results["models"].values()] for k in keys}
    results["final_mean_std"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))
                                     if len(v) > 1 else 0.0} for k, v in vals.items()}

    y_test = splits["test"]["label"].to_numpy()
    for base in ["majority", "logreg"]:
        bcfg = load_config(f"configs/baseline_{base}.yaml")
        size = bcfg["data"]["baseline_image_size"]
        X_tr, y_tr = D.load_flat_pixels(splits["train"], size)
        X_te, _ = D.load_flat_pixels(splits["test"], size)
        clf = build_baseline(base, bcfg).fit(X_tr, y_tr)
        results["baselines"][base] = full_report(y_test, clf.predict_proba(X_te), classes)

    # Detailed analysis of the first model (seed 42 by convention).
    name = model_names[0]
    model, cfg, proba = probas[name]
    y_pred = proba.argmax(axis=1)
    plot_confusion_matrix(y_test, y_pred, classes, f"{name} (test)").savefig(fig_dir / "test_confusion_matrix.png", dpi=150)
    plot_roc(y_test, proba, classes, f"{name} (test, one-vs-rest)").savefig(fig_dir / "test_roc.png", dpi=150)
    results["top_confusions_test"] = top_confusions(y_test, y_pred, classes)

    errors = worst_errors(splits["test"], proba, classes, n=25)
    err_path = out_dir / "error_analysis_test.csv"
    if err_path.exists():
        print("kept your hand-labelled", err_path, "(delete it to regenerate)")
    else:
        errors.to_csv(err_path, index=False)
    plot_errors(errors).savefig(fig_dir / "test_worst_errors.png", dpi=120)

    # The fix: choose the class and factor on VALIDATION, then apply once on test.
    proba_val = model.predict(D.make_dataset(splits["val"], cfg, training=False), verbose=0)
    y_val = splits["val"]["label"].to_numpy()
    true_cls = top_confusions(y_val, proba_val.argmax(axis=1), classes, n=1)[0][0]
    k = classes.index(true_cls)
    factor, table = tune_class_boost(y_val, proba_val, k)
    fixed = apply_class_boost(proba, k, factor)
    results["fix"] = {"boosted_class": true_cls, "factor_chosen_on_val": factor,
                      "val_table": table.to_dict("records"),
                      "test_before": classification_metrics(y_test, y_pred, classes),
                      "test_after": classification_metrics(y_test, fixed, classes)}

    (out_dir / "test_results.json").write_text(json.dumps(results, indent=2))
    print("final (mean ± std over seeds):",
          {k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in results["final_mean_std"].items()})
    print("wrote", out_dir / "test_results.json", "and figures in", fig_dir)
    return results


def main():
    """CLI: python -m src.evaluate --models final_seed42 final_seed7 final_seed123"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["final_seed42", "final_seed7", "final_seed123"],
                    help="names of saved final models in models/ (first one gets the detailed analysis)")
    evaluate_on_test(ap.parse_args().models)


if __name__ == "__main__":
    main()
