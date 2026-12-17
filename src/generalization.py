"""Generalization test on a second dataset (bonus). Owner: Data Engineer.

Question: does the final model, trained ONLY on HAM10000, still work on dermoscopy images from
another dataset? Nothing is retrained or tuned here. We take the saved final models, run them
on the external images with exactly the same preprocessing (src.data.make_dataset) and report
the same metrics as on the HAM10000 test set (src.evaluate.full_report).

Steps:
  1. Read the ISIC ground-truth CSV (one 0/1 column per diagnosis) and turn it into one label.
  2. Map ISIC names to our 7 HAM10000 classes. SCC and UNK have no HAM10000 class -> dropped.
  3. Check that no external image is also a HAM10000 image (same image_id) -> no leakage.
  4. Predict with every final model (one per seed), report mean ± std over seeds,
     plus the same metrics per subset (ISIC 2018 test images vs images added in 2019).

Usage (after data/download_external.py and with the final models in models/):
    python -m src.generalization --dataset isic2019_test --models final_seed42 final_seed7 final_seed123
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import ROOT

# ISIC column name -> HAM10000 class code. "AK" (2019) and "AKIEC" (2018) are the same class.
TO_HAM = {"AK": "akiec", "AKIEC": "akiec", "BCC": "bcc", "BKL": "bkl", "DF": "df",
          "MEL": "mel", "NV": "nv", "VASC": "vasc"}
# Diagnoses that do not exist in HAM10000: the model cannot predict them, so we drop them.
DROPPED = ["SCC", "UNK"]
EXTERNAL = ROOT / "data" / "raw" / "external"
LABEL_FILES = {"isic2019_test": "ISIC_2019_Test_GroundTruth.csv",
               "isic2018_test": "ISIC2018_Task3_Test_GroundTruth.csv"}


def one_hot_to_labels(gt, classes):
    """ISIC ground truth (columns MEL, NV, ... with 1.0 for the true class) -> one row per image
    with `image_id`, `isic_dx`, `dx` (HAM10000 code) and `label` (0..6).

    Returns (table, {dropped diagnosis: number of images}).
    """
    diag = [c for c in gt.columns if c in TO_HAM or c in DROPPED]
    assert (gt[diag].sum(axis=1) == 1).all(), "every image must have exactly one diagnosis"
    out = pd.DataFrame({"image_id": gt["image"], "isic_dx": gt[diag].idxmax(axis=1)})
    keep = out["isic_dx"].isin(TO_HAM)
    dropped = out.loc[~keep, "isic_dx"].value_counts().to_dict()
    out = out[keep].copy()
    out["dx"] = out["isic_dx"].map(TO_HAM)
    out["label"] = out["dx"].map({c: i for i, c in enumerate(classes)})
    return out.reset_index(drop=True), {k: int(v) for k, v in dropped.items()}


def check_no_overlap(external_ids, ham_ids):
    """Leakage check: an external image must not also be a HAM10000 image. Returns the overlap size."""
    overlap = set(external_ids) & set(ham_ids)
    assert not overlap, f"{len(overlap)} external images are also in HAM10000, e.g. {sorted(overlap)[:3]}"
    return 0


def load_external(dataset, cfg):
    """Table of the external images with `path`, `label` and `subset`, ready for make_dataset."""
    folder = EXTERNAL / dataset
    label_csv = next(folder.rglob(LABEL_FILES[dataset]))
    df, dropped = one_hot_to_labels(pd.read_csv(label_csv), cfg["data"]["classes"])

    paths = {p.stem: str(p) for p in folder.rglob("ISIC_*.jpg")}
    df["path"] = df["image_id"].map(paths)
    missing = int(df["path"].isna().sum())
    df = df.dropna(subset=["path"]).reset_index(drop=True)

    # Subsets: the ISIC 2018 test images come from the HAM10000 group (but are not in HAM10000).
    # The rest was added in 2019 and, per the license file, comes from BCN_20000 (Barcelona):
    # that subset is the real "other hospital, other cameras" test.
    if dataset == "isic2019_test":
        old = pd.read_csv(next(folder.rglob("ISIC2018_Task3_Test_GroundTruth.csv")))["image"]
        df["subset"] = np.where(df["image_id"].isin(set(old)), "isic2018_test_images", "added_in_2019")
    else:
        df["subset"] = "isic2018_test_images"

    ham_csv = ROOT / cfg["data"]["root"] / cfg["data"]["metadata_file"]
    if ham_csv.exists():
        check_no_overlap(df["image_id"], pd.read_csv(ham_csv)["image_id"])
        overlap = "checked: 0 shared image_ids with HAM10000"
    else:
        overlap = "NOT checked (HAM10000 metadata not found; run data/download.py first)"
    print(f"{dataset}: {len(df)} images kept, dropped {dropped}, {missing} label rows without image file")
    print("leakage check:", overlap)
    return df, {"dropped_classes": dropped, "missing_images": missing, "overlap_check": overlap}


def evaluate_external(model_names, dataset="isic2019_test", out_dir="experiments"):
    """Evaluate the saved final models on the external dataset and write
    experiments/generalization_<dataset>.json and a confusion matrix figure."""
    import matplotlib
    matplotlib.use("Agg")
    from src.data import make_dataset
    from src.evaluate import classification_metrics, full_report, plot_confusion_matrix
    from src.predict import load_trained

    out_dir, fig_dir = ROOT / out_dir, ROOT / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = {"dataset": dataset, "models": {}, "subsets": {}}
    ds, ds_key, probas = None, None, {}
    for name in model_names:
        model, cfg = load_trained(name)
        classes = cfg["data"]["classes"]
        if ds is None:
            df, info = load_external(dataset, cfg)
            results.update(info, n_images=len(df),
                           class_counts=df["dx"].value_counts().reindex(classes).fillna(0).astype(int).to_dict(),
                           subset_sizes=df["subset"].value_counts().to_dict())
        key = (cfg["data"]["image_size"], cfg["model"]["name"])
        if key != ds_key:                       # same preprocessing for all seeds -> build once
            ds, ds_key = make_dataset(df, cfg, training=False), key
        proba = model.predict(ds, verbose=0)
        probas[name] = proba
        y = df["label"].to_numpy()
        results["models"][name] = full_report(y, proba, classes)
        results["subsets"][name] = {
            s: {"n_images": int(m.sum()), **classification_metrics(y[m], proba[m].argmax(1), classes)}
            for s in sorted(df["subset"].unique()) for m in [df["subset"].to_numpy() == s]}
        print(name, {k: round(v, 3) for k, v in results["models"][name].items() if isinstance(v, float)})

    keys = ["balanced_accuracy", "macro_f1", "accuracy", "recall_mel", "roc_auc_ovr"]
    vals = {k: [r[k] for r in results["models"].values()] for k in keys}
    results["final_mean_std"] = {k: {"mean": float(np.mean(v)),
                                     "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                                 for k, v in vals.items()}

    # Put the HAM10000 test numbers next to it (if 08_test_evaluation was already run).
    ham = ROOT / "experiments" / "test_results.json"
    if ham.exists():
        results["ham10000_test_mean_std"] = json.loads(ham.read_text()).get("final_mean_std")

    first = model_names[0]
    y = df["label"].to_numpy()
    fig = plot_confusion_matrix(y, probas[first].argmax(1), classes, f"{first} on {dataset} (no retraining)")
    fig.savefig(fig_dir / f"generalization_{dataset}_confusion_matrix.png", dpi=150)

    path = out_dir / f"generalization_{dataset}.json"
    path.write_text(json.dumps(results, indent=2))
    print("external (mean ± std over seeds):",
          {k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in results["final_mean_std"].items()})
    print("wrote", path)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="isic2019_test", choices=sorted(LABEL_FILES))
    ap.add_argument("--models", nargs="+", default=["final_seed42", "final_seed7", "final_seed123"])
    a = ap.parse_args()
    evaluate_external(a.models, a.dataset)


if __name__ == "__main__":
    main()
