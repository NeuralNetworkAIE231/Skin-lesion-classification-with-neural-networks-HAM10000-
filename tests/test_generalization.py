"""Second-dataset label mapping and leakage check. No TensorFlow or dataset needed."""
import pandas as pd
import pytest

from src.generalization import TO_HAM, check_no_overlap, one_hot_to_labels

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def isic_csv(diagnoses):
    cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
    rows = [{"image": f"ISIC_{i:07d}", **{c: float(c == d) for c in cols}, "score_weight": 1.0}
            for i, d in enumerate(diagnoses)]
    return pd.DataFrame(rows)


def test_mapping_covers_every_ham_class():
    assert sorted(set(TO_HAM.values())) == CLASSES


def test_one_hot_to_labels_maps_and_drops():
    df, dropped = one_hot_to_labels(isic_csv(["MEL", "NV", "AK", "SCC", "UNK", "UNK", "VASC"]), CLASSES)
    assert list(df["dx"]) == ["mel", "nv", "akiec", "vasc"]
    assert list(df["label"]) == [4, 5, 0, 6]
    assert dropped == {"UNK": 2, "SCC": 1}


def test_2018_column_names():
    gt = pd.DataFrame({"image": ["a", "b"], "MEL": [1.0, 0.0], "NV": [0.0, 0.0], "BCC": [0.0, 0.0],
                       "AKIEC": [0.0, 1.0], "BKL": [0.0, 0.0], "DF": [0.0, 0.0], "VASC": [0.0, 0.0]})
    df, dropped = one_hot_to_labels(gt, CLASSES)
    assert list(df["dx"]) == ["mel", "akiec"] and dropped == {}


def test_rejects_rows_with_two_labels():
    gt = isic_csv(["MEL"])
    gt.loc[0, "NV"] = 1.0
    with pytest.raises(AssertionError):
        one_hot_to_labels(gt, CLASSES)


def test_overlap_check():
    assert check_no_overlap(["ISIC_0034321"], ["ISIC_0024306"]) == 0
    with pytest.raises(AssertionError):
        check_no_overlap(["ISIC_0024306"], ["ISIC_0024306"])
