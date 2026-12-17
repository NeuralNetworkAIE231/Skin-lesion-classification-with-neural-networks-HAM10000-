"""Download a SECOND dermoscopy dataset for the generalization test (bonus). Owner: Data Engineer.

We never train on it. The final model, trained on HAM10000 only, is evaluated on it as is.
Files come straight from the official ISIC challenge storage (no account or API key needed):

  isic2019_test  (default, about 3.8 GB, 8,238 images)
      The ISIC 2019 challenge test set. Its license file names two sources: the HAM10000 group
      (Medical University of Vienna) and BCN_20000 (Hospital Clinic de Barcelona).
      1,512 of its images are the ISIC 2018 test images (HAM10000 group, but NOT in HAM10000).
      The other 6,726 were added in 2019, so (per the license file) they come from the
      Barcelona source: another hospital and other cameras.
      Classes SCC and UNK do not exist in HAM10000 and are dropped later.
  isic2018_test  (quick option, about 0.4 GB, 1,512 images)
      Only the ISIC 2018 (HAM10000 challenge) test images. Same 7 classes as HAM10000.

Usage (from the project root):
    python data/download_external.py                       # isic2019_test
    python data/download_external.py --dataset isic2018_test
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://isic-archive.s3.amazonaws.com/challenges"
DATASETS = {
    "isic2019_test": {
        "images": f"{BASE}/2019/ISIC_2019_Test_Input.zip",
        "labels": f"{BASE}/2019/ISIC_2019_Test_GroundTruth.csv",
        # used only to mark which images are the 1,512 ISIC 2018 test images
        "extra": [f"{BASE}/2018/ISIC2018_Task3_Test_GroundTruth.zip"],
    },
    "isic2018_test": {
        "images": f"{BASE}/2018/ISIC2018_Task3_Test_Input.zip",
        "labels": f"{BASE}/2018/ISIC2018_Task3_Test_GroundTruth.zip",
        "extra": [],
    },
}
RAW = Path(__file__).resolve().parent / "raw" / "external"


def fetch(url, folder):
    """Download one file into `folder` (skipped if already there) and unzip it if it is a zip."""
    target = folder / url.rsplit("/", 1)[-1]
    if not target.exists():
        print("downloading", url)
        tmp = target.with_suffix(target.suffix + ".part")      # no half file if Colab stops
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(target)
    if target.suffix == ".zip" and not (folder / (target.stem + ".unzipped")).exists():
        print("unzipping", target.name)
        with zipfile.ZipFile(target) as z:
            z.extractall(folder)
        (folder / (target.stem + ".unzipped")).touch()        # marker: do not unzip twice
        target.unlink()                                        # free the disk space of the zip
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="isic2019_test", choices=sorted(DATASETS))
    name = ap.parse_args().dataset
    folder = RAW / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = DATASETS[name]
    for url in [spec["labels"], *spec["extra"], spec["images"]]:
        fetch(url, folder)
    n = sum(1 for _ in folder.rglob("ISIC_*.jpg"))
    print(f"Done: {n} images in {folder}")


if __name__ == "__main__":
    main()
