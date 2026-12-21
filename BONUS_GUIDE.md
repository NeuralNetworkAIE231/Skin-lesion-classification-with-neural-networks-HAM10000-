# Bonus guide: the four bonus items

The spec (section 7) gives up to 5 % for: a deployed public demo, unit tests with continuous
integration, a second dataset used to test generalization, and model-size and speed optimization
with measured results. This project does all four. Every number shown anywhere (web app, report)
comes from a command below run on the team's real trained models. Nothing is filled in by hand.

All four need the **final models** first: `models/final_seed42/7/123.yaml` + `.weights.h5`
(notebook 07). The test numbers (`experiments/test_results.json`) come from notebook 08.

| # | Item | Run | Output |
|---|---|---|---|
| 1 | Model size / speed optimization | notebook 11, or `python -m src.optimize --model final_seed42 --threads 1` | `experiments/optimization.json` |
| 2 | Second dataset (generalization) | notebook 10, or the three commands in section 2 | `experiments/generalization_isic2019_test.json`, `report/figures/generalization_isic2019_test_confusion_matrix.png` |
| 3 | Unit tests + CI | `python -m pytest -q`, and GitHub Actions on every push / PR | green run in the Actions tab |
| 4 | Deployed public demo | notebook 13 (`deploy/push_to_hf_space.py`) | `https://huggingface.co/spaces/<user>/dermavision-ai` |

Run 1 and 2 before 4, so the public demo shows their results too.

## 1. Model size and speed optimization (`src/optimize.py`)

```bash
python -m src.optimize --model final_seed42 --threads 1
```

It converts the trained Keras model to TensorFlow Lite with **dynamic-range quantization**
(weights stored as 8-bit integers instead of 32-bit floats, no calibration data needed), then runs
the original and the TFLite model on the **same full validation split**, on CPU, batch size 1,
after a warm-up, alternating which model goes first. The timer covers the model only (image loading
and preprocessing are excluded for both). It reports file size, mean and median latency, balanced
accuracy, macro-F1 and how often the two models predict the same class.

Report the measured numbers as they are. Quantization usually makes the file about 4x smaller; it
may or may not be faster on Colab's CPU, and accuracy can change slightly. Do not use the test set
for this, and do not change the final model because of it. The web app keeps the Keras model
because Grad-CAM needs gradients.

## 2. Second dataset: generalization (`src/generalization.py`)

```bash
python data/download.py                                    # HAM10000 (needed for the leakage check)
python data/download_external.py --dataset isic2019_test   # 3.8 GB, official ISIC storage, no account
python -m src.generalization --dataset isic2019_test --models final_seed42 final_seed7 final_seed123
```

**Dataset.** The ISIC 2019 challenge test set (8,238 dermoscopy images, CC BY-NC 4.0). Its license
file names two sources: the HAM10000 group (Medical University of Vienna) and BCN_20000 (Hospital
Clínic de Barcelona). The script reports two subsets:

- `isic2018_test_images` (1,512): the ISIC 2018 test images, from the HAM10000 group but **not**
  part of HAM10000;
- `added_in_2019`: the rest, from the Barcelona source, so another hospital and other cameras.
  This subset is the real generalization test.

**Labels.** ISIC gives one 0/1 column per diagnosis. AK → `akiec`, MEL/NV/BCC/BKL/DF/VASC map 1:1.
SCC (squamous cell carcinoma) and UNK (other / unknown) have no HAM10000 class, so the model cannot
predict them and those images are dropped (the JSON records how many). 6,026 images remain.

**No leakage, no retraining.** The script checks that no external image_id is a HAM10000 image_id.
The models are only loaded and run, with exactly the training preprocessing (`make_dataset`), and
the metrics are the same as for the HAM10000 test set (`full_report`), as mean ± std over the 3
seeds. Like the test set, this is a report: the external results must not be used to change the
model. Limitations for the report: overlap is checked by image ID only (the ISIC 2019 test set has
no lesion IDs), and the class mix differs from HAM10000 (relatively more melanoma), which is one
reason to compare **balanced** accuracy and per-class recall.

Quick option if time or disk is short: `--dataset isic2018_test` (0.4 GB, only the 1,512 ISIC 2018
test images, same 7 classes). It tests new images, but from the same clinics, so it says less about
generalization.

## 3. Unit tests and continuous integration (`tests/`, `.github/workflows/ci.yml`)

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

The tests use synthetic images only; they need no dataset and no trained weights:

- `tests/test_pipeline.py`: preprocessing range and VGG16 scaling, lesion-level split with no
  leakage, all 3 architectures output 7 probabilities that sum to 1, Grad-CAM gives a finite map in [0, 1];
- `tests/test_web.py`: pages and assets load, invalid uploads are rejected, **no prediction is
  invented when there is no trained checkpoint**, PNG is converted to JPEG, only aggregate results are exposed;
- `tests/test_generalization.py`: ISIC → HAM10000 label mapping, dropped classes, rows with two
  labels are rejected, the leakage check fails on a shared image ID.

GitHub Actions runs them on every push and pull request (Python 3.11, CPU, a few minutes, mostly
installing TensorFlow). Evidence for the report: the link of a green run from the **Actions** tab.
A skipped test is not a pass: the CI installs TensorFlow, so nothing is skipped there.

## 4. Deployed public demo (`app/web.py`, `Dockerfile`, `deploy/push_to_hf_space.py`)

The web studio (FastAPI + plain HTML/CSS/JS) shows: upload → prediction with all 7 probabilities,
inference time and a Grad-CAM heatmap (`src/gradcam.py`; notebook 12 makes the report figure); the HAM10000 test metrics and figures;
the optimization benchmark; and the second-dataset results. It uses the same `src.predict`
functions as the rest of the project. Without trained weights it shows a clearly labelled preview
and refuses to predict (it never shows invented results).

**Local run:** `python -m app.web`, then open http://127.0.0.1:7860.
**Colab preview** (temporary link): notebook 09.

**Public deployment on Hugging Face Spaces (free, permanent link).** Notebook 13 does all of it:

1. Free account at https://huggingface.co/join; token with **Write** access at
   https://huggingface.co/settings/tokens; in Colab add it as the secret `HF_TOKEN`.
2. Run notebook 13. `deploy/push_to_hf_space.py` creates a public **Docker** Space, uploads only
   `Dockerfile`, `requirements.txt`, `app/`, `src/`, `configs/`, the trained `final_seed42` files and the
   aggregate result files (never raw images or the error-analysis CSV), and writes the Space README with
   `sdk: docker` and `app_port: 7860`.
3. Hugging Face builds the image (5–10 min). When the status is **Running**, open the link in an
   incognito window, check the sidebar says **Checkpoint available**, and analyse one permitted image.
4. Put the link in the README bonus table and in the report. Free Spaces sleep after 48 hours
   without visitors; open the link once before the presentation.

Re-run notebook 13 after any change; it uploads the new files and the Space rebuilds.
Without Colab: `pip install huggingface_hub`, then `HF_TOKEN=hf_... python deploy/push_to_hf_space.py`.
Local Docker test: `docker build -t dermavision . && docker run -p 7860:7860 dermavision`.

Privacy: the demo is for de-identified dermoscopy research images only, not personal photos or
medical decisions. Uploads are processed in a temporary folder and not stored by the app.

## For the report

Add one short "Bonus" section: the Space link, the CI run link, the optimization table
(size, latency, balanced accuracy, agreement) and the generalization table (HAM10000 test vs
`added_in_2019` vs `isic2018_test_images`, with per-class recall), plus one sentence on the
Grad-CAM limitation (it shows where the model looked, not a lesion boundary or clinical evidence).
Cite ISIC 2019 (BCN_20000: Combalia et al., 2019) and TensorFlow Lite. The course requires
disclosing AI assistance: say what was assisted, and make sure each member can explain the code they own.
