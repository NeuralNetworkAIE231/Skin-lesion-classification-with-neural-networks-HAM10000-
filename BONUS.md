# Bonus work

The project covers the four optional items: model-size and speed optimization, a second dataset
for generalization, unit tests with continuous integration, and a web demo. Every number below
comes from the files in `experiments/`, produced by the commands shown, with the three final
models (`final_seed42`, `final_seed7`, `final_seed123`, Model C, downloaded by
`python -m src.download_weights`).

| # | Item | Command | Result file |
|---|---|---|---|
| 1 | Model size and speed optimization | `python -m src.optimize --model final_seed42 --threads 1` (notebook 11) | `experiments/optimization.json` |
| 2 | Second dataset (generalization) | `python -m src.generalization --dataset isic2019_test` (notebook 10) | `experiments/generalization_isic2019_test.json` |
| 3 | Unit tests and CI | `python -m pytest -q`, GitHub Actions on every push and pull request | [Actions tab](https://github.com/NeuralNetworkAIE231/Skin-lesion-classification-with-neural-networks-HAM10000-/actions) |
| 4 | Web demo | `python -m app.web` (local), notebook 09 (Colab link) | `report/figures/prediction_demo.png` |

## 1. Model size and speed optimization (`src/optimize.py`)

The final model (seed 42) is converted to TensorFlow Lite with **dynamic-range quantization**
(weights stored as 8-bit integers instead of 32-bit floats, no calibration data). The Keras model and
the TFLite model then run on the same full validation split (1,464 images), on one CPU thread,
batch size 1, after a warm-up, alternating which model goes first. The timer covers the model only.

| | Keras (float32) | TFLite (dynamic range) |
|---|---|---|
| File size | 59.5 MB | **14.9 MB** (4.0× smaller) |
| Mean latency per image (CPU, 1 thread) | 159.8 ms | **24.8 ms** (6.4× faster) |
| Validation balanced accuracy | 0.650 | 0.646 |
| Validation macro-F1 | 0.582 | 0.581 |
| Same predicted class | | 98.6 % of images |

The test set is not used for this comparison, and the final model is unchanged. The web demo keeps
the Keras model because Grad-CAM needs gradients.

## 2. Second dataset: generalization (`src/generalization.py`)

```bash
python data/download.py                                    # HAM10000 (for the leakage check)
python data/download_external.py --dataset isic2019_test   # 3.8 GB, official ISIC storage
python -m src.generalization --dataset isic2019_test --models final_seed42 final_seed7 final_seed123
```

**Dataset.** The ISIC 2019 challenge test set (8,238 dermoscopy images, CC BY-NC 4.0), from two
sources: the HAM10000 group (Medical University of Vienna) and BCN_20000 (Hospital Clínic de
Barcelona). AK maps to `akiec`, MEL/NV/BCC/BKL/DF/VASC map 1:1. SCC and UNK have no HAM10000 class
and are dropped, which leaves **6,026 images**. No image ID is shared with HAM10000 (checked by the
script). The models are not retrained or tuned; the preprocessing is the training preprocessing.

| Data (3 seeds, mean ± std) | Balanced accuracy |
|---|---|
| HAM10000 test set | 0.609 ± 0.010 |
| ISIC 2019, all 6,026 images | **0.366 ± 0.009** |
| `isic2018_test_images` (1,488, same clinics as HAM10000) | 0.584 |
| `added_in_2019` (4,538, mostly the Barcelona hospital) | 0.295 |

On all ISIC 2019 images ROC-AUC is 0.752 ± 0.018 and melanoma recall 0.334 ± 0.027. The drop is a
domain shift: other cameras and lighting, other patients and a different class mix (22 % melanoma
instead of 11 %). Limitations: overlap is checked by image ID only, because the ISIC 2019 test set
has no lesion IDs.

## 3. Unit tests and continuous integration (`tests/`, `.github/workflows/ci.yml`)

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

16 tests on synthetic images (no dataset, no trained weights needed):

- `tests/test_pipeline.py`: preprocessing range and VGG16 scaling, lesion-level split with no
  leakage, all 3 architectures output 7 probabilities that sum to 1, Grad-CAM gives a finite map in [0, 1];
- `tests/test_web.py`: pages and assets load, invalid uploads are rejected, no prediction is made
  without a trained checkpoint, PNG is converted to JPEG, only aggregate results are exposed;
- `tests/test_generalization.py`: ISIC → HAM10000 label mapping, dropped classes, rows with two
  labels are rejected, the leakage check fails on a shared image ID.

GitHub Actions runs them on every push and pull request (Python 3.13, CPU, with TensorFlow installed,
so no test is skipped).

## 4. Web demo (`app/web.py`, `app/app.py`, `Dockerfile`)

The web studio (FastAPI + HTML/CSS/JS) shows an upload → prediction with all 7 probabilities, the
inference time and a Grad-CAM heatmap (`src/gradcam.py`), plus the HAM10000 test metrics, the
optimization benchmark and the second-dataset results. It uses the same `src.predict` functions as
the rest of the project, and without trained weights it refuses to predict.

- Local: `python -m app.web`, then open http://127.0.0.1:7860.
- Colab: notebook 09, or the Gradio demo `python -m app.app --model final_seed42 --share`, which
  prints a temporary public link.
- Docker: `docker build -t dermavision . && docker run -p 7860:7860 dermavision`.
- A permanent Hugging Face Space can be created with `deploy/push_to_hf_space.py` (notebook 13,
  needs a Hugging Face write token). It is not deployed for this submission; the live demo runs on Colab.

The demo is for de-identified dermoscopy research images only, not for personal photos or medical
decisions. Uploads are processed in a temporary folder and are not stored.
