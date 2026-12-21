# Skin lesion classification with neural networks (HAM10000)

## Problem
Given a dermatoscopic photo of a skin lesion, predict which of 7 diagnoses it is
(akiec, bcc, bkl, df, mel, nv, vasc) with a confidence. Missing a melanoma is the most
costly error, so the primary metric is **balanced accuracy** (mean per-class recall) and we
also report **melanoma recall**. Course project, not a diagnostic tool.

Dataset: HAM10000, Tschandl et al. (2018), *Scientific Data* 5:180161, CC BY-NC 4.0. See `data/README.md`.

## Results
Model selection uses the validation set only. The test set is used once, at the end, by
`python -m src.evaluate` (numbers below are filled from `experiments/test_results.json`).

| Model | Val balanced acc. | Test balanced acc. | Test melanoma recall | Test macro-F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| Majority class (nv) | 0.143 | 0.143 | 0.000 | 0.114 | 0.500 |
| Logistic regression, 32×32 pixels | 0.417 | 0.428 | 0.387 | 0.356 | 0.813 |
| Model A: custom CNN | 0.426 | – | – | – | – |
| Model B: VGG16 frozen | 0.526 | – | – | – | – |
| Model C: VGG16 fine-tuned | 0.645 | – | – | – | – |
| **Final model** (`configs/final.yaml` = Model C, 3 seeds, mean ± std) | 0.647 ± 0.001 | **0.609 ± 0.010** | 0.639 ± 0.021 | 0.529 ± 0.010 | 0.917 ± 0.004 |

Most common test confusion: nevus predicted as melanoma (156 images). All runs: `experiments/runs_*.csv`;
test details: `experiments/test_results.json`; figures: `report/figures/`.

Inference: 37.4 ms per image on a Colab L4 GPU (batch 1, with preprocessing), model size 59.5 MB
(`python -m src.predict <folder> --benchmark`). TFLite version: 14.9 MB, 24.8 ms per image on one CPU
thread (vs 159.8 ms for the Keras model), validation balanced accuracy 0.646 vs 0.650
(`experiments/optimization.json`).

Second dataset (ISIC 2019 test, no retraining, 3 seeds): balanced accuracy 0.366 ± 0.009
(`experiments/generalization_isic2019_test.json`).

## Team
| Member | Role | Owns |
|---|---|---|
| Habiba Osama Mohamed Mohamed | Tech Lead + EDA & baselines | repo structure, `src/train.py`, `src/models.py` (baselines, Model A), `configs/final.yaml`, notebooks 00, 01, 07, final model (3 seeds), `report/` |
| Ganna Mohamed | Data Engineer | `data/`, `src/data.py` (split, imbalance, oversampling), data ablations (notebook 05) |
| Mariam Ahmed Mansour Abdullah | Model Architect | `src/config.py`, `src/augment.py`, `src/models.py` (Models B, C, focal loss), `src/manual_step.py`, notebooks 03 and 06 |
| Mohamed Tamer Ahmed | Experimentation Engineer | `src/experiment_log.py`, tuning configs (optimizer, learning rate, batch size), notebook 02 |
| Ahmed Ibrahim Mohamed | Evaluation & Deployment | `src/evaluate.py`, `src/predict.py`, `app/app.py`, notebooks 04 and 08 |

## Setup
```bash
pip install -r requirements.txt
python data/download.py          # about 3 GB into data/raw/ham10000/
```
On Colab, `notebooks/14_run_all.ipynb` runs the whole pipeline; each notebook 01-13 also runs on its own with a GPU runtime.

## Reproduce the final test numbers (one command)
```bash
git clone https://github.com/NeuralNetworkAIE231/Skin-lesion-classification-with-neural-networks-HAM10000-.git
cd Skin-lesion-classification-with-neural-networks-HAM10000-
bash reproduce.sh
```
It installs the pinned packages (on Colab it keeps the preinstalled ones), downloads HAM10000, downloads the three final models
(seeds 42, 7, 123) from the [models release](https://github.com/NeuralNetworkAIE231/Skin-lesion-classification-with-neural-networks-HAM10000-/releases/tag/models),
and evaluates them and both baselines once on the test set. Results go to
`experiments/test_results.json` and `report/figures/`. No training is needed.

## Train
```bash
python -m src.train --config configs/baseline_majority.yaml --author <github-login>
python -m src.train --config configs/baseline_logreg.yaml --author <github-login>
python -m src.train --config configs/model_a_cnn.yaml --author <github-login>
python -m src.train --config configs/model_b_vgg16_frozen.yaml --author <github-login>
python -m src.train --config configs/model_c_vgg16_finetune.yaml --author <github-login>
python -m src.train --config configs/lr_0.0001.yaml --author <github-login>       # any study / ablation config
```
On Colab use `notebooks/00_colab_runner.ipynb`. Every run appends a row to
`experiments/runs_<github-login>.csv` and saves its curves in `experiments/curves/`.

| Configs | Study |
|---|---|
| `baseline_*.yaml`, `model_a_cnn.yaml`, `model_b_*.yaml`, `model_c_*.yaml` | baselines and the 3 models |
| `opt_*.yaml`, `lr_*.yaml`, `bs_*.yaml` | optimizer, learning rate, batch size (reference = `model_a_cnn.yaml`) |
| `abl_*.yaml`, `arch_*.yaml`, `loss_focal.yaml`, `imb_oversample.yaml` | ablations (one change each vs `model_a_cnn.yaml`) |
| `final.yaml` | the final model, chosen on validation |

## Final model, test numbers and demo
```bash
# final model, 3 seeds (saved as models/final_seed<seed>.weights.h5 + .yaml)
for s in 42 7 123; do python -m src.train --config configs/final.yaml --author <login> --seed $s --save-as final_seed$s; done
# ONE command for every test number (final model x 3 seeds + both baselines), run once at the end
python -m src.evaluate --models final_seed42 final_seed7 final_seed123
# predict one image / measure speed and size
python -m src.predict path/to/image.jpg
python -m src.predict data/raw/ham10000/HAM10000_images_part_1 --benchmark
# live demo (add --share on Colab)
python -m app.app
```

## Layout
`configs/` one YAML per experiment · `data/` download script · `notebooks/` EDA, results, ablations, final model, test evaluation ·
`src/` data, models, train, evaluate, predict · `experiments/` run log · `models/` saved model ·
`app/` demo · `report/` report (HTML + PDF) and slides (PowerPoint + PDF)

## Bonus

| Bonus item (spec) | What we did | Command / file | Evidence |
|---|---|---|---|
| Web demo | web studio (prediction, Grad-CAM, metrics) as a FastAPI + Docker app; Gradio demo with a public Colab link | `python -m app.web`, `python -m app.app --share`, notebooks 09 and 13 | runs locally and on Colab (no permanent Space) |
| Unit tests with CI | pytest on synthetic data (upload checks, no-fake-prediction rule, split leakage, all 3 architectures, Grad-CAM, second-dataset labels) on every push / PR | `tests/`, `.github/workflows/ci.yml` | [Actions](https://github.com/NeuralNetworkAIE231/Skin-lesion-classification-with-neural-networks-HAM10000-/actions) |
| Second dataset (generalization) | final model, trained on HAM10000 only, evaluated without retraining on the ISIC 2019 test set | `python -m src.generalization`, notebook 10 | `experiments/generalization_isic2019_test.json` |
| Model size / speed optimization | TFLite dynamic-range quantization, size + latency + accuracy measured on the validation set | `python -m src.optimize`, notebook 11 | `experiments/optimization.json` |

Start the web studio locally with `python -m app.web` (the Gradio demo `app/app.py` still works).
Details and measured numbers: [BONUS.md](BONUS.md).
