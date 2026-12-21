# Saved models

`python -m src.train --config configs/final.yaml --seed 42 --save-as final_seed42` writes two files:

| File | What it is |
|---|---|
| `final_seed42.yaml` | full config of the run: image size, class order, model type. This is the preprocessing information `src/predict.py` needs. Small, committed. |
| `final_seed42.weights.h5` | trained weights only (no optimizer state), about 59.5 MB for the VGG16-based final model. |

The weight files are not in git (GitHub refuses files over 100 MB in a repository and they would
bloat the history). The three final models (seeds 42, 7 and 123) are in the GitHub release
[`models`](https://github.com/NeuralNetworkAIE231/Skin-lesion-classification-with-neural-networks-HAM10000-/releases/tag/models)
as one zip, `HAM10000_final_models.zip`. Download and unpack them into this folder with

```bash
python -m src.download_weights
```

then reproduce the test numbers with

```bash
python -m src.evaluate --models final_seed42 final_seed7 final_seed123
```

(`bash reproduce.sh` does both, plus the dataset download.)
