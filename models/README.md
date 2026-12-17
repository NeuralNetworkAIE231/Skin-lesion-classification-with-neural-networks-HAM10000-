# Saved models

`python -m src.train --config configs/final.yaml --seed 42 --save-as final_seed42` writes two files:

| File | What it is |
|---|---|
| `final_seed42.yaml` | full config of the run: image size, class order, model type. This is the preprocessing "object" `src/predict.py` needs. Small, **commit it**. |
| `final_seed42.weights.h5` | trained weights only (no optimizer state). Model A is about 2 MB; VGG16 models are about 60 MB. |

The weights files are in `.gitignore` because GitHub refuses files over 100 MB and the browser
upload stops at 25 MB. Put them in the **GitHub Release v1.0** instead:
repo page → Releases → Draft a new release → tag `v1.0` → drag the three `.weights.h5` files in.

To reproduce the test numbers on a clean machine: download the three `.weights.h5` files from the
release into this folder, then run

```bash
python -m src.evaluate --models final_seed42 final_seed7 final_seed123
```
