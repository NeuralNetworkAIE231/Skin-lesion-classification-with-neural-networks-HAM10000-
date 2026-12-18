# Report outline (IEEE conference format, 8-10 pages without references and appendix)

Write in Overleaf with the IEEE conference template ("IEEE Conference Template" in the Overleaf gallery).
Every figure and table: numbered, captioned, and discussed in the text. Every number must come from
`experiments/` (runs CSVs, `test_results.json`) so it can be reproduced from the repository.
The PDF and the slides go in this folder (`report/`).

| # | Section | Writer | Main sources in the repo |
|---|---|---|---|
| 1 | Abstract | Tech Lead (last) | everything |
| 2 | Introduction and problem statement (why balanced accuracy + melanoma recall) | Tech Lead | README, `configs/base.yaml` (eval) |
| 3 | Dataset and EDA (classes, imbalance, lesion_id leakage) | Tech Lead | `notebooks/01_eda.ipynb` |
| 4a | Preprocessing: cleaning, lesion-level split, scaling, imbalance, augmentation | Data Engineer | `src/data.py`, `notebooks/05_data_ablations.ipynb` |
| 4b | Baselines and Model A | Tech Lead | `src/models.py`, `notebooks/02_results.ipynb` §1 |
| 4c | Models B and C: architectures, hand parameter counts, justifications, GradientTape step | Model Architect | `notebooks/03_architecture.ipynb` |
| 5a | Experimental setup, experiment log, optimizer / learning-rate / batch-size studies | Experimentation Engineer | `notebooks/02_results.ipynb`, `report/figures/study_*.png` |
| 5b | Ablations: dropout, activation, init, batch norm, depth, focal loss | Model Architect | `notebooks/06_model_ablations.ipynb` |
| 5c | Ablations: augmentation, class weights vs oversampling (per-class recall) | Data Engineer | `notebooks/05_data_ablations.ipynb` |
| 6a | Final model selection (validation) and 3-seed results | Tech Lead | `notebooks/07_final_model.ipynb` |
| 6b | Test results, confusion matrix, ROC, error analysis, the fix | Evaluation Engineer | `notebooks/08_test_evaluation.ipynb`, `experiments/test_results.json` |
| 7 | Deployment: predict.py, demo, inference time, model size | Evaluation Engineer | `src/predict.py`, `app/app.py` |
| 8 | Limitations, ethics (health data, not a diagnostic tool, skin-type bias of HAM10000), future work | everyone, Tech Lead merges | |
| 9 | Team contributions table (member, work package, files, experiments run) | Tech Lead | `git log`, `experiments/runs_*.csv` |
| 10 | References (HAM10000 paper, VGG16, Adam, focal loss, Keras, any public notebook you read) | everyone | |

State in the report where AI coding assistants were used (spec section 8).
