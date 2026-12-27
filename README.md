# Chest Cancer Classifier

Chest CT-scan classification pipeline (VGG16 fine-tuning, DVC, optional MLflow/DagsHub tracking, and Flask web app).

## Setup

```bash
pip install -r requirements.txt
```

## Download Trained Model

The `artifacts/` directory is not stored in git. Before running the Flask app on a fresh clone, download `model_v4.h5` from the GitHub Releases page and place it at `artifacts/training/best_model/model_v4.h5`:

```bash
mkdir -p artifacts/training/best_model
curl -L -o artifacts/training/best_model/model_v4.h5 \
  https://github.com/ShlokBagwe/Chest-Cancer-Classifier/releases/download/<release-tag>/model_v4.h5
```

Replace `<release-tag>` with the published release tag containing `model_v4.h5`.
(If you retrain from scratch on a fresh clone instead, `archive_if_best()` will start archiving at `model_v1.h5`, not `model_v4.h5`.)

## Run the Flask App

```bash
python app.py
```

Open `http://localhost:8080` in your browser. The app loads `artifacts/training/best_model/model_v4.h5` once at startup and serves predictions via `POST /predict`.

## Run the Training & Evaluation Pipeline

```bash
dvc repro
```

MLflow/DagsHub logging during the evaluation stage is **disabled by default** so others can run evaluation without DagsHub credentials. To enable logging to DagsHub:

```bash
ENABLE_MLFLOW=true dvc repro
# or standalone evaluation:
ENABLE_MLFLOW=true python src/ChestCancer/pipeline/stage_05_evaluation.py
```

On Windows PowerShell:

```powershell
$env:ENABLE_MLFLOW="true"
dvc repro
```

## Workflow

1. Update config.yaml
2. Update params.yaml
3. Update the entity
4. Update the configuration manager in src config
5. Update the components
6. Update the pipeline
7. Update the main.py
8. Update the dvc.yaml
