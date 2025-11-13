# Water Quality Analysis and Prediction Models

This project contains two machine learning models related to water quality, both exposed through a FastAPI server for easy integration and API-based prediction.

1. Water Potability Prediction:
A classification model that predicts whether a water sample is safe for human consumption based on standard chemical metrics.

2. Electric Conductivity (EC) Prediction:
A regression model that predicts a river's Electric Conductivity based on environmental factors such as location (station, river), water discharge (debi), and time of year (Mah-B).


1. API Server (Recommended Usage)

This repository includes a FastAPI server (fastapi_server.py) that serves both models under one unified API.

▶ How to Run the API
1. Install requirements:
pip install -r requirements.txt

2. Run the server:
uvicorn fastapi_server:app --reload

3. Access the API:

Open http://127.0.0.1:8000
 → Welcome message

Open http://127.0.0.1:8000/docs
 → Interactive Swagger UI

API Endpoints
Endpoint	Method	Description
/predict/potability	POST	Accepts 9 chemical features (e.g. ph, Hardness, Solids...) and returns 0 (Not Potable) or 1 (Potable).
/predict/ec	POST	Accepts environmental features (Sal-B, Mah-B, debi, river, station) and returns a predicted EC value.



2. Model Details
2.1. Water Potability Model
# Water Quality Analysis & Prediction

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-ready-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Elegant, documented repository that contains two ML pipelines for water quality:

- A potability (binary classification) model that predicts whether water is safe to drink.
- An electric conductivity (EC) regression model that predicts river EC from environmental measurements.

This project includes a simple FastAPI server (see `fastapi_server.py`) that exposes both models as REST endpoints for easy integration.

## Quick links

- API server: `fastapi_server.py`
- Potability analysis & predictor: `potability_model/`
- EC analysis & predictor: `ec_prediction_model/`
- Dataset (example): `data/potability_data.csv`

## Features

- Cleaned notebooks with EDA and modeling steps.
- Exportable model artifacts (pickle pipelines) for inference.
- A single FastAPI app serving both models with interactive Swagger docs.

## Table of contents

1. [Getting started](#getting-started)
2. [Run the FastAPI server (recommended)](#run-the-fastapi-server-recommended)
3. [Standalone model usage](#standalone-model-usage)
4. [API reference](#api-reference)
5. [Repository structure](#repository-structure)
6. [Results summary](#results-summary)
7. [Notes & next steps](#notes--next-steps)

## Getting started

1. Create a virtual environment and activate it (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install project dependencies:

```bash
pip install -r requirements.txt
```

3. Place any model artifacts you want the server to load into the project root (optional):

- `Potability_model.pkl` — potability model (if you have it)
- `ec_prediction_model.pkl` — EC pipeline (if you have it)

If you don't have the trained pickles, the predictor scripts under each model folder can be used with locally trained models or data.

## Run the FastAPI server (recommended)

The FastAPI app combines both endpoints and provides interactive Swagger UI.

```bash
# from the repository root
uvicorn fastapi_server:app --reload
```

Open the docs at: http://127.0.0.1:8000/docs

## Standalone model usage

Each model folder contains a notebook for exploration and a small script for quick predictions.

- Potability:
	- Notebook: `potability_model/Potability_Analysis.ipynb`
	- Quick predict script: `potability_model/predict_potability.py`

- Electric Conductivity (EC):
	- Notebook: `ec_prediction_model/EC_Analysis.ipynb`
	- Quick predict script: `ec_prediction_model/predict_ec.py`

Usage example (standalone):

```bash
python potability_model/predict_potability.py --input sample.json
python ec_prediction_model/predict_ec.py --input sample_ec.json
```

Adjust the command-line options to match the script's interface.

## API reference

The FastAPI app exposes two main endpoints (see `/docs` for the full interactive spec):

- POST `/predict/potability`
	- Accepts JSON with chemical features (e.g. pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity).
	- Returns: { "potable": 0|1, "probability": float }

- POST `/predict/ec`
	- Accepts JSON with environmental features (e.g. Sal-B, Mah-B (month), debi (discharge), river, station).
	- Returns: { "predicted_ec": float }

Examples are available in the notebooks and in the `*_model/predict_*.py` scripts.

## Repository structure

```
.
├── fastapi_server.py              # FastAPI app that serves both models
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── data/
│   └── potability_data.csv
├── potability_model/
│   ├── Potability_Analysis.ipynb  # EDA and modeling
│   └── predict_potability.py      # small CLI for predictions
├── ec_prediction_model/
│   ├── EC_Analysis.ipynb          # EDA and modeling for EC
│   └── predict_ec.py              # small CLI for EC predictions
```

## Results summary

| Model      | Task           | Method                | Metric | Score |
|------------|----------------|-----------------------|--------|-------|
| Potability | Classification | Extra Trees Classifier | Acc    | 0.904 |
| EC         | Regression     | Random Forest Regressor | R²   | 0.92  |

> These numbers are recorded from the final experiments in the notebooks. See each notebook for full evaluation tables and comparisons.

## Credits

Project created by the repository owner. Notebooks contain dataset sources and references where applicable.

## License

MIT — see the LICENSE file.

---
