# ENERGIA — Energy Forecasting

An interactive workspace for next-hour electricity consumption forecasting, historical demand analytics and model evaluation.

## Run locally

Python 3.12 is recommended. From this dashboard directory, run on Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501. No GPU, TensorFlow, API key or external dataset download is required for inference.

## Product navigation

- Overview — forecast preview, verified model metrics and observed vs predicted demand.
- Forecast — select an example, upload CSV/XLSX or enter a 24-hour history; download the next-hour prediction.
- Consumption — historical load profiles, distribution, data quality and chronological split.
- Performance — baseline comparisons, residuals and peak-demand errors.
- Model Lab — optimization, fitting, regularization, both cross-validation strategies and model integrity.

## Forecast input

The Forecast page checks the complete input window before enabling inference. It shows the exact target interval and provides a downloadable second historical demo (`assets/demo_upload_hourly.csv`, 24 completed UCI-derived development hours on 12 March 2009). Uploading that sample produces approximately 0.3471 kWh for 13 March 2009 at 00:00. This is a demonstration, not a held-out evaluation. The exported forecast includes the interval, model and history summary. Plotly line and scatter charts explicitly use SVG rendering for browsers without WebGL.

Use columns `timestamp` and `consumption_kwh`. Provide at least 24 completed, consecutive hourly readings with local hour-start timestamps and nonnegative finite energy values in kWh. The app rejects gaps in the newest 24 readings, duplicate timestamps, missing and invalid values. It predicts the immediate next hour, not the current hour; it does not convert kW or raw minute records.

The historical example predicts 0.7070 kWh for 24 April 2010 at 17:00. If observation-level data are omitted, the app provides a synthetic demonstration instead. Neither example is a live meter reading. The model does not produce an uncertainty interval or promise accuracy for other households.

## Model integrity and evaluation

The frozen architecture is Dense 34 → 64 → 32 → 1, ReLU hidden layers, Dropout 0.2 during training, linear output, MSE, SGD with learning rate 0.01, batch size 64 and 40 epochs. The original .keras artifact, scaler and exported NumPy parameters preserve the model. Dropout is inactive during inference.

Across 4,805 saved predictions, the NumPy forward pass differed from Keras by at most approximately 3.52e-7 kWh. See assets/inference_verification.json. No weights changed during the redesign. A negative linear-output forecast is flagged rather than clipped.

Historical performance: MAE 0.3402 kWh, RMSE 0.4835 kWh, R² 0.5409; RMSE 4.08% below linear regression on identical test timestamps. Peak error is higher than non-peak error. The ordinary K-Fold versus TimeSeriesSplit comparison is descriptive, based on development folds only, and did not modify the frozen model.

## Regression tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover reference predictions, input validation, feature order, CSV/Excel parsing and the complete Streamlit navigation. The model was trained on the historical UCI [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54) dataset covering one household. No raw minute dataset is bundled. Derived data are attributed to their CC BY 4.0 source in the repository DATA_LICENSE.md.

## Files

- app.py — Streamlit interface and charts
- inference.py — input validation, features and exact NumPy inference
- model/ — frozen parameters, settings and feature order
- assets/ — evaluation summaries, experiment evidence and examples (where authorized)
- tests/ — regression tests
- requirements.txt — pinned runtime dependencies

AI was used to assist implementation, verification and UI redesign.
