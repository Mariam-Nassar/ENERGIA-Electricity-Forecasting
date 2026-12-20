# ENERGIA | Electricity Consumption Prediction Using Neural Networks

Next-hour electricity consumption forecasting · Historical research prototype

## Overview

ENERGIA forecasts a household's next-hour electricity consumption in kWh from 24 completed hourly observations and their calendar and statistical features. It combines an end-to-end neural-network notebook, controlled training experiments, baseline comparisons, temporal validation, a frozen-model evaluation and a Streamlit inference dashboard.

The application supports household demand awareness and planning. This project does not measure electricity savings, forecast current live-meter readings, or establish performance for other households.

## Results

Verified results on the same 4,805 previously held-out test observations:

| Model | MAE (kWh) | RMSE (kWh) | R² |
| --- | ---: | ---: | ---: |
| Dense neural network | 0.3402 | 0.4835 | 0.5409 |
| Linear regression | 0.3594 | 0.5040 | 0.5010 |
| Persistence | 0.3887 | 0.5877 | 0.3216 |
| Historical mean | 0.5077 | 0.6745 | 0.1064 |
| Seasonal naive | 0.5078 | 0.7584 | -0.1298 |

The frozen Dense model reduced RMSE by 4.08% relative to linear regression. Lower MAE and RMSE are better. R² is a regression metric, not classification accuracy.

![Test benchmark](results/baseline_comparison.png)

![Actual and predicted consumption](results/actual_vs_predicted.png)

See the full [verified metric table](results/verified_test_metrics.csv) and [evaluation summary](results/integrated_evaluation_summary.json).

## Data and methodology

[Individual Household Electric Power Consumption — UCI](https://doi.org/10.24432/C58K54), covering one French household between 2006 and 2010.

- 2,075,259 raw minute observations; 34,085 complete hourly observations.
- Hourly kWh is computed by summing 60 minute-average kW readings and dividing by 60.
- Preserve missing-hour gaps; do not replace them with zero. Exclude targets with incomplete 24-hour lag history.
- 34 causal inputs: 24 hourly lags, four rolling means, one rolling standard deviation, four cyclical calendar features and one weekend flag.
- Chronological train, validation and test split: 22,818 / 4,826 / 4,805 eligible observations.
- Scale using training data only during development and each CV training fold. The final refit uses development data only.
- The target is the next hour's energy, not power in kW.

| Frozen model component | Setting |
| --- | --- |
| Input | 34 features |
| Hidden layers | Dense(64), Dense(32) |
| Activation | ReLU |
| Dropout | 0.2, active during training only |
| Output | Dense(1), linear |
| Loss | Mean squared error |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Batch size | 64 |
| Epochs | 40 |
| Selection criterion | Development validation RMSE |

The original model was selected before the held-out test evaluation and refitted on all development data. Later exploratory experiments did not replace its weights.

## Experiments

- Batch Gradient Descent, Stochastic Gradient Descent and Mini-batch Gradient Descent: same starting weights, seed, learning rate, 1,024 training rows and four epochs. Equal epochs do not mean equal update counts.
- Fitting states: three network capacities and training schedules; interpret train and validation learning curves.
- Regularization: no regularization, Dropout, EarlyStopping and both.
- Supplemental EarlyStopping runs capped at 120 epochs, illustrating stopping at epochs 53 and 96 without and with dropout, respectively. Exploratory, after the original test.
- Original five-fold expanding-window validation plus the new comparison below.

| Experiment | Evidence |
| --- | --- |
| Gradient descent | [Learning curves](results/optimization.png) · [Table](results/optimization.csv) |
| Fitting states | [Learning curves](results/fit_states.png) · [Table](results/fit_states.csv) |
| Regularization | [Curves](results/regularization.png) · [Table](results/regularization.csv) |
| EarlyStopping | [Curves](results/early_stopping_validation.png) · [Table](results/early_stopping_validation.csv) |

## Ordinary K-Fold vs TimeSeriesSplit

Both approaches use five development-only folds with the same architecture and training settings.

| Diagnostic | Ordinary K-Fold | TimeSeriesSplit |
| --- | ---: | ---: |
| Mean validation MAE (kWh) | 0.4032 | 0.3990 |
| Mean validation RMSE (kWh) | 0.5781 | 0.5704 |
| Mean validation R² | 0.5946 | 0.5742 |
| Folds with future training samples | 4/5 | 0/5 |

![Cross-validation split diagrams](results/cv_split_comparison.png)

TimeSeriesSplit respects the chronological order required by forward forecasting. Ordinary K-Fold remains as a course-required comparison and look-ahead diagnostic. The folds differ in dates and training sizes, so the metric difference is descriptive, not a causal or statistically significant comparison. Neither method used held-out test data in this later experiment. The original frozen model is unchanged.

[Fold-level metrics and leakage checks](results/cv_comparison_folds.csv) · [Comparison summary](results/cv_comparison_summary.csv) · [Provenance](results/cv_comparison_provenance.json)

## Run the notebook in Google Colab

1. Download [ENERGIA_Final.ipynb](ENERGIA_Final.ipynb) and [ENERGIA_Notebook_Inputs.zip](ENERGIA_Notebook_Inputs.zip).
2. In Google Colab, choose File → Upload notebook and select the notebook.
3. Upload the ZIP to the notebook runtime's Files panel without extracting or renaming it.
4. Choose Runtime → Run all.
5. The default mode uses archived training evidence, verifies data and baseline calculations, displays the completed CV comparison, and recomputes frozen-model predictions and metrics.
6. Enable the individual rerun flags in the first code cell to reproduce raw-data preparation or training experiments. Raw-data preparation downloads from UCI; a network connection is required. A GPU is optional; retraining may take longer and timings or floating-point results may vary.

The notebook retains the preprocessing, feature engineering, models and experiment code. The final test is opened at the end of the standard workflow. The submitted notebook contains executed outputs. See its setup cell for the actual environment versions and rerun settings.

## Run the dashboard

[Open the deployed ENERGIA dashboard](https://energia-forecasting.streamlit.app/).

For a live upload demonstration, download [the second genuine historical sample](dashboard/assets/demo_upload_hourly.csv), select Forecast → Upload CSV / Excel, upload it and click Predict next hour. The expected estimate is approximately 0.3471 kWh for 13 March 2009 at 00:00. This is a historical development-data example, not an independent test score or a live reading.

Python 3.12 is recommended. The dashboard uses exported NumPy weights and does not require TensorFlow for inference.

Windows PowerShell, from the repository root:

```powershell
cd dashboard
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

macOS/Linux, from the repository root:

```bash
cd dashboard
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501. On the Forecast page, choose Historical example and click Predict next hour. The reference forecast is 0.7070 kWh for 24 April 2010 at 17:00.

The dashboard includes a consumption overview, next-hour forecast workspace, consumption analytics, model performance and model lab. The Model Lab contains the completed ordinary K-Fold and TimeSeriesSplit comparison. The model, feature engineering and historical test results remain unchanged.

The original dashboard's NumPy inference matched all 4,805 saved predictions to within approximately 3.52e-7 kWh; it uses the original frozen model, scaler and feature order. See [dashboard instructions](dashboard/README.md) and [verification evidence](dashboard/assets/inference_verification.json). Run tests from the dashboard directory:

```bash
python -m unittest discover -s tests -v
```

Use the environment's Python interpreter. Test fixtures contain genuine historical values.

## Limitations and future work

- One historical household limits generalization to new users and current consumption patterns.
- Missing intervals reduce usable sample coverage.
- The model assumes actual observed prior-hour values, not a recursive multi-hour forecast.
- Peak periods are harder to predict (MAE approximately 1.090 kWh versus 0.305 kWh outside peak periods).
- Add households, newer independent test periods, weather and occupancy features; evaluate multiple architectures and seeds.

## Repository contents

| Path | Contents |
| --- | --- |
| `ENERGIA_Final.ipynb` | Executed integrated notebook and implementation |
| `ENERGIA_Notebook_Inputs.zip` | Reproduction inputs, including saved artifacts |
| `dashboard/` | Streamlit application, requirements, assets, model and tests |
| `results/` | Verified evaluation and CV tables, plots and original frozen artifacts |
| `docs/CONTRIBUTIONS.md` | Contribution record for team confirmation |
| `SHA256SUMS.txt` | File integrity manifest |

The final project report and presentation are separate deliverables and are not included in this repository snapshot.

## Team and reproducibility

See [contributions](docs/CONTRIBUTIONS.md). AI assistance was used for implementation, verification, dashboard and notebook consolidation. Each member must review and understand the complete project. The specific contribution of the third team member must be confirmed before the final submission.

The raw minute dataset is not bundled. The derived hourly data, features and prediction artifacts are reproduced from the UCI dataset under CC BY 4.0. See [DATA_LICENSE.md](DATA_LICENSE.md) for source attribution and details. Personal student information is excluded from this public repository.

## References

- UCI. Individual Household Electric Power Consumption. https://doi.org/10.24432/C58K54
- Keras API. https://keras.io/api/
- scikit-learn cross-validation documentation. https://scikit-learn.org/stable/modules/cross_validation.html
- CET451 course project brief, Fall 2026.
