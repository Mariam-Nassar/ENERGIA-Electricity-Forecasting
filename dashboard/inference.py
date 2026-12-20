"""Frozen ENERGIA inference: exact Dense/ReLU/linear forward pass, no retraining."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = json.loads((ROOT / "model/feature_names.json").read_text())

class FrozenModel:
    def __init__(self, path=ROOT / "model/frozen_parameters.npz"):
        with np.load(path, allow_pickle=False) as archive:
            self.params = {key: archive[key] for key in archive.files}
        assert self.params["mean"].shape == self.params["scale"].shape == (34,)
        for i, shape in enumerate([(34, 64), (64, 32), (32, 1)]):
            assert self.params[f"W{i}"].shape == shape
            assert self.params[f"b{i}"].shape == (shape[1],)

    def predict(self, frame):
        if list(frame.columns) != FEATURES:
            raise ValueError("Expected the 34 features in their original order.")
        x = frame.to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Features must be finite.")
        x = ((x - self.params["mean"]) / self.params["scale"]).astype(np.float32)
        for i in range(3):
            x = x @ self.params[f"W{i}"] + self.params[f"b{i}"]
            if i < 2:
                x = np.maximum(x, 0)
        return x.ravel()

def prepare_history(frame):
    """Accept observed, hourly kWh rows. Never impute or use target-hour outcomes."""
    if not {"timestamp", "consumption_kwh"}.issubset(frame.columns):
        raise ValueError("Required columns: timestamp, consumption_kwh.")
    if len(frame) < 24:
        raise ValueError("Provide at least 24 complete hourly readings.")
    data = frame[["timestamp", "consumption_kwh"]].copy()
    try:
        data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise", format="mixed")
        data["consumption_kwh"] = pd.to_numeric(data["consumption_kwh"], errors="raise")
        if data.timestamp.dt.tz is not None:
            raise ValueError("Use timezone-naive local timestamps, consistent with training data.")
    except Exception as e:
        raise ValueError("Use local timestamps such as 2010-04-24 16:00:00 and numeric kWh values.") from e
    if data.timestamp.isna().any():
        raise ValueError("Timestamps cannot be blank.")
    if data.timestamp.duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed.")
    if (data.timestamp != data.timestamp.dt.floor("h")).any():
        raise ValueError("Timestamps must start on the hour.")
    values = data.consumption_kwh.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Consumption must be finite and non-negative.")
    data = data.sort_values("timestamp").reset_index(drop=True)
    tail = data.tail(24).reset_index(drop=True)
    if not tail.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("The most recent 24 readings must be consecutive hours without gaps.")
    return tail

def forecast_features(frame):
    history = prepare_history(frame)
    t = history.timestamp.iloc[-1] + pd.Timedelta(hours=1)
    s = history.consumption_kwh.to_numpy(dtype=float)
    features = {f"lag_{i}": s[-i] for i in range(1,25)}
    for w in [3,6,12,24]:
        features[f"rolling_mean_{w}"] = s[-w:].mean()
    features["rolling_std_24"] = s.std(ddof=1)
    features.update(hour_sin=np.sin(2*np.pi*t.hour/24), hour_cos=np.cos(2*np.pi*t.hour/24),
                    day_sin=np.sin(2*np.pi*t.dayofweek/7), day_cos=np.cos(2*np.pi*t.dayofweek/7),
                    is_weekend=int(t.dayofweek>=5))
    return t, pd.DataFrame([features], columns=FEATURES), history

def forecast(frame, model):
    target, features, history = forecast_features(frame)
    value = float(model.predict(features)[0])
    return target, value, history
