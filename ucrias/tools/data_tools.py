# tools/data_tools.py
import os
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path("./ucrias_outputs")
DEFAULT_OUTPUT.mkdir(parents=True, exist_ok=True)

def generate_synthetic_urban_sensor_data(output_dir: Path = DEFAULT_OUTPUT,
                                         num_sensors: int = 24,
                                         days: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    sensors = []
    for i in range(num_sensors):
        sensors.append({
            "sensor_id": f"sensor_{i+1}",
            "lat": 13.0 + rng.random() * 0.5,
            "lon": 80.0 + rng.random() * 0.5,
            "elevation": float(rng.integers(5, 50))
        })
    rows = []
    base_time = datetime.utcnow() - timedelta(days=days)
    for t in range(days * 24):
        ts = base_time + timedelta(hours=t)
        hour = ts.hour
        diurnal = 5 * np.sin((hour / 24.0) * 2 * np.pi - 0.5)
        for s in sensors:
            noise = rng.normal(0, 0.8)
            lat_factor = (s["lat"] - 13.25) * 2
            temp = 30.0 + diurnal + lat_factor + noise + (s["elevation"] * 0.01)
            rows.append({
                "sensor_id": s["sensor_id"],
                "timestamp": ts,
                "lat": s["lat"],
                "lon": s["lon"],
                "temperature": temp
            })
    df = pd.DataFrame(rows)
    out_path = output_dir / "synthetic_sensors.csv"
    df.to_csv(out_path, index=False)
    return df

def load_sensor_csv(path: str):
    return pd.read_csv(path, parse_dates=["timestamp"])

def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, default=str, indent=2)
