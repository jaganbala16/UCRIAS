# tools/ml_tools.py
from typing import Tuple, Any, List
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

def aggregate_zone_temperatures(df: pd.DataFrame, zone_grid=(4,4)) -> pd.DataFrame:
    import numpy as np
    df2 = df.copy()
    lat_min, lat_max = df2['lat'].min(), df2['lat'].max()
    lon_min, lon_max = df2['lon'].min(), df2['lon'].max()
    lat_bins = np.linspace(lat_min, lat_max, zone_grid[0]+1)
    lon_bins = np.linspace(lon_min, lon_max, zone_grid[1]+1)
    df2['zone_lat'] = pd.cut(df2['lat'], bins=lat_bins, labels=False, include_lowest=True)
    df2['zone_lon'] = pd.cut(df2['lon'], bins=lon_bins, labels=False, include_lowest=True)
    df2['zone_id'] = df2['zone_lat'].astype(str) + '_' + df2['zone_lon'].astype(str)
    agg = df2.groupby(['timestamp','zone_id']).temperature.mean().reset_index().rename(columns={'temperature':'avg_temp'})
    return agg

def train_prediction_model(agg_df: pd.DataFrame, zone_id: str) -> Tuple[Any, float]:
    dfz = agg_df[agg_df['zone_id'] == zone_id].copy()
    if len(dfz) < 50:
        return None, float('nan')
    dfz = dfz.sort_values('timestamp')
    dfz['hour'] = dfz['timestamp'].dt.hour
    dfz['temp_lag1'] = dfz['avg_temp'].shift(1).fillna(method='bfill')
    dfz['temp_lag24'] = dfz['avg_temp'].shift(24).fillna(method='bfill')
    features = ['hour', 'temp_lag1', 'temp_lag24']
    X = dfz[features]
    y = dfz['avg_temp']
    model = RandomForestRegressor(n_estimators=50, random_state=0)
    model.fit(X, y)
    preds = model.predict(X)
    mse = mean_squared_error(y, preds)
    return model, float(mse)

def run_prediction_model(model: Any, recent_features: pd.DataFrame, hours=24) -> List[float]:
    if model is None:
        return []
    X = recent_features.tail(hours)[['hour','temp_lag1','temp_lag24']].copy()
    return model.predict(X).tolist()
