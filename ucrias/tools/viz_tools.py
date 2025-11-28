# tools/viz_tools.py
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def generate_visualization(agg_df: pd.DataFrame, zone_id: str, preds: list, output_dir: Path):
    dfz = agg_df[agg_df['zone_id'] == zone_id].sort_values('timestamp')
    plt.figure(figsize=(10,4))
    plt.plot(dfz['timestamp'], dfz['avg_temp'], label='Observed')
    if preds:
        future_times = [dfz['timestamp'].max() + pd.Timedelta(hours=i+1) for i in range(len(preds))]
        plt.plot(future_times, preds, label='Predicted', linestyle='--')
    plt.title(f'Zone {zone_id} temperature')
    plt.xlabel('Time')
    plt.ylabel('Temperature (C)')
    plt.legend()
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = output_dir / f'zone_{zone_id}_plot.png'
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    return fname
