import pandas as pd
import numpy as np

url = "https://forecast.weather.gov/data/obhistory/KORD.html"

try:
    print(" Downloading Chicago weather...")
    tables = pd.read_html(url)
    df = next(t for t in tables if 'Temp' in str(t.columns))
    raw = df.iloc[2:50].copy()
    temp_c = (pd.to_numeric(raw.iloc[:, 6], errors='coerce').ffill().bfill() - 32) * 5/9
    press = pd.to_numeric(raw.iloc[:, 11], errors='coerce').ffill().bfill()
    # Expand to 200 points for the Builder
    temp_c = np.interp(np.linspace(0, len(temp_c), 200), np.arange(len(temp_c)), temp_c)
    press = np.interp(np.linspace(0, len(press), 200), np.arange(len(press)), press)
    solar = np.abs(np.sin(np.linspace(0, 4*np.pi, 200)))
    features = np.stack([temp_c, solar, press], axis=1)
    print(" Real data processed.")
except:
    print(" Using 200-point Synthetic Backup...")
    t = np.linspace(0, 48, 200)
    features = np.stack([
        -5 + 8 * np.sin(2 * np.pi * t / 24),
        np.maximum(0, 500 * np.sin(2 * np.pi * t / 24)),
        1013 + np.random.normal(0, 2, 200)
    ], axis=1)

norm = (features - features.mean(axis=0)) / features.std(axis=0)
np.savez('thermal_input.npz', normalized_input=norm, temp=features[:, 0])
print(" saved 'thermal_input.npz'")