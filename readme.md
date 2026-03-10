# 🛰️ Satellite Telemetry Anomaly Detector

Unsupervised anomaly detection for spacecraft telemetry using **Isolation Forest**, built on top of NASA's real SMAP/MSL benchmark dataset.

---

## 📁 Project Structure

```
satellite-anomaly/
├── app.py               ← Streamlit web app (deploy this)
├── pipeline.py          ← Core ML pipeline (CLI usage)
├── nasa_data_loader.py  ← Real NASA SMAP/MSL data integration
├── requirements.txt     ← Python dependencies
└── README.md
```

---

## 🚀 Deploy to Streamlit Cloud (Recommended)

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Satellite anomaly detector"
   git remote add origin https://github.com/YOUR_USERNAME/satellite-anomaly.git
   git push -u origin main
   ```

2. **Go to [share.streamlit.io](https://share.streamlit.io)**

3. Click **"New app"** → select your repo → set **Main file path**: `app.py`

4. Click **Deploy** — your app will be live in ~2 minutes!

---

## 💻 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## 📡 Using Real NASA Data

The app supports the **NASA Telemanom** dataset (SMAP & MSL spacecraft):

> Hundman et al., *"Detecting Spacecraft Anomalies Using LSTMs and
> Nonparametric Dynamic Thresholding"*, KDD 2018

### Option A — Upload via the App (easiest)

1. Download from GitHub:
   ```
   https://github.com/khundman/telemanom
   ```
   → Click **Code → Download ZIP** (save as `telemanom-master.zip`)
   → Also save `labeled_anomalies.csv` from the same repo

2. In the app sidebar → **"Upload NASA Dataset (zip)"**
3. Upload both files → real data loads instantly!

### Option B — Download Programmatically

```python
from nasa_data_loader import NASADataLoader

loader = NASADataLoader(data_dir="data")
loader.download()                          # ~40 MB one-time download

df = loader.build_feature_matrix(max_samples=2000)
print(df.head())
print(f"Anomaly rate: {df['true_anomaly'].mean():.2%}")
```

### Available Channels

| Channel | Spacecraft | Subsystem        | Sensor              |
|---------|-----------|------------------|---------------------|
| P-1     | SMAP      | Power            | battery_voltage     |
| S-1     | SMAP      | Solar Array      | solar_current       |
| E-1     | SMAP      | Thermal          | temperature_int     |
| E-2     | SMAP      | Thermal External | temperature_ext     |
| F-1     | SMAP      | Attitude Control | attitude_error      |
| G-1     | SMAP      | Propulsion       | thruster_pressure   |
| D-1     | SMAP      | Data Handling    | data_rate           |
| M-5     | MSL       | CPU              | cpu_load            |

---

## 🔧 Run the CLI Pipeline

```bash
# With simulated data (default)
python pipeline.py

# With real NASA data (after downloading)
python -c "from pipeline import run; run(use_nasa=True)"
```

Outputs saved to:
- `reports/anomaly_dashboard.png` — 9-panel visualization
- `reports/flagged_anomalies.csv` — detected anomalies
- `reports/metrics.json` — precision/recall/F1

---

## ⚙️ Model Details

| Parameter       | Value          |
|----------------|----------------|
| Algorithm       | Isolation Forest |
| n_estimators    | 200            |
| contamination   | auto (= anomaly rate) |
| max_features    | 0.8            |
| Preprocessing   | StandardScaler + quantile clipping |

### Simulated Failure Modes

| Mode           | Affected Sensors                              |
|---------------|-----------------------------------------------|
| power_fault    | battery_voltage ↓, solar_current ↓, cpu_load ↑ |
| thermal_spike  | temperature_int ↑, temperature_ext ↑          |
| thruster_leak  | thruster_pressure ↓, attitude_error ↑         |
| comms_dropout  | data_rate ↓, cpu_load ↑                       |

---

## 📊 App Features

- **3 data modes**: Simulated / NASA upload / Custom CSV upload
- **Interactive Plotly dashboards**: time series, score distribution, scatter plots
- **Live anomaly table**: sortable, with anomaly scores
- **Feature deviation analysis**: which sensors drove each detection
- **Confusion matrix**: precision/recall breakdown
- **Download buttons**: export predictions, flagged anomalies, metrics JSON
- **Sidebar controls**: contamination, sample size, feature explorer

---

## 📦 Custom CSV Format

Upload any CSV with numeric columns. Optionally include:

```csv
timestamp,battery_voltage,solar_current,temperature_int,...,true_anomaly,failure_mode
2024-01-01 00:00:00,28.1,4.4,22.3,...,0,normal
2024-01-01 00:00:30,17.9,1.2,21.8,...,1,power_fault
```

Missing feature columns are zero-filled automatically.

---

## 📚 References

- NASA SMAP/MSL Dataset: [github.com/khundman/telemanom](https://github.com/khundman/telemanom)
- Hundman et al., KDD 2018: [arxiv.org/abs/1802.04431](https://arxiv.org/abs/1802.04431)
- scikit-learn Isolation Forest: [scikit-learn.org](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
