import os
import io
import ast
import json
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NEXUS · Satellite Anomaly Intelligence",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — Deep Space · Military Grade · Brutalist Precision
# Fonts: Orbitron (display) + JetBrains Mono (data) + Syne (UI)
# Colors: Near-black voids, electric teal, hazard amber, alert crimson
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Space+Mono:wght@400;700&family=Bebas+Neue&display=swap" rel="stylesheet">

<style>
/* ── Design System: NEXUS 2025 ─────────────────────────────────────
   Aesthetic: Ultra-Modern Glassmorphism · Frosted Dark Panels
   Fonts: Bebas Neue (wordmark) · DM Sans (UI) · Space Mono (data)
   Palette: Ink black · Electric indigo · Neon mint · Hazard coral
──────────────────────────────────────────────────────────────────── */

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&family=Space+Mono:wght@400;700&family=Bebas+Neue&display=swap');

*, *::before, *::after { box-sizing: border-box; }

:root {
  --ink:         #08080f;
  --deep:        #0d0d18;
  --glass:       rgba(255,255,255,0.03);
  --glass-hi:    rgba(255,255,255,0.07);
  --glass-edge:  rgba(255,255,255,0.10);
  --glass-edge2: rgba(255,255,255,0.05);
  --indigo:      #6366f1;
  --indigo-soft: rgba(99,102,241,0.15);
  --indigo-glow: rgba(99,102,241,0.30);
  --mint:        #10b981;
  --mint-soft:   rgba(16,185,129,0.12);
  --coral:       #f43f5e;
  --coral-soft:  rgba(244,63,94,0.12);
  --amber:       #f59e0b;
  --amber-soft:  rgba(245,158,11,0.12);
  --text-1:      #f1f0ff;
  --text-2:      #9896b8;
  --text-3:      #4a4870;
  --radius-sm:   8px;
  --radius-md:   14px;
  --radius-lg:   20px;
  --shadow-sm:   0 1px 3px rgba(0,0,0,0.4);
  --shadow-md:   0 4px 24px rgba(0,0,0,0.5), 0 1px 0 var(--glass-edge2) inset;
  --shadow-lg:   0 16px 48px rgba(0,0,0,0.6), 0 1px 0 var(--glass-edge) inset;
  --blur:        blur(20px);
}

/* ── Base ── */
.stApp {
  background: var(--ink) !important;
  background-image:
    radial-gradient(ellipse 900px 600px at 20% 0%,   rgba(99,102,241,0.12) 0%, transparent 70%),
    radial-gradient(ellipse 600px 500px at 85% 15%,  rgba(16,185,129,0.06) 0%, transparent 60%),
    radial-gradient(ellipse 500px 400px at 10% 80%,  rgba(244,63,94,0.05)  0%, transparent 60%),
    radial-gradient(ellipse 800px 600px at 90% 90%,  rgba(99,102,241,0.07) 0%, transparent 70%) !important;
  font-family: 'DM Sans', sans-serif !important;
  color: var(--text-1) !important;
}

/* ── Hide chrome ── */
#MainMenu, footer, header { visibility: hidden !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--deep) !important;
  border-right: 1px solid var(--glass-edge2) !important;
  backdrop-filter: var(--blur) !important;
}
[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: 'Space Mono', monospace !important;
  font-size: 0.6rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.22em !important;
  color: var(--text-3) !important;
  text-transform: uppercase !important;
  margin: 1.6rem 0 0.6rem !important;
  padding-bottom: 0.4rem !important;
  border-bottom: 1px solid var(--glass-edge2) !important;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio label {
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.82rem !important;
  color: var(--text-2) !important;
}
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  color: var(--indigo) !important;
}
[data-testid="stSidebar"] caption,
[data-testid="stSidebar"] small {
  font-family: 'Space Mono', monospace !important;
  font-size: 0.62rem !important;
  color: var(--text-3) !important;
}

/* Sliders */
div[data-baseweb="slider"] > div { background: var(--glass-edge2) !important; }
div[data-baseweb="slider"] > div > div > div { background: var(--indigo) !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] {
  background: var(--indigo) !important;
  box-shadow: 0 0 0 3px var(--indigo-soft), 0 0 12px var(--indigo-glow) !important;
  width: 14px !important; height: 14px !important;
}

/* Selectbox */
div[data-baseweb="select"] > div {
  background: var(--glass) !important;
  border: 1px solid var(--glass-edge2) !important;
  border-radius: var(--radius-sm) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.82rem !important;
  color: var(--text-1) !important;
  backdrop-filter: var(--blur) !important;
  transition: border-color 0.2s !important;
}
div[data-baseweb="select"] > div:hover {
  border-color: var(--glass-edge) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
  border: 1px dashed var(--glass-edge2) !important;
  border-radius: var(--radius-md) !important;
  background: var(--glass) !important;
  backdrop-filter: var(--blur) !important;
  transition: border-color 0.2s, background 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--indigo) !important;
  background: var(--indigo-soft) !important;
}

/* Alerts */
.stAlert {
  background: var(--glass) !important;
  border: 1px solid var(--glass-edge2) !important;
  border-radius: var(--radius-md) !important;
  font-family: 'Space Mono', monospace !important;
  font-size: 0.72rem !important;
  color: var(--text-2) !important;
  backdrop-filter: var(--blur) !important;
}

/* Dataframe */
.stDataFrame {
  border: 1px solid var(--glass-edge2) !important;
  border-radius: var(--radius-md) !important;
  overflow: hidden !important;
  backdrop-filter: var(--blur) !important;
}
.stDataFrame th {
  background: rgba(99,102,241,0.08) !important;
  color: var(--indigo) !important;
  font-family: 'Space Mono', monospace !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
}
.stDataFrame td {
  background: var(--glass) !important;
  color: var(--text-2) !important;
  font-family: 'Space Mono', monospace !important;
  font-size: 0.7rem !important;
  border-color: var(--glass-edge2) !important;
}

/* Download buttons */
.stDownloadButton button {
  background: var(--glass) !important;
  border: 1px solid var(--glass-edge) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-1) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  letter-spacing: 0.02em !important;
  padding: 0.6rem 1.2rem !important;
  transition: all 0.25s ease !important;
  backdrop-filter: var(--blur) !important;
}
.stDownloadButton button:hover {
  background: var(--indigo-soft) !important;
  border-color: var(--indigo) !important;
  color: var(--text-1) !important;
  box-shadow: 0 0 20px var(--indigo-glow) !important;
  transform: translateY(-1px) !important;
}
.stDownloadButton button:active { transform: translateY(0) !important; }

/* Divider */
hr { border-color: var(--glass-edge2) !important; margin: 2rem 0 !important; }

/* Plotly */
.js-plotly-plot .plotly { border-radius: var(--radius-md) !important; }

/* ── Custom Components ──────────────────────────────────── */

/* Sidebar brand */
.nx-sidebar-brand {
  padding: 1.8rem 1.2rem 1.2rem;
  border-bottom: 1px solid var(--glass-edge2);
  margin-bottom: 0.5rem;
}
.nx-brand-word {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.7rem;
  letter-spacing: 0.18em;
  color: var(--text-1);
  line-height: 1;
}
.nx-brand-word span { color: var(--indigo); }
.nx-brand-tag {
  font-family: 'Space Mono', monospace;
  font-size: 0.55rem;
  color: var(--text-3);
  letter-spacing: 0.18em;
  text-transform: uppercase;
  margin-top: 3px;
}

/* Page header */
.nx-header {
  padding: 3rem 3.5rem 0;
  position: relative;
}
.nx-header-inner {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 1.5rem;
  padding-bottom: 1.8rem;
  border-bottom: 1px solid var(--glass-edge2);
}
.nx-wordmark {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 3.8rem;
  letter-spacing: 0.12em;
  color: var(--text-1);
  line-height: 0.9;
}
.nx-wordmark em {
  font-style: normal;
  background: linear-gradient(135deg, var(--indigo) 0%, #a78bfa 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.nx-tagline {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.82rem;
  font-weight: 300;
  color: var(--text-2);
  letter-spacing: 0.04em;
  margin-top: 0.5rem;
}
.nx-header-right {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 8px;
}

/* Status pill */
.nx-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 14px;
  border-radius: 100px;
  font-family: 'Space Mono', monospace;
  font-size: 0.62rem;
  font-weight: 400;
  letter-spacing: 0.08em;
  backdrop-filter: var(--blur);
  border: 1px solid;
}
.nx-pill-live   { background: var(--mint-soft);  border-color: rgba(16,185,129,0.3);  color: var(--mint); }
.nx-pill-sim    { background: var(--amber-soft); border-color: rgba(245,158,11,0.3);  color: var(--amber); }
.nx-pill-custom { background: var(--indigo-soft);border-color: rgba(99,102,241,0.3);  color: #a78bfa; }
.nx-dot {
  width: 5px; height: 5px; border-radius: 50%;
  background: currentColor;
  animation: nx-pulse 2s ease-in-out infinite;
}
@keyframes nx-pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.4;transform:scale(0.8)} }

.nx-sample-count {
  font-family: 'Space Mono', monospace;
  font-size: 0.6rem;
  color: var(--text-3);
  letter-spacing: 0.1em;
}

/* KPI grid */
.nx-kpi-row {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 12px;
  padding: 2rem 3.5rem;
}
.nx-kpi {
  background: var(--glass);
  border: 1px solid var(--glass-edge2);
  border-radius: var(--radius-md);
  padding: 1.3rem 1rem 1.1rem;
  text-align: center;
  backdrop-filter: var(--blur);
  position: relative;
  overflow: hidden;
  transition: border-color 0.25s, transform 0.25s;
  cursor: default;
}
.nx-kpi:hover {
  border-color: var(--glass-edge);
  transform: translateY(-2px);
}
.nx-kpi::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0; height: 1px;
  background: linear-gradient(90deg, transparent, var(--glass-edge), transparent);
}
.nx-kpi-val {
  font-family: 'DM Sans', sans-serif;
  font-size: 1.75rem;
  font-weight: 600;
  color: var(--text-1);
  line-height: 1.1;
  letter-spacing: -0.02em;
}
.nx-kpi-val.c-indigo { color: var(--indigo); }
.nx-kpi-val.c-mint   { color: var(--mint); }
.nx-kpi-val.c-coral  { color: var(--coral); text-shadow: 0 0 20px var(--coral-soft); }
.nx-kpi-val.c-amber  { color: var(--amber); }
.nx-kpi-lbl {
  font-family: 'Space Mono', monospace;
  font-size: 0.58rem;
  font-weight: 400;
  color: var(--text-3);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-top: 6px;
}

/* Section header */
.nx-section {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 0 3.5rem;
  margin: 1.6rem 0 0.6rem;
}
.nx-section-num {
  font-family: 'Space Mono', monospace;
  font-size: 0.58rem;
  color: var(--indigo);
  letter-spacing: 0.1em;
  opacity: 0.7;
}
.nx-section-title {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--text-2);
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.nx-section-line {
  flex: 1;
  height: 1px;
  background: var(--glass-edge2);
}

/* Alert table */
.nx-alert-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 0 3.5rem;
  margin: 2rem 0 0.8rem;
}
.nx-alert-title {
  font-family: 'DM Sans', sans-serif;
  font-size: 1rem;
  font-weight: 600;
  color: var(--coral);
}
.nx-alert-badge {
  font-family: 'Space Mono', monospace;
  font-size: 0.6rem;
  background: var(--coral-soft);
  border: 1px solid rgba(244,63,94,0.25);
  color: var(--coral);
  padding: 3px 10px;
  border-radius: 100px;
  animation: nx-pulse 1.5s ease-in-out infinite;
}

/* Chart containers */
.nx-chart-pad { padding: 0 3.5rem; }

/* Footer */
.nx-footer {
  text-align: center;
  padding: 3rem;
  font-family: 'Space Mono', monospace;
  font-size: 0.58rem;
  color: var(--text-3);
  letter-spacing: 0.1em;
  border-top: 1px solid var(--glass-edge2);
  margin-top: 4rem;
}
.nx-footer a { color: var(--indigo); text-decoration: none; }
.nx-footer a:hover { color: #a78bfa; }

/* Stagger-in animation for load */
@keyframes nx-fade-up {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0); }
}
.nx-header       { animation: nx-fade-up 0.5s ease both; }
.nx-kpi-row      { animation: nx-fade-up 0.5s 0.1s ease both; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURES = [
    "battery_voltage", "solar_current", "temperature_int", "temperature_ext",
    "thruster_pressure", "attitude_error", "data_rate", "cpu_load",
]
SENSOR_LABELS = {
    "battery_voltage":   "Battery Voltage (V)",
    "solar_current":     "Solar Current (A)",
    "temperature_int":   "Internal Temp (°C)",
    "temperature_ext":   "External Temp (°C)",
    "thruster_pressure": "Thruster Pressure (kPa)",
    "attitude_error":    "Attitude Error (°)",
    "data_rate":         "Data Rate (Mbps)",
    "cpu_load":          "CPU Load (%)",
}

# Design tokens
VOID   = "#08080f"
PANEL  = "#0c0a1a"
SURF   = "#110f22"
BORDER = "#1a1730"
TEAL   = "#6366f1"
AMBER  = "#f59e0b"
RED    = "#f43f5e"
BLUE   = "#2979ff"
TEXT   = "#f1f0ff"
MUTED  = "#9896b8"
GRID   = "#12101f"

PLOTLY_BASE = dict(
    paper_bgcolor=PANEL,
    plot_bgcolor=PANEL,
    font=dict(color=TEXT, family="JetBrains Mono, monospace", size=11),
    margin=dict(l=48, r=24, t=44, b=36),
    xaxis=dict(gridcolor=GRID, gridwidth=1, showgrid=True,
               zeroline=False, linecolor=BORDER,
               tickfont=dict(size=9, color=MUTED), title_font=dict(size=10, color=MUTED)),
    yaxis=dict(gridcolor=GRID, gridwidth=1, showgrid=True,
               zeroline=False, linecolor=BORDER,
               tickfont=dict(size=9, color=MUTED), title_font=dict(size=10, color=MUTED)),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                font=dict(size=9, color=MUTED)),
)


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def generate_simulated(n_samples: int, anomaly_fraction: float) -> pd.DataFrame:
    np.random.seed(42)
    n_anomaly = int(n_samples * anomaly_fraction)
    n_normal  = n_samples - n_anomaly
    t = np.linspace(0, 4 * np.pi, n_normal)

    normal_df = pd.DataFrame({
        "battery_voltage":   28.0 + 1.2*np.sin(t)   + np.random.normal(0, 0.15, n_normal),
        "solar_current":     4.5  + 1.0*np.cos(t)   + np.random.normal(0, 0.10, n_normal),
        "temperature_int":   22.0 + 3.0*np.sin(t+0.5) + np.random.normal(0, 0.5, n_normal),
        "temperature_ext":  -20.0 + 40.0*np.sin(t+1.0) + np.random.normal(0, 1.0, n_normal),
        "thruster_pressure": 220.0 + np.random.normal(0, 2.0, n_normal),
        "attitude_error":    np.abs(np.random.normal(0, 0.05, n_normal)),
        "data_rate":         2.0 + 0.3*np.sin(t)    + np.random.normal(0, 0.05, n_normal),
        "cpu_load":          45.0 + 10.0*np.cos(t*2) + np.random.normal(0, 2.0, n_normal),
        "true_anomaly":      0,
    })
    modes = {
        "power_fault":   {"battery_voltage":(18,2),   "solar_current":(1.5,0.5),"cpu_load":(80,5)},
        "thermal_spike": {"temperature_int":(60,5),   "temperature_ext":(80,8)},
        "thruster_leak": {"thruster_pressure":(160,10),"attitude_error":(1.5,0.3)},
        "comms_dropout": {"data_rate":(0.2,0.1),      "cpu_load":(90,4)},
    }
    mode_labels = list(modes.keys())
    rows = []
    for i in range(n_anomaly):
        mode = mode_labels[i % len(mode_labels)]
        row  = {f: float(np.random.normal(normal_df[f].mean(), normal_df[f].std())) for f in FEATURES}
        row.update({"true_anomaly": 1, "failure_mode": mode})
        for feat, (mu, sigma) in modes[mode].items():
            row[feat] = float(np.random.normal(mu, sigma))
        rows.append(row)

    anomaly_df = pd.DataFrame(rows)
    df = pd.concat([normal_df, anomaly_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    df["timestamp"]    = pd.date_range("2024-01-01", periods=len(df), freq="30s")
    df["failure_mode"] = df.get("failure_mode", pd.Series(["normal"]*len(df))).fillna("normal")
    return df


def _parse_labels(labels_df, channel_id, T):
    arr  = np.zeros(T, dtype=int)
    rows = labels_df[labels_df["chan_id"] == channel_id]
    for _, row in rows.iterrows():
        try:
            seqs = ast.literal_eval(str(row["anomaly_sequences"]))
            for start, end in seqs:
                arr[int(start):min(int(end)+1, T)] = 1
        except Exception:
            pass
    return arr


@st.cache_data(show_spinner=False)
def load_nasa_data_from_uploaded(zip_bytes, labels_bytes, max_samples=3000):
    labels_df = pd.read_csv(io.BytesIO(labels_bytes))
    channel_data = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            if "/data/test/" in member and member.endswith(".npy"):
                ch  = os.path.splitext(os.path.basename(member))[0]
                raw = np.load(io.BytesIO(zf.read(member)))
                if raw.ndim == 1: raw = raw.reshape(-1, 1)
                channel_data[ch] = raw

    CHAN_SENSOR = {
        "P-1":"battery_voltage","S-1":"solar_current","E-1":"temperature_int",
        "E-2":"temperature_ext","F-1":"attitude_error","G-1":"thruster_pressure",
        "D-1":"data_rate","M-5":"cpu_load",
    }
    preferred = ["P-1","S-1","E-1","E-2","F-1","G-1","D-1","M-5"]
    selected  = [c for c in preferred if c in channel_data] or list(channel_data.keys())[:8]
    T = min(max_samples, min(channel_data[c].shape[0] for c in selected))
    cols = {}; label_arr = None
    for ch in selected:
        sensor = CHAN_SENSOR.get(ch, ch)
        cols[sensor] = channel_data[ch][:T, 0]
        if label_arr is None:
            label_arr = _parse_labels(labels_df, ch, T)

    df = pd.DataFrame(cols)
    df["true_anomaly"] = label_arr if label_arr is not None else 0
    df["failure_mode"] = df["true_anomaly"].map({0:"normal",1:"anomaly"})
    df["timestamp"]    = pd.date_range("2024-01-01", periods=T, freq="1min")
    for feat in FEATURES:
        if feat not in df.columns: df[feat] = 0.0
    return df


@st.cache_data(show_spinner=False)
def load_user_csv(csv_bytes):
    df = pd.read_csv(io.BytesIO(csv_bytes))
    label_candidates = ['true_anomaly','label','anomaly','is_anomaly','target']
    label_col = next((c for c in label_candidates if c in df.columns), None)
    if label_col: df = df.rename(columns={label_col: 'true_anomaly'})
    df["true_anomaly"] = df.get("true_anomaly", 0).fillna(0).astype(int)
    df["failure_mode"] = df.get("failure_mode", "unknown").fillna("unknown")
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.date_range("2024-01-01", periods=len(df), freq="1min")
    for feat in FEATURES:
        if feat not in df.columns: df[feat] = 0.0
    return df


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def run_model(df_hash, contamination, df):
    X = df[FEATURES].copy()
    for col in X.columns:
        lo, hi = X[col].quantile(0.001), X[col].quantile(0.999)
        X[col] = X[col].clip(lo, hi)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model    = IsolationForest(n_estimators=100, contamination=contamination,
                               max_features=0.8, random_state=None, n_jobs=-1)
    model.fit(X_scaled)
    return model.predict(X_scaled), model.decision_function(X_scaled)


def compute_metrics(df, preds, scores):
    y_true = df["true_anomaly"].values
    y_pred = (preds == -1).astype(int)
    if y_true.sum() == 0:
        return {"precision":0,"recall":0,"f1":0,"cm":[[0,0],[0,0]],
                "n_anomalies_detected":int(y_pred.sum()),"n_true_anomalies":0}
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "cm":        confusion_matrix(y_true, y_pred).tolist(),
        "n_anomalies_detected": int(y_pred.sum()),
        "n_true_anomalies":     int(y_true.sum()),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS — Precision Plotly with design token consistency
# ══════════════════════════════════════════════════════════════════════════════

def _layout(**kw):
    d = dict(**PLOTLY_BASE)
    d.update(kw)
    return d


def timeline_chart(scores, is_anomaly):
    idx = np.arange(len(scores))
    fig = go.Figure()
    # Threshold fill
    fig.add_hrect(y0=scores.min()-0.05, y1=0,
                  fillcolor=RED, opacity=0.06, layer="below", line_width=0)
    # Score line
    fig.add_trace(go.Scattergl(
        x=idx, y=scores, mode="lines",
        line=dict(color=TEAL, width=1.2),
        name="Score", hovertemplate="Sample %{x}<br>Score: %{y:.4f}<extra></extra>",
    ))
    # Anomaly spikes
    fig.add_trace(go.Scattergl(
        x=idx[is_anomaly], y=scores[is_anomaly],
        mode="markers", marker=dict(size=5, color=RED, opacity=0.8, symbol="circle"),
        name="Flagged",
        hovertemplate="Sample %{x}<br>Score: %{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color=RED, line_width=1, opacity=0.7)
    fig.update_layout(
        **_layout(
            title=dict(text="▸ ANOMALY SCORE TIMELINE", font=dict(color=TEAL, size=11,
                       family="Orbitron, monospace"), x=0.01, y=0.97),
            height=220,
            xaxis_title="Sample Index",
            yaxis_title="IF Score",
            showlegend=True,
        )
    )
    return fig


def ts_chart(df, feature, is_anomaly):
    idx = np.arange(len(df))
    vals = df[feature].values
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=idx[~is_anomaly], y=vals[~is_anomaly], mode="markers",
        marker=dict(size=2.5, color=BLUE, opacity=0.55),
        name="Normal",
        hovertemplate="%{y:.3f}<extra>Normal</extra>",
    ))
    fig.add_trace(go.Scattergl(
        x=idx[is_anomaly], y=vals[is_anomaly], mode="markers",
        marker=dict(size=8, color=RED, symbol="x", line=dict(width=1.5), opacity=0.95),
        name="Anomaly",
        hovertemplate="%{y:.3f}<extra>⚠ Anomaly</extra>",
    ))
    label = SENSOR_LABELS.get(feature, feature)
    fig.update_layout(**_layout(
        title=dict(text=f"▸ {label.upper()}", font=dict(color=TEAL, size=11,
                   family="Orbitron, monospace"), x=0.01, y=0.97),
        height=240, xaxis_title="Sample", showlegend=False,
    ))
    return fig


def score_dist_chart(scores, is_anomaly):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=scores[~is_anomaly], nbinsx=45,
        name="Normal", marker_color=BLUE, opacity=0.7,
        hovertemplate="Score: %{x:.3f}<br>Count: %{y}<extra>Normal</extra>",
    ))
    fig.add_trace(go.Histogram(
        x=scores[is_anomaly], nbinsx=45,
        name="Anomaly", marker_color=RED, opacity=0.85,
        hovertemplate="Score: %{x:.3f}<br>Count: %{y}<extra>Anomaly</extra>",
    ))
    fig.add_vline(x=0, line_dash="dot", line_color=AMBER, line_width=1.2, opacity=0.8,
                  annotation_text="τ=0", annotation_font_color=AMBER,
                  annotation_font_size=9, annotation_position="top right")
    fig.update_layout(**_layout(
        title=dict(text="▸ SCORE DISTRIBUTION", font=dict(color=TEAL, size=11,
                   family="Orbitron, monospace"), x=0.01, y=0.97),
        barmode="overlay", height=280,
        xaxis_title="Isolation Forest Score", yaxis_title="Frequency",
    ))
    return fig


def scatter_chart(df, fx, fy, is_anomaly):
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=df[fx].values[~is_anomaly], y=df[fy].values[~is_anomaly],
        mode="markers", marker=dict(size=3, color=BLUE, opacity=0.35),
        name="Normal",
    ))
    fig.add_trace(go.Scattergl(
        x=df[fx].values[is_anomaly], y=df[fy].values[is_anomaly],
        mode="markers", marker=dict(size=7, color=RED, symbol="x",
                                    line=dict(width=1.5), opacity=0.9),
        name="Anomaly",
    ))
    fig.update_layout(**_layout(
        title=dict(text="▸ FEATURE SCATTER", font=dict(color=TEAL, size=11,
                   family="Orbitron, monospace"), x=0.01, y=0.97),
        xaxis_title=SENSOR_LABELS.get(fx, fx),
        yaxis_title=SENSOR_LABELS.get(fy, fy),
        height=280,
    ))
    return fig


def failure_mode_chart(df, is_anomaly):
    mode_counts = df[is_anomaly]["failure_mode"].value_counts()
    palette     = [RED, AMBER, "#06d6a0", BLUE, "#bf5af2"]
    fig = go.Figure(go.Bar(
        y=mode_counts.index.tolist(), x=mode_counts.values.tolist(),
        orientation="h",
        marker=dict(color=palette[:len(mode_counts)],
                    line=dict(width=0)),
        text=[f"  {v}" for v in mode_counts.values],
        textposition="outside",
        textfont=dict(color=TEXT, size=10, family="JetBrains Mono, monospace"),
        hovertemplate="%{y}: %{x} events<extra></extra>",
    ))
    fig.update_layout(**_layout(
        title=dict(text="▸ FAILURE MODES", font=dict(color=TEAL, size=11,
                   family="Orbitron, monospace"), x=0.01, y=0.97),
        xaxis_title="Event Count", height=260,
    ))
    return fig


def deviation_chart(df, is_anomaly):
    feats = [f for f in FEATURES if f in df.columns]
    nm    = df.loc[~is_anomaly, feats].mean()
    am    = df.loc[is_anomaly,  feats].mean()
    devs  = ((am - nm) / nm.abs().clip(1e-6) * 100).abs().sort_values()
    colors = [RED if v > 20 else BLUE for v in devs.values]
    labels = [SENSOR_LABELS.get(f, f) for f in devs.index]
    fig = go.Figure(go.Bar(
        y=labels, x=devs.values.tolist(), orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"  {v:.1f}%" for v in devs.values],
        textposition="outside",
        textfont=dict(color=TEXT, size=9, family="JetBrains Mono, monospace"),
        hovertemplate="%{y}: %{x:.1f}% deviation<extra></extra>",
    ))
    fig.add_vline(x=20, line_dash="dot", line_color=AMBER, line_width=1, opacity=0.6,
                  annotation_text="20% threshold", annotation_font_color=AMBER,
                  annotation_font_size=8)
    fig.update_layout(**_layout(
        title=dict(text="▸ FEATURE DEVIATION", font=dict(color=TEAL, size=11,
                   family="Orbitron, monospace"), x=0.01, y=0.97),
        xaxis_title="Mean % Deviation", height=260,
    ))
    return fig


def confusion_matrix_chart(cm_data):
    cm     = np.array(cm_data)
    maxval = cm.max() if cm.max() > 0 else 1
    colors = [[
        f"rgba(10,18,32,1)" if cm[i,j] == 0 else
        (f"rgba(255,45,85,{0.15 + 0.75*(cm[i,j]/maxval)})" if i == j and i == 1
         else f"rgba(0,229,200,{0.15 + 0.6*(cm[i,j]/maxval)})")
        for j in range(2)] for i in range(2)]

    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Pred · Normal", "Pred · Anomaly"],
        y=["True · Normal",  "True · Anomaly"],
        colorscale=[[0, PANEL],[0.5, "#0a3d6b"],[1, TEAL]],
        showscale=False,
        text=[[str(cm[i,j]) for j in range(2)] for i in range(2)],
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=22, color=TEXT, family="Orbitron, monospace"),
        hovertemplate="%{y} → %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(**_layout(
        title=dict(text="▸ CONFUSION MATRIX", font=dict(color=TEAL, size=11,
                   family="Orbitron, monospace"), x=0.01, y=0.97),
        height=260,
        xaxis=dict(side="top", tickfont=dict(size=9, color=MUTED,
                   family="JetBrains Mono, monospace"), gridcolor=GRID),
        yaxis=dict(tickfont=dict(size=9, color=MUTED,
                   family="JetBrains Mono, monospace"), gridcolor=GRID, autorange="reversed"),
    ))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def sidebar():
    st.sidebar.markdown("""
    <div class="nx-sidebar-brand">
      <div class="nx-brand-word">NE<span>X</span>US</div>
      <div class="nx-brand-tag">Anomaly Intelligence · v2.1</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("### Data Source")
    data_source = st.sidebar.radio(
        "", ["Simulated (NASA-style)", "Upload NASA Dataset", "Upload Custom CSV"],
        index=0, label_visibility="collapsed",
    )

    uploaded_zip = uploaded_labels = uploaded_csv = None

    if data_source == "Upload NASA Dataset":
        st.sidebar.caption("Download from [github.com/khundman/telemanom](https://github.com/khundman/telemanom)")
        uploaded_zip    = st.sidebar.file_uploader("telemanom-master.zip", type=["zip"])
        uploaded_labels = st.sidebar.file_uploader("labeled_anomalies.csv", type=["csv"])
    elif data_source == "Upload Custom CSV":
        st.sidebar.caption("Include `true_anomaly` (0/1) and `failure_mode` columns.")
        uploaded_csv = st.sidebar.file_uploader("telemetry.csv", type=["csv"])

    st.sidebar.markdown("### Model Parameters")
    n_samples        = st.sidebar.slider("Samples (simulated)", 500, 5000, 2000, 100)
    anomaly_fraction = st.sidebar.slider("Anomaly fraction",    0.02, 0.20, 0.06, 0.01)
    contamination    = st.sidebar.slider("IF contamination",    0.01, 0.20, 0.06, 0.01)

    st.sidebar.markdown("### Feature Explorer")
    feat_x     = st.sidebar.selectbox("Scatter X-axis", FEATURES, index=0)
    feat_y     = st.sidebar.selectbox("Scatter Y-axis", FEATURES, index=2)
    ts_feature = st.sidebar.selectbox("Time Series Channel", FEATURES, index=0)

    return dict(data_source=data_source, uploaded_zip=uploaded_zip,
                uploaded_labels=uploaded_labels, uploaded_csv=uploaded_csv,
                n_samples=n_samples, anomaly_fraction=anomaly_fraction,
                contamination=contamination, feat_x=feat_x, feat_y=feat_y,
                ts_feature=ts_feature)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    cfg = sidebar()

    # ── Load data ──────────────────────────────────────────────────────────────
    df = None; data_label = ""; error_msg = ""

    if cfg["data_source"] == "Upload NASA Dataset":
        if cfg["uploaded_zip"] and cfg["uploaded_labels"]:
            with st.spinner("Parsing NASA dataset …"):
                try:
                    df = load_nasa_data_from_uploaded(
                        cfg["uploaded_zip"].read(), cfg["uploaded_labels"].read(),
                        max_samples=cfg["n_samples"])
                    data_label = "NASA SMAP/MSL"
                except Exception as e:
                    error_msg = f"Parse error: {e}"
        else:
            st.info("Upload **both** files in the sidebar to use real NASA data.")
            df = generate_simulated(cfg["n_samples"], cfg["anomaly_fraction"])
            data_label = "Simulated — awaiting upload"

    elif cfg["data_source"] == "Upload Custom CSV":
        if cfg["uploaded_csv"]:
            with st.spinner("Loading CSV …"):
                try:
                    df = load_user_csv(cfg["uploaded_csv"].read())
                    data_label = cfg["uploaded_csv"].name
                except Exception as e:
                    error_msg = f"CSV error: {e}"
        else:
            st.info("Upload a telemetry CSV in the sidebar.")
            df = generate_simulated(cfg["n_samples"], cfg["anomaly_fraction"])
            data_label = "Simulated — awaiting upload"
    else:
        df = generate_simulated(cfg["n_samples"], cfg["anomaly_fraction"])
        data_label = "Simulated (NASA-style)"

    if error_msg:
        st.error(error_msg)
        df = generate_simulated(cfg["n_samples"], cfg["anomaly_fraction"])
        data_label = "Simulated — fallback"

    # ── Run model ──────────────────────────────────────────────────────────────
    with st.spinner(""):
        cont    = max(0.01, min(0.49, cfg["contamination"]))
        preds, scores = run_model(id(df), cont, df)

    is_anomaly = preds == -1
    metrics    = compute_metrics(df, preds, scores)

    # ── Header ─────────────────────────────────────────────────────────────────
    is_nasa = "NASA" in data_label
    is_csv  = not is_nasa and "Simulated" not in data_label
    pill_cls = "nx-pill-live" if is_nasa else ("nx-pill-custom" if is_csv else "nx-pill-sim")

    st.markdown(f"""
    <div class="nx-header">
      <div class="nx-header-inner">
        <div>
          <div class="nx-wordmark">NE<em>X</em>US</div>
          <div class="nx-tagline">Satellite Telemetry · Anomaly Intelligence Hub</div>
        </div>
        <div class="nx-header-right">
          <span class="nx-pill {pill_cls}">
            <span class="nx-dot"></span>
            {data_label}
          </span>
          <span class="nx-sample-count">{len(df):,} SAMPLES LOADED</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI strip ──────────────────────────────────────────────────────────────
    f1_cls     = "c-coral" if metrics["f1"] < 0.5 else ("c-amber" if metrics["f1"] < 0.75 else "c-mint")
    prec_cls   = "c-coral" if metrics["precision"] < 0.5 else "c-mint"
    recall_cls = "c-coral" if metrics["recall"] < 0.5 else "c-mint"
    det_cls    = "c-coral" if metrics["n_anomalies_detected"] > 0 else "c-mint"

    st.markdown(f"""
    <div class="nx-kpi-row">
      <div class="nx-kpi">
        <div class="nx-kpi-val c-indigo">{len(df):,}</div>
        <div class="nx-kpi-lbl">Total Samples</div>
      </div>
      <div class="nx-kpi">
        <div class="nx-kpi-val c-amber">{metrics['n_true_anomalies']:,}</div>
        <div class="nx-kpi-lbl">True Anomalies</div>
      </div>
      <div class="nx-kpi">
        <div class="nx-kpi-val {det_cls}">{metrics['n_anomalies_detected']:,}</div>
        <div class="nx-kpi-lbl">Detected</div>
      </div>
      <div class="nx-kpi">
        <div class="nx-kpi-val {prec_cls}">{metrics['precision']:.1%}</div>
        <div class="nx-kpi-lbl">Precision</div>
      </div>
      <div class="nx-kpi">
        <div class="nx-kpi-val {recall_cls}">{metrics['recall']:.1%}</div>
        <div class="nx-kpi-lbl">Recall</div>
      </div>
      <div class="nx-kpi">
        <div class="nx-kpi-val {f1_cls}">{metrics['f1']:.1%}</div>
        <div class="nx-kpi-lbl">F1 Score</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Timeline ───────────────────────────────────────────────────────────────
    st.markdown('<div class="nx-section"><span class="nx-section-num">01</span><span class="nx-section-title">Score Timeline</span><div class="nx-section-line"></div></div>', unsafe_allow_html=True)
    with st.container():
        st.plotly_chart(timeline_chart(scores, is_anomaly), use_container_width=True,
                        config={"displayModeBar": False})

    # ── Channel ────────────────────────────────────────────────────────────────
    st.markdown('<div class="nx-section"><span class="nx-section-num">02</span><span class="nx-section-title">Sensor Channel</span><div class="nx-section-line"></div></div>', unsafe_allow_html=True)
    st.plotly_chart(ts_chart(df, cfg["ts_feature"], is_anomaly), use_container_width=True,
                    config={"displayModeBar": False})

    st.markdown('<div class="nx-section"><span class="nx-section-num">03</span><span class="nx-section-title">Analysis</span><div class="nx-section-line"></div></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.plotly_chart(score_dist_chart(scores, is_anomaly), use_container_width=True,
                        config={"displayModeBar": False})
    with c2:
        st.plotly_chart(scatter_chart(df, cfg["feat_x"], cfg["feat_y"], is_anomaly),
                        use_container_width=True, config={"displayModeBar": False})

    # ── Row: Failure modes + Deviation + Confusion ────────────────────────────
    st.markdown('<div class="nx-section"><span class="nx-section-num">04</span><span class="nx-section-title">Diagnostics</span><div class="nx-section-line"></div></div>', unsafe_allow_html=True)
    c3, c4, c5 = st.columns(3, gap="small")
    with c3:
        st.plotly_chart(failure_mode_chart(df, is_anomaly), use_container_width=True,
                        config={"displayModeBar": False})
    with c4:
        st.plotly_chart(deviation_chart(df, is_anomaly), use_container_width=True,
                        config={"displayModeBar": False})
    with c5:
        st.plotly_chart(confusion_matrix_chart(metrics["cm"]), use_container_width=True,
                        config={"displayModeBar": False})

    # ── Flagged alerts table ───────────────────────────────────────────────────
    anomaly_df = df[is_anomaly].copy()
    anomaly_df["anomaly_score"] = scores[is_anomaly]
    anomaly_df_sorted = anomaly_df.sort_values("anomaly_score").head(50)
    n_flagged = len(anomaly_df)

    st.markdown(f"""
    <div class="nx-alert-bar">
      <span class="nx-alert-title">{'⚠ Flagged Anomalies' if n_flagged else '✓ No Anomalies Detected'}</span>
      {'<span class="nx-alert-badge">' + str(n_flagged) + ' events</span>' if n_flagged else ''}
    </div>
    """, unsafe_allow_html=True)

    if n_flagged:
        display_cols = (["timestamp","failure_mode","anomaly_score"] +
                        [f for f in FEATURES if f in df.columns])
        st.dataframe(
            anomaly_df_sorted[display_cols].reset_index(drop=True),
            use_container_width=True, height=260,
        )

    # ── Downloads ──────────────────────────────────────────────────────────────
    st.markdown("---")
    d1, d2, d3 = st.columns(3)
    with d1:
        csv_full = df.assign(
            predicted_anomaly=(preds==-1).astype(int), anomaly_score=scores
        ).to_csv(index=False)
        st.download_button("⬇  Full Telemetry + Predictions", csv_full,
                           "telemetry_predictions.csv", "text/csv", use_container_width=True)
    with d2:
        st.download_button("⬇  Flagged Anomalies Only", anomaly_df_sorted.to_csv(index=False),
                           "flagged_anomalies.csv", "text/csv", use_container_width=True)
    with d3:
        st.download_button("⬇  Metrics Report (JSON)", json.dumps(metrics, indent=2),
                           "metrics.json", "application/json", use_container_width=True)

    # ── Footer ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="nx-footer">
      NEXUS · Satellite Anomaly Intelligence Hub ·
      scikit-learn · Streamlit · Plotly ·
      <a href="https://github.com/khundman/telemanom" target="_blank">NASA SMAP/MSL Dataset</a>
      · Hundman et al., KDD 2018
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()