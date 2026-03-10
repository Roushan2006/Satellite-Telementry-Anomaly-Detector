import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')
import json
import os

# NOTE: Seed is intentionally NOT fixed globally so the model generalises
#       across different data distributions. Set GLOBAL_SEED = 42 only for
#       deterministic CI/CD runs, not for production evaluation.
GLOBAL_SEED = None   # ← change to 42 only for reproducible unit tests

FEATURES = [
    'battery_voltage', 'solar_current', 'temperature_int', 'temperature_ext',
    'thruster_pressure', 'attitude_error', 'data_rate', 'cpu_load'
]

# ──────────────────────────────────────────────────────────────────────────────
# 1. SIMULATED DATA
# ──────────────────────────────────────────────────────────────────────────────

def generate_telemetry(n_samples: int = 2000, anomaly_fraction: float = 0.06,
                       seed: int = None) -> pd.DataFrame:

    rng = np.random.default_rng(seed)          #

    n_anomaly = int(n_samples * anomaly_fraction)
    n_normal  = n_samples - n_anomaly
    t = np.linspace(0, 4 * np.pi, n_normal)

    normal_df = pd.DataFrame({
        'battery_voltage':   28.0 + 1.2 * np.sin(t) + rng.normal(0, 0.15, n_normal),
        'solar_current':     4.5  + 1.0 * np.cos(t) + rng.normal(0, 0.10, n_normal),
        'temperature_int':   22.0 + 3.0 * np.sin(t + 0.5) + rng.normal(0, 0.5, n_normal),
        'temperature_ext':   -20.0 + 40.0 * np.sin(t + 1.0) + rng.normal(0, 1.0, n_normal),
        'thruster_pressure': 220.0 + rng.normal(0, 2.0, n_normal),
        'attitude_error':    np.abs(rng.normal(0, 0.05, n_normal)),
        'data_rate':         2.0 + 0.3 * np.sin(t) + rng.normal(0, 0.05, n_normal),
        'cpu_load':          45.0 + 10.0 * np.cos(t * 2) + rng.normal(0, 2.0, n_normal),
        'true_anomaly':      0,
    })

    bv_std  = normal_df['battery_voltage'].std()   
    si_std  = normal_df['solar_current'].std()      
    ti_std  = normal_df['temperature_int'].std()   
    te_std  = normal_df['temperature_ext'].std()    
    tp_std  = normal_df['thruster_pressure'].std()  
    ae_std  = normal_df['attitude_error'].std()    
    dr_std  = normal_df['data_rate'].std()          
    cl_std  = normal_df['cpu_load'].std()           

    modes = {
        'power_fault':   {'battery_voltage': (28.0 - 1.5*bv_std, bv_std*2.0),
                          'solar_current':   (4.5  - 1.4*si_std, si_std*1.8),
                          'cpu_load':        (45.0 + 1.8*cl_std, cl_std*1.6)},
        'thermal_spike': {'temperature_int': (22.0 + 1.6*ti_std, ti_std*1.7),
                          'temperature_ext': (-20.0 + 1.5*te_std, te_std*1.5)},
        'thruster_leak': {'thruster_pressure': (220.0 - 1.4*tp_std, tp_std*2.2),
                          'attitude_error':    (0.0   + 1.8*ae_std, ae_std*2.0)},
        'comms_dropout': {'data_rate': (2.0 - 1.5*dr_std, dr_std*1.6),
                          'cpu_load':  (45.0 + 2.0*cl_std, cl_std*1.7)},
    }
    mode_labels = list(modes.keys())
    anomaly_rows = []
    for i in range(n_anomaly):
        mode = mode_labels[i % len(mode_labels)]
        row  = {f: rng.normal(normal_df[f].mean(), normal_df[f].std()) for f in FEATURES}
        row.update({'true_anomaly': 1, 'failure_mode': mode})
        for feat, (mu, sigma) in modes[mode].items():
            row[feat] = rng.normal(mu, sigma)
        anomaly_rows.append(row)

    anomaly_df = pd.DataFrame(anomaly_rows)
    df = pd.concat([normal_df, anomaly_df], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df['timestamp']    = pd.date_range('2024-01-01', periods=len(df), freq='30s')
    df['failure_mode'] = df.get('failure_mode', pd.Series(['normal'] * len(df))).fillna('normal')
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. DATA SOURCE ROUTER
# ──────────────────────────────────────────────────────────────────────────────

def get_data(
    use_nasa: bool = True,
    data_dir: str = 'data',
    n_samples: int = 2000,
    anomaly_fraction: float = 0.06,
    csv_path: str = './data/labeled_anomalies.csv',
) -> tuple:
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)

            # Normalise the anomaly label column to 'true_anomaly' (int 0/1)
            label_candidates = ['true_anomaly', 'label', 'anomaly', 'is_anomaly', 'target']
            label_col = next((c for c in label_candidates if c in df.columns), None)
            if label_col is None:
                raise ValueError(
                    f"No label column found in {csv_path}. "
                    f"Expected one of: {label_candidates}. Got: {list(df.columns)}"
                )
            df = df.rename(columns={label_col: 'true_anomaly'})
            df['true_anomaly'] = df['true_anomaly'].astype(int)

            # Ensure all model feature columns exist (fill missing with 0)
            for col in FEATURES:
                if col not in df.columns:
                    print(f"  ⚠ Feature '{col}' missing from CSV — filled with 0.")
                    df[col] = 0.0

            # Ensure failure_mode column
            if 'failure_mode' not in df.columns:
                df['failure_mode'] = df['true_anomaly'].map({0: 'normal', 1: 'anomaly'})

            # Optionally cap to n_samples (preserving class balance)
            if len(df) > n_samples:
                df = (
                    df.groupby('true_anomaly', group_keys=False)
                      .apply(lambda g: g.sample(
                          int(n_samples * len(g) / len(df)),
                          random_state=GLOBAL_SEED,
                      ))
                      .reset_index(drop=True)
                )

            print(f"  ✓ Loaded {len(df)} rows from {csv_path}")
            return df, f'Labeled CSV ({os.path.basename(csv_path)})'

        except Exception as e:
            print(f"  ⚠ Could not load CSV ({e}), falling back to simulator.")
    else:
        print(f"  ⚠ CSV not found at '{csv_path}', falling back to simulator.")

    # ── 3. Simulator fallback ─────────────────────────────────────────────────
    df = generate_telemetry(
        n_samples=n_samples,
        anomaly_fraction=anomaly_fraction,
        seed=GLOBAL_SEED,
    )
    return df, 'Simulated (NASA-style)'


# ──────────────────────────────────────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT  ← NEW
# ──────────────────────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame, test_size: float = 0.30):
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['true_anomaly'],   # preserves class balance
        random_state=GLOBAL_SEED,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# 4. PREPROCESSING
# ──────────────────────────────────────────────────────────────────────────────

def preprocess(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    FIX 3: Scaler is fit ONLY on training data, then applied to test data.
    Fitting on the full dataset leaks test-set statistics into the model.
    """
    X_train = train_df[FEATURES].copy()
    X_test  = test_df[FEATURES].copy()

    # Clip outliers using training-set percentiles only
    for col in FEATURES:
        lo = X_train[col].quantile(0.001)
        hi = X_train[col].quantile(0.999)
        X_train[col] = X_train[col].clip(lo, hi)
        X_test[col]  = X_test[col].clip(lo, hi)   # apply train bounds to test

    scaler   = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
    X_test_scaled  = scaler.transform(X_test)        # transform test without refitting

    return X_train_scaled, X_test_scaled, scaler


# ──────────────────────────────────────────────────────────────────────────────
# 5. MODEL
# ──────────────────────────────────────────────────────────────────────────────

def train_model(X_train_scaled, contamination: float = 0.06):
    """
    FIX 4: contamination is a domain prior (expected fault rate ≈ 5–8 %),
    NOT derived from ground-truth labels — that would be data leakage.
    Also reduced n_estimators (100 is sufficient; 200 over-memorises small sets).
    max_samples='auto' uses the sklearn default rather than seeing every point.
    """
    model = IsolationForest(
        n_estimators=100,          # FIX 4a: fewer trees → less memorisation
        contamination=contamination,
        max_features=0.8,
        max_samples='auto',        # FIX 4b: bootstrap subsample, not full dataset
        random_state=GLOBAL_SEED,
        n_jobs=-1,
    )
    model.fit(X_train_scaled)      # FIX 4c: train on training split only
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 6. EVALUATION  (on held-out test set)
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(test_df: pd.DataFrame, preds, scores) -> dict:
    """Metrics computed on the held-out test set only."""
    y_true = test_df['true_anomaly'].values
    y_pred = (preds == -1).astype(int)

    if y_true.sum() == 0:
        print("  ⚠ No ground-truth anomalies in test set. Metrics will be zero.")
        precision = recall = f1 = 0.0
        cm = confusion_matrix(y_true, y_pred)
    else:
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall    = recall_score(y_true, y_pred, zero_division=0)
        f1        = f1_score(y_true, y_pred, zero_division=0)
        cm        = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*50}")
    print("  SATELLITE TELEMETRY ANOMALY DETECTOR")
    print(f"{'='*50}")
    print(f"  Evaluated on : held-out TEST SET ({len(test_df)} samples)")
    print(f"  Precision    : {precision:.1%}")
    print(f"  Recall       : {recall:.1%}")
    print(f"  F1 Score     : {f1:.1%}")
    if cm.shape == (2, 2):
        print(f"  Confusion Matrix:\n  TN={cm[0,0]}  FP={cm[0,1]}\n  FN={cm[1,0]}  TP={cm[1,1]}")
    print(f"{'='*50}\n")

    return {
        'precision': precision, 'recall': recall, 'f1': f1,
        'cm': cm.tolist(),
        'n_anomalies_detected': int(y_pred.sum()),
        'n_true_anomalies':     int(y_true.sum()),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 7. VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

DARK_BG  = '#0a0e1a'
PANEL_BG = '#0f1628'
ACCENT   = '#00d4ff'
ANOMALY  = '#ff3d6b'
NORMAL   = '#1a8cff'
GRID_CLR = '#1e2a4a'
TEXT_CLR = '#c8d8f0'


def plot_dashboard(test_df, preds, scores, metrics, out_dir: str = 'reports',
                   data_source: str = '') -> str:
    os.makedirs(out_dir, exist_ok=True)
    # 'monospace' can trigger a tight-bbox render bug in matplotlib ≥ 3.9 on
    # Windows when combined with certain unicode glyphs.  Use 'DejaVu Sans Mono'
    # directly (always bundled with matplotlib) as a safe fallback.
    plt.rcParams.update({
        'font.family': 'DejaVu Sans Mono',
        'axes.facecolor': PANEL_BG,
        'figure.facecolor': DARK_BG,
        'text.color': TEXT_CLR,
        'axes.labelcolor': TEXT_CLR,
        'xtick.color': TEXT_CLR,
        'ytick.color': TEXT_CLR,
        'axes.edgecolor': GRID_CLR,
        'grid.color': GRID_CLR,
        'grid.alpha': 0.4,
    })

    is_anomaly = preds == -1
    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor(DARK_BG)
    gs  = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                   left=0.06, right=0.97, top=0.91, bottom=0.06)

    source_label = f"  [{data_source}]" if data_source else ""
    # NOTE: avoid non-ASCII glyphs in fig.text — they trigger a spine/tick
    # renderer crash on Windows with matplotlib >= 3.9 when bbox_inches='tight'.
    fig.text(0.5, 0.96, 'SATELLITE TELEMETRY ANOMALY DETECTOR', ha='center',
             fontsize=18, fontweight='bold', color=ACCENT, fontfamily='DejaVu Sans Mono')
    fig.text(0.5, 0.935,
             f"Isolation Forest{source_label}  ·  TEST SET  ·  "
             f"{metrics['n_true_anomalies']} true anomalies  ·  "
             f"Precision {metrics['precision']:.0%}  ·  Recall {metrics['recall']:.0%}  ·  F1 {metrics['f1']:.0%}",
             ha='center', fontsize=10, color=TEXT_CLR, alpha=0.8)

    channels = ['battery_voltage', 'temperature_int', 'thruster_pressure', 'attitude_error']
    titles   = ['Battery Voltage (V)', 'Internal Temp (°C)', 'Thruster Pressure (kPa)', 'Attitude Error (°)']
    for (r, c), ch, title in zip([(0,0),(0,1),(0,2),(1,0)], channels, titles):
        ax  = fig.add_subplot(gs[r, c])
        idx = np.arange(len(test_df))
        ax.scatter(idx[~is_anomaly], test_df[ch].values[~is_anomaly], s=1.5, color=NORMAL, alpha=0.5)
        ax.scatter(idx[is_anomaly],  test_df[ch].values[is_anomaly],  s=12, color=ANOMALY, alpha=0.9, zorder=5, marker='x')
        ax.set_title(title, fontsize=9, color=ACCENT, pad=6)
        ax.set_xlabel('Sample (Test Set)', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    ax5  = fig.add_subplot(gs[1, 1])
    bins = np.linspace(scores.min(), scores.max(), 40)
    ax5.hist(scores[~is_anomaly], bins=bins, color=NORMAL, alpha=0.7, label='Normal')
    ax5.hist(scores[is_anomaly],  bins=bins, color=ANOMALY, alpha=0.8, label='Anomaly')
    ax5.axvline(0, color='white', lw=1, ls='--', alpha=0.5)
    ax5.set_title('Anomaly Score Distribution (Test)', fontsize=9, color=ACCENT, pad=6)
    ax5.set_xlabel('Isolation Forest Score', fontsize=7)
    ax5.legend(fontsize=7, facecolor=PANEL_BG)
    ax5.grid(True, alpha=0.3)
    ax5.tick_params(labelsize=7)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.scatter(test_df['battery_voltage'][~is_anomaly], test_df['temperature_int'][~is_anomaly],
                s=3, color=NORMAL, alpha=0.4)
    ax6.scatter(test_df['battery_voltage'][is_anomaly],  test_df['temperature_int'][is_anomaly],
                s=25, color=ANOMALY, alpha=0.9, marker='x', linewidths=1.2)
    ax6.set_title('Battery V vs Internal Temp (Test)', fontsize=9, color=ACCENT, pad=6)
    ax6.set_xlabel('Battery Voltage (V)', fontsize=7)
    ax6.set_ylabel('Internal Temp (°C)', fontsize=7)
    ax6.grid(True, alpha=0.3)
    ax6.tick_params(labelsize=7)

    ax7 = fig.add_subplot(gs[2, 0])
    mode_counts = test_df[is_anomaly]['failure_mode'].value_counts()
    colors_bar  = [ANOMALY, '#ff8c42', '#ffd166', '#06d6a0', '#8ecae6']
    bars = ax7.barh(mode_counts.index, mode_counts.values,
                    color=colors_bar[:len(mode_counts)], edgecolor='none', height=0.6)
    for bar, val in zip(bars, mode_counts.values):
        ax7.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 str(val), va='center', fontsize=8, color=TEXT_CLR)
    ax7.set_title('Detected Anomalies by Failure Mode (Test)', fontsize=9, color=ACCENT, pad=6)
    ax7.set_xlabel('Count', fontsize=7)
    ax7.grid(True, alpha=0.3, axis='x')
    ax7.tick_params(labelsize=7)

    ax8 = fig.add_subplot(gs[2, 1])
    available_feats = [f for f in FEATURES if f in test_df.columns]
    normal_means    = test_df.loc[~is_anomaly, available_feats].mean()
    anomaly_means   = test_df.loc[is_anomaly,  available_feats].mean()
    deviations      = ((anomaly_means - normal_means) / normal_means.abs().clip(1e-6) * 100).abs()
    deviations_sorted = deviations.sort_values()
    feat_labels = [f.replace('_', '\n') for f in deviations_sorted.index]
    bar_colors  = [ANOMALY if v > 20 else NORMAL for v in deviations_sorted.values]
    ax8.barh(feat_labels, deviations_sorted.values, color=bar_colors, edgecolor='none', height=0.6)
    ax8.set_title('Feature Deviation in Anomalies — Test (%)', fontsize=9, color=ACCENT, pad=6)
    ax8.set_xlabel('Mean % Deviation from Normal', fontsize=7)
    ax8.grid(True, alpha=0.3, axis='x')
    ax8.tick_params(labelsize=7)

    ax9 = fig.add_subplot(gs[2, 2])
    cm  = np.array(metrics['cm'])
    im  = ax9.imshow(cm, cmap='Blues', aspect='auto')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax9.text(j, i, str(cm[i, j]), ha='center', va='center',
                     fontsize=14, fontweight='bold',
                     color='white' if cm[i, j] > cm.max() / 2 else TEXT_CLR)
    ax9.set_xticks([0, 1]); ax9.set_yticks([0, 1])
    ax9.set_xticklabels(['Pred Normal', 'Pred Anomaly'], fontsize=8)
    ax9.set_yticklabels(['True Normal', 'True Anomaly'], fontsize=8)
    ax9.set_title('Confusion Matrix (Test Set)', fontsize=9, color=ACCENT, pad=6)
    fig.colorbar(im, ax=ax9, fraction=0.03, pad=0.04)

    out_path = os.path.join(out_dir, 'anomaly_dashboard.png')
    try:
        plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
    except Exception:
        plt.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close()
    print(f"  Dashboard saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 8. FULL PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def run(base: str = '.', use_nasa: bool = True):
    os.makedirs(f'{base}/data',    exist_ok=True)
    os.makedirs(f'{base}/reports', exist_ok=True)

    print("\n[1/6] Loading telemetry data …")
    df, data_source = get_data(use_nasa=use_nasa, data_dir=f'{base}/data', n_samples=2000)
    df.to_csv(f'{base}/data/telemetry.csv', index=False)
    print(f"      Source  : {data_source}")
    print(f"      Samples : {len(df)}  |  True anomalies : {df['true_anomaly'].sum()}")

    # FIX 2: proper train/test split BEFORE any fitting
    print("[2/6] Splitting train / test (70 / 30, stratified) …")
    train_df, test_df = split_data(df, test_size=0.30)
    print(f"      Train : {len(train_df)} samples  |  Test : {len(test_df)} samples")

    # FIX 3: scaler fitted on training data only
    print("[3/6] Preprocessing (scaler fit on train only) …")
    X_train_scaled, X_test_scaled, scaler = preprocess(train_df, test_df)

    # FIX 4: contamination is a domain prior, not derived from labels
    print("[4/6] Training Isolation Forest …")
    DOMAIN_CONTAMINATION = 0.06   # expected ~6 % fault rate — set from domain knowledge
    model = train_model(X_train_scaled, contamination=DOMAIN_CONTAMINATION)

    # FIX 2 continued: predict on held-out test set only
    print("[5/6] Predicting on test set …")
    preds  = model.predict(X_test_scaled)
    scores = model.decision_function(X_test_scaled)

    print("[6/6] Evaluating on test set …")
    metrics = evaluate(test_df, preds, scores)
    with open(f'{base}/reports/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    plot_dashboard(test_df, preds, scores, metrics,
                   out_dir=f'{base}/reports', data_source=data_source)

    anomaly_df = test_df[preds == -1].copy()
    anomaly_df['anomaly_score'] = scores[preds == -1]
    anomaly_df.to_csv(f'{base}/reports/flagged_anomalies.csv', index=False)
    print(f"  Flagged {len(anomaly_df)} anomalies → reports/flagged_anomalies.csv")
    print("\n  ✓ Pipeline complete.\n")
    return metrics, test_df, preds, scores


if __name__ == '__main__':
    run(base='.', use_nasa=True)