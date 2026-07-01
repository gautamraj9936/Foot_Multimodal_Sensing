# adi_spot_allinone.py
# pip install pandas numpy scipy matplotlib
# ONE origin-style figure for ONE foot spot:
#   PPG (blue/green/red/IR)  raw + filtered
#   EDA  raw + tonic(SCL) + phasic(SCR)
#   Temp (if file given)
#   Gyro / ACC 3-axis (if file given)
# Everything time-aligned on a shared x-axis (same epoch clock).

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import butter, sosfiltfilt, savgol_filter, find_peaks
from scipy.interpolate import interp1d

# ===================== EDIT ONLY THIS PART =====================

SUBJECT = "Male - Gauri"
SPOT    = "Right foot — Toe"     # whatever spot label you want

PPG_FILES = {
    "blue":  r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_blue_R_Gauri_T_F.csv",
    "green": r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_green_R_Gauri_T_F.csv",
    "red":   r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_red_R_Gauri_T_F.csv",
    "IR":    r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_IR_R_Gauri_T_F.csv",
}
EDA_FILE  = r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_eda_R_Gauri_T_F.csv"
TEMP_FILE = r""      # <- put adi_temp.csv path here when you have it, else leave ""
GYRO_FILE = r""      # <- put adi_gyro/acc csv path here when you have it, else ""

CHANNEL   = "auto"   # "auto" | "S1" | "S2"  (which photodiode for PPG)

PPG_LOWCUT  = 0.5
PPG_HIGHCUT = 4.0

OUT_PNG = r"/mnt/user-data/outputs/adi_spot_allinone.png"

# ================================================================

LIGHT_ORDER = ["blue", "green", "red", "IR"]
LIGHT_COLOR = {"blue": "#1565C0", "green": "#1B8A3A",
               "red": "#C62828", "IR": "#555555"}


# ---------- loaders ----------
def load_ppg(path):
    """ADI PPG: skiprows=5, burst-average by timestamp, pick channel, return raw."""
    df = pd.read_csv(path, skiprows=5, header=None,
                     names=['blank', 'Timestamp', 'D1', 'S1', 'D2', 'S2'])
    for c in ['Timestamp', 'S1', 'S2']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['Timestamp', 'S1', 'S2']).reset_index(drop=True)
    grp = df.groupby('Timestamp', sort=True)
    s1 = grp['S1'].mean().values.astype(float)
    s2 = grp['S2'].mean().values.astype(float)
    ts = np.sort(df['Timestamp'].unique())         # ms epoch
    if CHANNEL == 'S1':
        raw, ch = s1, 'S1'
    elif CHANNEL == 'S2':
        raw, ch = s2, 'S2'
    else:
        raw, ch = (s1, 'S1') if s1.std() >= s2.std() else (s2, 'S2')
    return ts, raw, ch


def load_eda(path):
    """ADI EDA: skiprows=2, ADM Module(Ohms)*1e6 = uS. ~4 Hz."""
    df = pd.read_csv(path, skiprows=2)
    df.columns = [c.strip() for c in df.columns]
    ts = pd.to_numeric(df['Timestamp'], errors='coerce').values      # ms epoch
    adm = pd.to_numeric(df['ADM Module(Ohms)'], errors='coerce').values
    eda_us = adm * 1e6                                               # -> microsiemens
    good = ~np.isnan(ts) & ~np.isnan(eda_us)
    return ts[good], eda_us[good]


def load_generic(path, value_hint=None):
    """Flexible loader for temp / gyro: find header row containing 'Timestamp'."""
    raw_lines = Path(path).read_text().splitlines()
    hdr = 0
    for i, ln in enumerate(raw_lines[:15]):
        if 'Timestamp' in ln:
            hdr = i
            break
    df = pd.read_csv(path, skiprows=hdr)
    df.columns = [c.strip() for c in df.columns]
    ts = pd.to_numeric(df['Timestamp'], errors='coerce').values
    return ts, df


# ---------- ppg processing ----------
def process_ppg(ts, raw, t0):
    t = (ts - t0) / 1000.0                       # seconds, aligned to global t0
    fs_up = 100.0
    t_u = np.arange(t[0], t[-1], 1.0 / fs_up)
    raw_u = interp1d(t, raw, kind='cubic')(t_u)
    hi = min(PPG_HIGHCUT, fs_up * 0.45)
    sos = butter(3, [PPG_LOWCUT, hi], btype='bandpass', fs=fs_up, output='sos')
    pad = max(min(len(raw_u) - 1, int(fs_up * 3)), 9)
    ac = sosfiltfilt(sos, raw_u, padlen=pad)
    ac = savgol_filter(ac, 11, 3)
    # polarity via derivative skew (foot PPG can invert)
    from scipy.stats import skew
    if skew(np.diff(ac)) < 0:
        ac = -ac
    return t, raw, t_u, ac        # raw on native t, filtered on t_u


# ---------- eda processing ----------
def process_eda(ts, eda_us, t0):
    """Return ONLY pure physiological EDA.
    - drop startup/garbage samples (µS outside plausible skin range 0.05-60)
    - drop first WARMUP_S seconds (sensor settling)
    - real SCR only: prominence >= max(SCR_MIN_uS, 0.05*std) AND amplitude >= SCR_MIN_uS
    - if signal is flat/dead -> return dead=True, no SCR
    """
    WARMUP_S   = 3.0      # discard first N seconds (settling)
    EDA_LO, EDA_HI = 0.05, 60.0   # plausible skin EDA window (µS)
    SCR_MIN_uS = 0.05     # min real SCR amplitude (Ferreira/Braithwaite: 0.05 µS)
    DEAD_RANGE = 0.10     # if valid EDA spans < this many µS -> dead/flat

    t = (ts - t0) / 1000.0

    # --- keep only plausible skin EDA, after warmup ---
    valid = (eda_us >= EDA_LO) & (eda_us <= EDA_HI) & (t >= (t[0] + WARMUP_S))
    if valid.sum() < 5:
        # almost nothing usable
        return t, eda_us, None, None, None, np.array([], int), np.nan, True

    t_v   = t[valid]
    eda_v = eda_us[valid]
    fs = 1.0 / np.median(np.diff(t_v)) if len(t_v) > 2 else 4.0

    # --- clean (lowpass 1 Hz if fs allows) ---
    clean = eda_v.copy()
    if fs > 2.2 and len(eda_v) > 15:
        sos = butter(2, min(1.0, fs * 0.45), btype='low', fs=fs, output='sos')
        clean = sosfiltfilt(sos, eda_v, padlen=min(len(eda_v) - 1, 12))

    # --- dead / flat check ---
    if np.ptp(clean) < DEAD_RANGE:
        return t_v, eda_v, clean, None, None, np.array([], int), fs, True

    # --- tonic (SCL) + phasic ---
    win = max(int(10 * fs), 3)
    tonic = pd.Series(clean).rolling(win, center=True, min_periods=1).median().values
    phasic = clean - tonic

    # --- real SCR only: relative prominence + hard amplitude gate ---
    prom = max(SCR_MIN_uS, 0.05 * np.std(phasic))
    pk, props = find_peaks(phasic, prominence=prom, distance=max(int(fs), 1))
    if len(pk):
        keep = phasic[pk] >= SCR_MIN_uS       # amplitude gate
        pk = pk[keep]

    return t_v, eda_v, clean, tonic, phasic, pk, fs, False


# ---------- gather + global t0 ----------
ppg_raw = {}
for lt in LIGHT_ORDER:
    p = PPG_FILES.get(lt, "")
    if p and Path(p).exists():
        ppg_raw[lt] = load_ppg(p)

eda_loaded = None
if EDA_FILE and Path(EDA_FILE).exists():
    eda_loaded = load_eda(EDA_FILE)

temp_loaded = None
if TEMP_FILE and Path(TEMP_FILE).exists():
    temp_loaded = load_generic(TEMP_FILE)

gyro_loaded = None
if GYRO_FILE and Path(GYRO_FILE).exists():
    gyro_loaded = load_generic(GYRO_FILE)

# global t0 = earliest timestamp across everything -> true alignment
all_first = []
for lt, (ts, raw, ch) in ppg_raw.items():
    all_first.append(ts[0])
if eda_loaded is not None:
    all_first.append(eda_loaded[0][0])
if temp_loaded is not None:
    all_first.append(temp_loaded[0][0])
if gyro_loaded is not None:
    all_first.append(gyro_loaded[0][0])
t0 = min(all_first)

# ---------- build ROWS: one signal per row; col0 = FILTERED, col1 = RAW ----------
rows = []                      # each entry: ("kind", light_or_None)
for lt in LIGHT_ORDER:
    if lt in ppg_raw:
        rows.append(("ppg", lt))
if eda_loaded is not None:
    rows.append(("eda", None))
if temp_loaded is not None:
    rows.append(("temp", None))
if gyro_loaded is not None:
    rows.append(("gyro", None))

nrow = len(rows)
fig = plt.figure(figsize=(19, 2.0 * nrow), facecolor='white')
gs = GridSpec(nrow, 2, hspace=0.55, wspace=0.14,
              left=0.06, right=0.985, top=0.88, bottom=0.05)

fig.suptitle(f"ADI Watch — All Modalities at one spot   |   {SUBJECT}   |   {SPOT}"
             f"        (LEFT = raw      RIGHT = filtered)",
             fontsize=13, fontweight='bold', y=0.975)


def origin_style(ax):
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(1.0); s.set_color('#222222')
    ax.tick_params(direction='in', length=4, width=0.9, top=True, right=True,
                   labelsize=8)
    ax.grid(True, color='#eeeeee', lw=0.6)


xmax = 0.0
ppg_filt_cache = {}
axes_all = []

for i, (kind, lt) in enumerate(rows):
    axL = fig.add_subplot(gs[i, 0])   # raw
    axR = fig.add_subplot(gs[i, 1])   # filtered
    axes_all += [axL, axR]

    if kind == "ppg":
        ts, raw, ch = ppg_raw[lt]
        col = LIGHT_COLOR[lt]
        # LEFT = raw
        t = (ts - t0) / 1000.0
        xmax = max(xmax, t[-1])
        axL.plot(t, raw, color=col, lw=0.8)
        axL.set_title(f"{lt.capitalize()} — RAW  (ch {ch})",
                      fontsize=9, fontweight='bold', loc='left', color=col)
        axL.set_ylabel("ADC", fontsize=8)
        # RIGHT = filtered
        if lt not in ppg_filt_cache:
            ppg_filt_cache[lt] = process_ppg(ts, raw, t0)
        _, _, t_u, ac = ppg_filt_cache[lt]
        xmax = max(xmax, t_u[-1])
        axR.plot(t_u, ac, color=col, lw=0.8)
        axR.axhline(0, color='#aaaaaa', lw=0.6, ls='--')
        axR.set_title(f"{lt.capitalize()} — FILTERED  ({PPG_LOWCUT}-{PPG_HIGHCUT} Hz)",
                      fontsize=9, fontweight='bold', loc='left', color=col)
        axR.set_ylabel("AU", fontsize=8)

    elif kind == "eda":
        t, raw_us, clean, tonic, phasic, pk, fs, dead = process_eda(*eda_loaded, t0)
        xmax = max(xmax, t[-1])
        # LEFT = raw (trimmed to valid EDA only)
        axL.plot(t, raw_us, color='#7D3C98', lw=0.9)
        axL.set_title(f"EDA — RAW  (Fs≈{fs:.1f} Hz, pure EDA only)",
                      fontsize=9, fontweight='bold', loc='left', color='#7D3C98')
        axL.set_ylabel("µS", fontsize=8)
        # RIGHT = filtered
        if dead or clean is None:
            axR.text(0.5, 0.5, "EDA flat / dead at this spot\n— no valid SCR",
                     ha='center', va='center', fontsize=10, color='#999999',
                     transform=axR.transAxes)
            axR.set_title("EDA — FILTERED  (no usable signal)",
                          fontsize=9, fontweight='bold', loc='left', color='#999999')
        else:
            axR.plot(t, clean, color='#6A1B9A', lw=1.2, label='clean')
            axR.plot(t, tonic, color='#E67E22', lw=1.2, label='tonic SCL')
            if len(pk):
                axR.plot(t[pk], clean[pk], 'rv', ms=5, label=f'{len(pk)} SCR')
            axR.set_title("EDA — FILTERED  (clean + tonic + SCR)",
                          fontsize=9, fontweight='bold', loc='left', color='#6A1B9A')
            axR.set_ylabel("µS", fontsize=8)
            axR.legend(fontsize=7, ncol=3, loc='lower right',
                       bbox_to_anchor=(1.0, 1.02), frameon=False)

    elif kind == "temp":
        ts, df = temp_loaded
        t = (ts - t0) / 1000.0
        xmax = max(xmax, t[-1])
        tcol = None
        for c in df.columns:
            if c != 'Timestamp' and pd.to_numeric(df[c], errors='coerce').notna().any():
                tcol = c; break
        vals = pd.to_numeric(df[tcol], errors='coerce').values
        sm = pd.Series(vals).rolling(max(int(len(vals) * 0.02), 3),
                                     center=True, min_periods=1).mean().values
        axL.plot(t, vals, color='#D35400', lw=0.8)
        axL.set_title(f"Temp — RAW ({tcol})", fontsize=9, fontweight='bold',
                      loc='left', color='#D35400')
        axL.set_ylabel("°C", fontsize=8)
        axR.plot(t, sm, color='#D35400', lw=1.4)
        axR.set_title("Temp — SMOOTHED", fontsize=9, fontweight='bold',
                      loc='left', color='#D35400')
        axR.set_ylabel("°C", fontsize=8)

    elif kind == "gyro":
        ts, df = gyro_loaded
        t = (ts - t0) / 1000.0
        xmax = max(xmax, t[-1])
        axis_cols = [c for c in df.columns if c != 'Timestamp'][:3]
        colors3 = ['#C0392B', '#27AE60', '#2980B9']
        for c, cc in zip(axis_cols, colors3):
            v = pd.to_numeric(df[c], errors='coerce').values
            sm = pd.Series(v).rolling(max(int(len(v) * 0.02), 3),
                                      center=True, min_periods=1).mean().values
            axL.plot(t, v, color=cc, lw=0.7, label=c)
            axR.plot(t, sm, color=cc, lw=1.0, label=c)
        axL.set_title("Gyro/ACC — RAW (3-axis)", fontsize=9, fontweight='bold', loc='left')
        axL.set_ylabel("gyro", fontsize=8)
        axR.set_title("Gyro/ACC — SMOOTHED", fontsize=9, fontweight='bold', loc='left')
        axR.set_ylabel("gyro", fontsize=8)
        axL.legend(fontsize=7, ncol=3, loc='upper right')
        axR.legend(fontsize=7, ncol=3, loc='upper right')

    origin_style(axL)
    origin_style(axR)

# shared x-range; x label only bottom row
for ax in axes_all:
    ax.set_xlim(0, xmax)
axes_all[-1].set_xlabel("time (s)", fontsize=10)
axes_all[-2].set_xlabel("time (s)", fontsize=10)

Path(OUT_PNG).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
print(f"Saved -> {OUT_PNG}")
print(f"PPG lights loaded: {list(ppg_raw.keys())}")
print(f"EDA: {'yes' if eda_loaded is not None else 'no'} | "
      f"Temp: {'yes' if temp_loaded is not None else 'no'} | "
      f"Gyro: {'yes' if gyro_loaded is not None else 'no'}")
plt.show()   # window pop up, zoom with toolbar