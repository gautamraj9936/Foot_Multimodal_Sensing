# ppg_male_female_grid.py
# pip install pandas numpy scipy matplotlib
# 4 lights (blue/green/red/IR) x 2 columns (male | female)
# header per panel: ch / PI / cardiac-SNR ; best channel per column gets a star

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks, savgol_filter, welch

# ===================== EDIT ONLY THIS PART =====================

MALE_FILES = {
    "blue":  r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_blue_R_Gauri_H_F.csv",
    "green": r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_green_R_Gauri_H_F.csv",
    "red":   r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_red_R_Gauri_H_F.csv",
    "IR":    r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Gauri\Right_Foot\adi_IR_R_Gauri_H_F.csv",
}

FEMALE_FILES = {
    "blue":  r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Dhairya\Right\adi_blue_Dhairya_R_H_F.csv",
    "green": r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Dhairya\Right\adi_green_Dhairya_R_H_F.csv",
    "red":   r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Dhairya\Right\adi_red_Dhairya_R_H_F.csv",
    "IR":    r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\SUPINE_DATA\Dhairya\Right\adi_IR_Dhairya_R_H_F.csv",
}

MALE_LABEL   = "Gauri"     # name only
FEMALE_LABEL = "Dhairya"       # name only

CHANNEL       = "auto"   # "auto" | "S1" | "S2"
PLOT_SECONDS  = None     # None = full | 30 | 60
START_SECONDS = 0

# fix "compressing": force every panel onto same time scale, starting at 0.
# True  = all panels share x-range 0..(longest recording) -> aligned, comparable
# False = each panel auto-scales to its own data (old behaviour)
FORCE_COMMON_XLIM = True

LOWCUT_HZ  = 0.5
HIGHCUT_HZ = 4.0
CARDIAC_BAND = (0.7, 3.5)

OUT_PNG = r"/mnt/user-data/outputs/ppg_male_female_grid.png"

# ================================================================

LIGHT_ORDER  = ["blue", "green", "red", "IR"]
LIGHT_COLOR  = {"blue": "#1565C0", "green": "#1B8A3A",
                "red": "#C62828", "IR": "#555555"}

# numpy 2.x renamed trapz -> trapezoid; support both
_trapz = getattr(np, "trapz", None) or np.trapezoid


def load_adi(path):
    df = pd.read_csv(path, skiprows=5, header=None,
                     names=['blank', 'Timestamp', 'D1', 'S1', 'D2', 'S2'])
    for c in ['Timestamp', 'S1', 'S2']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['Timestamp', 'S1', 'S2']).reset_index(drop=True)
    return df


def burst_average(df):
    grp = df.groupby('Timestamp', sort=True)
    s1  = grp['S1'].mean().values.astype(float)
    s2  = grp['S2'].mean().values.astype(float)
    ts  = np.sort(df['Timestamp'].unique())
    t   = (ts - ts[0]) / 1000.0
    FS  = 1000.0 / np.median(np.diff(ts))
    return t, s1, s2, FS


def pick_channel(s1, s2, channel):
    if channel == 'S1':
        return s1, 'S1'
    if channel == 'S2':
        return s2, 'S2'
    return (s1, 'S1') if s1.std() >= s2.std() else (s2, 'S2')


def upsample(t, raw, fs_up=100.0):
    from scipy.interpolate import interp1d
    t_up   = np.arange(t[0], t[-1], 1.0 / fs_up)
    raw_up = interp1d(t, raw, kind='cubic')(t_up)
    return t_up, raw_up


def bandpass(x, fs):
    hi  = min(HIGHCUT_HZ, fs * 0.45)
    sos = butter(3, [LOWCUT_HZ, hi], btype='bandpass', fs=fs, output='sos')
    padlen = max(min(len(x) - 1, int(fs * 3)), 9)
    return sosfiltfilt(sos, x, padlen=padlen)


def fix_polarity(ac, fs):
    d = int(fs * 0.5)
    pp = find_peaks( ac, distance=d, prominence=np.std(ac) * 0.4)[0]
    pn = find_peaks(-ac, distance=d, prominence=np.std(ac) * 0.4)[0]
    return (-ac if len(pn) > len(pp) else ac)


def cardiac_snr(y, fs, band=CARDIAC_BAND):
    f, pxx = welch(y, fs=fs, nperseg=min(len(y), int(fs * 8)))
    m = (f >= band[0]) & (f <= band[1])
    bp = _trapz(pxx[m], f[m])
    tot = _trapz(pxx, f)
    return bp / tot if tot > 0 else np.nan


def process(path, channel='auto'):
    """return dict with t, ac_centred, ch, PI, snr ; or None if no file."""
    if not path or not Path(path).exists():
        return None
    df = load_adi(path)
    t_raw, s1, s2, fs_raw = burst_average(df)
    raw, ch = pick_channel(s1, s2, channel)
    fs_up = 100.0
    t_up, raw_up = upsample(t_raw, raw, fs_up)
    t_up = t_up - t_up[0]   # force start at 0 -> fixes shifted/compressed x-axis
    ac = bandpass(raw_up, fs_up)
    ac = savgol_filter(ac, 11, 3)
    ac = fix_polarity(ac, fs_up)
    dc = np.mean(np.abs(raw_up))
    PI = (np.percentile(ac, 95) - np.percentile(ac, 5)) / dc * 100 if dc > 0 else 0
    snr = cardiac_snr(ac, fs_up)
    return {"t": t_up, "ac": ac, "ch": ch, "PI": PI, "snr": snr}


def build_column(files, channel):
    """process all 4 lights for one sex, find best by snr."""
    res = {lt: process(files.get(lt, ""), channel) for lt in LIGHT_ORDER}
    best = None
    best_snr = -1
    for lt, r in res.items():
        if r and not np.isnan(r["snr"]) and r["snr"] > best_snr:
            best_snr, best = r["snr"], lt
    return res, best


# ---------- MAIN ----------
male_res,   male_best   = build_column(MALE_FILES,   CHANNEL)
female_res, female_best = build_column(FEMALE_FILES, CHANNEL)

fig, axes = plt.subplots(len(LIGHT_ORDER), 2, figsize=(22, 12),
                         facecolor='white')
plt.subplots_adjust(hspace=0.50, wspace=0.12, left=0.06, right=0.98,
                    top=0.82, bottom=0.06)

fig.suptitle("ADI Watch PPG — Male vs Female (4 light channels)",
             fontsize=13, fontweight='bold', y=0.965)

# ---- name + gender header per column (smaller, clear of suptitle) ----
fig.text(0.28, 0.915, f"MALE \u2642  —  {MALE_LABEL}",
         ha='center', va='center', fontsize=11.5, fontweight='bold',
         color='#15396b')
fig.text(0.76, 0.915, f"FEMALE \u2640  —  {FEMALE_LABEL}",
         ha='center', va='center', fontsize=11.5, fontweight='bold',
         color='#8b1c5a')

# ---- common x-limit across every panel (decompress / align) ----
all_durs = []
for res in (male_res, female_res):
    for r in res.values():
        if r is not None:
            all_durs.append(r["t"][-1])
common_max = max(all_durs) if all_durs else None

columns = [(0, MALE_LABEL,   male_res,   male_best),
           (1, FEMALE_LABEL, female_res, female_best)]

for col, label, res, best in columns:
    for row, lt in enumerate(LIGHT_ORDER):
        ax = axes[row, col]
        r = res[lt]
        color = LIGHT_COLOR[lt]
        if r is None:
            ax.text(0.5, 0.5, f"{lt.upper()} — no file",
                    ha='center', va='center', fontsize=11, color='#999999',
                    transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            continue

        t, ac = r["t"], r["ac"]
        if PLOT_SECONDS is None:
            mask = t >= START_SECONDS
        else:
            mask = (t >= START_SECONDS) & (t <= START_SECONDS + PLOT_SECONDS)

        ax.plot(t[mask], ac[mask], color=color, lw=1.0)
        ax.axhline(0, color='#bbbbbb', lw=0.6, ls='--')

        # force same time scale on every panel
        if FORCE_COMMON_XLIM and common_max is not None:
            lo = START_SECONDS
            hi = (START_SECONDS + PLOT_SECONDS) if PLOT_SECONDS else common_max
            ax.set_xlim(lo, hi)

        star = "  \u2605 best" if lt == best else ""
        head = (f"{lt.capitalize()}{star}    ch={r['ch']}    "
                f"PI {r['PI']:.2f}%    cardiac-SNR {r['snr']*100:.0f}%")
        ax.set_title(head, fontsize=10, fontweight='bold', loc='left')
        ax.set_ylabel('AU', fontsize=9)
        ax.grid(True, color='#f2f2f2', lw=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if row == len(LIGHT_ORDER) - 1:
            ax.set_xlabel('time (s)', fontsize=10)

Path(OUT_PNG).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
print(f"Saved -> {OUT_PNG}")
print(f"Male best   = {male_best}")
print(f"Female best = {female_best}")
plt.show()   # window pop up; use toolbar magnifier to zoom/pan