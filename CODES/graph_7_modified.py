# robust_ppg_plot_fixed.py
# pip install pandas numpy scipy matplotlib

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks, savgol_filter

# ===================== CHANGE ONLY THIS PART =====================

CSV_FILE = r"C:\Users\ASUS\OneDrive\Desktop\NEW_PPG\adi_IR.csv"

CHANNEL      = "auto"   # "auto" | "S1" | "S2"
PLOT_SECONDS = None     # None = full recording | 30 | 60 | 80
START_SECONDS = 0

LOWCUT_HZ  = 0.5
HIGHCUT_HZ = 4.0
MIN_HR_BPM = 40
MAX_HR_BPM = 180

# ================================================================


# ── STEP 1: Load CSV (ADI format — 5 metadata rows) ──────────
def load_adi(path):
    path = Path(path)
    df = pd.read_csv(path, skiprows=5, header=None,
                     names=['blank','Timestamp','D1','S1','D2','S2'])
    df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
    df['S1']        = pd.to_numeric(df['S1'],        errors='coerce')
    df['S2']        = pd.to_numeric(df['S2'],        errors='coerce')
    df = df.dropna(subset=['Timestamp','S1','S2']).reset_index(drop=True)
    return df


# ── STEP 2: Burst average → true ~16.6 Hz ────────────────────
def burst_average(df):
    """6 ADC reads per LED flash share the same timestamp.
       Average them → 1 true sample per flash → real Fs ~16.6 Hz."""
    grp = df.groupby('Timestamp', sort=True)
    s1  = grp['S1'].mean().values.astype(float)
    s2  = grp['S2'].mean().values.astype(float)
    ts  = np.sort(df['Timestamp'].unique())
    t   = (ts - ts[0]) / 1000.0                       # ms → seconds
    FS  = 1000.0 / np.median(np.diff(ts))             # auto-detect true Fs
    return t, s1, s2, FS


# ── STEP 3: Pick best channel ────────────────────────────────
def pick_channel(s1, s2, channel):
    if channel == 'S1':
        return s1, 'S1'
    if channel == 'S2':
        return s2, 'S2'
    # auto — pick higher std (more pulsatile)
    if s1.std() >= s2.std():
        return s1, 'S1'
    return s2, 'S2'


# ── STEP 4: Upsample to 100 Hz ───────────────────────────────
def upsample(t, raw, fs_up=100.0):
    from scipy.interpolate import interp1d
    t_up   = np.arange(t[0], t[-1], 1.0/fs_up)
    raw_up = interp1d(t, raw, kind='cubic')(t_up)
    return t_up, raw_up


# ── STEP 5: Bandpass filter ───────────────────────────────────
def bandpass(x, fs):
    lo  = LOWCUT_HZ
    hi  = min(HIGHCUT_HZ, fs * 0.45)
    sos = butter(3, [lo, hi], btype='bandpass', fs=fs, output='sos')
    padlen = min(len(x)-1, int(fs*3))
    padlen = max(padlen, 9)
    return sosfiltfilt(sos, x, padlen=padlen)


# ── STEP 6: Auto polarity fix ─────────────────────────────────
def fix_polarity(ac, fs):
    """Count upward vs downward peaks — more = correct polarity."""
    d = int(fs * 0.5)
    pp = find_peaks( ac, distance=d, prominence=np.std(ac)*0.4)[0]
    pn = find_peaks(-ac, distance=d, prominence=np.std(ac)*0.4)[0]
    flipped = len(pn) > len(pp)
    return (-ac if flipped else ac), flipped


# ── STEP 7: Normalise 0–1 ─────────────────────────────────────
def normalise(ac):
    from scipy.ndimage import median_filter
    bl = median_filter(ac, size=300)   # 3s @ 100Hz
    ac = ac - bl
    ac = ac - np.percentile(ac, 2)
    ac = np.clip(ac, 0, None)
    if ac.max() > 0:
        ac = ac / ac.max()
    return ac


# ── STEP 8: Peak detection ────────────────────────────────────
def detect_peaks(t_up, ac_norm, fs):
    pks, _ = find_peaks(ac_norm,
                         distance   = int(fs * 0.5),
                         height     = 0.35,
                         prominence = 0.15)
    pks = pks.astype(int)
    if len(pks) > 1:
        rri   = np.diff(t_up[pks]) * 1000
        valid = rri[(rri > 450) & (rri < 1300)]
        hr    = 60000 / valid.mean() if len(valid) > 3 else 0.0
        sdnn  = valid.std()          if len(valid) > 3 else 0.0
    else:
        hr = sdnn = 0.0
    return pks, hr, sdnn


# ── STEP 9: Wavelength colour ─────────────────────────────────
def wav_color(fname):
    n = Path(fname).stem.lower()
    if 'green' in n: return '#1B8A3A'
    if 'red'   in n: return '#C62828'
    if 'blue'  in n: return '#1565C0'
    if 'ir'    in n: return '#555555'
    return '#0066A6'


# ── MAIN ─────────────────────────────────────────────────────
def plot_ppg(csv_file, channel='auto'):
    print(f"\nLoading: {csv_file}")
    df = load_adi(csv_file)

    t_raw, s1, s2, FS_RAW = burst_average(df)
    raw, ch_name = pick_channel(s1, s2, channel)

    print(f"True Fs  = {FS_RAW:.2f} Hz  (after burst average)")
    print(f"Duration = {t_raw[-1]:.1f} s")
    print(f"Channel  = {ch_name}")

    # upsample
    FS_UP = 100.0
    t_up, raw_up = upsample(t_raw, raw, FS_UP)

    # filter
    ac = bandpass(raw_up, FS_UP)
    ac = savgol_filter(ac, window_length=11, polyorder=3)

    # polarity
    ac, flipped = fix_polarity(ac, FS_UP)
    print(f"Flipped  = {flipped}")

    # filtered (centred) for middle panel
    ac_centred = ac.copy()

    # normalise for peak panel
    ac_norm = normalise(ac.copy())

    # peaks
    pks, hr, sdnn = detect_peaks(t_up, ac_norm, FS_UP)
    print(f"Peaks    = {len(pks)}   HR ≈ {hr:.0f} bpm   SDNN = {sdnn:.1f} ms")

    # PI
    dc = np.mean(np.abs(raw_up))
    PI = np.ptp(ac_centred) / dc * 100 if dc > 0 else 0
    print(f"PI       = {PI:.3f}%")

    # time window
    if PLOT_SECONDS is None:
        mask = t_up >= START_SECONDS
    else:
        mask = (t_up >= START_SECONDS) & (t_up <= START_SECONDS + PLOT_SECONDS)

    pks_view = pks[mask[pks]]
    color = wav_color(csv_file)

    # ── PLOT ──────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(20, 11),
                              sharex=True, facecolor='white',
                              gridspec_kw={'height_ratios':[1,1.2,1.2]})
    plt.subplots_adjust(hspace=0.38, left=0.08, right=0.97,
                        top=0.92, bottom=0.08)

    stem = Path(csv_file).stem
    fig.suptitle(
        f"{stem}  |  {ch_name}  |  Fs={FS_RAW:.1f}→{FS_UP:.0f} Hz  |  "
        f"HR ≈ {hr:.0f} bpm  |  PI = {PI:.3f}%",
        fontsize=13, fontweight='bold')

    # Panel 1 — Raw
    axes[0].plot(t_raw, raw, color='#2c7bb6', lw=0.9)
    axes[0].set_title('Raw PPG  (burst-averaged)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('ADC counts', fontsize=9)
    axes[0].grid(True, color='#f0f0f0', lw=0.6)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # Panel 2 — Filtered centred
    axes[1].plot(t_up[mask], ac_centred[mask], color=color, lw=1.2)
    axes[1].axhline(0, color='#aaaaaa', lw=0.8, ls='--')
    axes[1].set_title('Filtered PPG  (bandpass 0.5–4 Hz)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Amplitude (AU)', fontsize=9)
    axes[1].grid(True, color='#f0f0f0', lw=0.6)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    # Panel 3 — Normalised + peaks
    axes[2].plot(t_up[mask], ac_norm[mask], color=color, lw=1.3)
    axes[2].fill_between(t_up[mask], ac_norm[mask], 0, alpha=0.12, color=color)
    axes[2].scatter(t_up[pks_view], ac_norm[pks_view],
                    color='red', marker='v', s=40, zorder=5,
                    label=f'{len(pks)} peaks  |  HR ≈ {hr:.0f} bpm')
    axes[2].axhline(0, color='#aaaaaa', lw=0.8, ls='--')
    axes[2].set_ylim(-0.05, 1.25)
    axes[2].set_title('Normalised PPG (0–1)', fontsize=11, fontweight='bold')
    axes[2].set_ylabel('Amplitude (0–1)', fontsize=9)
    axes[2].set_xlabel('Time (s)', fontsize=10)
    axes[2].grid(True, color='#f0f0f0', lw=0.6)
    axes[2].spines['top'].set_visible(False)
    axes[2].spines['right'].set_visible(False)
    axes[2].legend(fontsize=9, loc='upper right')

    plt.savefig('ppg_out.png', dpi=150, bbox_inches='tight')
    print("Saved -> ppg_out.png")
    plt.show()


plot_ppg(CSV_FILE, channel=CHANNEL)
