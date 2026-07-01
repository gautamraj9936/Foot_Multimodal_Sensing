# Foot Multimodal Sensing

Feasibility / proof-of-concept study on **multimodal foot sensing (PPG + EDA + temperature)** toward future diabetic-foot (DFU) screening. Signals are acquired from the foot in healthy adults using wearable sensors, and processed with reproducible Python pipelines.

> **Scope:** healthy subjects only, right foot only. This work validates the *acquisition + processing pipeline* and reports a normative baseline. It is **not** a clinical DFU-detection study — DFU is motivation and future work only.

---

## Modalities & hardware

| Modality | Sensor | Notes |
|----------|--------|-------|
| PPG | ADI Study Watch (4 wavelengths: green / red / IR / blue), EmotiBit, PLUX | Green most pulsatile at foot; red/IR weak |
| EDA | PLUX (wet Ag/AgCl) *best*; EmotiBit; ADI Study Watch (BioZ) *worst* | Wet electrodes on medial arch preferred |
| Temperature | ADI Study Watch skin thermistor, EmotiBit | Used as a warm-foot go/no-go gate (~30 °C target) |
| Motion | ADI Study Watch ADXL accelerometer | (no true gyroscope on this device) |

---

## What's in this repo

```
CODES/
  ├─ data collection      # ADI Study Watch acquisition scripts
  ├─ ppg processing       # burst-average, channel pick, filtering, PI / cardiac-SNR
  ├─ eda processing       # clean / tonic (SCL) / phasic (SCR), pure-EDA gating
  └─ visualisation        # per-spot all-modality plots, male vs female comparison
```

---

## Key methods

**PPG**
- ADI burst-sampling handled by group-averaging repeated timestamps → true Fs, then upsample to 100 Hz.
- Channel auto-selection between the two photodiodes (S1 / S2) by signal std.
- Polarity correction via derivative skew (foot PPG can invert).
- Quality metrics: Perfusion Index (robust p95–p5 AC / mean-abs DC) and cardiac-SNR (Welch power fraction in 0.7–3.5 Hz).

**EDA**
- Bioimpedance / admittance → microsiemens (µS).
- Startup/garbage samples removed; only physiologically plausible EDA retained (pure-EDA gating).
- Low-pass clean → tonic (rolling-median SCL) → phasic (SCR), with a real-amplitude SCR threshold and a dead/flat-signal flag.

**Temperature**
- ADI Study Watch temperature stream (skin + compensated temperature, ~1 Hz).

---

## Reproducibility

All plotting scripts share a common time base (epoch-aligned) so PPG, EDA and temperature line up per foot spot. Raw and filtered signals are shown side by side. Figures are exported for publication and are re-plottable in OriginLab from exported column-paired data.

---

## Requirements

```
python >= 3.10
numpy pandas scipy matplotlib
adi_study_watch   # for ADI Study Watch acquisition
```

Install:

```bash
pip install numpy pandas scipy matplotlib adi_study_watch
```

---

## Status

Active research (IIT Hyderabad, MInDH Lab). Pilot data collection and pipeline validation in progress.

## Data & ethics

Subject recordings are **not** included in this repository. Only code is version-controlled. Any human data is handled under the relevant institutional ethics approval.

## License

Not yet licensed — all rights reserved pending publication. Please do not reuse without permission.
