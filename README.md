# ECG Power-Line Interference Removal and Pan–Tompkins QRS Detection

A signal processing project that removes 50/60 Hz power-line interference from ECG signals and evaluates the impact on QRS detection using the Pan–Tompkins algorithm.

---

## Overview

ECG recordings are commonly contaminated by power-line interference at 50 or 60 Hz. This project implements and compares two filtering approaches — a fixed IIR notch filter and an FFT-based adaptive notch filter — then applies the Pan–Tompkins algorithm to detect R-peaks and evaluates detection performance against expert annotations.

**Dataset:** MIT-BIH Arrhythmia Database, Record 100 (MLII lead, 360 Hz sampling rate)

---

## Features

- MIT-BIH 212 binary format parser (no external WFDB dependency for signal reading)
- FFT-based power-line frequency estimation (auto-detects 50 Hz vs 60 Hz)
- Fixed IIR notch filter (Q = 30, zero-phase via `filtfilt`)
- FFT-based adaptive notch filter with overlapping 10-second segments
- Full Pan–Tompkins QRS detection pipeline (bandpass → derivative → squaring → MWI → thresholding)
- Scoring against expert annotations with configurable tolerance (±50 ms)
- Automated figure export (PNG + PDF)

---

## Results

| Method         | TP   | FP | FN | Se (%)  | PPV (%)  |
|----------------|------|----|----|---------|----------|
| Raw ECG        | 2273 | 0  | 1  | 99.96   | 100.00   |
| Fixed Notch    | 2273 | 0  | 1  | 99.96   | 100.00   |
| Adaptive Notch | 2273 | 0  | 1  | 99.96   | 100.00   |

- 60 Hz interference attenuated by **~20.9 dB**
- Adaptive filter estimated interference frequency stable at **60.0 Hz** across all segments

---

## Project Structure

```
├── p1.py            # Main script
├── 100.dat          # MIT-BIH Record 100 signal file (not included, see below)
├── 100.hea          # MIT-BIH Record 100 header file (not included, see below)
├── figures/         # Auto-generated output figures
└── Report.pdf       # Full project report (IEEE format)
```

---

## Getting Started

### 1. Download the dataset

Download Record 100 from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/):
- `100.dat`
- `100.hea`
- `100.atr` (annotations, required for scoring)

Place all three files in the same directory as `p1.py`.

### 2. Install dependencies

```bash
pip install numpy scipy matplotlib wfdb
```

### 3. Run

```bash
python p1.py
```

Figures will be saved to the `figures/` directory.

---

## Dependencies

| Library    | Purpose                        |
|------------|--------------------------------|
| numpy      | Numerical computation          |
| scipy      | IIR notch filter, FFT          |
| matplotlib | Plotting and figure export     |
| wfdb       | Reading annotation (.atr) file |

---

## Report

See [`Report.pdf`](./Report.pdf) for the full IEEE-format project report covering methodology, results, and discussion.

---

## Authors

- Nadeen Jaber
- Maria Massad
- Wafaa Shaheen

Department of Electrical Engineering, Birzeit University
