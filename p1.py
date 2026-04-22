import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from pathlib import Path


# Figure style 
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "lines.linewidth": 1.5,
    "figure.dpi": 140
})

SAVE_FIGS = True
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

def save_fig(name: str):
    """Save current figure as PNG + PDF with tight layout."""
    if not SAVE_FIGS:
        return
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")


# =========================
# Helpers: Reading MIT-BIH 212 format + header parsing
# =========================
def read_mit212(dat_path: str, n_samples: int):
    """
    MIT-BIH 212 format: 2 channels, 12-bit signed, packed.
    Each 3 bytes -> 1 sample from channel 1 + 1 sample from channel 2.
    """
    b = np.fromfile(dat_path, dtype=np.uint8)
    n_frames = b.size // 3
    n = min(n_samples, n_frames)
    b = b[:n * 3].reshape(-1, 3)

    byte0 = b[:, 0].astype(np.int32)
    byte1 = b[:, 1].astype(np.int32)
    byte2 = b[:, 2].astype(np.int32)

    s1 = byte0 + ((byte1 & 0x0F) << 8)
    s2 = byte2 + ((byte1 & 0xF0) << 4)

    # sign extend 12-bit
    s1 = np.where(s1 >= 2048, s1 - 4096, s1)
    s2 = np.where(s2 >= 2048, s2 - 4096, s2)

    return np.vstack([s1, s2]).T  # shape (n, 2)


def parse_hea_signal_line(line: str):
    """
    Typical WFDB .hea signal line includes:
      <file> <fmt> <gain> <bitres> <zerovalue> ... <label>
    We need:
      gain (adu per mV), baseline/zerovalue, label.
    """
    parts = line.split()
    label = parts[-1]

    def safe_int(x):
        try:
            return int(x)
        except Exception:
            return None

    gain = safe_int(parts[2]) if len(parts) > 2 else None
    baseline = safe_int(parts[4]) if len(parts) > 4 else None

    if gain is None or baseline is None:
        raise ValueError(f"Could not parse gain/baseline from header line:\n{line}")

    return gain, baseline, label


# =========================
# FFT helpers
# =========================
def compute_fft_mag(x, fs):
    """FFT magnitude (Hanning window) for visualization."""
    x = x.astype(np.float64)
    x = x - x.mean()
    N = x.size
    w = np.hanning(N)
    X = np.fft.rfft(x * w)
    freqs = np.fft.rfftfreq(N, d=1 / fs)
    mag = np.abs(X)
    return freqs, mag


def detect_mains_frequency(freqs, mag):
    """Pick 50 vs 60 by comparing small bands, then refine in ±5 Hz around chosen mains."""
    band50 = (freqs >= 49) & (freqs <= 51)
    band60 = (freqs >= 59) & (freqs <= 61)
    peak50 = mag[band50].max() if np.any(band50) else 0.0
    peak60 = mag[band60].max() if np.any(band60) else 0.0

    target = 50.0 if peak50 >= peak60 else 60.0
    lo, hi = (45, 55) if target == 50.0 else (55, 65)
    mask = (freqs >= lo) & (freqs <= hi)
    f0 = float(freqs[mask][np.argmax(mag[mask])])
    return f0


def peak_near_center(freqs, mag, center, half_width=1.0):
    """Peak frequency + magnitude within [center-half_width, center+half_width]."""
    lo = center - half_width
    hi = center + half_width
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return np.nan, np.nan
    idx = np.argmax(mag[mask])
    return float(freqs[mask][idx]), float(mag[mask][idx])


def band_energy(freqs, mag, lo, hi):
    """Sum of magnitudes in a band (simple energy proxy)."""
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.sum(mag[mask]))


# =========================
# Report-ready plotting functions (Unique titles)
# =========================
def plot_segment(t, x, start_s, duration_s, fs, title, fig_name=None):
    start = int(start_s * fs)
    end = int((start_s + duration_s) * fs)
    plt.figure(figsize=(10, 3))
    plt.plot(t[start:end], x[start:end])
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    if fig_name:
        save_fig(fig_name)


def plot_time_compare(t, x1, x2, start_s, duration_s, fs,
                      title, labels=("Raw ECG", "Notch-filtered ECG"),
                      fig_name=None, legend_loc="upper right"):
    start = int(start_s * fs)
    end = int((start_s + duration_s) * fs)
    plt.figure(figsize=(10, 3))
    plt.plot(t[start:end], x1[start:end], label=labels[0])
    plt.plot(t[start:end], x2[start:end], label=labels[1])
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.legend(loc=legend_loc, frameon=True)
    if fig_name:
        save_fig(fig_name)


def plot_time_compare_three(t, x_raw, x_fixed, x_adapt,
                            start_s, duration_s, fs,
                            title, fig_name=None, legend_loc="upper right"):
    start = int(start_s * fs)
    end = int((start_s + duration_s) * fs)
    plt.figure(figsize=(10, 3))
    plt.plot(t[start:end], x_raw[start:end], label="Raw ECG")
    plt.plot(t[start:end], x_fixed[start:end], label="Fixed notch-filtered ECG")
    plt.plot(t[start:end], x_adapt[start:end], label="Adaptive notch-filtered ECG")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.legend(loc=legend_loc, frameon=True)
    if fig_name:
        save_fig(fig_name)


def plot_spectrum(freqs, mag, title, xlim=(0, 120), mark_50_60=True, fig_name=None):
    plt.figure(figsize=(10, 3))
    plt.plot(freqs, mag)
    plt.xlim(*xlim)
    if mark_50_60:
        plt.axvline(50, linestyle="--", linewidth=1)
        plt.axvline(60, linestyle="--", linewidth=1)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (a.u.)")
    plt.title(title)
    if fig_name:
        save_fig(fig_name)


def plot_spectrum_compare(freqs, mag1, mag2, title,
                          labels=("Raw ECG", "Notch-filtered ECG"),
                          xlim=(0, 120), fig_name=None, legend_loc="upper right"):
    plt.figure(figsize=(10, 3))
    plt.plot(freqs, mag1, label=labels[0])
    plt.plot(freqs, mag2, label=labels[1])
    plt.xlim(*xlim)
    plt.axvline(50, linestyle="--", linewidth=1)
    plt.axvline(60, linestyle="--", linewidth=1)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (a.u.)")
    plt.title(title)
    plt.legend(loc=legend_loc, frameon=True)
    if fig_name:
        save_fig(fig_name)


def plot_spectrum_three(freqs, mag_raw, mag_fixed, mag_adapt, title,
                        xlim=(0, 120), fig_name=None, legend_loc="upper right"):
    plt.figure(figsize=(10, 3))
    plt.plot(freqs, mag_raw, label="Raw ECG")
    plt.plot(freqs, mag_fixed, label="Fixed notch-filtered ECG")
    plt.plot(freqs, mag_adapt, label="Adaptive notch-filtered ECG")
    plt.xlim(*xlim)
    plt.axvline(50, linestyle="--", linewidth=1)
    plt.axvline(60, linestyle="--", linewidth=1)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (a.u.)")
    plt.title(title)
    plt.legend(loc=legend_loc, frameon=True)
    if fig_name:
        save_fig(fig_name)


def plot_rpeaks(t, ecg, r_locs, fs, start_s, duration_s, title, fig_name=None):
    start = int(start_s * fs)
    end = int((start_s + duration_s) * fs)
    plt.figure(figsize=(10, 3))
    plt.plot(t[start:end], ecg[start:end], label="ECG signal")
    mask = (r_locs >= start) & (r_locs < end)
    plt.scatter(t[r_locs[mask]], ecg[r_locs[mask]],
                marker="x", s=70, linewidths=2, label="Detected R-peaks")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.legend(loc="lower left", frameon=True)
    if fig_name:
        save_fig(fig_name)


# =========================
# Adaptive notch filtering (chunk-wise)
# =========================
def estimate_mains_frequency(chunk, fs):
    x = chunk.astype(np.float64)
    x -= x.mean()
    N = x.size
    w = np.hanning(N)
    X = np.fft.rfft(x * w)
    freqs = np.fft.rfftfreq(N, d=1 / fs)
    mag = np.abs(X)
    return detect_mains_frequency(freqs, mag)


def adaptive_notch_filter_chunkwise(x, fs, chunk_len_s=10.0, overlap_s=2.0, Q=30.0):
    x = x.astype(np.float64)
    N = x.size

    chunk_len = int(chunk_len_s * fs)
    overlap = int(overlap_s * fs)
    hop = chunk_len - overlap
    if hop <= 0:
        raise ValueError("overlap_s must be smaller than chunk_len_s")

    y = np.zeros_like(x)
    wsum = np.zeros_like(x)

    win = np.ones(chunk_len)
    if overlap > 0:
        fade = np.linspace(0.0, 1.0, overlap, endpoint=False)
        win[:overlap] = fade
        win[-overlap:] = fade[::-1]

    f0_list = []
    start = 0
    while start < N:
        end = min(start + chunk_len, N)
        chunk = x[start:end]

        if end - start < chunk_len:
            pad = chunk_len - (end - start)
            chunk = np.pad(chunk, (0, pad), mode="edge")

        f0 = estimate_mains_frequency(chunk, fs)
        f0_list.append(float(f0))

        b, a = signal.iirnotch(w0=f0, Q=Q, fs=fs)
        chunk_filt = signal.filtfilt(b, a, chunk)
        chunk_filt = chunk_filt[:(end - start)]

        w_local = win[:(end - start)]
        y[start:end] += chunk_filt * w_local
        wsum[start:end] += w_local

        start += hop

    nz = wsum > 1e-12
    y[nz] /= wsum[nz]
    return y, f0_list


# =========================
# Pan–Tompkins (simplified, robust)
# =========================
def bandpass_ecg(x, fs, low=5.0, high=15.0, order=3):
    b, a = signal.butter(order, [low, high], btype="bandpass", fs=fs)
    return signal.filtfilt(b, a, x.astype(np.float64))


def derivative_5pt(x, fs):
    y = np.zeros_like(x, dtype=np.float64)
    y[2:-2] = (fs / 8.0) * (-x[:-4] - 2 * x[1:-3] + 2 * x[3:-1] + x[4:])
    return y


def moving_window_integration(x, fs, win_ms=150.0):
    N = int(round((win_ms / 1000.0) * fs))
    N = max(N, 1)
    kernel = np.ones(N) / N
    return np.convolve(x, kernel, mode="same"), N


def pan_tompkins_detect_rpeaks(ecg, fs, bp_low=5.0, bp_high=15.0, mwi_ms=150.0, refractory_ms=200.0):
    bp = bandpass_ecg(ecg, fs, low=bp_low, high=bp_high, order=3)
    der = derivative_5pt(bp, fs)
    sq = der * der
    mwi, _ = moving_window_integration(sq, fs, win_ms=mwi_ms)

    refr = int(round((refractory_ms / 1000.0) * fs))
    peaks, _ = signal.find_peaks(mwi, distance=refr)

    init_len = int(2.0 * fs)
    init_peaks = peaks[peaks < init_len]
    if init_peaks.size > 0:
        init_vals = mwi[init_peaks]
        th_seed = np.percentile(init_vals, 70)
        SPKI = float(np.mean(init_vals[init_vals >= th_seed])) if np.any(init_vals >= th_seed) else float(np.max(init_vals))
        NPKI = float(np.mean(init_vals[init_vals < th_seed])) if np.any(init_vals < th_seed) else float(np.min(init_vals))
    else:
        SPKI = float(np.max(mwi[:init_len])) if init_len > 0 else 0.0
        NPKI = float(np.median(mwi[:init_len])) if init_len > 0 else 0.0

    r_locs = []
    search_radius = int(round(0.150 * fs))

    for p in peaks:
        peakI = float(mwi[p])
        TH1 = NPKI + 0.25 * (SPKI - NPKI)

        if peakI >= TH1:
            lo = max(0, p - search_radius)
            hi = min(len(bp), p + search_radius + 1)
            r_local = lo + int(np.argmax(np.abs(bp[lo:hi])))

            if len(r_locs) == 0 or (r_local - r_locs[-1]) > refr:
                r_locs.append(r_local)

            SPKI = 0.125 * peakI + 0.875 * SPKI
        else:
            NPKI = 0.125 * peakI + 0.875 * NPKI

    return np.array(r_locs, dtype=int)


def summarize_hr(r_locs, fs):
    if len(r_locs) < 2:
        return None
    rr = np.diff(r_locs) / fs
    return float(60.0 / np.median(rr))


# =========================
# Scoring vs annotations (WFDB)
# =========================
def match_peaks(ref_locs, test_locs, tol_samples):
    ref_locs = np.asarray(ref_locs, dtype=int)
    test_locs = np.asarray(test_locs, dtype=int)

    i = j = 0
    TP = 0
    while i < len(ref_locs) and j < len(test_locs):
        r = ref_locs[i]
        d = test_locs[j]
        if abs(d - r) <= tol_samples:
            TP += 1
            i += 1
            j += 1
        elif d < r - tol_samples:
            j += 1
        else:
            i += 1

    FP = len(test_locs) - TP
    FN = len(ref_locs) - TP
    return TP, FP, FN


def compute_metrics(TP, FP, FN):
    Se = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    PPV = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    return Se, PPV


# =========================
# MAIN
# =========================
base = Path(".")
hea_path = base / "100.hea"
dat_path = base / "100.dat"

hea_lines = hea_path.read_text().strip().splitlines()
first = hea_lines[0].split()
record = first[0]
nsig = int(first[1])
fs = int(float(first[2]))
n_samples = int(first[3])

siginfo = []
for line in hea_lines[1:1 + nsig]:
    gain, baseline, label = parse_hea_signal_line(line)
    siginfo.append((gain, baseline, label))

print("Record:", record)
print("fs:", fs, "Hz")
print("Signals:", [s[2] for s in siginfo])

raw_adu = read_mit212(str(dat_path), n_samples)

(g1, b1, lab1) = siginfo[0]
(g2, b2, lab2) = siginfo[1]

sig_mV = np.empty_like(raw_adu, dtype=np.float64)
sig_mV[:, 0] = (raw_adu[:, 0] - b1) / g1
sig_mV[:, 1] = (raw_adu[:, 1] - b2) / g2

ecg_raw = sig_mV[:, 0].astype(np.float64)  # MLII
t = np.arange(ecg_raw.size) / fs

# Raw time plots
plot_segment(t, ecg_raw, 0, 5, fs,
             title="Raw ECG Signal (MLII Lead) — First 5 seconds",
             fig_name="01_raw_time_first_5s")
plot_segment(t, ecg_raw, 60, 15, fs,
             title="Raw ECG Signal (MLII Lead) — 15-second segment starting at 60 s",
             fig_name="02_raw_time_15s_from_60s")
plt.show()

# FFT window (10s starting at 60s)
start_s = 60
duration_s = 10
start = int(start_s * fs)
end = int((start_s + duration_s) * fs)
freqs_raw, mag_raw = compute_fft_mag(ecg_raw[start:end], fs)

plot_spectrum(freqs_raw, mag_raw,
              title="Frequency Spectrum of Raw ECG (MLII) — 10-second window",
              fig_name="03_raw_fft_10s_window")
plt.show()

# Mains detection
f0_detected = detect_mains_frequency(freqs_raw, mag_raw)
print(f"Estimated power-line interference frequency: {f0_detected:.1f} Hz")

# Fixed notch filter
Q = 30.0
b, a = signal.iirnotch(w0=f0_detected, Q=Q, fs=fs)
ecg_notched = signal.filtfilt(b, a, ecg_raw)

plot_time_compare(t, ecg_raw, ecg_notched, 0, 5, fs,
                  title="Time-Domain ECG Before and After Notch Filtering — First 5 seconds",
                  fig_name="04_time_raw_vs_notch_first_5s")
plot_time_compare(t, ecg_raw, ecg_notched, 60, 15, fs,
                  title="Time-Domain ECG Before and After Notch Filtering — 15-second segment starting at 60 s",
                  fig_name="05_time_raw_vs_notch_15s_from_60s")
plt.show()

freqs_flt, mag_flt = compute_fft_mag(ecg_notched[start:end], fs)
plot_spectrum_compare(freqs_raw, mag_raw, mag_flt,
                      title="Frequency Spectrum Before and After Notch Filtering — 10-second window",
                      fig_name="06_fft_raw_vs_notch_10s_window")
plt.show()

# Numeric mains attenuation check
center = float(f0_detected)
f_raw_p, a_raw_p = peak_near_center(freqs_raw, mag_raw, center=center, half_width=1.0)
f_flt_p, a_flt_p = peak_near_center(freqs_flt, mag_flt, center=center, half_width=1.0)
E_raw = band_energy(freqs_raw, mag_raw, lo=center - 5, hi=center + 5)
E_flt = band_energy(freqs_flt, mag_flt, lo=center - 5, hi=center + 5)

eps = 1e-12
peak_red_db = 20 * np.log10((a_flt_p + eps) / (a_raw_p + eps))
band_red_db = 20 * np.log10((E_flt + eps) / (E_raw + eps))

print(f"\nMains check centered at {center:.1f} Hz")
print(f"Peak near mains (raw):      {f_raw_p:.2f} Hz, magnitude={a_raw_p:.3f}")
print(f"Peak near mains (filtered): {f_flt_p:.2f} Hz, magnitude={a_flt_p:.3f}")
print(f"Peak reduction: {peak_red_db:.2f} dB (negative = reduced)")
print(f"Band energy ±5Hz reduction: {band_red_db:.2f} dB (negative = reduced)")

# Adaptive notch
ecg_adaptive, f0_track = adaptive_notch_filter_chunkwise(ecg_raw, fs, chunk_len_s=10.0, overlap_s=2.0, Q=30.0)
print("\nAdaptive notch frequency estimates (first 10 chunks):")
print([round(f, 2) for f in f0_track[:10]])
print("Average estimated mains:", round(float(np.mean(f0_track)), 2), "Hz")

plot_time_compare_three(t, ecg_raw, ecg_notched, ecg_adaptive, 60, 5, fs,
                        title="Time-Domain Comparison of ECG Filtering Methods — 5-second segment",
                        fig_name="07_time_raw_vs_fixed_vs_adapt_5s_segment")
plt.show()

_, mag_fixed = compute_fft_mag(ecg_notched[start:end], fs)
_, mag_adapt = compute_fft_mag(ecg_adaptive[start:end], fs)
plot_spectrum_three(freqs_raw, mag_raw, mag_fixed, mag_adapt,
                    title="Frequency-Domain Comparison of ECG Filtering Methods — 10-second window",
                    fig_name="08_fft_raw_vs_fixed_vs_adapt_10s_window")
plt.show()

# Pan–Tompkins R-peaks
r_raw = pan_tompkins_detect_rpeaks(ecg_raw, fs)
r_fixed = pan_tompkins_detect_rpeaks(ecg_notched, fs)
r_adapt = pan_tompkins_detect_rpeaks(ecg_adaptive, fs)

hr_raw = summarize_hr(r_raw, fs)
hr_fixed = summarize_hr(r_fixed, fs)
hr_adapt = summarize_hr(r_adapt, fs)

print("\nPan–Tompkins R-peak counts")
print("Raw:      ", len(r_raw),   "peaks | HR ≈", None if hr_raw is None else round(hr_raw, 1),   "bpm")
print("Notch:    ", len(r_fixed), "peaks | HR ≈", None if hr_fixed is None else round(hr_fixed, 1), "bpm")
print("Adaptive: ", len(r_adapt), "peaks | HR ≈", None if hr_adapt is None else round(hr_adapt, 1), "bpm")

plot_rpeaks(t, ecg_raw, r_raw, fs, 60, 10,
            title="R-Peak Detection Using the Pan–Tompkins Algorithm — Raw ECG",
            fig_name="09_rpeaks_raw")
plot_rpeaks(t, ecg_notched, r_fixed, fs, 60, 10,
            title="R-Peak Detection Using the Pan–Tompkins Algorithm — Notch-Filtered ECG",
            fig_name="10_rpeaks_notch_filtered")
plot_rpeaks(t, ecg_adaptive, r_adapt, fs, 60, 10,
            title="R-Peak Detection Using the Pan–Tompkins Algorithm — Adaptive Notch-Filtered ECG",
            fig_name="11_rpeaks_adaptive")
plt.show()

# Scoring vs annotations
import wfdb
ann = wfdb.rdann("100", "atr")
ref_r = ann.sample

tol_ms = 50
tol = int(round((tol_ms / 1000.0) * fs))
print(f"\nScoring vs annotations with tolerance ±{tol_ms} ms (±{tol} samples)")

def score_and_print(name, detected):
    TP, FP, FN = match_peaks(ref_r, detected, tol_samples=tol)
    Se, PPV = compute_metrics(TP, FP, FN)
    print(f"{name:<10} TP={TP:<5} FP={FP:<5} FN={FN:<5}  Se={Se*100:6.2f}%  +P={PPV*100:6.2f}%")

score_and_print("Raw", r_raw)
score_and_print("Notch", r_fixed)
score_and_print("Adaptive", r_adapt)

print("\nFigures saved to:", FIG_DIR.resolve() if SAVE_FIGS else "(saving disabled)")
