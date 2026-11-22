"""
Per-task detail features (block S): one call of measure() = one recording.

measure() only measures that recording: no healthy reference, no labels, no folds.
Normalisation against healthy speakers happens inside each training fold (step 5).

Returned features (per recording; step 4 prefixes them with the task):
  Praat  : f0_mean, f0_sd_st, f0_range_st, jitter_local/rap/ppq5, shimmer_local/apq3/apq11,
           hnr_db, cpps_praat, unvoiced_frac_pct, voice_breaks_n, voice_breaks_pct,
           f1_mean, f1_sd, f2_mean, f2_sd (formants: sustained vowels only)
  NumPy  : failed_f0_frac, periodicity_med, alpha_ratio_db, lh_ratio_db_mean, lh_ratio_db_sd,
           cpp_voiced_mean, cpp_voiced_sd, h1_h2_db (sustained /a/ only)
  EGG    : egg_f0_mean, egg_jitter_pct, egg_cq_mean, egg_cq_sd
Left out: egg_rise_frac, egg_periodicity_med, mic_egg_agreement (already in P) and the
bookkeeping counts duration_s, voiced_frames, egg_cycles (not voice measures).
Features that do not apply to a recording (formants on the sentence, H1-H2 outside /a/) are NaN.
"""
import re

import numpy as np
from scipy import signal
from scipy.io import wavfile

# Pitch search range per sex (Hz). Praat's manual recommends 75-300 (men) and
# 100-500 (women); the floor for men is lowered a bit for rough/creaky voices.
PITCH_RANGE = {"m": (60.0, 300.0), "w": (100.0, 500.0)}

# Wider ranges for the SVD pitch tasks: *_h = high, *_l = low, *_lhl = low-high-low glide.
PITCH_RANGE_TASK = {
    "h": {"m": (80.0, 600.0), "w": (150.0, 1000.0)},
    "l": {"m": (50.0, 250.0), "w": (75.0, 400.0)},
    "lhl": {"m": (50.0, 600.0), "w": (75.0, 1000.0)},
}


def pitch_range(sex, task=None):
    """Pitch floor/ceiling for a speaker's sex and the SVD task (e.g. 'a_h', 'i_lhl')."""
    if task and "_" in task:
        kind = task.split("_", 1)[1]
        if kind in PITCH_RANGE_TASK:
            return PITCH_RANGE_TASK[kind][sex]
    return PITCH_RANGE[sex]
MAX_FORMANT = {"m": 5000.0, "w": 5500.0}


# ----------------------------------------------------------------------------
# I/O and framing helpers
# ----------------------------------------------------------------------------
def load_wav(path):
    sr, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return sr, x


def trim_edges(x, sr, frac=0.10, min_sec=0.10):
    """Drop onset and offset of a sustained vowel (start/stop effects)."""
    cut = max(int(frac * len(x)), int(min_sec * sr))
    if len(x) - 2 * cut < int(0.3 * sr):          # too short to trim
        return x
    return x[cut:len(x) - cut]


def frames(x, sr, win=0.040, hop=0.010):
    n, h = int(win * sr), int(hop * sr)
    if len(x) < n:
        return np.empty((0, n)), n
    idx = np.arange(0, len(x) - n + 1, h)
    return np.stack([x[i:i + n] for i in idx]), n


def frame_periodicity(fr, sr, fmin, fmax):
    """Normalised autocorrelation peak (0..1) and its lag-based F0."""
    w = np.hanning(len(fr))
    y = (fr - fr.mean()) * w
    ac = np.correlate(y, y, "full")[len(y) - 1:]
    wac = np.correlate(w, w, "full")[len(w) - 1:]
    if ac[0] <= 0:
        return 0.0, np.nan
    ac = (ac / ac[0]) / (wac / wac[0] + 1e-12)
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(ac) - 1)
    k = lo + int(np.argmax(ac[lo:hi]))
    return float(np.clip(ac[k], 0, 1)), sr / k


def voicing_track(x, sr, sex, thr=0.45, task=None):
    """Per-frame periodicity, F0 and an 'energetic' mask (frames with sound)."""
    fmin, fmax = pitch_range(sex, task)
    F, n = frames(x, sr)
    if len(F) == 0:
        return F, np.array([]), np.array([]), np.array([], bool), np.array([], bool)
    rms = np.sqrt((F ** 2).mean(axis=1))
    energetic = rms > 0.1 * np.percentile(rms, 95)
    per, f0 = np.zeros(len(F)), np.full(len(F), np.nan)
    for i in np.where(energetic)[0]:
        per[i], f0[i] = frame_periodicity(F[i], sr, fmin, fmax)
    voiced = energetic & (per >= thr)
    return F, per, f0, energetic, voiced


# ----------------------------------------------------------------------------
# Praat (parselmouth) measures
# ----------------------------------------------------------------------------
def _num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def praat_features(path, sex, sustained, task=None):
    """Classic clinical measures. sustained=True for vowels (edges trimmed)."""
    import parselmouth
    from parselmouth.praat import call

    fmin, fmax = pitch_range(sex, task)
    snd = parselmouth.Sound(str(path))
    if sustained:
        d = snd.get_total_duration()
        cut = max(0.10 * d, 0.10)
        if d - 2 * cut >= 0.3:
            snd = snd.extract_part(from_time=cut, to_time=d - cut, preserve_times=False)

    out = {}
    errors = []

    def safe(name, fn):
        try:
            out[name] = _num(fn())
        except Exception as e:  # keep going, log the problem
            out[name] = np.nan
            errors.append(f"{name}: {e}")

    pitch = snd.to_pitch(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    f0v = f0[f0 > 0]
    out["f0_mean"] = float(np.mean(f0v)) if len(f0v) else np.nan
    out["f0_sd_st"] = float(np.std(12 * np.log2(f0v / np.median(f0v)))) if len(f0v) > 2 else np.nan
    out["f0_range_st"] = (float(12 * np.log2(np.percentile(f0v, 95) / np.percentile(f0v, 5)))
                          if len(f0v) > 10 else np.nan)

    pp = call(snd, "To PointProcess (periodic, cc)", fmin, fmax)
    safe("jitter_local", lambda: call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100)
    safe("jitter_rap", lambda: call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3) * 100)
    safe("jitter_ppq5", lambda: call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3) * 100)
    safe("shimmer_local", lambda: call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100)
    safe("shimmer_apq3", lambda: call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100)
    safe("shimmer_apq11", lambda: call([snd, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100)

    def hnr():
        h = call(snd, "To Harmonicity (cc)", 0.01, fmin, 0.1, 1.0)
        return call(h, "Get mean", 0, 0)
    safe("hnr_db", hnr)

    def cpps():
        pcg = call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50)
        # Argument list of "Get CPPS" differs between Praat versions; try both.
        try:
            return call(pcg, "Get CPPS", False, 0.01, 0.001, fmin, fmax, 0.05,
                        "Parabolic", 0.001, 0.05, "Exponential decay", "Robust")
        except Exception:
            return call(pcg, "Get CPPS", True, 0.02, 0.0005, fmin, fmax, 0.05,
                        "parabolic", 0.001, 0.05, "Straight", "Robust slow")
    safe("cpps_praat", cpps)

    # Voice report: voice breaks and unvoiced fraction
    try:
        rep = call([snd, pitch, pp], "Voice report", 0, 0, fmin, fmax, 1.3, 1.6, 0.03, 0.45)

        def grab(pattern):
            m = re.search(pattern, rep)
            return _num(m.group(1)) if m else np.nan
        out["unvoiced_frac_pct"] = grab(r"Fraction of locally unvoiced frames:\s*([\d.]+)")
        out["voice_breaks_n"] = grab(r"Number of voice breaks:\s*(\d+)")
        out["voice_breaks_pct"] = grab(r"Degree of voice breaks:\s*([\d.]+)")
    except Exception as e:
        out.update(unvoiced_frac_pct=np.nan, voice_breaks_n=np.nan, voice_breaks_pct=np.nan)
        errors.append(f"voice_report: {e}")

    if sustained:
        try:
            fm = call(snd, "To Formant (burg)", 0.0, 5, MAX_FORMANT[sex], 0.025, 50)
            for k in (1, 2):
                out[f"f{k}_mean"] = _num(call(fm, "Get mean", k, 0, 0, "hertz"))
                out[f"f{k}_sd"] = _num(call(fm, "Get standard deviation", k, 0, 0, "hertz"))
        except Exception as e:
            out.update(f1_mean=np.nan, f1_sd=np.nan, f2_mean=np.nan, f2_sd=np.nan)
            errors.append(f"formants: {e}")
    return out, errors


# ----------------------------------------------------------------------------
# NumPy spectral / cepstral measures (microphone)
# ----------------------------------------------------------------------------
def _band_energy(spec, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return spec[..., m].sum(axis=-1)


def frame_cpp(fr, sr, fmin, fmax):
    """Cepstral peak prominence (dB) of one frame (Hillenbrand-style)."""
    w = np.hanning(len(fr))
    nfft = int(2 ** np.ceil(np.log2(len(fr))))
    spec_db = 10 * np.log10(np.abs(np.fft.rfft((fr - fr.mean()) * w, nfft)) ** 2 + 1e-12)
    ceps_db = 10 * np.log10(np.abs(np.fft.irfft(spec_db, nfft)) ** 2 + 1e-12)
    q = np.arange(len(ceps_db)) / sr
    search = (q >= 1 / fmax) & (q <= 1 / fmin)
    if not search.any():
        return np.nan
    k = np.where(search)[0][np.argmax(ceps_db[search])]
    reg = (q >= 0.001) & (q <= min(0.025, q[len(q) // 2 - 1]))
    a, b = np.polyfit(q[reg], ceps_db[reg], 1)
    return float(ceps_db[k] - (a * q[k] + b))


def np_features(path, sex, sustained, task=None):
    sr, x = load_wav(path)
    if sustained:
        x = trim_edges(x, sr)
    fmin, fmax = pitch_range(sex, task)
    F, per, f0, energetic, voiced = voicing_track(x, sr, sex, task=task)
    out = {"duration_s": len(x) / sr,
           "voiced_frames": int(voiced.sum()),
           "failed_f0_frac": float(1 - voiced.sum() / max(energetic.sum(), 1)),
           "periodicity_med": float(np.median(per[energetic])) if energetic.any() else np.nan}
    if voiced.sum() < 3:
        return out

    Fv = F[voiced]
    w = np.hanning(F.shape[1])
    spec = np.abs(np.fft.rfft(Fv * w, axis=1)) ** 2
    freqs = np.fft.rfftfreq(F.shape[1], 1 / sr)

    # Spectral balance: alpha ratio (1-5 kHz vs 50 Hz-1 kHz) and low/high ratio at 4 kHz
    ltas = spec.mean(axis=0)
    out["alpha_ratio_db"] = float(10 * np.log10(_band_energy(ltas, freqs, 1000, 5000) /
                                                (_band_energy(ltas, freqs, 50, 1000) + 1e-12)))
    lh = 10 * np.log10(_band_energy(spec, freqs, 0, 4000) /
                       (_band_energy(spec, freqs, 4000, min(10000, sr / 2)) + 1e-12))
    out["lh_ratio_db_mean"] = float(np.mean(lh))
    out["lh_ratio_db_sd"] = float(np.std(lh))

    # Voiced-only CPP (task-independent, Murton et al. 2023 idea)
    cpp = np.array([frame_cpp(fr, sr, fmin, fmax) for fr in Fv])
    out["cpp_voiced_mean"] = float(np.nanmean(cpp))
    out["cpp_voiced_sd"] = float(np.nanstd(cpp))

    # H1-H2 (meaningful on /a/ only: F1 is high, so it does not boost H1/H2)
    if sustained and (task is None or task.startswith("a")):
        nfft = 8192
        h = []
        for fr, f in zip(Fv, f0[voiced]):
            s = 20 * np.log10(np.abs(np.fft.rfft((fr - fr.mean()) * w, nfft)) + 1e-12)
            fq = np.fft.rfftfreq(nfft, 1 / sr)
            h1 = s[(fq > 0.85 * f) & (fq < 1.15 * f)].max()
            h2 = s[(fq > 1.85 * f) & (fq < 2.15 * f)].max()
            h.append(h1 - h2)
        out["h1_h2_db"] = float(np.median(h))
    return out


# ----------------------------------------------------------------------------
# EGG measures (vocal-fold contact)
# ----------------------------------------------------------------------------
def egg_features(egg_path, mic_path, sex, sustained=True, task=None):
    """Contact quotient, closing speed, EGG jitter/periodicity, mic-EGG agreement."""
    sr, e = load_wav(egg_path)
    _, a = load_wav(mic_path)
    n = min(len(e), len(a))
    e, a = e[:n], a[:n]
    if sustained:
        e, a = trim_edges(e, sr), trim_edges(a, sr)
    fmin, fmax = pitch_range(sex, task)

    b, aa = signal.butter(2, [40, 3000], "band", fs=sr)
    ef = signal.filtfilt(b, aa, e)
    d = np.gradient(ef)
    if abs(d.min()) > abs(d.max()):          # make closing (steepest rise) positive
        ef, d = -ef, -d

    env = signal.filtfilt(*signal.butter(2, 30, fs=sr), np.abs(signal.hilbert(ef)))
    voiced = env > 0.15 * np.percentile(env, 99)
    pk, _ = signal.find_peaks(d, distance=int(sr / fmax))
    loc = signal.filtfilt(*signal.butter(2, 20, fs=sr), np.abs(d))
    pk = pk[voiced[pk] & (d[pk] > 2.0 * loc[pk])]

    T, CQ, RISE = [], [], []
    for s, t in zip(pk[:-1], pk[1:]):
        per = (t - s) / sr
        if not (1 / fmax < per < 1 / fmin) or not voiced[s:t].all():
            continue
        c = ef[s:t]
        lo, hi = c.min(), c.max()
        T.append(per)
        CQ.append(np.mean(c > lo + 0.25 * (hi - lo)))
        L = t - s
        seg = ef[max(s - L // 4, 0): s + L // 4]
        slo, shi = seg.min(), seg.max()
        i10, i90 = np.argmax(seg > slo + .1 * (shi - slo)), np.argmax(seg > slo + .9 * (shi - slo))
        if i90 > i10:
            RISE.append((i90 - i10) / L)
    T = np.array(T)
    out = {"egg_cycles": len(T)}
    if len(T) >= 5:
        ok = np.abs(np.log(T[1:] / T[:-1])) < 0.2
        out["egg_f0_mean"] = float(np.mean(1 / T))
        out["egg_jitter_pct"] = float(np.mean(np.abs(np.diff(T))[ok]) / np.mean(T) * 100) if ok.any() else np.nan
        out["egg_cq_mean"] = float(np.mean(CQ))
        out["egg_cq_sd"] = float(np.std(CQ))
        out["egg_rise_frac"] = float(np.median(RISE)) if RISE else np.nan

    # frame-wise periodicity of EGG vs microphone -> agreement / EGG quality flag
    Fa, _ = frames(a, sr)
    Fe, _ = frames(ef, sr)
    pa, pe = [], []
    rms = np.sqrt((Fa ** 2).mean(axis=1)) if len(Fa) else np.array([])
    for i in range(len(Fa)):
        if rms[i] < 0.3 * np.sqrt(np.mean(a ** 2)):
            continue
        ra, _ = frame_periodicity(Fa[i], sr, fmin, fmax)
        if ra < 0.45:
            continue
        pa.append(ra)
        pe.append(frame_periodicity(Fe[i], sr, fmin, fmax)[0])
    if pa:
        pa, pe = np.array(pa), np.array(pe)
        out["egg_periodicity_med"] = float(np.median(pe))
        out["mic_egg_agreement"] = float(np.mean(np.abs(pa - pe) < 0.1))
    return out


# ----------------------------------------------------------------------------
# Interface used by 03_features.py (--part detail)
# ----------------------------------------------------------------------------
PLACEHOLDER = False

IN_P = {"egg_rise_frac", "egg_periodicity_med", "mic_egg_agreement"}
BOOKKEEPING = {"duration_s", "voiced_frames", "egg_cycles"}
FEATURES = [
    "f0_mean", "f0_sd_st", "f0_range_st", "jitter_local", "jitter_rap", "jitter_ppq5",
    "shimmer_local", "shimmer_apq3", "shimmer_apq11", "hnr_db", "cpps_praat",
    "unvoiced_frac_pct", "voice_breaks_n", "voice_breaks_pct", "f1_mean", "f1_sd", "f2_mean", "f2_sd",
    "failed_f0_frac", "periodicity_med", "alpha_ratio_db", "lh_ratio_db_mean", "lh_ratio_db_sd",
    "cpp_voiced_mean", "cpp_voiced_sd", "h1_h2_db",
    "egg_f0_mean", "egg_jitter_pct", "egg_cq_mean", "egg_cq_sd",
]
LAST_ERRORS = []      # problems from the latest measure() call (step 3b can log them)


def measure(mic, egg, sex, task, sustained):
    """All per-task detail features for ONE recording -> {feature: value}.

    mic, egg : paths to the microphone and EGG WAV of this recording (egg may be None/missing)
    sex      : "m" or "w" (sets the pitch search range)
    task     : e.g. "a_n", "i_h", "u_lhl", "phrase"
    sustained: True for steady vowels (a/i/u at n, h, l): edges trimmed, formants measured
    """
    from pathlib import Path
    LAST_ERRORS.clear()
    out = {f: np.nan for f in FEATURES}
    try:
        praat, errs = praat_features(mic, sex, sustained, task)
        out.update(praat)
        LAST_ERRORS.extend(errs)
    except Exception as e:
        LAST_ERRORS.append(f"praat: {e}")
    try:
        out.update(np_features(mic, sex, sustained, task))
    except Exception as e:
        LAST_ERRORS.append(f"numpy: {e}")
    if egg is not None and Path(egg).exists():
        try:
            out.update(egg_features(egg, mic, sex, sustained, task))
        except Exception as e:
            LAST_ERRORS.append(f"egg: {e}")
    else:
        LAST_ERRORS.append("no EGG file")
    return {f: out[f] for f in FEATURES}
