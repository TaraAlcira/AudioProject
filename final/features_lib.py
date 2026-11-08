"""
Feature functions for one recording (microphone WAV + its EGG WAV).

  egemaps()     Tara  : 88 eGeMAPS v02 functionals (openSMILE), whole file
  praat_tara()  Tara  : f0_mean, jitter_local, shimmer_local, hnr_mean, cpps (Praat, fractions as Praat gives them)
  egg_all()     Tara  : egg_cq_mean, egg_cq_stddev, egg_f0_mean, egg_period_cv, egg_n_cycles
                Sheylle physiology: egg_rise_frac, egg_periodicity_med, mic_egg_agreement, egg_shape_irreg
                + the speaker's average normalised EGG cycle (for the physiology figure and the app)

Every function returns NaN values instead of raising, so one bad file never stops a run.
Sustained vowels (a/i/u at n, h, l) are trimmed by 10% at both ends for Praat and EGG
(onset/offset are unstable in everyone); eGeMAPS uses the whole file, as openSMILE intends.
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile

# Pitch search range per sex (Hz) and per SVD pitch task (_h high, _l low, _lhl glide)
PITCH_RANGE = {"m": (60.0, 300.0), "w": (100.0, 500.0)}
PITCH_RANGE_TASK = {"h": {"m": (80.0, 600.0), "w": (150.0, 1000.0)},
                    "l": {"m": (50.0, 250.0), "w": (75.0, 400.0)},
                    "lhl": {"m": (50.0, 600.0), "w": (75.0, 1000.0)}}
CQ_THRESHOLD = 0.25          # contact = above 25% of the cycle's EGG range
N_POINTS = 100               # samples per normalised EGG cycle


def pitch_range(sex, task=None):
    kind = task.split("_", 1)[1] if task and "_" in task else None
    return PITCH_RANGE_TASK[kind][sex] if kind in PITCH_RANGE_TASK else PITCH_RANGE[sex]


def load_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float64) / np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else x.astype(float)
    return sr, (x.mean(axis=1) if x.ndim > 1 else x)


def trim_edges(x, sr, frac=0.10, min_sec=0.10):
    cut = max(int(frac * len(x)), int(min_sec * sr))
    return x if len(x) - 2 * cut < int(0.3 * sr) else x[cut:len(x) - cut]


def frames(x, sr, win=0.040, hop=0.010):
    n, h = int(win * sr), int(hop * sr)
    if len(x) < n:
        return np.empty((0, n))
    return np.stack([x[i:i + n] for i in range(0, len(x) - n + 1, h)])


def frame_periodicity(fr, sr, fmin, fmax, return_f0=False):
    """Normalised autocorrelation peak (0..1); optionally also the F0 at that peak."""
    w = np.hanning(len(fr))
    y = (fr - fr.mean()) * w
    ac = np.correlate(y, y, "full")[len(y) - 1:]
    wac = np.correlate(w, w, "full")[len(w) - 1:]
    if ac[0] <= 0:
        return (0.0, np.nan) if return_f0 else 0.0
    ac = (ac / ac[0]) / (wac / wac[0] + 1e-12)
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(ac) - 1)
    seg = ac[lo:hi]
    k = int(np.argmax(seg))
    if return_f0:   # earliest local peak within 90% of the best one: avoids octave-down errors
        peaks, _ = signal.find_peaks(seg)
        good = peaks[seg[peaks] >= 0.9 * seg[k]]
        if len(good):
            k = int(good[0])
    r = float(np.clip(seg[k], 0, 1))
    return (r, sr / (lo + k)) if return_f0 else r


def _num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


# ----------------------------------------------------------------------------
# eGeMAPS (openSMILE)
# ----------------------------------------------------------------------------
_SMILE = None


def egemaps(path):
    global _SMILE
    import opensmile
    if _SMILE is None:
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    return _SMILE.process_file(str(path)).iloc[0].to_dict()


# ----------------------------------------------------------------------------
# Praat (parselmouth), Tara's column names and units
# ----------------------------------------------------------------------------
def praat_tara(path, sex, task, sustained):
    import parselmouth
    from parselmouth.praat import call
    fmin, fmax = pitch_range(sex, task)
    snd = parselmouth.Sound(str(path))
    if sustained:
        d = snd.get_total_duration()
        cut = max(0.10 * d, 0.10)
        if d - 2 * cut >= 0.3:
            snd = snd.extract_part(from_time=cut, to_time=d - cut, preserve_times=False)
    out, errors = {}, []

    def safe(name, fn):
        try:
            out[name] = _num(fn())
        except Exception as e:
            out[name] = np.nan
            errors.append(f"{name}: {e}")

    pitch = snd.to_pitch(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    out["f0_mean"] = float(f0[f0 > 0].mean()) if (f0 > 0).any() else np.nan
    pp = call(snd, "To PointProcess (periodic, cc)", fmin, fmax)
    safe("jitter_local", lambda: call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
    safe("shimmer_local", lambda: call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    safe("hnr_mean", lambda: call(call(snd, "To Harmonicity (cc)", 0.01, fmin, 0.1, 1.0), "Get mean", 0, 0))

    def cpps():
        pcg = call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50)
        try:     # argument list differs between Praat versions
            return call(pcg, "Get CPPS", False, 0.01, 0.001, fmin, fmax, 0.05,
                        "Parabolic", 0.001, 0.05, "Exponential decay", "Robust")
        except Exception:
            return call(pcg, "Get CPPS", True, 0.02, 0.0005, fmin, fmax, 0.05,
                        "parabolic", 0.001, 0.05, "Straight", "Robust slow")
    safe("cpps", cpps)
    return out, errors


# ----------------------------------------------------------------------------
# EGG: Tara's columns + Sheylle's physiology measures + average cycle
# ----------------------------------------------------------------------------
EGG_NAN = {k: np.nan for k in ["egg_cq_mean", "egg_cq_stddev", "egg_f0_mean", "egg_period_cv",
                               "egg_rise_frac", "egg_periodicity_med", "mic_egg_agreement",
                               "egg_shape_irreg"]}


def egg_all(egg_path, mic_path, sex, task, sustained):
    """Returns (features dict, average normalised cycle or None)."""
    sr, e = load_wav(egg_path)
    _, a = load_wav(mic_path)
    n = min(len(e), len(a))
    e, a = e[:n], a[:n]
    if sustained:
        e, a = trim_edges(e, sr), trim_edges(a, sr)
    fmin, fmax = pitch_range(sex, task)
    out = dict(EGG_NAN, egg_n_cycles=0)

    b, aa = signal.butter(2, [40, 3000], "band", fs=sr)
    ef = signal.filtfilt(b, aa, e)
    d = np.gradient(ef)
    if abs(d.min()) > abs(d.max()):          # closing (fast contact increase) = positive dEGG peak
        ef, d = -ef, -d
    env = signal.filtfilt(*signal.butter(2, 30, fs=sr), np.abs(signal.hilbert(ef)))
    voiced = env > 0.15 * np.percentile(env, 99)

    # local F0 of the EGG per 10 ms frame: used to reject split or merged cycles
    hop = int(0.010 * sr)
    Fe = frames(ef, sr)
    f0_track = np.full(len(Fe), np.nan)
    for i, fr in enumerate(Fe):
        r, f = frame_periodicity(fr, sr, fmin, fmax, return_f0=True)
        if r >= 0.7:                     # clearly periodic EGG frame
            f0_track[i] = f
    if np.isnan(f0_track).all():
        return out, None
    top = np.nanpercentile(f0_track, 95)
    pk, _ = signal.find_peaks(d, distance=max(1, int(0.6 * sr / top)))
    loc = signal.filtfilt(*signal.butter(2, 20, fs=sr), np.abs(d))
    pk = pk[voiced[pk] & (d[pk] > 2.0 * loc[pk])]

    grid = np.linspace(0, 1, N_POINTS, endpoint=False)
    T, CQ, RISE, CYC = [], [], [], []
    for s, t in zip(pk[:-1], pk[1:]):
        per = (t - s) / sr
        fi = min(int(s / hop), len(f0_track) - 1)
        expected = f0_track[fi]
        if (not (1 / fmax < per < 1 / fmin) or not voiced[s:t].all() or np.isnan(expected)
                or abs(np.log(per * expected)) > 0.2):     # cycle within 20% of the local period
            continue
        c = ef[s:t]
        lo, hi = c.min(), c.max()
        T.append(per)
        CQ.append(np.mean(c > lo + CQ_THRESHOLD * (hi - lo)))
        cn = (c - lo) / (hi - lo + 1e-12)
        CYC.append(np.interp(grid, np.linspace(0, 1, len(cn), endpoint=False), cn))
        L = t - s
        seg = ef[max(s - L // 4, 0): s + L // 4]
        slo, shi = seg.min(), seg.max()
        i10, i90 = np.argmax(seg > slo + .1 * (shi - slo)), np.argmax(seg > slo + .9 * (shi - slo))
        if i90 > i10:
            RISE.append((i90 - i10) / L)
    T = np.array(T)
    out["egg_n_cycles"] = len(T)
    mean_cycle = None
    if len(T) >= 5:
        out["egg_f0_mean"] = float(np.mean(1 / T))
        out["egg_period_cv"] = float(np.std(T) / np.mean(T))
        out["egg_cq_mean"] = float(np.mean(CQ))
        out["egg_cq_stddev"] = float(np.std(CQ))
        out["egg_rise_frac"] = float(np.median(RISE)) if RISE else np.nan
    if len(CYC) >= 10:
        C = np.array(CYC)
        med = np.median(C, axis=0)
        out["egg_shape_irreg"] = float(np.median(np.sqrt(((C - med) ** 2).mean(axis=1))))
        mean_cycle = med if sustained else None

    # frame-wise periodicity, EGG vs microphone (EGG quality / agreement)
    Fa = frames(a, sr)
    if len(Fa):
        rms = np.sqrt((Fa ** 2).mean(axis=1))
        pa, pe = [], []
        for i in np.where(rms >= 0.3 * np.sqrt(np.mean(a ** 2)))[0]:
            ra = frame_periodicity(Fa[i], sr, fmin, fmax)
            if ra >= 0.45:
                pa.append(ra)
                pe.append(frame_periodicity(Fe[i], sr, fmin, fmax))
        if pa:
            pa, pe = np.array(pa), np.array(pe)
            out["egg_periodicity_med"] = float(np.median(pe))
            out["mic_egg_agreement"] = float(np.mean(np.abs(pa - pe) < 0.1))
    return out, mean_cycle
