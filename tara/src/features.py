"""
Extract acoustic features per recording: eGeMAPS (via openSMILE), a few
Praat measures openSMILE doesn't give us directly (CPPS in particular,
one of the stronger dysphonia markers), and electroglottograph (EGG)
contact-quotient features.

Run after download.py / cohort_counts.py have confirmed the cohort.
Reads audio and EGG straight from sbvoicedb's in-memory arrays
(Recording.nspdata, Recording.eggdata), no separate wav conversion step
needed. db.iter_recordings() defaults to full_file_paths=True, so
Recording.eggdata resolves without any extra config.

Usage:
    python -m src.features
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call
import opensmile
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from tqdm import tqdm

from src.config import PATHOLOGIES, RESULTS_DIR
from src.download import build_db

smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,
)

EGG_NAN = {
    "egg_cq_mean": np.nan,
    "egg_cq_stddev": np.nan,
    "egg_f0_mean": np.nan,
    "egg_period_cv": np.nan,
    "egg_n_cycles": 0,
    # -- added Oct 2026, see extract_egg_features() docstring -------------
    "egg_cq_perturbation": np.nan,
    "egg_period_perturbation": np.nan,
    "egg_cq_skew": np.nan,
    "egg_cq_kurtosis": np.nan,
    "egg_cq_p10p90": np.nan,
    "egg_cq_drift": np.nan,
    "egg_degg_ratio_mean": np.nan,
    "egg_degg_ratio_stddev": np.nan,
    "egg_closure_sharpness": np.nan,
}


def extract_egg_features(egg_raw: np.ndarray, fs: float) -> dict:
    """
    Contact quotient (CQ) and related glottal-cycle features from the EGG
    channel, via the dEGG peak-detection method (Rothenberg 1992; Howard
    1995's DECOM): glottal closure instants (GCIs) are the steepest
    positive-going edges of the EGG waveform (vocal folds snapping shut),
    glottal opening instants (GOIs) the steepest negative-going edges
    between consecutive GCIs. CQ per cycle = (GOI - GCI) / period, the
    fraction of each glottal cycle the folds spend in contact -- a more
    direct measure of glottal closure than any purely acoustic descriptor,
    which only infers it indirectly (e.g. via CPPS/HNR noise).

    EGG polarity isn't standardised across recording setups, so the
    signal is auto-corrected to the convention where the closed phase
    (which dominates at normal phonation) appears as the larger-amplitude
    phase, using the sign of the raw signal's skewness as the polarity
    cue (Henrich et al., 2004).

    Returns NaN-filled dict (see EGG_NAN) if the signal is missing, too
    short, or not periodic enough to extract reliable cycles from --
    this is expected for noisy or non-phonated EGG segments and should
    not crash the extraction run for every other recording.

    Extended with per-cycle measures beyond the mean and standard
    deviation: cycle-to-cycle perturbation of CQ and period (local
    instability, as opposed to the global spread egg_cq_stddev captures),
    the shape of the CQ distribution, and the dEGG closing-to-opening
    peak ratio as an index of how abruptly the folds close. The ratio is
    used rather than raw amplitude because EGG gain is not standardised
    across recordings. These are arithmetic over arrays the loop already
    builds, so they cost nothing next to reading the audio.

    Note: on this dataset the perturbation measures turned out to
    correlate with egg_cq_stddev at r > 0.95, because the per-cycle CQ
    series is noise-dominated rather than slowly drifting. They add
    little, and the feature clustering drops them as duplicates.

    """
    out = dict(EGG_NAN)
    try:
        if egg_raw is None:
            return out
        egg = np.asarray(egg_raw, dtype=np.float64).reshape(-1)
        if len(egg) < fs * 0.05:  # need at least ~50ms to find a handful of cycles
            return out

        egg = egg - np.mean(egg)
        if skew(egg) < 0:
            egg = -egg  # polarity correction, see docstring

        degg = np.diff(egg)
        min_period = int(fs / 500)  # cap F0 at 500 Hz
        max_period = int(fs / 60)   # floor F0 at 60 Hz
        if min_period < 1:
            return out

        gci_idx, _ = find_peaks(degg, distance=min_period, height=0.25 * degg.max())
        if len(gci_idx) < 5:  # need a handful of full cycles to trust the average
            return out

        egg_pp = float(np.ptp(egg))  # peak-to-peak, for gain normalisation

        cqs, periods, ratios, sharps = [], [], [], []
        for start, end in zip(gci_idx[:-1], gci_idx[1:]):
            period = end - start
            if not (min_period <= period <= max_period):
                continue
            goi_rel = int(np.argmin(degg[start:end]))
            if goi_rel <= 0:
                continue
            cqs.append(goi_rel / period)
            periods.append(period / fs)

            # dEGG peak at the GCI is the closing slope, the minimum at the
            # GOI is the opening slope. Their ratio is gain-invariant, so it
            # survives the lack of EGG calibration across recordings.
            closing = float(degg[start])
            opening = float(degg[start + goi_rel])
            if closing > 0 and opening < 0:
                ratios.append(closing / abs(opening))
                if egg_pp > 0:
                    sharps.append(closing / egg_pp * period)

        if len(cqs) < 4:
            return out

        cqs = np.array(cqs)
        periods = np.array(periods)
        out["egg_cq_mean"] = float(np.mean(cqs))
        out["egg_cq_stddev"] = float(np.std(cqs))
        out["egg_f0_mean"] = float(1.0 / np.mean(periods))
        out["egg_period_cv"] = float(np.std(periods) / np.mean(periods))
        out["egg_n_cycles"] = int(len(cqs))

        # -- local (cycle-to-cycle) instability, as opposed to global spread
        out["egg_cq_perturbation"] = float(
            np.mean(np.abs(np.diff(cqs))) / np.mean(cqs))
        out["egg_period_perturbation"] = float(
            np.mean(np.abs(np.diff(periods))) / np.mean(periods))

        # -- shape of the per-cycle CQ distribution
        out["egg_cq_skew"] = float(skew(cqs))
        out["egg_cq_kurtosis"] = float(kurtosis(cqs))
        out["egg_cq_p10p90"] = float(
            np.percentile(cqs, 90) - np.percentile(cqs, 10))

        # -- drift across the recording, as a fraction of the mean CQ
        idx = np.arange(len(cqs), dtype=np.float64)
        slope = float(np.polyfit(idx, cqs, 1)[0])
        out["egg_cq_drift"] = float(slope * len(cqs) / np.mean(cqs))

        # -- closure abruptness
        if len(ratios) >= 4:
            out["egg_degg_ratio_mean"] = float(np.mean(ratios))
            out["egg_degg_ratio_stddev"] = float(np.std(ratios))
        if len(sharps) >= 4:
            out["egg_closure_sharpness"] = float(np.mean(sharps))
    except Exception:
        return dict(EGG_NAN)
    return out


def extract_cpps(sound: parselmouth.Sound) -> float:
    """
    Smoothed cepstral peak prominence, via Praat's PowerCepstrogram.
    Not part of eGeMAPS but well supported in the dysphonia literature
    as a robustness-to-breathiness measure.
    """
    try:
        power_cepstrogram = call(sound, "To PowerCepstrogram", 60, 0.002, 5000, 50)
        cpps = call(
            power_cepstrogram,
            "Get CPPS",
            False,  # subtract tilt before fitting trend line
            0.01, 0.001,  # time/quefrency step
            60, 330,      # pitch floor/ceiling
            0.05, "Parabolic",
            0.001, 0.0, "Straight", "Robust",
        )
        return float(cpps)
    except Exception:
        return np.nan


def extract_praat_measures(sound: parselmouth.Sound) -> dict:
    """Jitter, shimmer, HNR, mean F0 and CPPS via Parselmouth."""
    try:
        pitch = call(sound, "To Pitch", 0.0, 75, 500)
        point_process = call(sound, "To PointProcess (periodic, cc)", 75, 500)

        mean_f0 = call(pitch, "Get mean", 0, 0, "Hertz")
        jitter_local = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer_local = call(
            [sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
        )
        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)
    except Exception:
        mean_f0 = jitter_local = shimmer_local = hnr = np.nan

    return {
        "f0_mean": mean_f0,
        "jitter_local": jitter_local,
        "shimmer_local": shimmer_local,
        "hnr_mean": hnr,
        "cpps": extract_cpps(sound),
    }


def extract_all(db=None, out_filename: str = "features.csv"):
    """
    :param db: an already-built SbVoiceDb instance. Defaults to the full
        build_db() cohort from config.py.
    :param out_filename: output CSV name under results/ -- pass a distinct
        name to avoid overwriting an existing run.
    """
    if db is None:
        db = build_db()  # default download_mode="lazy": downloads on first access below
    inv_map = {v: k for k, v in PATHOLOGIES.items()}

    print("[features] Calling db.iter_recordings() -- this is what triggers the "
          "actual zip downloads below (if they haven't finished already).", flush=True)
    # NOTE: iter_recordings() is a generator backed by a SQLAlchemy session that
    # only stays open while the generator is actively being consumed. Collecting
    # it into a list up front (list(db.iter_recordings())) drains the generator
    # immediately, closing that session before the loop below ever runs -- then
    # rec.session (a lazy-loaded relationship, unlike the plain columns) blows up
    # with DetachedInstanceError. Iterating the generator directly instead keeps
    # its session open for the whole loop.
    total = db.get_recording_count()
    print(f"[features] {total} recordings found -- starting feature extraction "
          f"now (downloads happen inline above if they haven't finished already).",
          flush=True)

    rows = []
    for rec in tqdm(db.iter_recordings(), desc="Extracting features", total=total):
        audio = rec.nspdata  # raw np.int16 array, roughly -32768..32767
        if audio is None or len(audio) == 0:
            continue
        # nspdata comes back shaped (n_samples, 1) for mono recordings, not a
        # flat 1D array. Both Parselmouth and openSMILE expect plain 1D mono
        # audio, and handed a (N, 1) array they silently misread the shape as
        # many near-zero-length "channels" instead of one real channel -- this,
        # not amplitude scaling, is what caused the all-NaN output (Parselmouth
        # threw a bizarre "minimum pitch must not be less than 150000 Hz" error,
        # and openSMILE logged "Segment too short, filling with NaN").
        audio = audio.reshape(-1)

        # Both Parselmouth and openSMILE's process_signal() expect audio on
        # the standard WAV float scale (-1.0 to 1.0), the same scale a wav
        # file reader would hand them. Passing the raw int16 magnitudes
        # directly makes every sample ~32768x too loud, which openSMILE
        # reads as implausible and silently drops to NaN ("Segment too
        # short, filling with NaN" -- seen in every extraction run so far),
        # and which breaks Praat's amplitude-threshold-based pitch/voicing
        # detection the same way, caught by the try/except below so it
        # also fails silently rather than raising.
        audio_norm = audio.astype(np.float64) / 32768.0

        sound = parselmouth.Sound(audio_norm, sampling_frequency=rec.rate)

        egemaps = (
            smile.process_signal(audio_norm.astype(np.float32), rec.rate)
            .reset_index(drop=True)
            .iloc[0]
            .to_dict()
        )
        praat_measures = extract_praat_measures(sound)

        egg_raw = rec.eggdata  # None if eggfile missing/not downloaded for this recording
        egg_measures = extract_egg_features(egg_raw, rec.rate)

        session = rec.session
        speaker = session.speaker
        pathology_names = [p.name for p in session.pathologies]
        label = inv_map.get(pathology_names[0], "healthy") if pathology_names else "healthy"

        rows.append(
            {
                "speaker_id": speaker.id,
                "sex": speaker.gender,
                "age": session.speaker_age,
                "label": label,
                "utterance": rec.utterance,
                "recording_type": "sentence" if rec.utterance == "phrase" else "vowel",
                **egemaps,
                **praat_measures,
                **egg_measures,
            }
        )

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / out_filename
    df.to_csv(out_path, index=False)
    print(f"{len(df)} recordings -> {out_path} ({len(df.columns)} columns)")
    return df


if __name__ == "__main__":
    extract_all()
