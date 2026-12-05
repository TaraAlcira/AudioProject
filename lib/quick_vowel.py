"""
Quick one-vowel models for the demo's "Try your own voice" section.

The main FOLDS model needs 13 microphone + EGG recordings per speaker, which a visitor cannot
provide. These small models use only one sustained vowel (/a/, /i/ or /u/, normal pitch) from a
microphone, plus the visitor's sex and age.

Made robust for laptop and phone microphones:
  * Only measures that do not depend on microphone gain, distance or room colouring: Praat CPPS, HNR,
    jitter, shimmer and F0, and the eGeMAPS jitter/shimmer/HNR, pitch and loudness *variation*
    (stddevNorm) and harmonic differences (H1-H2, H1-A3). Absolute loudness, sound level, MFCCs,
    spectral slopes and formant amplitudes are left out: a different microphone shifts them and a
    healthy visitor then looks "disordered".
  * Logistic regression (smooth, less overconfident than trees), within-sex normalisation against
    healthy training speakers, age as an input (voice disorders are more common with age).
  * The decision threshold is set on healthy speakers (out-of-fold): "within the healthy range" below
    the 85th percentile of healthy scores, "borderline" up to the 95th, "signs of a voice disorder" above.
    The score is shown as a percentile among healthy speakers instead of an overconfident probability.

Trained on folds 1-4; scored once on the hold-out speakers (fold 0).
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META = ["session_id", "speaker_id", "sex", "age", "label", "fold", "utterance", "recording_type"]
VOWELS = {"a": "a_n", "i": "i_n", "u": "u_n"}   # vowel -> SVD task (normal pitch)
ROBUST = ["cpps", "hnr_mean", "jitter_local", "shimmer_local", "f0_mean",
          "F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "loudness_sma3_stddevNorm",
          "jitterLocal_sma3nz_amean", "jitterLocal_sma3nz_stddevNorm",
          "shimmerLocaldB_sma3nz_amean", "shimmerLocaldB_sma3nz_stddevNorm",
          "HNRdBACF_sma3nz_amean", "HNRdBACF_sma3nz_stddevNorm",
          "logRelF0-H1-H2_sma3nz_amean", "logRelF0-H1-A3_sma3nz_amean"]
BORDER, DISORDER = 0.85, 0.95     # percentiles of healthy out-of-fold scores


def mic_columns(rec):
    return [c for c in rec.columns if c not in META and "egg" not in c and c != "mic_egg_agreement"]


def _binary():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def _multi():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                          class_weight="balanced", random_state=0)


class VowelModel:
    def __init__(self, features_csv, task="a_n"):
        rec = features_csv if isinstance(features_csv, pd.DataFrame) else pd.read_csv(features_csv)
        self.task = task
        self.cols = [c for c in ROBUST if c in rec.columns]
        v = rec[rec.utterance == task]
        # one row per diagnostic episode (mean over its sessions)
        ep = v.groupby(["speaker_id", "label"], as_index=False).agg(
            {**{c: "mean" for c in self.cols}, "sex": "first", "age": "first", "fold": "first"})
        self.train, self.hold = ep[ep.fold != 0], ep[ep.fold == 0]
        self.healthy = self.train[self.train.label == "healthy"]
        self._fit_norm()
        Xtr, Xho = self._X(self.train), self._X(self.hold)
        ytr = (self.train.label != "healthy").astype(int)

        # threshold from healthy speakers' out-of-fold scores
        oof = cross_val_predict(_binary(), Xtr, ytr, groups=self.train.speaker_id, method="predict_proba",
                                cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))[:, 1]
        self.healthy_scores = np.sort(oof[ytr.values == 0])
        self.t_border, self.t_disorder = np.quantile(self.healthy_scores, [BORDER, DISORDER])
        self.binary = _binary().fit(Xtr, ytr)
        self.multi = _multi().fit(Xtr, self.train.label)

        # honest scores on speakers the model never saw
        yho = (self.hold.label != "healthy").astype(int).values
        p = self.binary.predict_proba(Xho)[:, 1]
        self.scores = {"auc": roc_auc_score(yho, p),
                       "healthy_ok": float((p[yho == 0] < self.t_border).mean()),     # specificity
                       "disorder_found": float((p[yho == 1] >= self.t_border).mean()),  # sensitivity
                       "uar6": balanced_accuracy_score(self.hold.label, self.multi.predict(Xho)),
                       "n_train": len(self.train), "n_hold": len(self.hold)}

    # within-sex normalisation against healthy training speakers (as in the main model)
    def _fit_norm(self):
        self.norm = {}
        for s in ("w", "m"):
            h = self.healthy[self.healthy.sex == s][self.cols]
            self.norm[s] = (h.median(), (h.quantile(.75) - h.quantile(.25)).replace(0, 1).fillna(1))

    def _X(self, df):
        out = []
        for s, g in df.groupby("sex"):
            med, iqr = self.norm[s]
            out.append(((g[self.cols] - med) / iqr).clip(-10, 10).assign(sex_m=int(s == "m"), age=g.age))
        return pd.concat(out).loc[df.index]

    def healthy_ref(self, sex, age, window=10, minimum=15):
        """Healthy training speakers of the same sex and similar age."""
        h = self.healthy[self.healthy.sex == sex]
        near = h[(h.age - age).abs() <= window]
        return near if len(near) >= minimum else h.loc[(h.age - age).abs().nsmallest(minimum).index]

    def features(self, wav_path, sex):
        from lib.features import egemaps, praat_tara
        f = egemaps(wav_path)
        p, _ = praat_tara(wav_path, sex, self.task, sustained=True)
        f.update(p)
        return {c: f.get(c, np.nan) for c in self.cols}

    def predict(self, wav_path, sex, age):
        """Returns a dict: zone ('healthy' | 'borderline' | 'disorder'), percentile among healthy
        speakers, closest disorder pattern, six-class probabilities and the measured features."""
        f = self.features(wav_path, sex)
        row = pd.DataFrame([{**f, "sex": sex, "age": float(age)}])
        X = self._X(row)
        p = float(self.binary.predict_proba(X)[0, 1])
        zone = "disorder" if p >= self.t_disorder else "borderline" if p >= self.t_border else "healthy"
        multi = dict(zip(self.multi.classes_, self.multi.predict_proba(X)[0]))
        dis = {k: v for k, v in multi.items() if k != "healthy"}
        return {"zone": zone, "score": p,
                "pct_healthy": float(np.searchsorted(self.healthy_scores, p) / len(self.healthy_scores)),
                "closest": max(dis, key=dis.get), "multi": multi, "features": f}


def train_all(features_csv):
    """One quick model per vowel, sharing one read of the feature table."""
    rec = pd.read_csv(features_csv)
    return {v: VowelModel(rec, t) for v, t in VOWELS.items() if (rec.utterance == t).any()}


def clean_recording(path, min_sec=1.0):
    """Mono, trimmed to the voiced part (frames above 10% of the loudest), 16-bit WAV.
    Returns (new_path, seconds) or (None, seconds) if too short."""
    sr, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if not len(x) or np.abs(x).max() == 0:
        return None, 0.0
    x = x / np.abs(x).max()
    hop = int(0.02 * sr)
    rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop, hop)])
    on = np.where(rms > 0.1 * rms.max())[0]
    if len(on):
        x = x[on[0] * hop:(on[-1] + 1) * hop]
    secs = len(x) / sr
    if secs < min_sec:
        return None, secs
    out = Path(tempfile.mkdtemp()) / "your_vowel.wav"
    wavfile.write(out, sr, (x * 0.9 * 32767).astype(np.int16))
    return str(out), secs
