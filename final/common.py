"""
Shared pieces for the combined (Sheylle + Tara) analysis.

Column naming in final/outputs/dataset.csv:
    T__<col>   Tara: speaker-averaged eGeMAPS + Praat + EGG (her load_speaker_data "spk_")
    C__<col>   Tara: within-speaker pitch contrasts (her build_contrast_features "ctr_")
    S__<task>__<feature>   Sheylle: per-task Praat / spectral / EGG features (step 3)
    P__<col>   Sheylle: physiology measures (step 6: EGG shape irregularity, task consistency)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import f_classif

ROOT = Path(__file__).resolve().parent.parent          # repo root (final/ sits inside it)
OUT = Path(__file__).resolve().parent / "outputs"
SEED = 42
CORR_THRESHOLD = 0.9                                   # Tara's Spearman clustering cut

# Tara's English labels <-> Sheylle's German SVD labels
LABEL_EN = {"Rekurrensparese": "recurrent_laryngeal_paralysis", "Laryngitis": "laryngitis",
            "Funktionelle Dysphonie": "functional_dysphonia",
            "Hyperfunktionelle Dysphonie": "hyperfunctional_dysphonia",
            "Psychogene Dysphonie": "psychogenic_dysphonia", "healthy": "healthy"}
CLASSES = ["healthy", "recurrent_laryngeal_paralysis", "laryngitis", "hyperfunctional_dysphonia",
           "functional_dysphonia", "psychogenic_dysphonia"]
SHORT = {"healthy": "Healthy", "recurrent_laryngeal_paralysis": "Rec. paralysis",
         "laryngitis": "Laryngitis", "hyperfunctional_dysphonia": "Hyperfunct.",
         "functional_dysphonia": "Functional", "psychogenic_dysphonia": "Psychogenic"}
ORGANIC = {"recurrent_laryngeal_paralysis", "laryngitis"}

SOURCES = {"T": "Tara: eGeMAPS + Praat (speaker mean)", "C": "Tara: pitch contrasts",
           "S": "Sheylle: per-task features", "P": "Sheylle: physiology measures"}


# ----------------------------------------------------------------------------
# Physiological grouping of every feature (used for SHAP shares and the scorecard)
# Order matters: the first matching rule wins.
# ----------------------------------------------------------------------------
PHYS_GROUPS = [
    ("Not physiologically interpretable", r"mfcc|spectralflux"),
    ("Consistency across tasks", r"inconsistency|sentence_vowel_gap|^(range|up|down|glide_sd|cpps_cost_up|cq_shift_up)_cv$"),
    ("Cost of pitch change", r"_cost_"),
    ("Vocal-fold contact (EGG)", r"egg|cq_shift"),
    ("Loudness / effort", r"loudness|equivalentsoundlevel"),
    ("Formants / articulation", r"(^|_)f[123](frequency|bandwidth|amplitude|_mean|_sd)"),
    ("Perturbation (jitter/shimmer)", r"jitter|shimmer"),
    ("Noise / cepstral (HNR, CPP)", r"hnr|cpp|periodicity"),
    ("Spectral tilt (breathy/pressed)", r"alpha|hammarberg|slope|h1-h2|h1_h2|h1-a3|lh_ratio"),
    ("Pitch level & control", r"f0|semitone|range|(^|_)up_|down_|glide|updown"),
    ("Voicing / breaks", r"unvoiced|voice_breaks|failed_f0|voicedsegment|unvoicedsegment"),
]


def phys_group(col):
    name = col.split("__", 1)[1].lower() if "__" in col else col.lower()
    if col.startswith("S__"):
        name = col.split("__", 2)[2].lower()
    for g, pat in PHYS_GROUPS:
        if re.search(pat, name):
            return g
    return "Other"


def source_of(col):
    return col.split("__", 1)[0]


def pretty(col):
    src, rest = col.split("__", 1)
    if src == "S":
        task, f = rest.split("__", 1)
        return f"{f} [{task}] (S)"
    return f"{rest.replace('_sma3nz', '').replace('_sma3', '')} ({src})"


# ----------------------------------------------------------------------------
class SexNormaliser:
    """(x - healthy median) / healthy IQR per sex, fitted on the healthy TRAINING speakers."""

    def fit(self, X, sex):
        self.stats = {}
        for s in ("m", "w"):
            ref = X[sex == s]
            med = ref.median()
            iqr = (ref.quantile(.75) - ref.quantile(.25)).replace(0, np.nan)
            self.stats[s] = (med, iqr.fillna(ref.std()).replace(0, 1.0).fillna(1.0))
        return self

    def transform(self, X, sex):
        Z = X.copy()
        for s, (med, iqr) in self.stats.items():
            m = (sex == s).values
            Z.loc[m] = ((X.loc[m] - med) / iqr).clip(-10, 10)
        return Z


def cluster_representatives(Z, y, threshold=CORR_THRESHOLD):
    """Tara's reduction, now fitted on TRAINING data only: average-linkage clustering on
    |Spearman r|, cut at `threshold`; keep per cluster the feature with the highest ANOVA F."""
    Zf = Z.fillna(Z.median()).fillna(0)
    keep = Zf.columns[Zf.std() > 0]
    Zf = Zf[keep]
    corr = Zf.rank().corr().abs().fillna(0).values.copy()
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(1 - (corr + corr.T) / 2, 0, None)
    np.fill_diagonal(dist, 0)
    cid = fcluster(linkage(squareform(dist, checks=False), "average"), t=1 - threshold, criterion="distance")
    F, _ = f_classif(Zf.values, y)
    F = np.nan_to_num(F, nan=-1)
    reps = [keep[np.flatnonzero(cid == c)[np.argmax(F[cid == c])]] for c in np.unique(cid)]
    return list(reps), dict(zip(keep, cid))


# ----------------------------------------------------------------------------
# Models: LightGBM as in Tara's speaker_level_model.py; a stand-in when it is missing
# ----------------------------------------------------------------------------
try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:          # only for testing without lightgbm
    HAVE_LGB = False


def make_lgbm():
    if HAVE_LGB:
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                  class_weight="balanced", random_state=SEED, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=40, learning_rate=0.1, max_leaf_nodes=15,  # stand-in for testing only
                                          class_weight="balanced", random_state=SEED)


def make_logreg():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def shap_values(model, X):
    """Exact TreeSHAP from LightGBM (pred_contrib) -> array (n, n_classes, n_features).
    For a binary model the last axis is the log-odds of the second class (n, 1, n_features).
    Without lightgbm: linear SHAP of a logistic regression fitted to the same data (test only)."""
    n, F = X.shape
    if HAVE_LGB and hasattr(model, "booster_"):
        c = model.predict(X, pred_contrib=True)
        c = np.hstack([np.asarray(b.todense()) if hasattr(b, "todense") else b for b in c]) \
            if isinstance(c, list) else np.asarray(c)
        k = c.shape[1] // (F + 1)
        return c.reshape(n, k, F + 1)[:, :, :F]
    raise RuntimeError("lightgbm is needed for TreeSHAP")


def linear_shap(X, y):
    """Fallback used when lightgbm is missing: phi = coef * (x - mean) of a logistic regression."""
    lr = make_logreg().fit(X, y)
    Xt = lr[:-1].transform(X)
    coef = lr[-1].coef_
    return (Xt - Xt.mean(0))[:, None, :] * coef[None, :, :]


def cohens_d(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan, n1, n2
    sp = np.sqrt(((n1 - 1) * a.var() + (n2 - 1) * b.var()) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    return d, np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2))), n1, n2
