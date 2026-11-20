"""
Shared code for 05a_ablation.py, 05b_final_model.py and pairwise.py.

Columns in dataset.csv: T__ (Tara, speaker means), C__ (Tara, pitch contrasts), P__ (Sheylle, physiology),
S__ (Sheylle, per task; only after step 3b).
load_data() also adds R__<feature>__<task>: the raw per-task inputs for the consistency measures, so
FoldModel can recompute those from training speakers only.

Rewritten after the original common.py was lost; LightGBM settings follow Tara's speaker_level_model.py.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).absolute().parent))
from config import CONSISTENCY_FEATURES, CONSISTENCY_TASKS, OUT, SEED, phys_group  # noqa: E402,F401

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:
    HAVE_LGB = False

CLASSES = ["healthy", "recurrent_laryngeal_paralysis", "laryngitis",
           "hyperfunctional_dysphonia", "functional_dysphonia", "psychogenic_dysphonia"]
SHORT = {"healthy": "Healthy", "recurrent_laryngeal_paralysis": "Rec. paralysis",
         "laryngitis": "Laryngitis", "hyperfunctional_dysphonia": "Hyperfunct.",
         "functional_dysphonia": "Functional", "psychogenic_dysphonia": "Psychogenic"}
CONSISTENCY_OUT = ["P__inconsistency", "P__sentence_vowel_gap", "P__inconsistency_adj"]
PRAAT = {"f0_mean", "jitter_local", "shimmer_local", "hnr_mean", "cpps"}


def load_data(path=None, features_dir=None):
    df = pd.read_csv(path or OUT / "dataset" / "dataset.csv")
    rec = pd.read_csv(Path(features_dir or OUT / "features") / "features_recordings.csv")
    df = df.merge(consistency_inputs(rec), on=["speaker_id", "label"], how="left")
    cv = df[df.fold != 0].reset_index(drop=True)
    hold = df[df.fold == 0].reset_index(drop=True)
    return df, cv, hold


def feature_sets(cols):
    T = [c for c in cols if c.startswith("T__")]
    C = [c for c in cols if c.startswith("C__")]
    P = [c for c in cols if c.startswith("P__")]
    S = [c for c in cols if c.startswith("S__")]
    egemaps = [c for c in T if c[3:] not in PRAAT and "egg" not in c]
    sets = {"Tara eGeMAPS": egemaps, "T": T, "T+C": T + C, "T+P": T + P, "T+C+P": T + C + P, "P only": P}
    if S:
        sets.update({"S": S, "T+S": T + S, "T+P+S": T + P + S})
    return sets


def pretty(col):
    prefix, _, name = col.partition("__")
    name = re.sub(r"_sma3(nz)?", "", name).replace("_", " ")
    return f"{name} [{prefix}]"


class SexNormaliser:
    """(x - healthy median) / healthy IQR, per sex."""

    def fit(self, X, sex):
        self.stats = {}
        for s in ("w", "m"):
            x = X[(sex == s).values]
            iqr = (x.quantile(.75) - x.quantile(.25)).replace(0, np.nan)
            self.stats[s] = (x.median(), iqr.fillna(1.0))
        return self

    def transform(self, X, sex):
        Z = pd.DataFrame(np.nan, index=X.index, columns=X.columns, dtype=float)
        for s, (med, iqr) in self.stats.items():
            m = (sex == s).values
            Z.loc[m] = ((X[m] - med) / iqr).values
        return Z


def consistency_inputs(rec):
    tasks = [t for t in CONSISTENCY_TASKS if t in set(rec.utterance)]
    per = (rec[rec.utterance.isin(tasks)].groupby(["speaker_id", "label", "utterance"])
           [list(CONSISTENCY_FEATURES)].mean().unstack("utterance"))
    per.columns = [f"R__{f}__{t}" for f, t in per.columns]
    return per.reset_index()


class FoldConsistency:
    """Same maths as consistency() in 04_build_dataset.py, but the healthy reference and the
    severity regression only see the speakers it is fitted on."""

    def _R(self, df):
        cols = [c for c in df.columns if c.startswith("R__")]
        R = df[cols].astype(float).copy()
        R.columns = pd.MultiIndex.from_tuples([tuple(c.split("__")[1:]) for c in cols], names=["feat", "task"])
        return R

    def _z(self, df):
        R = self._R(df)
        Z = pd.DataFrame(np.nan, index=R.index, columns=R.columns, dtype=float)
        for s, (med, iqr) in self.ref.items():
            m = (df.sex == s).values
            Z.loc[m] = ((R[m] - med) / iqr).values
        for f, sign in CONSISTENCY_FEATURES.items():
            Z[f] = (sign * Z[f]).clip(-10, 10)
        return Z

    def _raw(self, df):
        Z = self._z(df)
        sd = pd.concat([Z[f].std(axis=1).where(Z[f].notna().sum(axis=1) >= 3) for f in CONSISTENCY_FEATURES],
                       axis=1)
        out = pd.DataFrame(index=df.index)
        out["P__inconsistency"] = sd.mean(axis=1)
        tasks = Z.columns.get_level_values("task")
        if "phrase" in set(tasks):
            out["P__sentence_vowel_gap"] = (Z.xs("phrase", axis=1, level="task").mean(axis=1)
                                            - Z.loc[:, tasks != "phrase"].mean(axis=1))
        return out, Z.mean(axis=1)

    def fit(self, df):
        R = self._R(df)
        h = (df.label == "healthy").values
        self.ref = {}
        for s in ("w", "m"):
            x = R[h & (df.sex == s).values]
            iqr = (x.quantile(.75) - x.quantile(.25)).replace(0, np.nan).fillna(1.0)
            self.ref[s] = (x.median(), iqr)

        out, level = self._raw(df)
        self.coef = {}
        for s in ("w", "m"):
            m = (df.sex == s).values & out.P__inconsistency.notna().values & level.notna().values
            self.coef[s] = np.polyfit(level[m], out.P__inconsistency[m], 1) if m.sum() > 10 else None
        return self

    def transform(self, df):
        out, level = self._raw(df)
        out["P__inconsistency_adj"] = np.nan
        for s, b in self.coef.items():
            m = (df.sex == s).values & out.P__inconsistency.notna().values & level.notna().values
            if b is not None:
                out.loc[m, "P__inconsistency_adj"] = out.P__inconsistency[m] - np.polyval(b, level[m])
        return out


def cluster_representatives(Z, labels, thr=0.9):
    """Cluster features with |Spearman| > thr, keep the one with the highest ANOVA F per cluster."""
    cols = list(Z.columns)
    if len(cols) < 2:
        return cols, [cols]
    corr = Z.corr(method="spearman").abs().fillna(0).values
    np.fill_diagonal(corr, 1.0)
    cl = fcluster(linkage(squareform(1 - corr, checks=False), "average"), t=1 - thr, criterion="distance")
    F = np.nan_to_num(f_classif(Z.fillna(0), labels)[0])

    keep, groups = set(), []
    for k in np.unique(cl):
        idx = np.where(cl == k)[0]
        keep.add(cols[idx[np.argmax(F[idx])]])
        groups.append([cols[i] for i in idx])
    return [c for c in cols if c in keep], groups


def make_lgbm():
    if HAVE_LGB:
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                  class_weight="balanced", random_state=SEED, n_jobs=1, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)


def make_logreg():
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


class FoldModel:
    """Consistency reference -> sex normalisation -> correlation reduction -> classifier(s),
    all fitted on the training speakers. Kept here, not in a script, so the pickled model loads in the app."""

    def __init__(self, cols, kinds=("lgbm",), add_age_sex=False, shuffle=None, seed=SEED):
        self.cols, self.kinds, self.add_age_sex = list(cols), tuple(kinds), add_age_sex
        self.shuffle, self.seed = list(shuffle or []), seed

    def _prep(self, df, fit):
        cons = [c for c in self.cols if c in CONSISTENCY_OUT]
        if cons:
            if not any(c.startswith("R__") for c in df.columns):
                raise ValueError("consistency features need the R__ columns, use common.load_data()")
            df = df.copy()
            if fit:
                self.cons = FoldConsistency().fit(df)
            df[cons] = self.cons.transform(df)[cons].values
        if self.shuffle:  # control set: same columns, rows permuted
            df = df.copy()
            idx = np.random.default_rng(self.seed + (0 if fit else 1)).permutation(len(df))
            df[self.shuffle] = df[self.shuffle].values[idx]
        return df

    def _design(self, Z, d):
        if self.add_age_sex:
            Z = Z.assign(age=d.age.values, sex_m=(d.sex == "m").astype(int).values)
        return Z

    def fit(self, df):
        d = self._prep(df, True)
        h = d[d.label == "healthy"]
        self.norm = SexNormaliser().fit(h[self.cols], h.sex)
        Z = self.norm.transform(d[self.cols], d.sex)
        self.features = cluster_representatives(Z, d.label)[0]
        X = self._design(Z[self.features], d)
        self.models = {k: (make_lgbm() if k == "lgbm" else make_logreg()).fit(X, d.label) for k in self.kinds}
        return self

    @property
    def model(self):
        return self.models[self.kinds[0]]

    def transform(self, df):
        d = self._prep(df, False)
        return self._design(self.norm.transform(d[self.cols], d.sex)[self.features], d)

    def predict(self, df, kind=None):
        return self.models[kind or self.kinds[0]].predict(self.transform(df))

    def predict_proba(self, df, kind=None):
        return self.models[kind or self.kinds[0]].predict_proba(self.transform(df))


class AgeSex:
    def __init__(self, kinds=("lgbm",)):
        self.kinds = tuple(kinds)

    def _X(self, df):
        return pd.DataFrame({"age": df.age.values, "sex_m": (df.sex == "m").astype(int).values})

    def fit(self, df):
        self.models = {k: (make_lgbm() if k == "lgbm" else make_logreg()).fit(self._X(df), df.label)
                       for k in self.kinds}
        self.features = ["age", "sex_m"]
        return self

    def predict(self, df, kind=None):
        return self.models[kind or self.kinds[0]].predict(self._X(df))


def make_splits(cv, repeats):
    """Repeated 5-fold CV, stratified on diagnosis x sex, grouped by speaker."""
    strat = cv.label + "_" + cv.sex
    out = []
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r)
        for k, (tr, te) in enumerate(sgkf.split(cv, strat, groups=cv.speaker_id)):
            out.append((r, k, tr, te))
    return out


def corrected_ttest(diff, n_train, n_test):
    """Nadeau & Bengio (2003). Repeated-CV folds overlap, so a plain t-test is far too confident.
    Returns mean, CI low, CI high, p."""
    d = np.asarray(diff, float)
    k = len(d)
    se = np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    if se == 0:
        return d.mean(), d.mean(), d.mean(), 1.0
    h = stats.t.ppf(.975, k - 1) * se
    p = 2 * stats.t.sf(abs(d.mean() / se), k - 1)
    return d.mean(), d.mean() - h, d.mean() + h, p


def holm(p):
    p = np.asarray(p, float)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(np.argsort(p)):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def bootstrap_uar_ci(y, p, n=2000, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    s = [balanced_accuracy_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(s, [2.5, 97.5])


def shap_values(model, Z):
    """TreeSHAP as (samples, classes, features), whichever layout the shap version returns."""
    import shap
    sv = shap.TreeExplainer(model).shap_values(Z)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=1)
    elif sv.ndim == 3 and sv.shape[1] == Z.shape[1]:
        sv = np.transpose(sv, (0, 2, 1))
    return sv


def linear_shap(Z, labels):
    """Fallback without lightgbm/shap: coefficient x standardised value."""
    pipe = make_logreg().fit(Z, labels)
    X = pipe[:-1].transform(Z)
    return X[:, None, :] * pipe[-1].coef_[None, :, :]
