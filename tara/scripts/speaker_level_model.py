"""
Episode-level model with within-speaker pitch contrasts.

train_model.py treats every recording as an independent row of static
summary statistics. That cannot express a within-speaker contrast: how
far a speaker can shift pitch before the voice destabilises is a
relation between their recordings, not a property of any one of them.

That mattered. Adding the nine pitch-varied vowel recordings tripled the
dataset and changed pairwise AUC by a median of -0.002, because the
extra conditions entered as extra rows rather than as information.
Re-expressing the same recordings as contrasts lifted the two hardest
pairs by 0.054 and 0.101 AUC, while adding nothing to pairs that were
already separable.

Unit of analysis is the diagnostic episode, not the speaker: 17 speakers
appear under two diagnoses from separate sessions, and averaging those
together would merge a healthy voice with a pathological one. CV still
groups by speaker so no one spans a train/test split.

train_model.py is left intact so the recording-level result stays
reproducible and the two can be reported side by side.

Usage:
    python scripts/speaker_level_model.py
"""

import json
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import RESULTS_DIR
from train_model import (  # reuse the exact reduction used at recording level
    CORR_THRESHOLD,
    LABEL_DISPLAY,
    LABEL_ORDER,
    cluster_correlated_features,
    select_cluster_representatives,
)

warnings.filterwarnings("ignore")

FEATURES_CSV = RESULTS_DIR / "features_subset1.csv"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
N_REPEATS = 10
N_REPEATS_PAIRWISE = 5
RANDOM_STATE = 42

NON_FEATURE_COLS = {"speaker_id", "sex", "age", "label", "utterance", "recording_type"}
# unit of analysis: one row per diagnostic episode, see load_speaker_data()
KEY = ["speaker_id", "label"]

VOWELS = ["a", "i", "u"]
F0 = "F0semitoneFrom27.5Hz_sma3nz_amean"
F0SD = "F0semitoneFrom27.5Hz_sma3nz_stddevNorm"
F0RANGE = "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# -- feature construction ------------------------------------------------

def build_contrast_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within-speaker contrasts across SVD's pitch conditions.

    Every feature here answers "what happens to this voice when it is
    pushed", which is the construct the static per-recording features
    cannot hold. Three families:

      F0 control     -- how much range the speaker produced on command
                        (range/up/down/asymmetry) and how stable the
                        glide was (glide_sd, glide_range).
      Cost of change -- how far voice quality degrades at the extremes
                        (cpps_cost, jit_cost, hnr_cost, sd_cost).
      Laryngeal      -- how vocal-fold contact shifts with pitch
                        (cq_shift_up/dn), straight off the EGG channel.

    _MEAN pools a contrast over /a/ /i/ /u/; _CV captures whether the
    speaker behaves consistently across vowels or only struggles on some.
    """
    def wide(col):
        return df.pivot_table(index=KEY, columns="utterance",
                              values=col, aggfunc="mean")

    w_f0, w_f0sd, w_f0rng = wide(F0), wide(F0SD), wide(F0RANGE)
    w_cq, w_cpps = wide("egg_cq_mean"), wide("cpps")
    w_jit, w_hnr = wide("jitter_local"), wide("hnr_mean")

    out = {}
    for v in VOWELS:
        n, h, l, g = f"{v}_n", f"{v}_h", f"{v}_l", f"{v}_lhl"
        get = lambda t, w: w[t] if t in w.columns else pd.Series(np.nan, index=w.index)

        out[f"range_{v}"] = get(h, w_f0) - get(l, w_f0)
        out[f"up_{v}"] = get(h, w_f0) - get(n, w_f0)
        out[f"down_{v}"] = get(n, w_f0) - get(l, w_f0)
        out[f"updown_asym_{v}"] = out[f"up_{v}"] - out[f"down_{v}"]
        out[f"glide_sd_{v}"] = get(g, w_f0sd)
        out[f"glide_range_{v}"] = get(g, w_f0rng)
        out[f"cpps_cost_up_{v}"] = get(n, w_cpps) - get(h, w_cpps)
        out[f"jit_cost_up_{v}"] = get(h, w_jit) - get(n, w_jit)
        out[f"hnr_cost_up_{v}"] = get(n, w_hnr) - get(h, w_hnr)
        out[f"cq_shift_up_{v}"] = get(h, w_cq) - get(n, w_cq)
        out[f"cq_shift_dn_{v}"] = get(l, w_cq) - get(n, w_cq)
        out[f"sd_cost_up_{v}"] = get(h, w_f0sd) - get(n, w_f0sd)
        out[f"sd_cost_dn_{v}"] = get(l, w_f0sd) - get(n, w_f0sd)

    X = pd.DataFrame(out)
    for stem in ["range", "up", "down", "glide_sd", "cpps_cost_up", "cq_shift_up"]:
        cols = [f"{stem}_{v}" for v in VOWELS]
        X[f"{stem}_MEAN"] = X[cols].mean(axis=1)
        X[f"{stem}_CV"] = X[cols].std(axis=1) / (X[cols].mean(axis=1).abs() + 1e-6)
    return X


def load_speaker_data():
    """
    One row per DIAGNOSTIC EPISODE, that is per (speaker, diagnosis), not per
    speaker.

    SVD is partly longitudinal. 17 speakers in this cohort appear under two
    different diagnoses because they were recorded at different points in
    time, for instance speaker 120 (woman, 48) contributes 13 healthy
    recordings and 26 hyperfunctional ones from separate sessions. Keying on
    speaker_id alone and taking the first label would average a healthy voice
    together with a pathological voice into a single feature vector and then
    attach one arbitrary label to it, which corrupts both the features and the
    target for those speakers.

    Keying on (speaker_id, label) keeps each diagnostic state separate.
    Speaker identity is still returned as `groups` so that cross-validation
    uses StratifiedGroupKFold and no speaker is ever split across train and
    test, which would otherwise reintroduce leakage through exactly these 17.
    """
    df = pd.read_csv(FEATURES_CSV)
    present = [l for l in LABEL_ORDER if l in df["label"].unique()]

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in NON_FEATURE_COLS]
    static = df.groupby(KEY)[num_cols].mean().add_prefix("spk_")
    contrast = build_contrast_features(df).add_prefix("ctr_")

    meta = df.groupby(KEY).agg(sex=("sex", "first"), age=("age", "first"),
                               n_rec=("utterance", "size"))
    X = static.join(contrast, how="left").loc[meta.index]
    labels = meta.index.get_level_values("label")
    groups = meta.index.get_level_values("speaker_id").to_numpy()
    y_lab = pd.Categorical(labels, categories=present, ordered=True)

    n_multi = int(pd.Series(groups).duplicated().sum())
    log(f"  {len(X)} diagnostic episodes from {len(set(groups))} speakers "
        f"({n_multi} speaker(s) contribute more than one episode)")
    log(f"  {len(present)} classes, {X.shape[1]} raw features "
        f"({static.shape[1]} session-averaged static + {contrast.shape[1]} contrast)")
    return X, pd.Series(y_lab.codes, index=X.index), meta, present, groups


# -- models --------------------------------------------------------------

def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              class_weight="balanced", verbose=-1,
                              random_state=RANDOM_STATE)


def logreg():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=3000,
                                                class_weight="balanced"))])


def repeated_cv(build, X, y, groups, n_repeats, label, present):
    uars, all_oof = [], []
    for rep in range(n_repeats):
        skf = StratifiedGroupKFold(N_FOLDS, shuffle=True,
                                   random_state=RANDOM_STATE + rep)
        oof = np.full(len(y), -1)
        for tr, te in skf.split(X, y, groups=groups):
            m = build()
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[te] = m.predict(X.iloc[te])
        assert (oof >= 0).all(), "every episode should get exactly one prediction"
        u = recall_score(y, oof, average="macro")
        uars.append(u)
        all_oof.append(oof)
        log(f"  [{label}] repeat {rep+1}/{n_repeats}: UAR = {u:.3f}")
    log(f"[{label}] UAR across {n_repeats} repeats: "
        f"{np.mean(uars):.3f} (std {np.std(uars):.3f})")
    recalls = {}
    for i, name in enumerate(present):
        per = [recall_score(y, o, average=None, labels=range(len(present)))[i]
               for o in all_oof]
        recalls[name] = (float(np.mean(per)), float(np.std(per)))
        log(f"  recall[{name}] = {np.mean(per):.3f} (std {np.std(per):.3f})")
    return float(np.mean(uars)), float(np.std(uars)), recalls, all_oof[0]


def pairwise_matrix(X, y, groups, present, meta, tag="", zscore_sex=False):
    """All 15 diagnosis pairs: binary AUC + the contrast/static features
    SHAP says drive each one."""
    Xp = X.copy()
    if zscore_sex:
        for s in meta["sex"].unique():
            idx = meta.index[meta["sex"] == s]
            sub = Xp.loc[idx]
            Xp.loc[idx] = (sub - sub.mean()) / (sub.std() + 1e-9)

    rows = []
    for ia, ib in combinations(range(len(present)), 2):
        a, b = present[ia], present[ib]
        m = y.isin([ia, ib])
        Xb, yb = Xp.loc[m.values], (y[m] == ia).astype(int)
        gb = groups[m.values]
        aucs = []
        for rep in range(N_REPEATS_PAIRWISE):
            skf = StratifiedGroupKFold(N_FOLDS, shuffle=True,
                                       random_state=RANDOM_STATE + rep)
            oof = np.full(len(yb), np.nan)
            for tr, te in skf.split(Xb, yb, groups=gb):
                clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                         num_leaves=15, class_weight="balanced",
                                         verbose=-1, random_state=RANDOM_STATE + rep)
                clf.fit(Xb.iloc[tr], yb.iloc[tr])
                oof[te] = clf.predict_proba(Xb.iloc[te])[:, 1]
            aucs.append(roc_auc_score(yb, oof))

        final = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                   num_leaves=15, class_weight="balanced",
                                   verbose=-1, random_state=RANDOM_STATE)
        final.fit(Xb, yb)
        sv = shap.TreeExplainer(final).shap_values(Xb)
        if isinstance(sv, list):
            sv = sv[1]
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        imp = pd.Series(np.abs(sv).mean(axis=0), index=Xb.columns)
        top = "; ".join(f"{f} ({v:.3f})" for f, v in imp.nlargest(5).items())

        rows.append({"class_a": a, "class_b": b,
                     "n_episodes_a": int((y == ia).sum()),
                     "n_episodes_b": int((y == ib).sum()),
                     "auc_mean": round(float(np.mean(aucs)), 3),
                     "auc_std": round(float(np.std(aucs)), 3),
                     "top_shap_features": top})
        log(f"  {LABEL_DISPLAY[a]} vs {LABEL_DISPLAY[b]}: "
            f"AUC = {np.mean(aucs):.3f} (std {np.std(aucs):.3f})")

    res = pd.DataFrame(rows).sort_values("auc_mean").reset_index(drop=True)
    out = RESULTS_DIR / f"speaker_level_pairwise{tag}.csv"
    res.to_csv(out, index=False)
    log(f"  wrote {out}")
    return res


def plot_pairwise_heatmap(res, present, path):
    n = len(present)
    M = np.full((n, n), np.nan)
    idx = {c: i for i, c in enumerate(present)}
    for _, r in res.iterrows():
        i, j = idx[r.class_a], idx[r.class_b]
        M[i, j] = M[j, i] = r.auc_mean
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.4, vmax=1.0)
    names = [LABEL_DISPLAY[c] for c in present]
    ax.set_xticks(range(n), names, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(n), names, fontsize=9)
    for i in range(n):
        for j in range(n):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center", fontsize=9)
            elif i == j:
                ax.text(j, i, "--", ha="center", va="center", color="grey")
    ax.set_title("Pairwise separability, speaker level with within-speaker contrasts\n"
                 "(binary AUC, 5x5-fold CV)", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, label="AUC")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log(f"  wrote {path}")


def main():
    log(f"Loading {FEATURES_CSV}")
    X, y, meta, present, groups = load_speaker_data()

    log("Clustering correlated features at Spearman > %.2f..." % CORR_THRESHOLD)
    Xf = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X),
                      columns=X.columns, index=X.index)
    cmap = cluster_correlated_features(Xf, list(X.columns), CORR_THRESHOLD)
    log(f"  {X.shape[1]} features -> {len(set(cmap.values()))} clusters")
    reps = select_cluster_representatives(Xf, y.values, list(X.columns), cmap)
    log(f"  reduced {X.shape[1]} features -> {len(reps)} for modelling")
    n_ctr = sum(1 for f in reps if f.startswith("ctr_"))
    log(f"  of which {n_ctr} are within-speaker contrasts, "
        f"{len(reps)-n_ctr} speaker-averaged static")
    Xr = X[reps]

    log(f"Running {N_REPEATS}x{N_FOLDS}-fold speaker-GROUPED stratified CV (LightGBM)...")
    uar_l, sd_l, rec_l, oof_l = repeated_cv(lgbm, Xr, y, groups, N_REPEATS, "LightGBM", present)

    log("Running logistic regression baseline...")
    uar_r, sd_r, rec_r, _ = repeated_cv(logreg, Xr, y, groups, N_REPEATS, "LogReg", present)

    cm = confusion_matrix(y, oof_l, labels=range(len(present)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    names = [LABEL_DISPLAY[c] for c in present]
    ax.set_xticks(range(len(present)), names, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(present)), names, fontsize=9)
    for i in range(len(present)):
        for j in range(len(present)):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Speaker-level confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix_speaker_level.png", dpi=160)
    plt.close(fig)

    # Features are z-scored WITHIN SEX for the primary matrix. This is not a
    # robustness check, it is required by the contrast features themselves:
    # pitch range in semitones differs substantially between men and women,
    # so in a mixed-sex cohort that between-sex variance dominates features
    # like range_a and swamps the much smaller within-sex disease signal.
    # Normalising within sex removes the nuisance variance and, as a side
    # effect, stops any pair separating on the classes' differing sex ratios
    # (e.g. hyperfunctional is 32m/100w, laryngitis 44m/30w).
    #
    # The effect is large and in the direction that confirms the reasoning:
    # on raw scales the functional trio scores 0.461/0.539/0.418, and after
    # within-sex normalisation 0.537/0.584/0.474. The raw-scale matrix is
    # still written out below so the difference is auditable rather than a
    # silent preprocessing choice.
    log("Building the 15-pair separability matrix (features z-scored within sex)...")
    res = pairwise_matrix(Xr, y, groups, present, meta, zscore_sex=True)
    plot_pairwise_heatmap(res, present,
                          FIG_DIR / "pairwise_separability_speaker_level.png")

    log("Audit: same matrix on raw feature scales, no within-sex normalisation...")
    res_z = pairwise_matrix(Xr, y, groups, present, meta, tag="_rawscale", zscore_sex=False)

    metrics = {
        "unit_of_analysis": "speaker",
        "n_episodes": int(len(X)),
        "n_speakers": int(len(set(groups))),
        "n_features_before_reduction": int(X.shape[1]),
        "n_features_modelled": len(reps),
        "n_contrast_features_modelled": n_ctr,
        "lightgbm": {"uar_mean": uar_l, "uar_std": sd_l,
                     "per_class_recall_mean": {k: v[0] for k, v in rec_l.items()},
                     "per_class_recall_std": {k: v[1] for k, v in rec_l.items()}},
        "logreg": {"uar_mean": uar_r, "uar_std": sd_r,
                   "per_class_recall_mean": {k: v[0] for k, v in rec_r.items()}},
        "pairwise_auc_sex_normalised": {f"{r.class_a}|{r.class_b}": r.auc_mean
                                        for _, r in res.iterrows()},
        "pairwise_auc_raw_scale": {f"{r.class_a}|{r.class_b}": r.auc_mean
                                   for _, r in res_z.iterrows()},
    }
    out = RESULTS_DIR / "speaker_level_metrics_full.json"
    out.write_text(json.dumps(metrics, indent=2))
    log(f"  wrote {out}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
