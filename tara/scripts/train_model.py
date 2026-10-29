"""
Multiclass LightGBM classifier + per-diagnosis, per-sex TreeSHAP over
results/features_subset1.csv. This is the real model behind the
Methodology section: speaker-grouped stratified CV, UAR as the headline
metric, and SHAP attribution with correlated features summed into
clusters (Spearman > 0.9) rather than split arbitrarily across
near-duplicate eGeMAPS columns.

CV is now repeated over several fold-assignment seeds (not just one
split) so the reported UAR comes with a sense of how much it moves
around depending on how speakers happen to fall into folds. Before
training, correlated eGeMAPS columns are also reduced to one
representative per cluster (the feature with the strongest univariate
link to diagnosis), so the model and the logistic-regression baseline
below both train on a smaller, decorrelated feature set instead of 99
raw, partly-redundant columns. The logistic regression baseline runs
on the exact same speaker-grouped folds as LightGBM, so the two UARs
are directly comparable.

Usage:
    python scripts/train_model.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PATHOLOGIES, RESULTS_DIR

FEATURES_CSV = RESULTS_DIR / "features_subset1.csv"
FIG_DIR = RESULTS_DIR / "figures"
N_FOLDS = 5
N_REPEATS = 10  # distinct speaker-grouped fold assignments per model
CORR_THRESHOLD = 0.9  # matches the Methodology section's correlated-features cut
RANDOM_STATE = 42

NON_FEATURE_COLS = {"speaker_id", "sex", "age", "label", "utterance", "recording_type"}

LABEL_ORDER = [k for k in PATHOLOGIES if k != "spasmodic_dysphonia"] + ["healthy"]

# Matches scripts/visualize_features.py's LABEL_DISPLAY, kept as a flat
# (no-newline) version here since the confusion matrix has room for it.
LABEL_DISPLAY = {
    "recurrent_laryngeal_paralysis": "Recurrent laryngeal paralysis",
    "laryngitis": "Laryngitis",
    "functional_dysphonia": "Functional dysphonia",
    "hyperfunctional_dysphonia": "Hyperfunctional dysphonia",
    "psychogenic_dysphonia": "Psychogenic dysphonia",
    "healthy": "Healthy",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data():
    df = pd.read_csv(FEATURES_CSV)
    present = [l for l in LABEL_ORDER if l in df["label"].unique()]
    df["label"] = pd.Categorical(df["label"], categories=present, ordered=True)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].copy()

    # recording_type ("vowel"/"sentence") has a real, consistent effect on
    # jitter/shimmer/HNR/CPPS (see vowel_vs_sentence.png) that is otherwise
    # invisible to the model and gets silently conflated with diagnosis.
    # Giving it its own feature lets LightGBM account for it directly.
    X["is_sentence"] = (df["recording_type"] == "sentence").astype(int)
    feature_cols = feature_cols + ["is_sentence"]

    y = df["label"].cat.codes.values
    groups = df["speaker_id"].values
    return df, X, y, groups, present, feature_cols


def cluster_correlated_features(X, feature_cols, threshold=CORR_THRESHOLD):
    """Average-linkage hierarchical clustering on Spearman correlation,
    cut at `threshold`, exactly as described in the Methodology section.
    Returns {feature: cluster_id}."""
    corr = X.corr(method="spearman").abs().values.copy()
    np.fill_diagonal(corr, 1.0)
    dist = 1 - corr
    dist = (dist + dist.T) / 2  # guard against float asymmetry
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=1 - threshold, criterion="distance")
    return dict(zip(feature_cols, cluster_ids))


def select_cluster_representatives(X_filled, y, feature_cols, cluster_map):
    """For each correlation cluster, keep only the feature with the
    strongest univariate link to diagnosis (ANOVA F-statistic). This
    stops near-duplicate eGeMAPS columns (which previously all entered
    the model, then had their SHAP importance re-merged afterwards)
    from inflating the feature count and adding noise without adding
    independent signal. X_filled must have no missing values."""
    f_scores, _ = f_classif(X_filled[feature_cols], y)
    score_map = dict(zip(feature_cols, f_scores))
    clusters = {}
    for feat in feature_cols:
        clusters.setdefault(cluster_map[feat], []).append(feat)
    representatives = []
    for cid, feats in clusters.items():
        best = max(feats, key=lambda f: score_map.get(f, -np.inf))
        representatives.append(best)
    return representatives


def repeated_group_cv(build_model, X, y, groups, n_repeats, label):
    """Runs speaker-grouped stratified k-fold CV n_repeats times, each
    with a different fold assignment (different random_state), so the
    reported UAR reflects averaging over fold-assignment variance
    rather than one lucky/unlucky split. Returns the out-of-fold
    predictions for every repeat (every recording predicted exactly
    once per repeat, by a model that never saw that speaker during
    training) plus the per-repeat UAR list, per the speaker-leakage
    concern in Vrba et al. (2025) that the Methodology section cites."""
    uars = []
    oof_preds = []
    for rep in range(n_repeats):
        seed = RANDOM_STATE + rep
        skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof_pred = np.full(len(y), -1)
        for train_idx, test_idx in skf.split(X, y, groups):
            model = build_model()
            model.fit(X.iloc[train_idx], y[train_idx])
            oof_pred[test_idx] = model.predict(X.iloc[test_idx])
        assert (oof_pred >= 0).all(), "every row should get exactly one out-of-fold prediction"
        uar = recall_score(y, oof_pred, average="macro")
        uars.append(uar)
        oof_preds.append(oof_pred)
        log(f"  [{label}] repeat {rep + 1}/{n_repeats} (seed={seed}): UAR = {uar:.3f}")
    return oof_preds, uars


def report_cv_metrics(y, oof_preds, uars, present, model_label):
    uar_mean = float(np.mean(uars))
    uar_std = float(np.std(uars))
    log(f"[{model_label}] UAR across {len(uars)} repeats: {uar_mean:.3f} (std {uar_std:.3f})")

    per_class_recalls = np.array([recall_score(y, oof, average=None) for oof in oof_preds])
    per_class_mean = per_class_recalls.mean(axis=0)
    per_class_std = per_class_recalls.std(axis=0)
    for lbl, m, s in zip(present, per_class_mean, per_class_std):
        log(f"  recall[{lbl}] = {m:.3f} (std {s:.3f})")

    return {
        "uar_mean": uar_mean,
        "uar_std": uar_std,
        "n_repeats": len(uars),
        "per_class_recall_mean": {l: float(m) for l, m in zip(present, per_class_mean)},
        "per_class_recall_std": {l: float(s) for l, s in zip(present, per_class_std)},
        "n_folds": N_FOLDS,
    }


def plot_confusion_matrix(y, oof_pred, present, uar_mean, uar_std):
    """Confusion matrix from the first repeat's out-of-fold predictions
    (any single repeat is representative for visual inspection; the
    headline UAR in the title is the across-repeat mean)."""
    cm = confusion_matrix(y, oof_pred, normalize="true")
    display_labels = [LABEL_DISPLAY.get(l, l) for l in present]
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    sns.heatmap(
        cm, ax=ax, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f",
        xticklabels=display_labels, yticklabels=display_labels, square=True,
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "proportion of true class", "shrink": 0.85},
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(
        f"Confusion matrix (speaker-grouped CV, 1 of {N_REPEATS} repeats; "
        f"UAR={uar_mean:.3f}±{uar_std:.3f} across repeats)",
        fontsize=12, fontweight="bold",
    )
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out = FIG_DIR / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {out}")


def shap_per_diagnosis_sex(df, X, y, feature_cols, present, cluster_map, top_n=8):
    """Fit one model on all data (for interpretability, not held-out
    evaluation -- CV already reported the honest performance above),
    get TreeSHAP values, then for each diagnosis x sex report the top
    feature CLUSTERS by mean |SHAP|, summing SHAP within a cluster so a
    near-duplicate eGeMAPS pair doesn't split importance arbitrarily.
    After cluster-representative feature selection, most clusters here
    collapse to a single surviving feature; the merge logic is kept so
    any pair that still crosses the correlation threshold is still
    reported as one unit rather than two."""
    n_classes = len(present)
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=n_classes, class_weight="balanced",
        random_state=RANDOM_STATE, n_estimators=300, verbosity=-1,
    )
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X)
    # shap returns either a list of (n_samples, n_features) per class, or
    # a single (n_samples, n_features, n_classes) array depending on version.
    if isinstance(raw_shap, list):
        shap_by_class = raw_shap
    else:
        shap_by_class = [raw_shap[:, :, c] for c in range(n_classes)]

    rows = []
    for class_idx, label in enumerate(present):
        sv = np.abs(shap_by_class[class_idx])
        for sex in ("m", "w"):
            mask = (df["label"] == label).values & (df["sex"] == sex).values
            n = mask.sum()
            if n < 5:
                log(f"  skipping {label}/{sex}: only {n} recordings, too few for a stable ranking")
                continue
            mean_abs = sv[mask].mean(axis=0)
            cluster_scores = {}
            cluster_members = {}
            for feat, score in zip(feature_cols, mean_abs):
                cid = cluster_map[feat]
                cluster_scores[cid] = cluster_scores.get(cid, 0.0) + score
                cluster_members.setdefault(cid, []).append(feat)
            ranked = sorted(cluster_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
            for rank, (cid, score) in enumerate(ranked, start=1):
                members = cluster_members[cid]
                rows.append({
                    "diagnosis": label, "sex": sex, "n_recordings": int(n), "rank": rank,
                    "feature_cluster": " + ".join(members) if len(members) > 1 else members[0],
                    "cluster_size": len(members),
                    "mean_abs_shap": round(float(score), 4),
                })

    out_df = pd.DataFrame(rows)
    out = RESULTS_DIR / "shap_top_features.csv"
    out_df.to_csv(out, index=False)
    log(f"  wrote {out} ({len(out_df)} rows)")
    return out_df


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Loading {FEATURES_CSV}")
    df, X, y, groups, present, feature_cols = load_data()
    log(f"  {len(df)} recordings, {len(present)} classes, {len(feature_cols)} features")

    egemaps_cols = [c for c in feature_cols if c != "is_sentence"]
    log(f"Clustering correlated features at Spearman > {CORR_THRESHOLD}...")
    cluster_map = cluster_correlated_features(X[egemaps_cols], egemaps_cols, CORR_THRESHOLD)
    n_clusters = len(set(cluster_map.values()))
    log(f"  {len(egemaps_cols)} eGeMAPS features -> {n_clusters} clusters")

    log("Selecting one representative feature per cluster (strongest univariate link to diagnosis)...")
    X_filled = X[egemaps_cols].fillna(X[egemaps_cols].median())
    representatives = select_cluster_representatives(X_filled, y, egemaps_cols, cluster_map)
    reduced_feature_cols = representatives + ["is_sentence"]
    cluster_map["is_sentence"] = max(cluster_map.values()) + 1  # its own singleton cluster
    X_reduced = X[reduced_feature_cols]
    log(f"  reduced {len(feature_cols)} features -> {len(reduced_feature_cols)} for modelling")

    log(f"Running {N_REPEATS}x{N_FOLDS}-fold speaker-grouped stratified CV (LightGBM)...")
    lgb_oof, lgb_uars = repeated_group_cv(
        lambda: lgb.LGBMClassifier(
            objective="multiclass", num_class=len(present), class_weight="balanced",
            random_state=RANDOM_STATE, n_estimators=300, verbosity=-1,
        ),
        X_reduced, y, groups, N_REPEATS, "LightGBM",
    )
    metrics = report_cv_metrics(y, lgb_oof, lgb_uars, present, "LightGBM")
    metrics["n_features_before_reduction"] = len(feature_cols)
    metrics["n_features_after_reduction"] = len(reduced_feature_cols)
    metrics["n_feature_clusters"] = n_clusters
    plot_confusion_matrix(y, lgb_oof[0], present, metrics["uar_mean"], metrics["uar_std"])

    log(f"Running {N_REPEATS}x{N_FOLDS}-fold speaker-grouped stratified CV (logistic regression baseline)...")
    logreg_oof, logreg_uars = repeated_group_cv(
        lambda: Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        X_reduced, y, groups, N_REPEATS, "LogReg baseline",
    )
    baseline_uar_mean = float(np.mean(logreg_uars))
    baseline_uar_std = float(np.std(logreg_uars))
    log(f"[LogReg baseline] UAR across {N_REPEATS} repeats: {baseline_uar_mean:.3f} (std {baseline_uar_std:.3f})")
    metrics["baseline_logreg_uar_mean"] = baseline_uar_mean
    metrics["baseline_logreg_uar_std"] = baseline_uar_std

    log("Fitting final model on all data and computing per-diagnosis, per-sex SHAP...")
    shap_per_diagnosis_sex(df, X_reduced, y, reduced_feature_cols, present, cluster_map)

    metrics_path = RESULTS_DIR / "model_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"  wrote {metrics_path}")

    log("ALL DONE")


if __name__ == "__main__":
    main()
