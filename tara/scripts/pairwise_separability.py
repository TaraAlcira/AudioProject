"""
Tier 1 diagnostic #3 (the main one): pairwise separability matrix.

The project's actual research question is "which acoustic features
separate one diagnosis from another, and do they match physiology?"
A single 6-way UAR answers a different question (how good is one
classifier across all six at once) and buries the per-pair story
under whichever pair is hardest.

This fits one binary LightGBM per diagnosis pair (15 pairs from the 6
classes used in train_model.py -- spasmodic_dysphonia is already
excluded there as too small), using the SAME cluster-reduced feature
set train_model.py selected globally (not re-clustered per pair, so
results stay comparable across pairs and with the main model). For
each pair: speaker-grouped stratified CV AUC (how separable the two
classes are) and TreeSHAP on a model fit to all of that pair's data
(which features drive the separation).

Output is a 6x6 symmetric AUC matrix plus a per-pair top-features
table -- this is the artefact that actually answers the project's
stated question, and it should make the functional/psychogenic
weakness legible as a *pattern* (low AUC specifically among
functional-vs-functional pairs) rather than a single bad number.

Usage:
    python scripts/pairwise_separability.py
"""

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from train_model import (
    CORR_THRESHOLD,
    RANDOM_STATE,
    RESULTS_DIR,
    FIG_DIR,
    LABEL_DISPLAY,
    cluster_correlated_features,
    load_data,
    log,
    select_cluster_representatives,
)

N_PAIR_FOLDS = 5
N_PAIR_REPEATS = 5
TOP_N_FEATURES = 5


def pairwise_cv_auc(X_pair, y_pair, groups_pair, n_repeats=N_PAIR_REPEATS):
    aucs = []
    for rep in range(n_repeats):
        seed = RANDOM_STATE + rep
        skf = StratifiedGroupKFold(n_splits=N_PAIR_FOLDS, shuffle=True, random_state=seed)
        oof_proba = np.full(len(y_pair), np.nan)
        for train_idx, test_idx in skf.split(X_pair, y_pair, groups_pair):
            model = lgb.LGBMClassifier(
                objective="binary", class_weight="balanced",
                random_state=RANDOM_STATE, n_estimators=200, verbosity=-1,
            )
            model.fit(X_pair.iloc[train_idx], y_pair[train_idx])
            oof_proba[test_idx] = model.predict_proba(X_pair.iloc[test_idx])[:, 1]
        assert not np.isnan(oof_proba).any()
        aucs.append(roc_auc_score(y_pair, oof_proba))
    return float(np.mean(aucs)), float(np.std(aucs))


def pairwise_top_shap_features(X_pair, y_pair, feature_cols, top_n=TOP_N_FEATURES):
    model = lgb.LGBMClassifier(
        objective="binary", class_weight="balanced",
        random_state=RANDOM_STATE, n_estimators=200, verbosity=-1,
    )
    model.fit(X_pair, y_pair)
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_pair)
    sv = raw_shap[1] if isinstance(raw_shap, list) else raw_shap
    mean_abs = np.abs(sv).mean(axis=0)
    ranked = sorted(zip(feature_cols, mean_abs), key=lambda kv: kv[1], reverse=True)[:top_n]
    return ranked


def main():
    log("Loading data and reducing features (same prep as train_model.py)...")
    df, X, y, groups, present, feature_cols = load_data()
    egemaps_cols = [c for c in feature_cols if c != "is_sentence"]
    cluster_map = cluster_correlated_features(X[egemaps_cols], egemaps_cols, CORR_THRESHOLD)
    X_filled = X[egemaps_cols].fillna(X[egemaps_cols].median())
    representatives = select_cluster_representatives(X_filled, y, egemaps_cols, cluster_map)
    reduced_feature_cols = representatives + ["is_sentence"]
    X_reduced = X[reduced_feature_cols]
    y_series = pd.Series(y, index=X_reduced.index)
    groups_series = pd.Series(groups, index=X_reduced.index)

    n_classes = len(present)
    auc_matrix = np.full((n_classes, n_classes), np.nan)
    rows = []

    pairs = list(combinations(range(n_classes), 2))
    log(f"Fitting {len(pairs)} pairwise binary models "
        f"({N_PAIR_REPEATS}x{N_PAIR_FOLDS}-fold speaker-grouped CV each)...")

    for a, b in pairs:
        label_a, label_b = present[a], present[b]
        mask = (y_series == a) | (y_series == b)
        X_pair = X_reduced[mask]
        y_pair = (y_series[mask] == b).astype(int).values  # 1 = label_b
        groups_pair = groups_series[mask].values
        n_a, n_b = int((y_pair == 0).sum()), int((y_pair == 1).sum())

        auc_mean, auc_std = pairwise_cv_auc(X_pair, y_pair, groups_pair)
        top_feats = pairwise_top_shap_features(X_pair, y_pair, reduced_feature_cols)
        top_feats_str = "; ".join(f"{f} ({v:.3f})" for f, v in top_feats)

        auc_matrix[a, b] = auc_mean
        auc_matrix[b, a] = auc_mean
        rows.append({
            "class_a": label_a, "class_b": label_b,
            "n_recordings_a": n_a, "n_recordings_b": n_b,
            "auc_mean": round(auc_mean, 3), "auc_std": round(auc_std, 3),
            "top_shap_features": top_feats_str,
        })
        log(f"  {LABEL_DISPLAY.get(label_a, label_a)} vs {LABEL_DISPLAY.get(label_b, label_b)}: "
            f"AUC = {auc_mean:.3f} (std {auc_std:.3f})  top: {top_feats[0][0]}")

    results_df = pd.DataFrame(rows).sort_values("auc_mean")
    out_path = RESULTS_DIR / "pairwise_separability.csv"
    results_df.to_csv(out_path, index=False)
    log(f"wrote {out_path}")

    log("")
    log("All 15 pairs, sorted hardest to easiest:")
    for _, r in results_df.iterrows():
        log(f"  AUC={r['auc_mean']:.3f}  {LABEL_DISPLAY.get(r['class_a'], r['class_a'])} vs "
            f"{LABEL_DISPLAY.get(r['class_b'], r['class_b'])}")

    # heatmap
    display_labels = [LABEL_DISPLAY.get(l, l) for l in present]
    fig, ax = plt.subplots(figsize=(8, 7))
    mask_diag = np.eye(n_classes, dtype=bool)
    sns.heatmap(
        auc_matrix, ax=ax, cmap="RdYlGn", vmin=0.5, vmax=1.0, annot=True, fmt=".2f",
        xticklabels=display_labels, yticklabels=display_labels, square=True,
        mask=mask_diag, linewidths=0.6, linecolor="white",
        cbar_kws={"label": "pairwise AUC (speaker-grouped CV)", "shrink": 0.85},
    )
    ax.set_title("Pairwise separability: AUC for each diagnosis pair\n"
                  "(0.5 = indistinguishable, 1.0 = perfectly separable)",
                  fontsize=11, fontweight="bold")
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig_out = FIG_DIR / "pairwise_separability_heatmap.png"
    plt.savefig(fig_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {fig_out}")

    log("ALL DONE")


if __name__ == "__main__":
    main()
