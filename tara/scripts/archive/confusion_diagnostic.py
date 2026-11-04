"""
Tier 1 diagnostic #1: where do the errors actually go?

model_metrics.json gives per-class recall but not the confusion matrix
itself, and train_model.py's confusion_matrix.png is normalized (row
proportions), which hides raw counts and doesn't break out *who* a
misclassified psychogenic/functional recording gets predicted as.

This reruns the same speaker-grouped CV as train_model.py (same feature
reduction, same LightGBM config) for one repeat -- enough to get a
clean out-of-fold confusion matrix, since we're reading off error
*patterns*, not a precise UAR (train_model.py / model_metrics.json
already has that, averaged over 10 repeats).

Answers the question from the "why are functional/psychogenic stuck
near chance" discussion: if their errors land overwhelmingly on each
other and on hyperfunctional dysphonia (the other "functional" class)
rather than scattering across laryngitis/paralysis, that's evidence
the model is picking up a real functional-vs-organic axis and failing
specifically at the sub-split the literature says is clinically soft
-- not evidence of a broken pipeline.

Usage:
    python scripts/confusion_diagnostic.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold

from train_model import (
    CORR_THRESHOLD,
    N_FOLDS,
    RANDOM_STATE,
    RESULTS_DIR,
    LABEL_DISPLAY,
    cluster_correlated_features,
    load_data,
    log,
    select_cluster_representatives,
)

FUNCTIONAL_LABELS = {"functional_dysphonia", "hyperfunctional_dysphonia", "psychogenic_dysphonia"}


def main():
    log("Loading data and reducing features (same prep as train_model.py)...")
    df, X, y, groups, present, feature_cols = load_data()
    egemaps_cols = [c for c in feature_cols if c != "is_sentence"]
    cluster_map = cluster_correlated_features(X[egemaps_cols], egemaps_cols, CORR_THRESHOLD)
    X_filled = X[egemaps_cols].fillna(X[egemaps_cols].median())
    representatives = select_cluster_representatives(X_filled, y, egemaps_cols, cluster_map)
    reduced_feature_cols = representatives + ["is_sentence"]
    X_reduced = X[reduced_feature_cols]

    log(f"Running 1x{N_FOLDS}-fold speaker-grouped CV for a clean out-of-fold confusion matrix...")
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = np.full(len(y), -1)
    for train_idx, test_idx in skf.split(X_reduced, y, groups):
        model = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(present), class_weight="balanced",
            random_state=RANDOM_STATE, n_estimators=300, verbosity=-1,
        )
        model.fit(X_reduced.iloc[train_idx], y[train_idx])
        oof_pred[test_idx] = model.predict(X_reduced.iloc[test_idx])
    assert (oof_pred >= 0).all()

    # raw-count confusion matrix, rows = true, cols = predicted
    n_classes = len(present)
    counts = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y, oof_pred):
        counts[t, p] += 1

    cm_df = pd.DataFrame(counts, index=present, columns=present)
    out_path = RESULTS_DIR / "confusion_matrix_counts.csv"
    cm_df.to_csv(out_path)
    log(f"wrote {out_path}")

    log("")
    log("Raw confusion matrix (rows = true, cols = predicted):")
    display_cols = [LABEL_DISPLAY.get(c, c) for c in present]
    print(cm_df.rename(columns=dict(zip(present, display_cols)),
                        index=dict(zip(present, display_cols))).to_string())

    # the actual diagnostic: for each "soft" functional class, where do its
    # errors go, as a proportion of that class's total recordings
    log("")
    log("Where do misclassified recordings of each functional/psychogenic class go?")
    log("(proportion of that class's total recordings, errors only, descending)")
    for label in [l for l in present if l in FUNCTIONAL_LABELS]:
        i = present.index(label)
        row = counts[i].astype(float)
        total = row.sum()
        row_no_diag = row.copy()
        row_no_diag[i] = 0
        order = np.argsort(-row_no_diag)
        log(f"  {LABEL_DISPLAY.get(label, label)} (n={int(total)}, correct={row[i]}/{int(total)}):")
        for j in order:
            if row_no_diag[j] == 0:
                continue
            pred_label = LABEL_DISPLAY.get(present[j], present[j])
            log(f"    -> predicted as {pred_label}: {int(row_no_diag[j])} ({row_no_diag[j]/total:.1%})")

    # summary stat used in the writeup: what fraction of each functional
    # class's errors land on ANOTHER functional/psychogenic class, vs. on
    # an organic class (laryngitis, paralysis) or healthy
    log("")
    log("Summary: fraction of errors landing on another functional/psychogenic class")
    log("vs. on an organic class or healthy (tests the 'soft category' hypothesis):")
    functional_idx = [present.index(l) for l in present if l in FUNCTIONAL_LABELS]
    for label in [l for l in present if l in FUNCTIONAL_LABELS]:
        i = present.index(label)
        row = counts[i].astype(float)
        row[i] = 0
        total_errors = row.sum()
        if total_errors == 0:
            continue
        to_functional = sum(row[j] for j in functional_idx if j != i)
        log(f"  {LABEL_DISPLAY.get(label, label)}: "
            f"{to_functional/total_errors:.1%} of errors -> another functional/psychogenic class, "
            f"{1 - to_functional/total_errors:.1%} -> organic/healthy")

    log("ALL DONE")


if __name__ == "__main__":
    main()
