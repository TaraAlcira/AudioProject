"""
Hyperparameter search for the LightGBM classifier, to check whether its
gap under logistic regression (see model_metrics.json: LightGBM 0.246
UAR vs logreg 0.288 UAR, both on the cluster-reduced feature set) is a
tuning problem or a genuine ceiling on this feature set.

Search is a RandomizedSearchCV over LightGBM hyperparameters, scored by
macro recall (UAR) on a speaker-grouped CV so no speaker's recordings
leak between the search's own train/validation split (same leakage
concern as scripts/train_model.py). This is a single CV pass used for
both selecting and scoring candidates, not a nested CV, so the
reported search score is mildly optimistic; the subsequent repeated
evaluation at the bottom is what should actually be trusted and
compared against the logreg baseline.

Usage:
    python scripts/tune_model.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from train_model import (
    CORR_THRESHOLD,
    N_FOLDS,
    RANDOM_STATE,
    RESULTS_DIR,
    cluster_correlated_features,
    load_data,
    log,
    report_cv_metrics,
    repeated_group_cv,
    select_cluster_representatives,
)

N_TUNE_REPEATS = 5  # repeats for the final honest evaluation of the tuned model
SEARCH_N_ITER = 12
SEARCH_CV_FOLDS = 4


def main():
    log("Loading data and reducing features (same prep as train_model.py)...")
    df, X, y, groups, present, feature_cols = load_data()
    egemaps_cols = [c for c in feature_cols if c != "is_sentence"]
    cluster_map = cluster_correlated_features(X[egemaps_cols], egemaps_cols, CORR_THRESHOLD)
    X_filled = X[egemaps_cols].fillna(X[egemaps_cols].median())
    representatives = select_cluster_representatives(X_filled, y, egemaps_cols, cluster_map)
    reduced_feature_cols = representatives + ["is_sentence"]
    X_reduced = X[reduced_feature_cols]
    log(f"  {len(reduced_feature_cols)} features after cluster reduction")

    param_distributions = {
        "num_leaves": [15, 31, 63],
        "max_depth": [-1, 5, 8],
        "learning_rate": loguniform(0.02, 0.2),
        "n_estimators": [100, 200, 300],
        "min_child_samples": [5, 15, 30],
        "reg_alpha": [0.0, 0.1, 0.5, 1.0],
        "reg_lambda": [0.0, 0.1, 0.5, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "subsample": [0.6, 0.8, 1.0],
    }

    base_model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(present), class_weight="balanced",
        random_state=RANDOM_STATE, subsample_freq=1, verbosity=-1,
    )
    search_cv = StratifiedGroupKFold(n_splits=SEARCH_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    log(f"Searching {SEARCH_N_ITER} candidates x {SEARCH_CV_FOLDS} speaker-grouped folds "
        f"({SEARCH_N_ITER * SEARCH_CV_FOLDS} fits)...")
    t0 = time.time()
    search = RandomizedSearchCV(
        estimator=base_model, param_distributions=param_distributions,
        n_iter=SEARCH_N_ITER, cv=search_cv, scoring="recall_macro",
        n_jobs=-1, random_state=RANDOM_STATE, refit=False,
    )
    search.fit(X_reduced, y, groups=groups)
    log(f"  search finished in {time.time() - t0:.0f}s")
    log(f"  best params: {search.best_params_}")
    log(f"  best single-CV UAR (optimistic, selection+scoring on same split): {search.best_score_:.3f}")

    log(f"Evaluating tuned model honestly with {N_TUNE_REPEATS}x{N_FOLDS}-fold repeated speaker-grouped CV...")
    tuned_params = dict(
        objective="multiclass", num_class=len(present), class_weight="balanced",
        random_state=RANDOM_STATE, subsample_freq=1, verbosity=-1,
        **search.best_params_,
    )
    tuned_oof, tuned_uars = repeated_group_cv(
        lambda: lgb.LGBMClassifier(**tuned_params),
        X_reduced, y, groups, N_TUNE_REPEATS, "LightGBM (tuned)",
    )
    tuned_metrics = report_cv_metrics(y, tuned_oof, tuned_uars, present, "LightGBM (tuned)")

    metrics_path = RESULTS_DIR / "model_metrics.json"
    with open(metrics_path) as f:
        metrics = json.load(f)
    metrics["tuned_lightgbm_best_params"] = search.best_params_
    metrics["tuned_lightgbm_search_uar_optimistic"] = float(search.best_score_)
    metrics["tuned_lightgbm_uar_mean"] = tuned_metrics["uar_mean"]
    metrics["tuned_lightgbm_uar_std"] = tuned_metrics["uar_std"]
    metrics["tuned_lightgbm_n_repeats"] = tuned_metrics["n_repeats"]
    metrics["tuned_lightgbm_per_class_recall_mean"] = tuned_metrics["per_class_recall_mean"]
    metrics["tuned_lightgbm_per_class_recall_std"] = tuned_metrics["per_class_recall_std"]
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"  wrote {metrics_path}")

    log("")
    log("Summary:")
    log(f"  LightGBM (default params): UAR = {metrics['uar_mean']:.3f} (std {metrics['uar_std']:.3f})")
    log(f"  LightGBM (tuned):          UAR = {tuned_metrics['uar_mean']:.3f} (std {tuned_metrics['uar_std']:.3f})")
    log(f"  Logistic regression:       UAR = {metrics['baseline_logreg_uar_mean']:.3f} "
        f"(std {metrics['baseline_logreg_uar_std']:.3f})")
    log("ALL DONE")


if __name__ == "__main__":
    main()
