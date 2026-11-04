"""
Tier 2: hierarchical classifier, evaluated end-to-end on PREDICTED stage
outputs (not true labels), which is the thing that makes a hierarchical
result honest. A paper that reports 100% recall on an "easy" branch at
stage 2 because it fed that stage the true stage-1 label is reporting
something other than what the pipeline would actually do on new data
(see the Annabestani et al. 2025 critique referenced in the Tier
breakdown). This script never does that: at test time every sample
is routed through its OWN model's prediction at each stage, exactly as
a fresh recording would be.

Structure (chosen from today's pairwise_separability.py result, not
assumed up front):
  Stage 1: healthy vs pathological
  Stage 2 (pathological only): functional-family vs organic
    - functional-family = {functional, hyperfunctional, psychogenic}
      -- these three were mutually near-chance in the pairwise matrix
         (AUC 0.43-0.54) but each separated fine from everything else,
         which is exactly the split a hierarchy should exploit
    - organic = {recurrent_laryngeal_paralysis, laryngitis}
  Stage 3a (functional-family only): 3-way functional vs hyperfunctional
    vs psychogenic -- this is the hard sub-split the pairwise matrix
    flagged; the hierarchy is NOT expected to fix this on its own (it's
    the same weak signal, just isolated from the rest of the softmax
    instead of competing with it) -- that's what Tier 2's "add the
    pitch-varied vowels" item is for.
  Stage 3b (organic only): paralysis vs laryngitis

Every stage uses the SAME cluster-reduced feature set train_model.py
selected globally, for comparability with the flat model and across
stages (not re-clustered per stage -- same simplifying choice as
pairwise_separability.py).

Reports:
  - end-to-end UAR over the original 6 leaf classes, on the same
    speaker-grouped CV folds/seeds as the flat model, for a direct
    apples-to-apples comparison against model_metrics.json
  - per-class recall, end-to-end
  - stage-level diagnostics: how often each stage is correct in
    isolation, so a disappointing end-to-end number can be traced to
    a specific stage rather than left as one opaque figure

Usage:
    python scripts/hierarchical_model.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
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

N_REPEATS = 5  # lighter than the flat model's 10 -- 4 stage-fits per fold here, not 1

FUNCTIONAL_LABELS = ["functional_dysphonia", "hyperfunctional_dysphonia", "psychogenic_dysphonia"]
ORGANIC_LABELS = ["recurrent_laryngeal_paralysis", "laryngitis"]


def fit_stage(X_train, y_train_bin_or_multi, n_classes=2):
    model = lgb.LGBMClassifier(
        objective="multiclass" if n_classes > 2 else "binary",
        num_class=n_classes if n_classes > 2 else None,
        class_weight="balanced", random_state=RANDOM_STATE,
        n_estimators=200, verbosity=-1,
    )
    model.fit(X_train, y_train_bin_or_multi)
    return model


INNER_THRESHOLD_FOLDS = 3
CANDIDATE_THRESHOLDS = np.linspace(0.10, 0.90, 17)


def fit_stage1_with_threshold(X_train, y1_train, groups_train):
    """Stage 1's plain 0.5 cutoff turned out to be the main reason the
    hierarchy underperformed the flat model (see hierarchical_metrics.json
    from the first run): healthy is only ~8% of recordings, so a 0.5
    threshold on predict_proba quietly favours "pathological" almost as
    much as just guessing the majority class would, and the resulting
    false negatives on healthy propagate into the rest of the cascade.

    This picks a different threshold by an INNER speaker-grouped CV
    within X_train only (never touching the outer test fold), choosing
    whichever threshold maximises macro recall (balanced accuracy
    between healthy and pathological) on the inner out-of-fold
    predictions. The final Stage 1 model is then refit on the full
    X_train and used with that threshold at test time.
    """
    inner_skf = StratifiedGroupKFold(n_splits=INNER_THRESHOLD_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_proba = np.full(len(y1_train), np.nan)
    for inner_train_idx, inner_val_idx in inner_skf.split(X_train, y1_train, groups_train):
        inner_model = fit_stage(X_train.iloc[inner_train_idx], y1_train[inner_train_idx], n_classes=2)
        oof_proba[inner_val_idx] = inner_model.predict_proba(X_train.iloc[inner_val_idx])[:, 1]
    assert not np.isnan(oof_proba).any()

    best_threshold, best_score = 0.5, -1.0
    for t in CANDIDATE_THRESHOLDS:
        pred = (oof_proba >= t).astype(int)
        score = recall_score(y1_train, pred, average="macro")
        if score > best_score:
            best_score, best_threshold = score, t

    final_model = fit_stage(X_train, y1_train, n_classes=2)
    return final_model, float(best_threshold), float(best_score)


def run_one_fold(X, present, train_idx, test_idx, label_to_idx, groups):
    """Trains all 4 stage models on train_idx only, then predicts every
    test_idx recording by chaining through PREDICTED stages. Returns
    the final leaf-label prediction (as an index into `present`) for
    every test recording, plus per-stage correctness flags (computed
    against ground truth, for diagnostics only -- never used to route
    the chain itself)."""
    df_train = present_df.iloc[train_idx]
    df_test = present_df.iloc[test_idx]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    groups_train = groups[train_idx]

    # --- Stage 1: healthy vs pathological, with a tuned decision threshold ---
    y1_train = (df_train["label"] != "healthy").astype(int).values
    stage1, stage1_threshold, _ = fit_stage1_with_threshold(X_train, y1_train, groups_train)
    stage1_proba = stage1.predict_proba(X_test)[:, 1]
    stage1_pred = (stage1_proba >= stage1_threshold).astype(int)

    # --- Stage 2: functional-family vs organic (trained on pathological only) ---
    path_mask_train = df_train["label"] != "healthy"
    y2_train = df_train.loc[path_mask_train, "label"].isin(FUNCTIONAL_LABELS).astype(int).values
    stage2 = fit_stage(X_train[path_mask_train.values], y2_train, n_classes=2)

    # --- Stage 3a: functional vs hyperfunctional vs psychogenic ---
    func_mask_train = df_train["label"].isin(FUNCTIONAL_LABELS)
    func_label_map = {l: i for i, l in enumerate(FUNCTIONAL_LABELS)}
    y3a_train = df_train.loc[func_mask_train, "label"].map(func_label_map).astype(int).values
    stage3a = fit_stage(X_train[func_mask_train.values], y3a_train, n_classes=3)

    # --- Stage 3b: paralysis vs laryngitis ---
    organic_mask_train = df_train["label"].isin(ORGANIC_LABELS)
    organic_label_map = {l: i for i, l in enumerate(ORGANIC_LABELS)}
    y3b_train = df_train.loc[organic_mask_train, "label"].map(organic_label_map).astype(int).values
    stage3b = fit_stage(X_train[organic_mask_train.values], y3b_train, n_classes=2)

    # --- chain predictions on the test fold, routing through PREDICTIONS only ---
    final_pred = np.full(len(test_idx), -1)
    stage1_correct = np.zeros(len(test_idx), dtype=bool)
    stage2_correct = np.full(len(test_idx), np.nan)  # nan where stage1 said healthy
    stage3_correct = np.full(len(test_idx), np.nan)  # nan where not reached

    true_labels = df_test["label"].values

    for i in range(len(test_idx)):
        true_is_pathological = true_labels[i] != "healthy"
        stage1_correct[i] = (stage1_pred[i] == 1) == true_is_pathological

        if stage1_pred[i] == 0:
            final_pred[i] = label_to_idx["healthy"]
            continue

        # reached stage 2 (model believes pathological)
        x_i = X_test.iloc[[i]]
        stage2_pred_i = int(round(stage2.predict(x_i)[0]))
        if true_is_pathological:
            true_is_functional = true_labels[i] in FUNCTIONAL_LABELS
            stage2_correct[i] = (stage2_pred_i == 1) == true_is_functional

        if stage2_pred_i == 1:
            stage3a_pred_i = int(round(stage3a.predict(x_i)[0]))
            pred_label = FUNCTIONAL_LABELS[stage3a_pred_i]
            if true_is_pathological and true_labels[i] in FUNCTIONAL_LABELS:
                stage3_correct[i] = (pred_label == true_labels[i])
        else:
            stage3b_pred_i = int(round(stage3b.predict(x_i)[0]))
            pred_label = ORGANIC_LABELS[stage3b_pred_i]
            if true_is_pathological and true_labels[i] in ORGANIC_LABELS:
                stage3_correct[i] = (pred_label == true_labels[i])

        final_pred[i] = label_to_idx[pred_label]

    assert (final_pred >= 0).all()
    return final_pred, stage1_correct, stage2_correct, stage3_correct, stage1_threshold


def main():
    global present_df
    log("Loading data and reducing features (same prep as train_model.py)...")
    df, X, y, groups, present, feature_cols = load_data()
    egemaps_cols = [c for c in feature_cols if c != "is_sentence"]
    cluster_map = cluster_correlated_features(X[egemaps_cols], egemaps_cols, CORR_THRESHOLD)
    X_filled = X[egemaps_cols].fillna(X[egemaps_cols].median())
    representatives = select_cluster_representatives(X_filled, y, egemaps_cols, cluster_map)
    reduced_feature_cols = representatives + ["is_sentence"]
    X_reduced = X[reduced_feature_cols].reset_index(drop=True)
    present_df = df.reset_index(drop=True)
    label_to_idx = {l: i for i, l in enumerate(present)}
    y_arr = present_df["label"].map(label_to_idx).values

    log(f"Classes: {present}")
    log(f"Functional-family: {FUNCTIONAL_LABELS}")
    log(f"Organic: {ORGANIC_LABELS}")

    hier_uars = []
    hier_per_class = []
    stage1_accs, stage2_accs, stage3_accs = [], [], []
    stage1_thresholds_used = []

    for rep in range(N_REPEATS):
        seed = RANDOM_STATE + rep
        skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof_pred = np.full(len(y_arr), -1)
        all_s1, all_s2, all_s3, fold_thresholds = [], [], [], []

        for train_idx, test_idx in skf.split(X_reduced, y_arr, groups):
            final_pred, s1c, s2c, s3c, s1_threshold = run_one_fold(
                X_reduced, present, train_idx, test_idx, label_to_idx, groups
            )
            oof_pred[test_idx] = final_pred
            all_s1.append(s1c)
            all_s2.append(s2c)
            all_s3.append(s3c)
            fold_thresholds.append(s1_threshold)

        assert (oof_pred >= 0).all()
        uar = recall_score(y_arr, oof_pred, average="macro")
        per_class = recall_score(y_arr, oof_pred, average=None)
        hier_uars.append(uar)
        hier_per_class.append(per_class)

        s1_acc = np.mean(np.concatenate(all_s1))
        s2_vals = np.concatenate(all_s2)
        s2_acc = np.nanmean(s2_vals)
        s3_vals = np.concatenate(all_s3)
        s3_acc = np.nanmean(s3_vals)
        stage1_accs.append(s1_acc)
        stage2_accs.append(s2_acc)
        stage3_accs.append(s3_acc)
        stage1_thresholds_used.extend(fold_thresholds)

        log(f"  repeat {rep + 1}/{N_REPEATS} (seed={seed}): end-to-end UAR = {uar:.3f}  "
            f"[stage1 acc={s1_acc:.3f} (thresholds {min(fold_thresholds):.2f}-{max(fold_thresholds):.2f}), "
            f"stage2 acc={s2_acc:.3f}, stage3 acc={s3_acc:.3f}]")

    uar_mean, uar_std = float(np.mean(hier_uars)), float(np.std(hier_uars))
    per_class_mean = np.mean(hier_per_class, axis=0)

    log("")
    log(f"Hierarchical end-to-end UAR: {uar_mean:.3f} (std {uar_std:.3f})")
    log("Per-class recall:")
    for lbl, v in zip(present, per_class_mean):
        log(f"  {LABEL_DISPLAY.get(lbl, lbl):35s} {v:.3f}")

    log("")
    log("Stage-level diagnostics (averaged across repeats):")
    log(f"  Stage 1 (healthy vs pathological) accuracy:        {np.mean(stage1_accs):.3f}")
    log(f"  Stage 1 thresholds chosen per fold (inner CV, range across all folds/repeats): "
        f"{min(stage1_thresholds_used):.2f}-{max(stage1_thresholds_used):.2f} "
        f"(mean {np.mean(stage1_thresholds_used):.2f}; 0.50 = untuned default)")
    log(f"  Stage 2 (functional-family vs organic) accuracy:   {np.mean(stage2_accs):.3f}  "
        f"(conditional on truly pathological, regardless of whether stage 1 agreed)")
    log(f"  Stage 3 (3a or 3b correct) accuracy:                {np.mean(stage3_accs):.3f}  "
        f"(conditional on reaching the right branch)")

    try:
        with open(RESULTS_DIR / "model_metrics.json") as f:
            flat_metrics = json.load(f)
        flat_uar = flat_metrics.get("tuned_lightgbm_uar_mean", flat_metrics.get("uar_mean"))
        log("")
        log(f"Flat LightGBM UAR (from model_metrics.json): {flat_uar:.3f}")
        log(f"Hierarchical UAR:                              {uar_mean:.3f}")
        log(f"Difference:                                    {uar_mean - flat_uar:+.3f}")
    except (FileNotFoundError, KeyError):
        log("  (could not load model_metrics.json for a flat-model comparison)")

    metrics = {
        "hierarchical_uar_mean": uar_mean,
        "hierarchical_uar_std": uar_std,
        "n_repeats": N_REPEATS,
        "n_folds": N_FOLDS,
        "per_class_recall_mean": {l: float(v) for l, v in zip(present, per_class_mean)},
        "stage1_accuracy_mean": float(np.mean(stage1_accs)),
        "stage2_accuracy_mean": float(np.mean(stage2_accs)),
        "stage3_accuracy_mean": float(np.mean(stage3_accs)),
        "stage1_threshold_mean": float(np.mean(stage1_thresholds_used)),
        "stage1_threshold_min": float(min(stage1_thresholds_used)),
        "stage1_threshold_max": float(max(stage1_thresholds_used)),
        "functional_family_labels": FUNCTIONAL_LABELS,
        "organic_labels": ORGANIC_LABELS,
    }
    out_path = RESULTS_DIR / "hierarchical_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"wrote {out_path}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
