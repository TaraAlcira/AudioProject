"""
Does merging the functional trio help, or only flatter the metric? A
4-class UAR is not comparable to a 6-class one (chance .167 -> .250), so
this scores two models on the SAME 4-class problem with identical folds:
one trained on 6 labels then collapsed at scoring time, one trained on
the merged labels. Also tests whether class imbalance is the limit, by
undersampling each training fold to its smallest class.

Answer: merging does not help (0.442 merged vs 0.461 collapsed-after),
and balancing lifts the two weak classes only to chance.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")
W = Path(__file__).resolve().parent.parent  # repo root
sys.path.insert(0, str(W)); sys.path.insert(0, str(W / "scripts"))
import speaker_level_model as slm
from train_model import (CORR_THRESHOLD, cluster_correlated_features,
                         select_cluster_representatives)

OUT = Path(__file__).resolve().parent / "merge_test.json"
TRIO = {"functional_dysphonia", "hyperfunctional_dysphonia", "psychogenic_dysphonia"}
N_REP, N_FOLD, SEED = 10, 5, 42


def model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              class_weight="balanced", verbose=-1, random_state=SEED)


def undersample(idx, y, rng):
    """Cut every class in a training fold down to the smallest class present."""
    labels = y.iloc[idx]
    n = labels.value_counts().min()
    keep = []
    for cls in labels.unique():
        pos = idx[labels.values == cls]
        keep.append(rng.choice(pos, size=n, replace=False))
    return np.sort(np.concatenate(keep))


def fit_predict(Xr, y, tr, te, rng=None):
    if rng is not None:
        tr = undersample(tr, y, rng)
    m = model()
    m.fit(Xr.iloc[tr], y.iloc[tr])
    return m.predict(Xr.iloc[te]), len(tr)


def main():
    slm.FEATURES_CSV = W / "results" / "features_subset1_preEGG.csv"
    X, y6, meta, present, groups = slm.load_speaker_data()
    Xf = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X),
                      columns=X.columns, index=X.index)
    cmap = cluster_correlated_features(Xf, list(X.columns), CORR_THRESHOLD)
    reps = select_cluster_representatives(Xf, y6.values, list(X.columns), cmap)
    Xr = X[reps].copy()
    for s in meta["sex"].unique():
        i = meta.index[meta["sex"] == s]
        sub = Xr.loc[i]
        Xr.loc[i] = (sub - sub.mean()) / (sub.std() + 1e-9)

    names6 = list(present)
    names4 = [n for n in names6 if n not in TRIO] + ["functional_family"]
    to4 = {i: (names4.index("functional_family") if n in TRIO else names4.index(n))
           for i, n in enumerate(names6)}
    y4 = y6.map(to4)

    print(f"{len(X)} episodes, {len(reps)} features")
    print("6-class sizes:", {names6[i]: int((y6 == i).sum()) for i in range(len(names6))})
    print("4-class sizes:", {names4[i]: int((y4 == i).sum()) for i in range(len(names4))})
    print(flush=True)

    arms = {k: [] for k in ("6_weighted", "6_undersampled",
                            "4_collapsed_after", "4_merged_weighted",
                            "4_merged_undersampled")}
    rec = {k: [] for k in arms}
    train_sizes = {}

    for rep in range(N_REP):
        rng = np.random.default_rng(SEED + rep)
        skf = StratifiedGroupKFold(N_FOLD, shuffle=True, random_state=SEED + rep)
        oof = {k: np.full(len(y6), -1) for k in arms}
        for tr, te in skf.split(Xr, y6, groups=groups):
            oof["6_weighted"][te], n_full = fit_predict(Xr, y6, tr, te)
            oof["6_undersampled"][te], n_us6 = fit_predict(Xr, y6, tr, te, rng)
            oof["4_merged_weighted"][te], _ = fit_predict(Xr, y4, tr, te)
            oof["4_merged_undersampled"][te], n_us4 = fit_predict(Xr, y4, tr, te, rng)
            train_sizes = {"full": n_full, "undersampled_6": n_us6,
                           "undersampled_4": n_us4}
        oof["4_collapsed_after"] = pd.Series(oof["6_weighted"]).map(to4).values

        for k in arms:
            truth = y6 if k.startswith("6_") else y4
            labels = range(len(names6) if k.startswith("6_") else len(names4))
            arms[k].append(recall_score(truth, oof[k], average="macro"))
            rec[k].append(recall_score(truth, oof[k], average=None, labels=labels))
        print(f"  repeat {rep+1}/{N_REP}  " + "  ".join(
            f"{k}={arms[k][-1]:.3f}" for k in
            ("6_weighted", "6_undersampled", "4_collapsed_after",
             "4_merged_weighted", "4_merged_undersampled")), flush=True)

    res = {"n_episodes": int(len(X)), "n_features": len(reps),
           "train_fold_sizes": train_sizes,
           "uar": {k: [float(np.mean(v)), float(np.std(v))] for k, v in arms.items()},
           "recall": {k: {(names6 if k.startswith("6_") else names4)[i]:
                          round(float(np.mean([r[i] for r in rec[k]])), 3)
                          for i in range(len(rec[k][0]))} for k in arms}}
    OUT.write_text(json.dumps(res, indent=2))

    u = res["uar"]
    print(f"\ntraining rows per fold: {train_sizes}")
    print("\n=== 6-class problem (chance 0.167) ===")
    print(f"  class_weight balanced : {u['6_weighted'][0]:.3f} (sd {u['6_weighted'][1]:.3f})")
    print(f"  undersampled to equal : {u['6_undersampled'][0]:.3f} (sd {u['6_undersampled'][1]:.3f})")
    print(f"  difference            : {u['6_undersampled'][0]-u['6_weighted'][0]:+.3f}")
    print("\n=== 4-class problem, identical folds (chance 0.250) ===")
    print(f"  collapsed after 6     : {u['4_collapsed_after'][0]:.3f} (sd {u['4_collapsed_after'][1]:.3f})")
    print(f"  trained merged        : {u['4_merged_weighted'][0]:.3f} (sd {u['4_merged_weighted'][1]:.3f})")
    print(f"  trained merged + under: {u['4_merged_undersampled'][0]:.3f} (sd {u['4_merged_undersampled'][1]:.3f})")
    print(f"  merging gains         : {u['4_merged_weighted'][0]-u['4_collapsed_after'][0]:+.3f}")
    print("\n=== per-class recall ===")
    for k in ("6_weighted", "6_undersampled"):
        print(f"  {k}: {res['recall'][k]}")
    for k in ("4_collapsed_after", "4_merged_weighted", "4_merged_undersampled"):
        print(f"  {k}: {res['recall'][k]}")


if __name__ == "__main__":
    main()
