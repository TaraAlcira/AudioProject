"""
Six-class UAR, pre-EGG vs EGG-enriched feature set, identical folds.
Writes JSON as it goes so a kill cannot lose the result.

Answer: 0.305 vs 0.317, about one standard deviation, and not
corroborated by the pairwise matrix.
"""
import json
import sys
import time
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

OUT = Path(__file__).resolve().parent / "uar_compare.json"
RESULTS = {}


def save():
    OUT.write_text(json.dumps(RESULTS, indent=2))


def run(tag, csv_path):
    slm.FEATURES_CSV = csv_path           # module reads this at call time
    X, y, meta, present, groups = slm.load_speaker_data()
    Xf = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X),
                      columns=X.columns, index=X.index)
    cmap = cluster_correlated_features(Xf, list(X.columns), CORR_THRESHOLD)
    reps = select_cluster_representatives(Xf, y.values, list(X.columns), cmap)
    Xr = X[reps]
    print(f"[{tag}] {X.shape[1]} raw -> {len(reps)} modelled features", flush=True)

    uars, per_class = [], []
    for rep in range(10):
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep)
        oof = np.full(len(y), -1)
        for tr, te in skf.split(Xr, y, groups=groups):
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                   num_leaves=15, class_weight="balanced",
                                   verbose=-1, random_state=42)
            m.fit(Xr.iloc[tr], y.iloc[tr])
            oof[te] = m.predict(Xr.iloc[te])
        assert (oof >= 0).all()
        uars.append(recall_score(y, oof, average="macro"))
        per_class.append(recall_score(y, oof, average=None,
                                      labels=range(len(present))))
        print(f"[{tag}] repeat {rep+1}/10: UAR={uars[-1]:.3f}  "
              f"({time.strftime('%H:%M:%S')})", flush=True)
        RESULTS[tag] = {
            "n_features": len(reps),
            "repeats_done": len(uars),
            "uar_mean": float(np.mean(uars)),
            "uar_std": float(np.std(uars)),
            "per_class": {present[i]: round(float(np.mean([p[i] for p in per_class])), 3)
                          for i in range(len(present))},
        }
        save()
    print(f"[{tag}] FINAL UAR = {np.mean(uars):.3f} (std {np.std(uars):.3f})", flush=True)


run("preEGG", W / "results" / "features_subset1_preEGG.csv")
run("withEGG", W / "results" / "features_subset1_egg.csv")
print("\n=== SUMMARY ===")
for k, v in RESULTS.items():
    print(f"{k:8} UAR={v['uar_mean']:.3f} (sd {v['uar_std']:.3f})  "
          f"{v['n_features']} features")
    print(f"         {v['per_class']}")
save()
