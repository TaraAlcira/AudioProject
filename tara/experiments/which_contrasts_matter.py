"""
Which contrasts drive the hyperfunctional vs psychogenic gain?

Answer: a roughly even split between F0 control and the cost-of-pitch-
change family, with EGG contact-quotient shift in every hard pair.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from contrast_vs_static_control import build_contrasts, zscore_within_sex, CSV

PAIRS = [
    ("hyperfunctional_dysphonia", "psychogenic_dysphonia"),
    ("functional_dysphonia", "psychogenic_dysphonia"),
]


def source_of(feat: str) -> str:
    if feat.startswith(("cq_shift", "cpps_cost", "hnr_cost", "jit_cost")):
        return "EGG/voice-quality cost of pitch change"
    if feat.startswith(("range", "up", "down", "updown", "glide", "sd_cost")):
        return "F0 control (pitch range / glide)"
    return "other"


def main():
    df = pd.read_csv(CSV)
    C = build_contrasts(df)
    meta = df.groupby("speaker_id").agg(label=("label", "first"), sex=("sex", "first"))
    C = C.reindex(meta.index)
    Cz = zscore_within_sex(C, meta["sex"])
    y = meta["label"]

    for a, b in PAIRS:
        m = y.isin([a, b])
        X, yb = Cz.loc[m], (y[m] == a).astype(int)
        imp = np.zeros(X.shape[1])
        for rep in range(5):
            skf = StratifiedKFold(5, shuffle=True, random_state=42 + rep)
            for tr, _ in skf.split(X, yb):
                clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                         num_leaves=15, class_weight="balanced",
                                         verbose=-1, random_state=42 + rep,
                                         importance_type="gain")
                clf.fit(X.iloc[tr], yb.iloc[tr])
                imp += clf.feature_importances_
        s = pd.Series(imp, index=X.columns).sort_values(ascending=False)
        s = s / s.sum()
        print(f"=== {a} vs {b} ===")
        print("top 12 contrast features by gain:")
        for f, v in s.head(12).items():
            print(f"   {v*100:5.1f}%  {f:<22} [{source_of(f)}]")
        grp = s.groupby(s.index.map(source_of)).sum().sort_values(ascending=False)
        print("  by source:")
        for k, v in grp.items():
            print(f"   {v*100:5.1f}%  {k}")
        print()


if __name__ == "__main__":
    main()
