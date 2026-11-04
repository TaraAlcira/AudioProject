"""
Control for pitch_contrast_test.py, which changed unit of analysis and
feature type at once. Holds the unit at the speaker and compares three
feature sets on identical folds: static only, contrast only, both.

Answer: contrasts lift the two hardest pairs (+0.107, +0.036) and add
almost nothing to pairs that already separated, which is what real
signal looks like rather than extra room to overfit.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
WORK = HERE.parent  # repo root
CSV = WORK / "results" / "features_subset1.csv"

VOWELS = ["a", "i", "u"]
F0 = "F0semitoneFrom27.5Hz_sma3nz_amean"
F0SD = "F0semitoneFrom27.5Hz_sma3nz_stddevNorm"
F0RANGE = "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"
META = ("speaker_id", "label", "sex", "age", "utterance")

PAIRS = [
    ("functional_dysphonia", "psychogenic_dysphonia"),
    ("functional_dysphonia", "hyperfunctional_dysphonia"),
    ("hyperfunctional_dysphonia", "psychogenic_dysphonia"),
    ("laryngitis", "healthy"),
    ("recurrent_laryngeal_paralysis", "healthy"),
]


def build_contrasts(df):
    def wide(col):
        return df.pivot_table(index="speaker_id", columns="utterance", values=col,
                              aggfunc="mean")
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


def zscore_within_sex(X, sex):
    X = X.copy()
    for s in sex.unique():
        idx = sex.index[sex == s]
        sub = X.loc[idx]
        X.loc[idx] = (sub - sub.mean()) / (sub.std() + 1e-9)
    return X


def pairwise_auc(X, y, a, b, n_rep=5, seed0=42):
    m = y.isin([a, b])
    Xb, yb = X.loc[m], (y[m] == a).astype(int)
    aucs = []
    for rep in range(n_rep):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed0 + rep)
        oof = np.full(len(yb), np.nan)
        for tr, te in skf.split(Xb, yb):
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                     num_leaves=15, class_weight="balanced",
                                     verbose=-1, random_state=seed0 + rep)
            clf.fit(Xb.iloc[tr], yb.iloc[tr])
            oof[te] = clf.predict_proba(Xb.iloc[te])[:, 1]
        aucs.append(roc_auc_score(yb, oof))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    df = pd.read_csv(CSV)
    # numeric columns only, and explicitly drop identifiers/demographics so
    # nothing separates classes on speaker id or age rather than on voice
    feat_cols = [c for c in df.select_dtypes(include="number").columns
                 if c not in ("speaker_id", "age")]

    static = df.groupby("speaker_id")[feat_cols].mean()
    contrast = build_contrasts(df)
    meta = df.groupby("speaker_id").agg(label=("label", "first"), sex=("sex", "first"))

    idx = static.index
    contrast = contrast.reindex(idx)
    sex, y = meta.loc[idx, "sex"], meta.loc[idx, "label"]

    S = zscore_within_sex(static, sex)
    C = zscore_within_sex(contrast, sex)
    B = pd.concat([S.add_prefix("s_"), C.add_prefix("c_")], axis=1)

    print(f"speakers {len(idx)} | STATIC {S.shape[1]} feats | "
          f"CONTRAST {C.shape[1]} feats | BOTH {B.shape[1]} feats\n")

    rows = []
    for a, b in PAIRS:
        r = {"pair": f"{a.split('_')[0]} vs {b.split('_')[0]}"}
        for name, X in (("STATIC", S), ("CONTRAST", C), ("BOTH", B)):
            m, sd = pairwise_auc(X, y, a, b)
            r[name] = m
            r[name + "_sd"] = sd
            print(f"  {r['pair']:<34} {name:<9} AUC={m:.3f} (±{sd:.3f})", flush=True)
        r["gain_both_over_static"] = r["BOTH"] - r["STATIC"]
        rows.append(r)
        print()

    res = pd.DataFrame(rows)
    res.to_csv(HERE / "contrast_vs_static_control.csv", index=False)
    print("=== SUMMARY: does adding contrasts beat speaker-averaged statics? ===")
    print(res[["pair", "STATIC", "CONTRAST", "BOTH", "gain_both_over_static"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
