"""
First pass: do within-speaker pitch contrasts carry signal that the
row-independent static features cannot express? Builds 51 contrast
features and tests them on their own.

Answer: 6-class UAR 0.257 against 0.167 chance. See
contrast_vs_static_control.py for the control that isolates the effect.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, recall_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")

WORK = Path(__file__).resolve().parent.parent  # repo root
CSV = WORK / "results" / "features_subset1.csv"

VOWELS = ["a", "i", "u"]
F0 = "F0semitoneFrom27.5Hz_sma3nz_amean"
F0SD = "F0semitoneFrom27.5Hz_sma3nz_stddevNorm"
F0RANGE = "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"


def build_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per speaker, columns = within-speaker contrasts across pitch conditions."""
    meta = df.groupby("speaker_id").agg(label=("label", "first"), sex=("sex", "first"),
                                        age=("age", "first"))
    # wide: speaker x utterance for each base feature
    def wide(col):
        return df.pivot_table(index="speaker_id", columns="utterance", values=col,
                              aggfunc="mean")

    w_f0, w_f0sd = wide(F0), wide(F0SD)
    w_f0rng = wide(F0RANGE)
    w_cq, w_cpps = wide("egg_cq_mean"), wide("cpps")
    w_jit, w_hnr = wide("jitter_local"), wide("hnr_mean")

    out = {}
    for v in VOWELS:
        n, h, l, g = f"{v}_n", f"{v}_h", f"{v}_l", f"{v}_lhl"
        have = lambda t, w: w[t] if t in w.columns else pd.Series(np.nan, index=w.index)

        # pitch control: how much range the speaker actually produced on command
        out[f"range_{v}"] = have(h, w_f0) - have(l, w_f0)
        out[f"up_{v}"] = have(h, w_f0) - have(n, w_f0)
        out[f"down_{v}"] = have(n, w_f0) - have(l, w_f0)
        # asymmetry: can they go up but not down, or vice versa
        out[f"updown_asym_{v}"] = out[f"up_{v}"] - out[f"down_{v}"]
        # glide performance
        out[f"glide_sd_{v}"] = have(g, w_f0sd)
        out[f"glide_range_{v}"] = have(g, w_f0rng)
        # cost of pitching up: does voice quality collapse at high pitch
        out[f"cpps_cost_up_{v}"] = have(n, w_cpps) - have(h, w_cpps)
        out[f"jit_cost_up_{v}"] = have(h, w_jit) - have(n, w_jit)
        out[f"hnr_cost_up_{v}"] = have(n, w_hnr) - have(h, w_hnr)
        # laryngeal adjustment: contact quotient shift with pitch
        out[f"cq_shift_up_{v}"] = have(h, w_cq) - have(n, w_cq)
        out[f"cq_shift_dn_{v}"] = have(l, w_cq) - have(n, w_cq)
        # instability at the extremes relative to normal
        out[f"sd_cost_up_{v}"] = have(h, w_f0sd) - have(n, w_f0sd)
        out[f"sd_cost_dn_{v}"] = have(l, w_f0sd) - have(n, w_f0sd)

    X = pd.DataFrame(out)
    # cross-vowel consistency: does the speaker behave the same on /a/ /i/ /u/
    for stem in ["range", "up", "down", "glide_sd", "cpps_cost_up", "cq_shift_up"]:
        cols = [f"{stem}_{v}" for v in VOWELS]
        X[f"{stem}_MEAN"] = X[cols].mean(axis=1)
        X[f"{stem}_CV"] = X[cols].std(axis=1) / (X[cols].mean(axis=1).abs() + 1e-6)

    X = X.join(meta)
    return X


def zscore_within_sex(X: pd.DataFrame, feat_cols: list) -> pd.DataFrame:
    X = X.copy()
    for s, idx in X.groupby("sex").groups.items():
        sub = X.loc[idx, feat_cols]
        X.loc[idx, feat_cols] = (sub - sub.mean()) / (sub.std() + 1e-9)
    return X


def pairwise_auc(X, y, feat_cols, a, b, n_rep=5, seed0=42):
    m = y.isin([a, b])
    Xb, yb = X.loc[m, feat_cols], (y[m] == a).astype(int)
    if yb.sum() < 10 or (1 - yb).sum() < 10:
        return np.nan, np.nan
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


def multiclass_uar(X, y, feat_cols, n_rep=5, seed0=42):
    uars = []
    for rep in range(n_rep):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed0 + rep)
        oof = np.empty(len(y), dtype=object)
        for tr, te in skf.split(X[feat_cols], y):
            clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                     num_leaves=15, class_weight="balanced",
                                     verbose=-1, random_state=seed0 + rep)
            clf.fit(X[feat_cols].iloc[tr], y.iloc[tr])
            oof[te] = clf.predict(X[feat_cols].iloc[te])
        uars.append(recall_score(y, oof, average="macro"))
    return float(np.mean(uars)), float(np.std(uars))


def main():
    df = pd.read_csv(CSV)
    X = build_contrasts(df)
    feat_cols = [c for c in X.columns if c not in ("label", "sex", "age")]
    print(f"speakers: {len(X)}   contrast features: {len(feat_cols)}")
    print(f"NaN rate across contrast features: {X[feat_cols].isna().mean().mean():.3f}")
    print()

    Xz = zscore_within_sex(X, feat_cols)
    y = Xz["label"]

    print("=== 6-class speaker-level UAR, CONTRAST FEATURES ONLY ===")
    u, s = multiclass_uar(Xz, y, feat_cols)
    print(f"UAR = {u:.3f} (std {s:.3f})   [chance = {1/6:.3f}]")
    print()

    print("=== pairwise AUC on CONTRAST FEATURES ONLY ===")
    trio = ["functional_dysphonia", "hyperfunctional_dysphonia", "psychogenic_dysphonia"]
    others = ["healthy", "laryngitis", "recurrent_laryngeal_paralysis"]
    pairs = []
    allc = trio + others
    for i in range(len(allc)):
        for j in range(i + 1, len(allc)):
            pairs.append((allc[i], allc[j]))
    rows = []
    for a, b in pairs:
        m, sd = pairwise_auc(Xz, y, feat_cols, a, b)
        rows.append({"a": a, "b": b, "auc": m, "std": sd})
    res = pd.DataFrame(rows).sort_values("auc")
    for _, r in res.iterrows():
        tag = "  <-- functional trio" if (r.a in trio and r.b in trio) else ""
        print(f"  AUC={r.auc:.3f} (±{r['std']:.3f})  {r.a} vs {r.b}{tag}")
    res.to_csv(Path(__file__).parent / "pitch_contrast_pairwise.csv", index=False)
    print()
    print("saved pitch_contrast_pairwise.csv")


if __name__ == "__main__":
    main()
