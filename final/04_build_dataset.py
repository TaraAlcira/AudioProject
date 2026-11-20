"""
Step 4 - Speaker-level dataset for modelling: one row per diagnostic episode (speaker_id, label).

Column prefixes:
  T__  T's features averaged over all of the episode's recordings (her load_speaker_data "spk_")
  C__  T's within-speaker pitch contrasts (her build_contrast_features "ctr_", logic unchanged)
  P__  S's physiology features:
         egg_rise_frac, egg_periodicity_med, mic_egg_agreement, egg_shape_irreg  (mean over sustained vowels)
         inconsistency, inconsistency_adj, sentence_vowel_gap                    (consistency across tasks)
  S__  S's per-task features, S__<task>__<feature>, only if step 3b has been run

The consistency measures z-score each task against healthy speakers of the same sex. That
reference, and the severity correction in inconsistency_adj, use only speakers OUTSIDE the
hold-out (fold != 0), so the hold-out stays unseen.

Usage:   python final/04_build_dataset.py
Outputs (final/outputs/dataset/):
    dataset.csv          meta (speaker_id, label, sex, age, fold, demo_holdout, source) + T__/C__/P__ features
    feature_info.csv     every feature: source, physiology group, % missing
    egg_mean_cycles.csv  average EGG cycle (/a/ normal) per episode, for the physiology figure and the app
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).absolute().parent))
from config import (CONSISTENCY_FEATURES, CONSISTENCY_TASKS, OUT, PHYSIO_RECORDING, SUSTAINED,  # noqa: E402
                    phys_group)

KEY = ["speaker_id", "label"]
META = {"speaker_id", "session_id", "sex", "age", "label", "fold", "utterance", "recording_type"}
DROP = {"egg_n_cycles"}                       # bookkeeping count, not a voice feature
VOWELS = ["a", "i", "u"]
F0, F0SD, F0RANGE = ("F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
                     "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2")
SOURCE = {"T": "Tara: eGeMAPS + Praat + EGG (mean over recordings)", "C": "Tara: pitch contrasts",
          "P": "Sheylle: physiology", "S": "Sheylle: per-task features"}


def tara_contrasts(df):
    """Tara's speaker_level_model.build_contrast_features, unchanged."""
    def wide(col):
        return df.pivot_table(index=KEY, columns="utterance", values=col, aggfunc="mean")
    w_f0, w_f0sd, w_f0rng = wide(F0), wide(F0SD), wide(F0RANGE)
    w_cq, w_cpps = wide("egg_cq_mean"), wide("cpps")
    w_jit, w_hnr = wide("jitter_local"), wide("hnr_mean")
    out = {}
    for v in VOWELS:
        n, h, l, g = f"{v}_n", f"{v}_h", f"{v}_l", f"{v}_lhl"
        get = lambda t, w: w[t] if t in w.columns else pd.Series(np.nan, index=w.index)  # noqa: E731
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


def consistency(rec, meta):
    """Sheylle's step-6 consistency measures, per episode."""
    tasks = [t for t in CONSISTENCY_TASKS if t in set(rec.utterance)]
    per = rec[rec.utterance.isin(tasks)].groupby(KEY + ["utterance"])[list(CONSISTENCY_FEATURES)].mean()
    per = per.unstack("utterance")                                   # columns: (feature, task)
    m = meta.set_index(KEY).reindex(per.index)
    is_healthy = m.index.get_level_values("label") == "healthy"
    ref = pd.Series(is_healthy & (m.fold != 0).values, index=m.index)  # healthy, outside the hold-out
    Z = pd.DataFrame(index=per.index, columns=per.columns, dtype=float)
    for sex in ("w", "m"):
        s = (m.sex == sex).values
        h = per[s & ref.values]
        iqr = (h.quantile(.75) - h.quantile(.25)).replace(0, np.nan).fillna(1.0)
        Z.loc[s] = (per[s] - h.median()) / iqr
    for f, sign in CONSISTENCY_FEATURES.items():
        Z[f] = (sign * Z[f]).clip(-10, 10)
    sd = pd.concat([Z[f].std(axis=1).where(Z[f].notna().sum(axis=1) >= 3) for f in CONSISTENCY_FEATURES], axis=1)
    out = pd.DataFrame(index=per.index)
    out["inconsistency"] = sd.mean(axis=1)
    level = Z.mean(axis=1)
    vowel_tasks = [t for t in tasks if t != "phrase"]
    if "phrase" in tasks:
        out["sentence_vowel_gap"] = (Z.xs("phrase", axis=1, level=1).mean(axis=1)
                                     - Z.loc[:, Z.columns.get_level_values(1).isin(vowel_tasks)].mean(axis=1))
    out["inconsistency_adj"] = np.nan
    for sex in ("w", "m"):
        s = (m.sex == sex).values & out.inconsistency.notna().values & level.notna().values
        fit = s & (m.fold != 0).values
        if fit.sum() > 10:
            b = np.polyfit(level[fit], out.inconsistency[fit], 1)
            out.loc[s, "inconsistency_adj"] = out.inconsistency[s] - np.polyval(b, level[s])
    return out


def sheylle_block(s):
    """S's per-task features: mean over the episode's sessions, one column per task x feature."""
    feats = [c for c in s.select_dtypes("number").columns if c not in META | {"session_id"} | set(PHYSIO_RECORDING)]
    wide = s.groupby(KEY + ["utterance"])[feats].mean().unstack("utterance")
    wide.columns = [f"S__{t}__{f}" for f, t in wide.columns]
    return wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(OUT / "features"))
    ap.add_argument("--cohort", default=str(OUT / "cohort"))
    ap.add_argument("--out", default=str(OUT / "dataset"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rec = pd.read_csv(Path(args.features) / "features_recordings.csv")
    ep = pd.read_csv(Path(args.cohort) / "episodes.csv")
    feat_cols = [c for c in rec.select_dtypes("number").columns if c not in META | DROP]
    tara_cols = [c for c in feat_cols if c not in PHYSIO_RECORDING]

    T = rec.groupby(KEY)[tara_cols].mean().add_prefix("T__")
    C = tara_contrasts(rec).add_prefix("C__")
    phys = [c for c in PHYSIO_RECORDING if c in rec]
    P1 = rec[rec.utterance.isin(SUSTAINED)].groupby(KEY)[phys].mean()
    P2 = consistency(rec, ep)
    P = P1.join(P2, how="outer").add_prefix("P__")

    meta = ep.set_index(KEY)[["sex", "age", "fold", "demo_holdout", "source", "n_sessions"]]
    meta["n_recordings"] = rec.groupby(KEY).size()
    df = meta.join(T, how="inner").join(C).join(P)
    s_path = Path(args.features) / "features_sheylle.csv"
    if s_path.exists():
        df = df.join(sheylle_block(pd.read_csv(s_path)))
    else:
        print(f"No {s_path.name} yet (step 3b), building without the S block.")
    df = df.reset_index()
    feats = [c for c in df.columns if "__" in c]
    keep = [c for c in feats if df[c].notna().mean() >= 0.5]
    dropped = sorted(set(feats) - set(keep))
    df = df[[c for c in df.columns if c not in feats] + keep]
    df.to_csv(out / "dataset.csv", index=False)

    info = pd.DataFrame({"feature": keep, "source": [SOURCE[c[0]] for c in keep],
                         "physiology_group": [phys_group(c) for c in keep],
                         "missing_pct": [round(100 * df[c].isna().mean(), 1) for c in keep]})
    info.to_csv(out / "feature_info.csv", index=False)

    cyc_path = Path(args.features) / "egg_cycles.csv"
    if cyc_path.exists():
        cyc = pd.read_csv(cyc_path)
        cyc = cyc[cyc.utterance == "a_n"].merge(rec[["session_id", "speaker_id", "label"]].drop_duplicates(),
                                                 on="session_id")
        cyc.groupby(KEY)[[c for c in cyc.columns if c.startswith("p")]].mean().round(4) \
           .to_csv(out / "egg_mean_cycles.csv")

    print(f"{len(df)} episodes ({(df.fold != 0).sum()} CV, {(df.fold == 0).sum()} hold-out), "
          f"{len(keep)} features")
    print(info.groupby(["source"]).size().to_string())
    if dropped:
        print(f"Dropped {len(dropped)} features with > 50% missing: {dropped[:8]}{' ...' if len(dropped) > 8 else ''}")
    print("\nFeatures per physiology group:")
    print(pd.crosstab(info.physiology_group, info.source.str[0]).to_string())
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
