"""
Build the combined speaker-level table: one row per speaker, Sheylle's cohort and folds,
Tara's speaker-level features + pitch contrasts, Sheylle's per-task + physiology features.

Cohort rules (decided together):
  * speakers in BOTH tables with the SAME diagnosis (joined on speaker_id + label);
  * Sheylle's folds: fold 0 = demo hold-out, never trained on;
  * healthy speakers aged >= --healthy-min-age (default 40) to remove the age confound;
  * spasmodic dysphonia excluded (too few speakers).

Usage (from the repo root):
    python final/build_dataset.py
    python final/build_dataset.py --sheylle sheylle/outputs --tara tara/results/features_subset1.csv
Writes final/outputs/dataset.csv and final/outputs/feature_info.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABEL_EN, OUT, ROOT, SOURCES, phys_group, source_of

NON_FEATURE = {"speaker_id", "sex", "age", "label", "utterance", "recording_type"}
TARA_DROP = {"egg_n_cycles"}                                   # bookkeeping count
SHEYLLE_DROP = ("duration_s", "voiced_frames", "egg_cycles", "egg_f0_mean")
ZERO_IF_NAN = ("voice_breaks_pct", "unvoiced_frac_pct")        # Praat prints "0" without %
VOWELS = ["a", "i", "u"]
F0, F0SD, F0RANGE = ("F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
                     "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2")


def tara_contrasts(df):
    """Copied from Tara's speaker_level_model.build_contrast_features (unchanged logic)."""
    def wide(col):
        return df.pivot_table(index="speaker_id", columns="utterance", values=col, aggfunc="mean")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheylle", default=str(ROOT / "sheylle" / "outputs"))
    ap.add_argument("--tara", default=str(ROOT / "tara" / "results" / "features_subset1.csv"))
    ap.add_argument("--healthy-min-age", type=float, default=40)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Sheylle: cohort, folds, per-task features ---------------------------
    sh = pd.read_csv(Path(args.sheylle) / "features.csv")
    sh = sh[sh.in_classifier.astype(bool)].copy()
    sh["label"] = sh.label.map(LABEL_EN)
    for c in sh.columns:
        if c.endswith(ZERO_IF_NAN):
            sh[c] = sh[c].fillna(0)
    s_feats = [c for c in sh.columns if "__" in c and not c.endswith(SHEYLLE_DROP)
               and not (c.endswith("__h1_h2_db") and not c.startswith("a_"))]
    sh = sh[(sh.label != "healthy") | (sh.age >= args.healthy_min_age)]
    meta = sh[["speaker_id", "session_id", "label", "sex", "age", "fold"]]
    S = sh[["speaker_id"] + s_feats].rename(columns={c: f"S__{c}" for c in s_feats})

    phys = Path(args.sheylle) / "physiology" / "physiology_measures_per_speaker.csv"
    if phys.exists():
        p = pd.read_csv(phys)
        pcols = [c for c in p.columns if c.startswith("x__") or c == "a_n__egg_shape_irreg"]
        pcols = [c for c in pcols if c != "x__level"]
        P = p[["session_id"] + pcols].rename(columns={c: "P__" + c.replace("x__", "").replace("a_n__", "")
                                                      for c in pcols})
        P = sh[["speaker_id", "session_id"]].merge(P, on="session_id").drop(columns="session_id")
        print(f"Sheylle physiology measures: {len(pcols)} columns")
    else:
        P = None
        print(f"(no {phys} - run sheylle step 6 to add the physiology measures)")

    # ---- Tara: speaker-level static means + contrasts ----------------------
    ta = pd.read_csv(args.tara)
    num = [c for c in ta.select_dtypes("number").columns if c not in NON_FEATURE | TARA_DROP]
    T = ta.groupby(["speaker_id", "label"])[num].mean().add_prefix("T__").reset_index()
    C = tara_contrasts(ta).add_prefix("C__").reset_index()

    # ---- Join on speaker AND diagnosis -------------------------------------
    df = meta.merge(T, on=["speaker_id", "label"], how="inner")
    lost = meta[~meta.set_index(["speaker_id", "label"]).index.isin(df.set_index(["speaker_id", "label"]).index)]
    df = df.merge(C, on="speaker_id", how="left").merge(S, on="speaker_id", how="left")
    if P is not None:
        df = df.merge(P, on="speaker_id", how="left")
    df = df.reset_index(drop=True)

    feat = [c for c in df.columns if "__" in c]
    df = df.loc[:, [c for c in df.columns if c not in feat] + [c for c in feat if df[c].notna().mean() > 0.5]]
    feat = [c for c in df.columns if "__" in c]
    info = pd.DataFrame({"feature": feat, "source": [SOURCES[source_of(c)] for c in feat],
                         "physiology_group": [phys_group(c) for c in feat],
                         "missing_pct": [round(100 * df[c].isna().mean(), 1) for c in feat]})
    df.to_csv(out / "dataset.csv", index=False)
    info.to_csv(out / "feature_info.csv", index=False)

    print(f"\nCombined cohort: {len(df)} speakers ({(df.fold != 0).sum()} CV, {(df.fold == 0).sum()} hold-out), "
          f"healthy aged {args.healthy_min_age:g}+")
    print(pd.crosstab(df.label, [df.fold == 0, df.sex], margins=True)
          .rename(columns={False: "CV", True: "hold-out"}).to_string())
    print(f"\nSheylle speakers with no matching speaker + diagnosis in Tara's table (dropped): {len(lost)}")
    print(lost.label.value_counts().to_string())
    print(f"\n{len(feat)} features by source and physiology group:")
    print(pd.crosstab(info.physiology_group, info.source.str.split(":").str[1].str.strip()).to_string())
    print(f"\nWrote {out / 'dataset.csv'} and {out / 'feature_info.csv'}")


if __name__ == "__main__":
    main()
