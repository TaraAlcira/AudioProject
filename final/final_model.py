"""
Final model: Tara's LightGBM on the combined dataset, evaluated Sheylle's way.

Per training fold (nothing is fitted on test speakers):
  1. within-sex normalisation against the healthy training speakers (median / IQR)
  2. Tara's correlation clustering (|Spearman| > 0.9) + one representative per cluster
  3. LightGBM (Tara's speaker-level settings) and a logistic-regression baseline

Ablation over feature sets shows what each part adds:
  age + sex baseline | Tara eGeMAPS | Tara full (eGeMAPS + contrasts) | Sheylle features |
  combined | combined + physiology measures

Repeated 5-fold CV (stratified on diagnosis x sex, grouped by speaker) on folds 1-4,
then ONE test per feature set on the hold-out (fold 0).
The best set (by CV UAR) is refitted on all CV speakers -> TreeSHAP per diagnosis and sex,
summed into physiological groups.

Usage:  python final/final_model.py [--repeats 5]
Outputs in final/outputs/model/.
"""
import argparse
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from common import (CLASSES, HAVE_LGB, OUT, SEED, SHORT, SexNormaliser, cluster_representatives,  # noqa: E402
                    linear_shap, make_lgbm, make_logreg, phys_group, pretty, shap_values)

warnings.filterwarnings("ignore")


def feature_sets(cols):
    T = [c for c in cols if c.startswith("T__")]
    C = [c for c in cols if c.startswith("C__")]
    S = [c for c in cols if c.startswith("S__")]
    P = [c for c in cols if c.startswith("P__")]
    egemaps = [c for c in T if c[3:] not in {"f0_mean", "jitter_local", "shimmer_local", "hnr_mean", "cpps"}
               and "egg" not in c]
    sets = {"Tara: eGeMAPS": egemaps, "Tara: full (static + contrasts)": T + C,
            "Sheylle: per-task + EGG": S, "Combined": T + C + S}
    if P:
        sets["Combined + physiology"] = T + C + S + P
    return sets


class FoldModel:
    """normalise -> reduce -> fit; reusable for the final model and the app."""

    def __init__(self, cols, kind="lgbm", reduce=True):
        self.cols, self.kind, self.reduce = cols, kind, reduce

    def fit(self, df):
        h = df[df.label == "healthy"]
        self.norm = SexNormaliser().fit(h[self.cols], h.sex)
        Z = self.norm.transform(df[self.cols], df.sex)
        self.features = cluster_representatives(Z, df.label)[0] if self.reduce else list(self.cols)
        self.model = (make_lgbm() if self.kind == "lgbm" else make_logreg()).fit(Z[self.features], df.label)
        return self

    def transform(self, df):
        return self.norm.transform(df[self.cols], df.sex)[self.features]

    def predict(self, df):
        return self.model.predict(self.transform(df))

    def predict_proba(self, df):
        return self.model.predict_proba(self.transform(df))


class AgeSex:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, df):
        self.model = (make_lgbm() if self.kind == "lgbm" else make_logreg()).fit(self._X(df), df.label)
        return self

    def _X(self, df):
        return pd.DataFrame({"age": df.age.values, "sex_m": (df.sex == "m").astype(int).values})

    def predict(self, df):
        return self.model.predict(self._X(df))


def splits(cv, repeats):
    strat = cv.label + "_" + cv.sex
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r)
        for k, (tr, te) in enumerate(sgkf.split(cv, strat, groups=cv.speaker_id)):
            yield r, tr, te


def plot_cm(y, p, title, path):
    cm = confusion_matrix(y, p, labels=CLASSES, normalize="true")
    names = [SHORT[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > .55 else "#1a1a1a")
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_group_shares(shares, counts, path, min_n=15):
    """shares: DataFrame index (sex, group), columns = classes, values = % of |SHAP|."""
    groups = shares.loc["w"].index
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(groups) + 2.4), sharey=True)
    for ax, sex, ttl in zip(axes, ["w", "m"], ["Women", "Men"]):
        T = shares.loc[sex].reindex(groups)[CLASSES]
        im = ax.imshow(T.values, cmap="Purples", vmin=0, vmax=np.nanmax(shares.values), aspect="auto")
        for j, c in enumerate(CLASSES):
            n = counts.get((c, sex), 0)
            for i in range(len(groups)):
                if n < min_n:
                    continue
                ax.text(j, i, f"{T.values[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if T.values[i, j] > 0.6 * np.nanmax(shares.values) else "#1a1a1a")
            if n < min_n:
                ax.add_patch(plt.Rectangle((j - .5, -.5), 1, len(groups), color="#d9d9d9", zorder=2))
        ax.set_xticks(range(len(CLASSES)), [f"{SHORT[c]}\n(n={counts.get((c, sex), 0)})" for c in CLASSES],
                      rotation=35, ha="right", fontsize=9)
        ax.set_title(ttl)
    axes[0].set_yticks(range(len(groups)), groups, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.7, label="% of the model's evidence (mean |SHAP|)")
    fig.suptitle("Where the model's evidence for each diagnosis comes from, by physiological group",
                 fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(OUT / "dataset.csv"))
    ap.add_argument("--out", default=str(OUT / "model"))
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not HAVE_LGB:
        print("WARNING: lightgbm not installed - using sklearn HistGradientBoosting and linear SHAP "
              "as a stand-in. Install lightgbm for the real results.\n")

    df = pd.read_csv(args.data)
    cols = [c for c in df.columns if "__" in c]
    cv = df[df.fold != 0].reset_index(drop=True)
    hold = df[df.fold == 0].reset_index(drop=True)
    sets = feature_sets(cols)
    print(f"{len(cv)} CV speakers, {len(hold)} hold-out, {args.repeats}x5-fold CV, chance UAR = "
          f"{1 / len(CLASSES):.3f}")

    rows, oof_store = [], {}
    configs = [("Age + sex baseline", None)] + list(sets.items())
    for set_name, set_cols in configs:
        for kind in ("lgbm", "logreg"):
            t0 = time.time()
            uars, true, pred, nfeat = [], [], [], []
            for r, tr, te in splits(cv, args.repeats):
                m = AgeSex(kind) if set_cols is None else FoldModel(set_cols, kind)
                m.fit(cv.iloc[tr])
                p = m.predict(cv.iloc[te])
                uars.append(balanced_accuracy_score(cv.label.iloc[te], p))
                if r == 0:
                    true += list(cv.label.iloc[te])
                    pred += list(p)
                if set_cols is not None:
                    nfeat.append(len(m.features))
            m = (AgeSex(kind) if set_cols is None else FoldModel(set_cols, kind)).fit(cv)
            hp = m.predict(hold)
            rec = recall_score(true, pred, labels=CLASSES, average=None, zero_division=0)
            rows.append({"feature_set": set_name, "model": "LightGBM" if kind == "lgbm" else "LogReg",
                         "n_features_in": 2 if set_cols is None else len(set_cols),
                         "n_features_used": 2 if set_cols is None else int(np.median(nfeat)),
                         "cv_uar_mean": np.mean(uars), "cv_uar_sd": np.std(uars),
                         "holdout_uar": balanced_accuracy_score(hold.label, hp),
                         **{f"recall_{SHORT[c]}": v for c, v in zip(CLASSES, rec)}})
            oof_store[(set_name, kind)] = (true, pred, hp)
            print(f"  {set_name:32s} {rows[-1]['model']:8s} CV UAR {np.mean(uars):.3f} ± {np.std(uars):.3f}  "
                  f"hold-out {rows[-1]['holdout_uar']:.3f}  ({rows[-1]['n_features_used']} features, "
                  f"{time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    res.round(3).to_csv(out / "ablation_results.csv", index=False)

    # ---- best set: confusion matrices, final model, SHAP ---------------------
    best = res[(res.feature_set != "Age + sex baseline") & (res.model == "LightGBM")] \
        .sort_values("cv_uar_mean", ascending=False).iloc[0]
    true, pred, hp = oof_store[(best.feature_set, "lgbm")]
    plot_cm(true, pred, f"CV (repeat 1): {best.feature_set}, LightGBM\nUAR {best.cv_uar_mean:.3f}",
            out / "confusion_cv_best.png")
    plot_cm(hold.label, hp, f"HOLD-OUT: {best.feature_set}, LightGBM\nUAR {best.holdout_uar:.3f}",
            out / "confusion_holdout_best.png")

    final = FoldModel(sets[best.feature_set], "lgbm").fit(cv)
    joblib.dump({"model": final, "classes": list(final.model.classes_), "feature_set": best.feature_set,
                 "cols": final.cols, "features": final.features}, out / "final_model.joblib")
    Z = final.transform(cv)
    if HAVE_LGB:
        sv = shap_values(final.model, Z)
    else:
        sv = linear_shap(Z, cv.label)
    order = list(final.model.classes_)
    long = []
    for k, c in enumerate(order):
        for sex in ("w", "m"):
            msk = ((cv.label == c) & (cv.sex == sex)).values
            if not msk.any():
                continue
            imp = np.abs(sv[msk, k, :]).mean(0)
            for f, v in zip(final.features, imp):
                long.append({"diagnosis": c, "sex": sex, "n": int(msk.sum()), "feature": f,
                             "feature_label": pretty(f), "physiology_group": phys_group(f),
                             "source": f.split("__")[0], "mean_abs_shap": v})
    shap_long = pd.DataFrame(long)
    shap_long["rank"] = shap_long.groupby(["diagnosis", "sex"]).mean_abs_shap.rank(ascending=False)
    shap_long.round(5).to_csv(out / "shap_per_diagnosis_sex.csv", index=False)

    g = shap_long.groupby(["sex", "physiology_group", "diagnosis"]).mean_abs_shap.sum().unstack()
    shares = 100 * g / g.groupby(level="sex").transform("sum")
    shares.round(1).to_csv(out / "shap_share_by_physiology_group.csv")
    counts = cv.groupby(["label", "sex"]).size().to_dict()
    plot_group_shares(shares, counts, out / "shap_share_by_physiology_group.png")
    src = shap_long.groupby(["sex", "source", "diagnosis"]).mean_abs_shap.sum().unstack()
    (100 * src / src.groupby(level="sex").transform("sum")).round(1).to_csv(out / "shap_share_by_source.csv")

    print(f"\nBest: {best.feature_set} / LightGBM - CV UAR {best.cv_uar_mean:.3f}, "
          f"hold-out {best.holdout_uar:.3f}, {len(final.features)} features after reduction")
    print("\nShare of the model's evidence per physiological group (%, both sexes pooled):")
    pooled = shap_long.groupby(["physiology_group", "diagnosis"]).mean_abs_shap.sum().unstack()
    print((100 * pooled / pooled.sum()).round(0)[CLASSES].rename(columns=SHORT).to_string())
    print("\nTop 5 features per diagnosis (women | men):")
    for c in CLASSES:
        for sex in ("w", "m"):
            t = shap_long[(shap_long.diagnosis == c) & (shap_long.sex == sex)].nsmallest(5, "rank")
            print(f"  {SHORT[c]:13s} {sex}: " + "; ".join(t.feature_label))
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
