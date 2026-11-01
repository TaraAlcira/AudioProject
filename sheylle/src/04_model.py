"""
Step 4 - Multiclass classifier on unseen speakers + vowel vs sentence comparison.

* Classes: speakers with in_classifier == True (spasmodic dysphonia excluded),
  healthy speakers restricted to age >= --healthy-min-age (age matching).
* Folds come from speakers_clean.csv: folds 1-4 = cross-validation,
  fold 0 = demo hold-out (only used once, for the final test).
* Every feature is normalised WITHIN SEX against the HEALTHY TRAINING speakers
  (median / IQR), fitted inside each training fold only -> no leakage.
* Metric: UAR (unweighted average recall = balanced accuracy) + confusion matrix.

Usage:
    python src/04_model.py --out outputs

Outputs (in --out/model):
    results.csv                 feature set x model: CV UAR (mean, sd), hold-out UAR, recall per class
    confusion_<set>_<model>.png row-normalised confusion matrices (CV and hold-out)
    oof_predictions.csv         out-of-fold predictions for every CV speaker
    final_model.joblib          best model trained on folds 1-4 (for the web app)
    healthy_reference.csv       per sex: 5th / 50th / 95th percentile of each feature (age-matched healthy)
"""
import argparse
import warnings
from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

# NaN in these Praat voice-report fields means "0" (Praat omits the % sign at zero)
ZERO_IF_NAN = ["voice_breaks_pct", "unvoiced_frac_pct"]
# bookkeeping columns, not voice features
DROP_SUFFIX = ["duration_s", "voiced_frames", "egg_cycles"]
EGG_TAG = "__egg_"
EGG_EXTRA = "mic_egg_agreement"

SHORT = {"healthy": "Healthy", "Hyperfunktionelle Dysphonie": "Hyperfunct.",
         "Rekurrensparese": "Rek.parese", "Laryngitis": "Laryngitis",
         "Funktionelle Dysphonie": "Funct.", "Psychogene Dysphonie": "Psychogen",
         "Spasmodische Dysphonie": "Spasmodic"}

class SexNormaliser:
    """z-like scores: (x - healthy median) / healthy IQR, per sex, fitted on training data."""

    def fit(self, X, sex, healthy):
        self.stats = {}
        for s in ("m", "w"):
            ref = X[(sex == s) & healthy]
            med = ref.median()
            iqr = (ref.quantile(0.75) - ref.quantile(0.25)).replace(0, np.nan)
            self.stats[s] = (med, iqr.fillna(ref.std()).replace(0, 1.0))
        return self

    def transform(self, X, sex):
        Z = X.copy()
        for s, (med, iqr) in self.stats.items():
            m = sex == s
            Z.loc[m] = ((X.loc[m] - med) / iqr).clip(-10, 10)
        return Z


TASK_ORDER = ["a_n", "a_h", "a_l", "a_lhl", "i_n", "u_n", "phrase"]

def feature_sets(cols):
    """One set per task (microphone only), plus combinations. Keys are the table rows."""
    def mic(task):
        return [c for c in cols if c.startswith(task + "__") and EGG_TAG not in c and EGG_EXTRA not in c]
    egg_of = lambda tasks: [c for c in cols if c.split("__")[0] in tasks and (EGG_TAG in c or EGG_EXTRA in c)]
    tasks = [t for t in TASK_ORDER if mic(t)] + sorted({c.split("__")[0] for c in cols} - set(TASK_ORDER))
    sets = {t: mic(t) for t in tasks}
    vowels = [t for t in tasks if t != "phrase"]
    if "a_n" in tasks and "phrase" in tasks:
        sets["a_n+phrase"] = mic("a_n") + mic("phrase")
        sets["a_n+phrase+EGG"] = sets["a_n+phrase"] + egg_of(["a_n", "phrase"])
    if len(vowels) > 1:
        sets["all vowel tasks"] = sum((mic(t) for t in vowels), [])
    if len(tasks) > 2:
        sets["all tasks"] = sum((mic(t) for t in tasks), [])
        sets["all tasks+EGG"] = sets["all tasks"] + egg_of(tasks)
    return sets

def models():
    return {
        "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000)),
        "forest": make_pipeline(SimpleImputer(strategy="median"),
                                RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
    }


def fit_predict(model, df_tr, df_te, cols, normalise=True, healthy_ref=None):
    """healthy_ref: healthy training speakers used for normalisation (default: those in df_tr)."""
    Xtr, Xte = df_tr[cols], df_te[cols]
    norm = None
    if normalise:
        ref = healthy_ref if healthy_ref is not None else df_tr[df_tr.label == "healthy"]
        norm = SexNormaliser().fit(ref[cols], ref.sex, pd.Series(True, index=ref.index))
        Xtr, Xte = norm.transform(Xtr, df_tr.sex), norm.transform(Xte, df_te.sex)
    m = clone(model).fit(Xtr, df_tr.label)
    return m.predict(Xte), m.predict_proba(Xte), m, norm


def pairwise_analysis(cv, classes, cols, mdir):
    """For every pair of classes: CV UAR of voice features vs the age+sex baseline."""
    rows = []
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            d = cv[cv.label.isin([a, b])]
            res = {"voice": [], "age+sex": []}
            for k in sorted(d.fold.unique()):
                tr, te = d[d.fold != k], d[d.fold == k]
                ref = cv[(cv.label == "healthy") & (cv.fold != k)]
                p, _, _, _ = fit_predict(models()["logreg"], tr, te, cols, True, ref)
                res["voice"].append(balanced_accuracy_score(te.label, p))
                p, _, _, _ = fit_predict(models()["logreg"], tr, te, ["age", "sex_m"], False)
                res["age+sex"].append(balanced_accuracy_score(te.label, p))
            rows.append({"class_a": a, "class_b": b, "voice_uar": np.mean(res["voice"]), "agesex_uar": np.mean(res["age+sex"])})
    pw = pd.DataFrame(rows)
    pw["gain_over_agesex"] = pw.voice_uar - pw.agesex_uar
    pw.round(3).to_csv(mdir / "pairwise_voice_vs_agesex.csv", index=False)

    n = len(classes)
    M = np.full((n, n), np.nan)
    G = np.full((n, n), np.nan)
    for r in pw.itertuples():
        i, j = classes.index(r.class_a), classes.index(r.class_b)
        M[j, i] = r.voice_uar
        G[j, i] = r.gain_over_agesex
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(G, cmap="RdBu", vmin=-0.2, vmax=0.2)
    names = [SHORT.get(c, c) for c in classes]
    ax.set_xticks(range(n), names, rotation=40, ha="right")
    ax.set_yticks(range(n), names)
    for i in range(n):
        for j in range(n):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}\n({G[i, j]:+.2f})", ha="center", va="center", fontsize=8)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("UAR gain of voice over age+sex baseline")
    ax.set_title("Pairwise separability: voice UAR (gain vs age+sex)", fontsize=11)
    fig.tight_layout()
    fig.savefig(mdir / "pairwise_separability.png", dpi=150)
    plt.close(fig)
    return pw


def plot_cm(y, p, classes, title, path):
    cm = confusion_matrix(y, p, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    names = [SHORT.get(c, c) for c in classes]
    ax.set_xticks(range(len(classes)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), names)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.55 else "#1a1a1a", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--healthy-min-age", type=float, default=40)
    args = ap.parse_args()

    out = Path(args.out)
    mdir = out / "model"
    mdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out / "features.csv")
    for c in df.columns:
        if any(c.endswith("__" + z) for z in ZERO_IF_NAN):
            df[c] = df[c].fillna(0)
    feat_cols = [c for c in df.columns if "__" in c and not any(c.endswith(s) for s in DROP_SUFFIX)
                 and not (c.endswith("__h1_h2_db") and not c.startswith("a_"))]   # H1-H2 only valid on /a/

    df = df[df.in_classifier.astype(bool)]
    df = df[(df.label != "healthy") | (df.age >= args.healthy_min_age)].reset_index(drop=True).copy()
    classes = ["healthy"] + sorted(c for c in df.label.unique() if c != "healthy")
    cv = df[df.fold != 0].reset_index(drop=True).copy()
    hold = df[df.fold == 0].reset_index(drop=True).copy()
    print(f"Speakers: {len(df)} ({len(cv)} CV, {len(hold)} hold-out); "
          f"healthy age >= {args.healthy_min_age:g}")
    print(pd.crosstab(df.label, df.sex, margins=True).to_string())
    print(f"Chance UAR = {1 / len(classes):.3f}\n")

    sets = feature_sets(feat_cols)
    sets_with_baseline = {"age+sex baseline": None, **sets}
    df["sex_m"] = (df.sex == "m").astype(int)
    cv["sex_m"], hold["sex_m"] = (cv.sex == "m").astype(int), (hold.sex == "m").astype(int)

    rows, oof_all = [], []
    for set_name, cols in sets_with_baseline.items():
        for mname, model in models().items():
            use_cols = ["age", "sex_m"] if cols is None else cols
            normalise = cols is not None
            fold_uar, oof = [], []
            for k in sorted(cv.fold.unique()):
                tr, te = cv[cv.fold != k], cv[cv.fold == k]
                pred, _, _, _ = fit_predict(model, tr, te, use_cols, normalise)
                fold_uar.append(balanced_accuracy_score(te.label, pred))
                oof.append(pd.DataFrame({"session_id": te.session_id.values, "true": te.label.values, "pred": pred, "set": set_name, "model": mname}))
            oof = pd.concat(oof)
            hpred, _, _, _ = fit_predict(model, cv, hold, use_cols, normalise)
            rec = recall_score(oof.true, oof.pred, labels=classes, average=None, zero_division=0)
            rows.append({"feature_set": set_name, "model": mname, "n_features": len(use_cols),
                         "cv_uar_mean": np.mean(fold_uar), "cv_uar_sd": np.std(fold_uar),
                         "holdout_uar": balanced_accuracy_score(hold.label, hpred),
                         **{f"recall_{SHORT[c]}": r for c, r in zip(classes, rec)}})
            oof_all.append(oof)
            print(f"  {set_name:22s} {mname:7s}  CV UAR {np.mean(fold_uar):.3f} ± {np.std(fold_uar):.3f}"
                  f"   hold-out {rows[-1]['holdout_uar']:.3f}")
            if cols is not None:
                plot_cm(oof.true, oof.pred, classes,
                        f"{set_name} / {mname} - CV (UAR {np.mean(fold_uar):.2f})",
                        mdir / f"confusion_{set_name.replace('+', '_').replace(' ', '_')}_{mname}_cv.png")

    res = pd.DataFrame(rows)
    res.round(3).to_csv(mdir / "results.csv", index=False)
    pd.concat(oof_all).to_csv(mdir / "oof_predictions.csv", index=False)

    # Best voice model (by CV UAR) -> train on all CV folds, save for the app
    best = res[res.feature_set != "age+sex baseline"].sort_values("cv_uar_mean", ascending=False).iloc[0]
    cols = sets[best.feature_set]
    hpred, hproba, model, norm = fit_predict(models()[best.model], cv, hold, cols)
    plot_cm(hold.label, hpred, classes,
            f"HOLD-OUT: {best.feature_set} / {best.model} (UAR {best.holdout_uar:.2f})", mdir / "confusion_holdout_best.png")
    joblib.dump({"model": model, "normaliser": norm, "features": cols, "classes": list(model.classes_),
                 "feature_set": best.feature_set, "model_name": best.model}, mdir / "final_model.joblib")

    # Healthy reference ranges per sex (age-matched healthy, excluding the hold-out)
    ref = cv[cv.label == "healthy"].groupby("sex")[feat_cols].quantile([0.05, 0.5, 0.95])
    ref.index.names = ["sex", "quantile"]
    ref.to_csv(mdir / "healthy_reference.csv")

    print(f"\nPairwise separability (logreg, {best.feature_set}) vs age+sex baseline:")
    pw = pairwise_analysis(cv, classes, cols, mdir)
    print(pw.round(3).to_string(index=False))

    print(f"\nBest: {best.feature_set} / {best.model}  CV UAR {best.cv_uar_mean:.3f}, " f"hold-out UAR {best.holdout_uar:.3f}")
    print(f"Saved results, confusion matrices and final model to {mdir}")


if __name__ == "__main__":
    main()
