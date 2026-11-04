"""
"How dysphonic" vs "which disorder": severity analysis + feature heatmaps.

Research question: do acoustic features encode the DEGREE of dysphonia (severity)
or the TYPE of disorder? Four analyses:

  A. Severity score   = 1st principal component of the sex-normalised features (fitted inside each training fold). Plot per diagnosis and sex.
  B. Classification   = repeated CV (default 5 x 5) on three variants:
                          full features | severity score only | severity REMOVED from features & a three-level view: healthy / organic / functional.
  C. Pairwise heatmap = every pair of classes, full vs severity-removed (UAR).
  D. Feature heatmaps per diagnosis, WOMEN and MEN separately:
                          - effect size (Cohen's d) vs age-matched healthy of the same sex
                          - SHAP importance (exact linear SHAP of the logistic regression)
                        both per feature (top N) and per feature group.

Usage:
    python src/05_analysis.py --out outputs                          # a_n + phrase + EGG
    python src/05_analysis.py --out outputs --set "all tasks+EGG"    # any set from step 4
    python src/05_analysis.py --out outputs --repeats 2              # faster

Outputs in outputs/analysis/.
"""
import argparse
import importlib.util
import warnings
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, recall_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

warnings.filterwarnings("ignore")

# Reuse helpers from step 4 (file name starts with a digit, so load it by path)
_spec = importlib.util.spec_from_file_location("step4", Path(__file__).with_name("04_model.py"))
step4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step4)
SexNormaliser, SHORT = step4.SexNormaliser, step4.SHORT

ORGANIC = {"Rekurrensparese", "Laryngitis"}
FUNCTIONAL = {"Funktionelle Dysphonie", "Hyperfunktionelle Dysphonie", "Psychogene Dysphonie"}
MIN_N_CELL = 20   # heatmap cells with fewer speakers are greyed out

GROUPS = [  # (group name, substrings of the feature name after "task__")
    ("Perturbation", ["jitter", "shimmer"]),
    ("EGG contact", ["egg_cq", "egg_rise", "egg_periodicity", "mic_egg_agreement"]),
    ("Noise / cepstral", ["hnr", "cpp", "periodicity_med"]),
    ("Spectral balance", ["alpha_ratio", "lh_ratio", "h1_h2"]),
    ("Pitch (F0)", ["f0_"]),
    ("Voicing / breaks", ["unvoiced", "voice_breaks", "failed_f0"]),
    ("Formants", ["f1_", "f2_"]),
]


def feature_group(col):
    name = col.split("__", 1)[1]
    for g, keys in GROUPS:
        if any(k in name for k in keys):
            return g
    return "Other"


def pretty(col):
    task, name = col.split("__", 1)
    return f"{name} [{task}]"


# Fold preparation: normalise -> impute -> standardise -> severity -> residuals
class FoldPrep:
    def fit(self, tr, cols):
        self.cols = cols
        ref = tr[tr.label == "healthy"]
        self.norm = SexNormaliser().fit(ref[cols], ref.sex, pd.Series(True, index=ref.index))
        Z = self.norm.transform(tr[cols], tr.sex)
        self.med = Z.median()
        Z = Z.fillna(self.med).fillna(0)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        Z = (Z - self.mu) / self.sd
        self.pca = PCA(n_components=1).fit(Z.values)
        sev = self.pca.transform(Z.values)[:, 0]
        # orient: higher severity = further from healthy
        if sev[(tr.label != "healthy").values].mean() < sev[(tr.label == "healthy").values].mean():
            self.sign = -1.0
        else:
            self.sign = 1.0
        sev = sev * self.sign
        self.beta = (Z.values * (sev - sev.mean())[:, None]).sum(0) / ((sev - sev.mean()) ** 2).sum()
        self.sev_mean = sev.mean()
        return self

    def transform(self, df):
        Z = self.norm.transform(df[self.cols], df.sex).fillna(self.med).fillna(0)
        Z = ((Z - self.mu) / self.sd).values
        sev = self.pca.transform(Z)[:, 0] * self.sign
        resid = Z - np.outer(sev - self.sev_mean, self.beta)
        return Z, sev, resid


def make_models():
    return {
        "logreg": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", max_features="sqrt", random_state=42, n_jobs=-1),
    }


def repeated_cv(df, cols, classes, repeats, label_col="label"):
    """Return {variant: {model: (uar list, pooled recall per class)}}."""
    strat = df[label_col] + "_" + df.sex
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    out = {}
    for tr_i, te_i in rskf.split(df, strat):
        tr, te = df.iloc[tr_i], df.iloc[te_i]
        prep = FoldPrep().fit(tr, cols)
        Ztr, str_, Rtr = prep.transform(tr)
        Zte, ste, Rte = prep.transform(te)
        variants = {"full features": (Ztr, Zte),
                    "severity only": (str_[:, None], ste[:, None]),
                    "severity removed": (Rtr, Rte)}
        for vname, (Xtr, Xte) in variants.items():
            for mname, model in make_models().items():
                model.fit(Xtr, tr[label_col])
                p = model.predict(Xte)
                d = out.setdefault(vname, {}).setdefault(mname, {"uar": [], "true": [], "pred": []})
                d["uar"].append(balanced_accuracy_score(te[label_col], p))
                d["true"] += list(te[label_col])
                d["pred"] += list(p)
    rows = []
    for vname, mods in out.items():
        for mname, d in mods.items():
            rec = recall_score(d["true"], d["pred"], labels=classes, average=None, zero_division=0)
            rows.append({"variant": vname, "model": mname, "uar_mean": np.mean(d["uar"]), "uar_sd": np.std(d["uar"]),
                         **{f"recall_{SHORT.get(c, c)}": r for c, r in zip(classes, rec)}})
    return pd.DataFrame(rows)


def pairwise(df, cols, classes, repeats):
    rows = []
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            d = df[df.label.isin([a, b])]
            strat = d.label + "_" + d.sex
            res = {"full features": [], "severity removed": []}
            for tr_i, te_i in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42).split(d, strat):
                tr, te = d.iloc[tr_i], d.iloc[te_i]
                # severity / normalisation always fitted with the healthy training speakers
                ref_tr = pd.concat([tr, df[(df.label == "healthy") & ~df.index.isin(te.index)]]).drop_duplicates("session_id")
                prep = FoldPrep().fit(ref_tr, cols)
                Ztr, _, Rtr = prep.transform(tr)
                Zte, _, Rte = prep.transform(te)
                for v, (Xtr, Xte) in {"full features": (Ztr, Zte), "severity removed": (Rtr, Rte)}.items():
                    m = make_models()["logreg"].fit(Xtr, tr.label)
                    res[v].append(balanced_accuracy_score(te.label, m.predict(Xte)))
            rows.append({"class_a": a, "class_b": b,
                         "uar_full": np.mean(res["full features"]),
                         "uar_severity_removed": np.mean(res["severity removed"])})
    return pd.DataFrame(rows)

# Plots
def plot_pairwise(pw, classes, path):
    n = len(classes)
    names = [SHORT.get(c, c) for c in classes]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, col, title in zip(axes, ["uar_full", "uar_severity_removed"], ["All features", "Severity removed"]):
        M = np.full((n, n), np.nan)
        for r in pw.itertuples():
            M[classes.index(r.class_b), classes.index(r.class_a)] = getattr(r, col)
        im = ax.imshow(M, cmap="Blues", vmin=0.5, vmax=0.85)
        for i in range(n):
            for j in range(n):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > 0.72 else "#1a1a1a")
        ax.set_xticks(range(n), names, rotation=40, ha="right")
        ax.set_yticks(range(n), names)
        ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pairwise UAR (0.5 = chance)")
    fig.suptitle("Pairwise separability before and after removing the severity axis", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_severity(df_sev, classes, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, sex, title in zip(axes, ["w", "m"], ["Women", "Men"]):
        data, labels = [], []
        for c in classes:
            v = df_sev[(df_sev.label == c) & (df_sev.sex == sex)].severity
            if len(v):
                data.append(v.values)
                labels.append(f"{SHORT.get(c, c)}\n(n={len(v)})")
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=30, ha="right", fontsize=9)
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_title(title)
    axes[0].set_ylabel("Severity score (PC1, higher = more dysphonic)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmap_pair(tables, counts, path, title, cmap, vmin, vmax, cbar_label):
    """tables: {'w': DataFrame rows=features, cols=classes}, same for 'm'."""
    rows = tables["w"].index
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.32 * len(rows) + 2.2), sharey=True)
    for ax, sex, ttl in zip(axes, ["w", "m"], ["Women", "Men"]):
        T = tables[sex].reindex(rows)
        im = ax.imshow(T.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for j, c in enumerate(T.columns):
            if counts.get((c, sex), 0) < MIN_N_CELL:
                ax.add_patch(plt.Rectangle((j - .5, -.5), 1, len(rows), color="#d9d9d9", zorder=2))
                ax.text(j, len(rows) / 2, f"n={counts.get((c, sex), 0)}\ntoo few", ha="center", va="center", fontsize=8, rotation=90, zorder=3)
            else:
                for i in range(len(rows)):
                    v = T.values[i, j]
                    if np.isfinite(v) and abs(v) >= (vmax * 0.5):
                        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(T.columns)),
                      [f"{SHORT.get(c, c)}\n(n={counts.get((c, sex), 0)})" for c in T.columns],
                      rotation=35, ha="right", fontsize=9)
        ax.set_title(ttl)
    axes[0].set_yticks(range(len(rows)), rows, fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label=cbar_label)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--set", default="a_n+phrase+EGG", help="feature set name from step 4")
    ap.add_argument("--healthy-min-age", type=float, default=40)
    ap.add_argument("--repeats", type=int, default=5, help="repeats of 5-fold CV")
    ap.add_argument("--top", type=int, default=25, help="features shown in per-feature heatmaps")
    args = ap.parse_args()

    out = Path(args.out)
    adir = out / "analysis"
    adir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out / "features.csv")
    for c in df.columns:
        if any(c.endswith("__" + z) for z in step4.ZERO_IF_NAN):
            df[c] = df[c].fillna(0)
    feat_cols = [c for c in df.columns if "__" in c and not any(c.endswith(s) for s in step4.DROP_SUFFIX)
                 and not (c.endswith("__h1_h2_db") and not c.startswith("a_"))
                 and not c.endswith("egg_f0_mean")]
    sets = step4.feature_sets(feat_cols)
    if args.set not in sets:
        raise SystemExit(f"Unknown set '{args.set}'. Available: {list(sets)}")
    cols = sets[args.set]

    df = df[df.in_classifier.astype(bool)]
    df = df[(df.label != "healthy") | (df.age >= args.healthy_min_age)]
    cv = df[df.fold != 0].reset_index(drop=True).copy()      # hold-out fold 0 is never used here
    classes = ["healthy"] + sorted(c for c in cv.label.unique() if c != "healthy")
    print(f"Feature set '{args.set}': {len(cols)} features, {len(cv)} CV speakers, "
          f"{args.repeats}x5-fold repeated CV")

    # A. Severity score (descriptive, fitted on all CV speakers) 
    prep = FoldPrep().fit(cv, cols)
    _, sev, _ = prep.transform(cv)
    cv["severity"] = sev
    expl = prep.pca.explained_variance_ratio_[0]
    load = pd.Series(prep.pca.components_[0] * prep.sign, index=cols).sort_values(key=abs, ascending=False)
    load.rename("loading").to_csv(adir / "severity_loadings.csv")
    plot_severity(cv, classes, adir / "severity_by_diagnosis.png")
    sev_tab = cv.groupby(["label", "sex"]).severity.median().unstack().round(2)
    print(f"\nA. Severity = PC1, explains {expl:.0%} of feature variance. Top loadings:")
    print(load.head(8).round(3).to_string())
    print("\nMedian severity per diagnosis and sex (0 = typical healthy):")
    print(sev_tab.to_string())

    # B. Classification: full vs severity only vs severity removed 
    print("\nB. Six-class classification (repeated CV):")
    res6 = repeated_cv(cv, cols, classes, args.repeats)
    res6.insert(0, "task", "6 classes")
    print(res6[["variant", "model", "uar_mean", "uar_sd"]].round(3).to_string(index=False))

    cv["level"] = np.where(cv.label == "healthy", "healthy", np.where(cv.label.isin(ORGANIC), "organic", "functional"))
    lvl = ["healthy", "organic", "functional"]
    res3 = repeated_cv(cv, cols, lvl, args.repeats, label_col="level")
    res3.insert(0, "task", "healthy / organic / functional")
    print("\n   Three-level view (chance = 0.333):")
    print(res3[["variant", "model", "uar_mean", "uar_sd"]].round(3).to_string(index=False))
    pd.concat([res6, res3]).round(3).to_csv(adir / "severity_classification.csv", index=False)

    # C. Pairwise: full vs severity removed 
    print("\nC. Pairwise separability (logreg) ...")
    pw = pairwise(cv, cols, classes, max(1, args.repeats // 2))
    pw["drop"] = pw.uar_full - pw.uar_severity_removed
    pw.round(3).to_csv(adir / "pairwise_full_vs_severity_removed.csv", index=False)
    plot_pairwise(pw, classes, adir / "pairwise_full_vs_severity_removed.png")
    print(pw.round(3).to_string(index=False))

    # - D. Feature heatmaps per diagnosis and sex 
    counts = cv.groupby(["label", "sex"]).size().to_dict()
    patients = [c for c in classes if c != "healthy"]

    # D1. Effect size vs age-matched healthy of the same sex
    eff = {}
    for sex in ("w", "m"):
        h = cv[(cv.label == "healthy") & (cv.sex == sex)]
        T = {}
        for c in patients:
            p = cv[(cv.label == c) & (cv.sex == sex)]
            sd = np.sqrt(((len(p) - 1) * p[cols].var() + (len(h) - 1) * h[cols].var()) / (len(p) + len(h) - 2))
            T[c] = (p[cols].mean() - h[cols].mean()) / sd.replace(0, np.nan)
        eff[sex] = pd.DataFrame(T)
    pd.concat(eff, names=["sex", "feature"]).round(3).to_csv(adir / "effect_sizes.csv")

    # D2. Linear SHAP per class: phi = coef_k * (x - mean), averaged |phi| per sex
    prep_all = FoldPrep().fit(cv, cols)
    Z, _, _ = prep_all.transform(cv)
    lr = make_models()["logreg"].fit(Z, cv.label)
    Zc = Z - Z.mean(0)
    shap = {}
    for sex in ("w", "m"):
        m = (cv.sex == sex).values
        shap[sex] = pd.DataFrame({k: np.abs(Zc[m] * lr.coef_[i]).mean(0)
                                  for i, k in enumerate(lr.classes_)}, index=cols)[classes]
    pd.concat(shap, names=["sex", "feature"]).round(4).to_csv(adir / "shap_importance.csv")

    # top features: largest |effect| / SHAP across classes and sexes (well-populated cells only)
    def top_rows(tabs, n):
        score = pd.concat([tabs[s][[c for c in tabs[s].columns if counts.get((c, s), 0) >= MIN_N_CELL]]
                           .abs().max(axis=1) for s in ("w", "m")], axis=1).max(axis=1)
        return score.sort_values(ascending=False).index[:n]

    rows = top_rows(eff, args.top)
    plot_heatmap_pair({s: eff[s].loc[rows].rename(index=pretty) for s in eff}, counts,
                      adir / "heatmap_effect_size_features.png",
                      "Effect size vs age-matched healthy of the same sex (Cohen's d)",
                      "RdBu_r", -1.5, 1.5, "Cohen's d (red = higher than healthy)")
    rows = top_rows(shap, args.top)
    smax = float(np.nanpercentile(pd.concat(shap).values, 99))
    plot_heatmap_pair({s: shap[s].loc[rows].rename(index=pretty) for s in shap}, counts,
                      adir / "heatmap_shap_features.png",
                      "Feature importance per diagnosis (mean |SHAP|, logistic regression)",
                      "Purples", 0, smax, "mean |SHAP| (log-odds)")

    # group level (sum of |SHAP| / max |d| within each feature group)
    grp = pd.Series({c: feature_group(c) for c in cols})
    gshap = {s: shap[s].groupby(grp).sum() for s in shap}
    geff = {s: eff[s].abs().groupby(grp).max() for s in eff}
    pd.concat(gshap, names=["sex", "group"]).round(4).to_csv(adir / "shap_importance_groups.csv")
    plot_heatmap_pair(gshap, counts, adir / "heatmap_shap_groups.png",
                      "Which feature groups drive each diagnosis (sum of mean |SHAP|)",
                      "Purples", 0, float(np.nanmax(pd.concat(gshap).values)), "sum of mean |SHAP|")
    plot_heatmap_pair(geff, counts, adir / "heatmap_effect_size_groups.png",
                      "Largest effect size per feature group vs healthy (|Cohen's d|)",
                      "Reds", 0, 1.5, "max |Cohen's d| in group")

    print(f"\nD. Heatmaps and tables saved in {adir}")


if __name__ == "__main__":
    main()
