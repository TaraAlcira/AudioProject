"""
Step 6 - Do the features measure HOW dysphonic someone is, or WHICH disorder? And do they match
voice physiology?

  A. Severity score: first principal component of the voice-quality features (block T), normalised
     within sex against healthy speakers. Plotted per diagnosis and sex.
  B. Pairwise separability: all 15 pairs of classes, LightGBM AUC with
       all features | the severity axis removed | age + sex only.
     A pair that stays separable once severity is removed differs in TYPE, not only in degree.
     CV speakers only (folds 1-4), speaker-grouped; everything fitted inside the training fold.
  C. Physiology scorecard: predictions written from physiology (PREDICTIONS below), tested against
     the data (Cohen's d with a 95% CI, per sex, vs healthy speakers aged >= --healthy-min-age) and
     against the final model (is the feature in the top --top-k TreeSHAP features of that diagnosis?).
  D. Average EGG cycle per diagnosis and sex (vocal-fold contact over one vibration).

Usage:
    python 06_physiology.py                 # set for B = the final model's set (step 5)
    python 06_physiology.py --set "T+C+P" --repeats 3
Outputs: results/physiology/
"""
import argparse
import json
import warnings
from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from lib.models import (CLASSES, CONSISTENCY_OUT, OUT, SEED, SHORT, FoldConsistency,  # noqa: E402
                        SexNormaliser, cluster_representatives, feature_sets, load_data, make_lgbm)

warnings.filterwarnings("ignore")
PDIR = OUT / "physiology"
MIN_N = 15

# ----------------------------------------------------------------------------
# Physiology predictions: (hypothesis, group, reference, feature, direction, reason)
# direction +1 higher than the reference, -1 lower, 0 about the same (|d| < 0.3)
# S__ features need step 3 --part detail; predictions on missing features are skipped.
# ----------------------------------------------------------------------------
R, L, H, F, P, HL = ("recurrent_laryngeal_paralysis", "laryngitis", "hyperfunctional_dysphonia",
                     "functional_dysphonia", "psychogenic_dysphonia", "healthy")
PREDICTIONS = [
    # Laryngitis: swollen, heavier folds -> irregular, noisy, lower vibration
    ("L1 irregular vibration", L, HL, "S__a_n__jitter_local", +1, "swollen folds vibrate irregularly"),
    ("L1 irregular vibration", L, HL, "T__jitter_local", +1, "same, mean over all recordings"),
    ("L2 amplitude instability", L, HL, "S__a_n__shimmer_local", +1, "swollen folds vibrate irregularly"),
    ("L2 amplitude instability", L, HL, "T__shimmer_local", +1, "same, mean over all recordings"),
    ("L3 noise", L, HL, "T__hnr_mean", -1, "irregular vibration adds noise"),
    ("L3 noise", L, HL, "S__phrase__cpp_voiced_mean", -1, "less clear harmonics in speech"),
    ("L4 lower pitch", L, HL, "S__a_n__f0_mean", -1, "heavier folds vibrate slower"),
    ("L5 contact varies", L, HL, "P__egg_shape_irreg", +1, "contact pattern changes cycle to cycle"),
    ("L6 smaller range", L, HL, "C__range_MEAN", -1, "stiff swollen folds limit pitch range"),
    # Recurrent laryngeal paralysis: one fold does not close -> breathy, air leak, less control
    ("R1 incomplete closure", R, HL, "S__a_n__egg_cq_mean", -1, "paralysed fold: shorter contact"),
    ("R1 incomplete closure", R, HL, "T__egg_cq_mean", -1, "same, mean over all recordings"),
    ("R2 breathy", R, HL, "S__a_n__h1_h2_db", +1, "air leak strengthens the fundamental"),
    ("R2 breathy", R, HL, "T__logRelF0-H1-H2_sma3nz_amean", +1, "same, eGeMAPS"),
    ("R2 breathy", R, HL, "T__hammarbergIndexV_sma3nz_amean", +1, "steeper spectral tilt"),
    ("R3 noise", R, HL, "T__hnr_mean", -1, "air leak adds noise"),
    ("R3 noise", R, HL, "T__cpps", -1, "air leak adds noise"),
    ("R4 less pitch control", R, HL, "C__range_MEAN", -1, "cannot tense the paralysed fold"),
    ("R4 less pitch control", R, HL, "C__up_MEAN", -1, "cannot reach high pitch"),
    ("R5 quality cost going high", R, HL, "C__cpps_cost_up_MEAN", +1, "voice degrades more when pushed"),
    ("R6 voice breaks", R, HL, "S__phrase__voice_breaks_pct", +1, "weak closure, voicing drops out"),
    # Hyperfunctional: pressed voice, too much squeezing
    ("H1 pressed: long contact", H, HL, "S__a_n__egg_cq_mean", +1, "folds squeezed together longer"),
    ("H1 pressed: long contact", H, HL, "T__egg_cq_mean", +1, "same, mean over all recordings"),
    ("H2 pressed: weak fundamental", H, HL, "S__a_n__h1_h2_db", -1, "pressed voice"),
    ("H2 pressed: weak fundamental", H, HL, "T__logRelF0-H1-H2_sma3nz_amean", -1, "same, eGeMAPS"),
    ("H3 pressed: flat tilt", H, HL, "S__a_n__alpha_ratio_db", +1, "more high-frequency energy"),
    ("H3 pressed: flat tilt", H, HL, "T__hammarbergIndexV_sma3nz_amean", -1, "same, eGeMAPS"),
    ("H4 no lesion", H, HL, "T__jitter_local", 0, "no structural lesion"),
    # Functional / psychogenic: no lesion, variable
    ("F1 no lesion", F, HL, "T__jitter_local", 0, "no structural lesion"),
    ("F2 varies between tasks", F, HL, "P__inconsistency_adj", +1, "functional problem comes and goes"),
    ("P1 no lesion", P, HL, "T__jitter_local", 0, "no structural lesion"),
    ("P2 varies between tasks", P, HL, "P__inconsistency_adj", +1, "voice varies with the task"),
    ("P2 varies between tasks", P, HL, "C__range_CV", +1, "pitch range differs between vowels"),
    ("P3 worse in speech", P, HL, "P__sentence_vowel_gap", +1, "worse in speech than in a vowel"),
    # Type, not severity: disorders against each other
    ("T1 breathy vs pressed", R, H, "S__a_n__egg_cq_mean", -1, "open (paralysis) vs closed (pressed)"),
    ("T1 breathy vs pressed", R, H, "T__egg_cq_mean", -1, "same, mean over all recordings"),
    ("T1 breathy vs pressed", R, H, "T__logRelF0-H1-H2_sma3nz_amean", +1, "breathy vs pressed"),
    ("T2 rough vs breathy", L, R, "T__logRelF0-H1-H2_sma3nz_amean", -1, "laryngitis rough, paralysis breathy"),
    ("T2 rough vs breathy", L, R, "T__egg_cq_mean", +1, "swollen folds still close"),
]
ARROW = {1: "↑", -1: "↓", 0: "≈"}
VCOL = {"found + used": "#1a9850", "found": "#91cf60", "found, not used": "#91cf60",
        "used, not found": "#fdae61", "not found": "#999999", "opposite": "#d73027", "too few": "#dddddd"}
COLORS = {R: "#0072B2", L: "#009E73", H: "#D55E00", F: "#E69F00", P: "#CC79A7"}


# ============================================================================
# A + B. Severity axis and pairwise separability
# ============================================================================
class PairModel:
    """normalise (vs healthy reference) -> standardise -> [remove severity] -> reduce -> LightGBM.
    `ref` holds the healthy training speakers, so patient-only pairs are normalised the same way."""

    def __init__(self, cols, remove_severity=False):
        self.cols, self.remove = list(cols), remove_severity

    def _cons(self, df, fit_df=None):
        cons = [c for c in self.cols if c in CONSISTENCY_OUT]
        if not cons:
            return df
        if fit_df is not None:
            self.fc = FoldConsistency().fit(fit_df)
        df = df.copy()
        df[cons] = self.fc.transform(df)[cons].values
        return df

    def _Z(self, df):
        Z = self.norm.transform(df[self.cols], df.sex).fillna(self.med)
        Z = (Z - self.mu) / self.sd
        if self.remove:
            sev = self.pca.transform(Z.values)[:, 0]
            Z = Z - np.outer(sev - self.sev_mean, self.beta)
        return Z

    def fit(self, train, ref):
        both = pd.concat([train, ref[~ref.index.isin(train.index)]])
        both = self._cons(both, fit_df=both)
        train = self._cons(train)
        h = both[both.label == "healthy"]
        self.norm = SexNormaliser().fit(h[self.cols], h.sex)
        Zb = self.norm.transform(both[self.cols], both.sex)
        self.med = Zb.median().fillna(0)
        Zb = Zb.fillna(self.med)
        self.mu, self.sd = Zb.mean(), Zb.std().replace(0, 1).fillna(1)
        Zb = (Zb - self.mu) / self.sd
        self.pca = PCA(1, random_state=SEED).fit(Zb.values)
        sev = self.pca.transform(Zb.values)[:, 0]
        self.sev_mean = sev.mean()
        sc = sev - self.sev_mean
        self.beta = (Zb.values * sc[:, None]).sum(0) / (sc ** 2).sum()
        Z = self._Z(train)
        self.features = cluster_representatives(Z, train.label)[0]
        self.model = make_lgbm().fit(Z[self.features], train.label)
        return self

    def proba(self, df, pos):
        p = self.model.predict_proba(self._Z(self._cons(df))[self.features])
        return p[:, list(self.model.classes_).index(pos)]


def severity_axis(cv, healthy_min_age):
    """Descriptive severity score (fitted once on all CV speakers): PC1 of block T within sex."""
    cols = [c for c in cv.columns if c.startswith("T__")]
    ref = cv[(cv.label == "healthy") & (cv.age >= healthy_min_age)]
    norm = SexNormaliser().fit(ref[cols], ref.sex)
    Z = norm.transform(cv[cols], cv.sex)
    Z = Z.fillna(Z.median()).fillna(0)
    Z = (Z - Z.mean()) / Z.std().replace(0, 1).fillna(1)
    pca = PCA(1, random_state=SEED).fit(Z.values)
    sev = pca.transform(Z.values)[:, 0]
    sign = 1.0 if sev[(cv.label != "healthy").values].mean() >= sev[(cv.label == "healthy").values].mean() else -1.0
    load = pd.Series(pca.components_[0] * sign, index=cols).sort_values(key=abs, ascending=False)
    return sev * sign, load, pca.explained_variance_ratio_[0]


def plot_severity(cv, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, sex, title in zip(axes, ["w", "m"], ["Women", "Men"]):
        data, labels = [], []
        for c in CLASSES:
            v = cv[(cv.label == c) & (cv.sex == sex)].severity
            data.append(v.values)
            labels.append(f"{SHORT[c]}\n(n={len(v)})")
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=30, ha="right", fontsize=9)
        ax.axhline(np.median(data[0]), color="grey", lw=0.8, ls="--")
        ax.set_title(title)
    axes[0].set_ylabel("Severity score (PC1, higher = further from healthy)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pairwise(cv, cols, repeats):
    healthy = cv[cv.label == "healthy"]
    rows = []
    for a, b in combinations(CLASSES, 2):
        d = cv[cv.label.isin([a, b])]
        res = {"full": [], "removed": [], "agesex": []}
        for r in range(repeats):
            sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r)
            for tr_i, te_i in sgkf.split(d, d.label + "_" + d.sex, groups=d.speaker_id):
                tr, te = d.iloc[tr_i], d.iloc[te_i]
                ref = healthy[~healthy.speaker_id.isin(te.speaker_id)]
                y = (te.label == b).values
                res["full"].append(roc_auc_score(y, PairModel(cols).fit(tr, ref).proba(te, b)))
                res["removed"].append(roc_auc_score(y, PairModel(cols, True).fit(tr, ref).proba(te, b)))
                A = lambda x: pd.DataFrame({"age": x.age.values, "m": (x.sex == "m").astype(int).values})  # noqa: E731
                m = make_lgbm().fit(A(tr), tr.label)
                res["agesex"].append(roc_auc_score(y, m.predict_proba(A(te))[:, list(m.classes_).index(b)]))
        rows.append({"class_a": a, "class_b": b, "n_a": int((d.label == a).sum()), "n_b": int((d.label == b).sum()),
                     "auc_full": np.mean(res["full"]), "auc_full_sd": np.std(res["full"]),
                     "auc_severity_removed": np.mean(res["removed"]), "auc_age_sex": np.mean(res["agesex"])})
        r = rows[-1]
        print(f"  {SHORT[a]:14s} vs {SHORT[b]:14s} AUC {r['auc_full']:.3f}  severity removed "
              f"{r['auc_severity_removed']:.3f}  age+sex {r['auc_age_sex']:.3f}")
    pw = pd.DataFrame(rows)
    pw["drop_without_severity"] = pw.auc_full - pw.auc_severity_removed
    pw["gain_over_age_sex"] = pw.auc_full - pw.auc_age_sex
    return pw


def plot_pairwise(pw, path, set_name):
    n, names = len(CLASSES), [SHORT[c] for c in CLASSES]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, col, ttl in zip(axes, ["auc_full", "auc_severity_removed", "auc_age_sex"],
                            ["All features", "Severity axis removed", "Age + sex only (baseline)"]):
        M = np.full((n, n), np.nan)
        for r in pw.itertuples():
            M[CLASSES.index(r.class_b), CLASSES.index(r.class_a)] = getattr(r, col)
        im = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=0.9)
        for i in range(n):
            for j in range(n):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5)
        ax.set_xticks(range(n), names, rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(n), names, fontsize=9)
        ax.set_title(ttl, fontsize=10.5)
    fig.colorbar(im, ax=axes, shrink=0.75, label="pairwise AUC (0.5 = indistinguishable)")
    fig.suptitle(f"Pairwise separability ({set_name}, LightGBM, speaker-grouped CV)", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# C. Scorecard
# ============================================================================
def cohens_d(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan, n1, n2
    sp = np.sqrt(((n1 - 1) * a.var() + (n2 - 1) * b.var()) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    return d, np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2))), n1, n2


def data_verdict(d, se, pred, n1, n2):
    if n1 < MIN_N or n2 < MIN_N or not np.isfinite(d):
        return "too few"
    lo, hi = d - 1.96 * se, d + 1.96 * se
    if pred == 0:
        return "found" if abs(d) < 0.3 else "not found"
    if (pred > 0 and lo > 0) or (pred < 0 and hi < 0):
        return "found"
    if (pred > 0 and hi < 0) or (pred < 0 and lo > 0):
        return "opposite"
    return "not found"


def scorecard(df, shap, healthy_min_age, top_k):
    ref_ok = (df.label != "healthy") | (df.age >= healthy_min_age)
    d0, rows, skipped = df[ref_ok], [], set()
    for hyp, grp, ref, feat, pred, why in PREDICTIONS:
        if feat not in df:
            skipped.add(feat)
            continue
        for sex in ("w", "m"):
            d, se, n1, n2 = cohens_d(d0[(d0.label == grp) & (d0.sex == sex)][feat],
                                     d0[(d0.label == ref) & (d0.sex == sex)][feat])
            dv = data_verdict(d, se, pred, n1, n2)
            rank = np.nan
            if shap is not None:
                s = shap[(shap.diagnosis == grp) & (shap.sex == sex) & (shap.feature == feat)]
                rank = float(s["rank"].iloc[0]) if len(s) else np.nan
            used = bool(np.isfinite(rank) and rank <= top_k)
            if dv in ("too few", "opposite") or pred == 0 or shap is None:
                verdict = dv
            elif dv == "found":
                verdict = "found + used" if used else "found, not used"
            else:
                verdict = "used, not found" if used else "not found"
            rows.append({"hypothesis": hyp, "group": grp, "reference": ref, "feature": feat,
                         "predicted": ARROW[pred], "reason": why, "sex": sex, "n_group": n1, "n_ref": n2,
                         "d": d, "ci_low": d - 1.96 * se, "ci_high": d + 1.96 * se, "data": dv,
                         "shap_rank": rank, "verdict": verdict})
    if skipped:
        print(f"  skipped {len(skipped)} predictions on features not in the dataset "
              f"(S__ needs step 3 --part detail): {sorted(skipped)[:4]}{' ...' if len(skipped) > 4 else ''}")
    return pd.DataFrame(rows)


def plot_scorecard(sc, path, top_k):
    keys = sc[["hypothesis", "group", "reference", "feature", "predicted"]].drop_duplicates()
    labels = [f"{k.hypothesis}: {k.feature.split('__', 1)[1].replace('_sma3nz', '')} ({k.feature[0]}) {k.predicted}"
              + ("" if k.reference == HL else f"  [vs {SHORT[k.reference]}]") for k in keys.itertuples()]
    y = np.arange(len(keys))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.3 * len(keys) + 2), sharey=True)
    for ax, sex, ttl in zip(axes, ["w", "m"], ["Women", "Men"]):
        s = sc[sc.sex == sex].set_index(["hypothesis", "group", "reference", "feature"])
        for yi, k in zip(y, keys.itertuples()):
            key = (k.hypothesis, k.group, k.reference, k.feature)
            if key not in s.index:
                continue
            r = s.loc[key]
            c = VCOL.get(r.verdict, "#999999")
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=c, lw=2)
            filled = r.verdict in ("found + used", "used, not found", "found")
            ax.plot(r.d, yi, "o", ms=6.5, color=c, mfc=c if filled else "white", mew=1.6)
        ax.axvline(0, color="black", lw=.8)
        for v in (-.3, .3):
            ax.axvline(v, color="grey", lw=.5, ls=":")
        ax.set_xlim(-2.2, 2.2)
        ax.set_xlabel("Cohen's d (group minus reference)")
        cnt = sc[sc.sex == sex].verdict.value_counts()
        ax.set_title(f"{ttl}\n" + "  ".join(f"{k}: {cnt.get(k, 0)}" for k in
                                             ["found + used", "found, not used", "opposite"]), fontsize=10)
    axes[0].set_yticks(y, labels, fontsize=7.5)
    keys_leg = ["found + used", "found, not used", "used, not found", "not found", "opposite", "too few"]
    hs = [plt.Line2D([], [], color=VCOL[k], marker="o", lw=2,
                     mfc=VCOL[k] if k in ("found + used", "used, not found") else "white", label=k) for k in keys_leg]
    fig.legend(handles=hs, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(.6, -.02), fontsize=9)
    fig.suptitle("Physiology predictions: found in the data (95% CI) and used by the model "
                 f"(filled = top {top_k} SHAP)", fontsize=12)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# D. EGG cycles
# ============================================================================
def plot_cycles(df, cycles, healthy_min_age, path):
    cyc = cycles.set_index(["speaker_id", "label"])
    meta = df.set_index(["speaker_id", "label"])[["sex", "age"]]
    cyc = cyc.join(meta, how="inner")
    pts = [c for c in cyc.columns if c.startswith("p")]
    x = np.linspace(0, 100, len(pts), endpoint=False)
    patients = [c for c in CLASSES if c != "healthy"]
    fig, axes = plt.subplots(2, len(patients), figsize=(3.1 * len(patients), 6.2), sharex=True, sharey=True)
    for i, sex in enumerate(["w", "m"]):
        hl = cyc.xs("healthy", level="label")
        hc = hl[(hl.sex == sex) & (hl.age >= healthy_min_age)][pts].values
        for j, lab in enumerate(patients):
            ax = axes[i, j]
            if len(hc):
                lo, mid, hi = np.percentile(hc, [25, 50, 75], axis=0)
                ax.fill_between(x, lo, hi, color="#bbbbbb", alpha=.5, lw=0, label="healthy IQR")
                ax.plot(x, mid, color="#555555", lw=1.2, label=f"healthy (n={len(hc)})")
            g = cyc.xs(lab, level="label") if lab in cyc.index.get_level_values("label") else cyc.iloc[:0]
            pc = g[g.sex == sex][pts].values
            if len(pc):
                ax.plot(x, np.median(pc, axis=0), color=COLORS[lab], lw=2.2, ls="-" if len(pc) >= MIN_N else ":",
                        label=f"{SHORT[lab]} (n={len(pc)})")
            ax.legend(fontsize=7, loc="upper right", frameon=False)
            if i == 0:
                ax.set_title(SHORT[lab], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{'Women' if sex == 'w' else 'Men'}\nvocal-fold contact (norm.)")
            if i == 1:
                ax.set_xlabel("% of cycle (0 = closing)")
    fig.suptitle(f"Average EGG cycle, sustained /a/ (healthy aged {healthy_min_age:g}+). "
                 "Wide hump = long closed phase", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help="feature set for the pairwise test (default: final model's)")
    ap.add_argument("--repeats", type=int, default=3, help="repeats of 5-fold CV per pair")
    ap.add_argument("--healthy-min-age", type=float, default=40,
                    help="age-matched healthy reference for the severity axis, scorecard and EGG cycles")
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--skip-pairwise", action="store_true")
    args = ap.parse_args()
    PDIR.mkdir(parents=True, exist_ok=True)
    df, cv, hold = load_data()

    # A. severity axis
    print("A. Severity axis")
    cv["severity"], load, expl = severity_axis(cv, args.healthy_min_age)
    load.rename("loading").round(4).to_csv(PDIR / "severity_loadings.csv")
    plot_severity(cv, PDIR / "severity_by_diagnosis.png")
    print(f"  PC1 explains {expl:.0%} of block T. Top loadings: "
          + ", ".join(f"{k[3:]} ({v:+.2f})" for k, v in load.head(5).items()))
    print(cv.groupby(["label", "sex"]).severity.median().unstack().round(2).to_string())

    # B. pairwise
    summary_path = OUT / "model" / "final" / "final_summary.json"
    set_name = args.set or (json.loads(summary_path.read_text())["feature_set"] if summary_path.exists() else "T+C+P")
    if not args.skip_pairwise:
        cols = feature_sets([c for c in df.columns if c[:3] in ("T__", "C__", "P__", "S__")])[set_name]
        print(f"\nB. Pairwise separability on '{set_name}' ({len(cols)} features), {args.repeats}x5-fold")
        pw = pairwise(cv, cols, args.repeats)
        pw.round(3).to_csv(PDIR / "pairwise_auc.csv", index=False)
        plot_pairwise(pw, PDIR / "pairwise_auc.png", set_name)

    # C. scorecard
    print("\nC. Physiology scorecard")
    shap_path = OUT / "model" / "final" / "shap_per_diagnosis_sex.csv"
    shap = pd.read_csv(shap_path) if shap_path.exists() else None
    if shap is None:
        print("  (no SHAP from step 5 yet: model evidence left out)")
    sc = scorecard(df, shap, args.healthy_min_age, args.top_k)
    sc.round(3).to_csv(PDIR / "physiology_scorecard.csv", index=False)
    plot_scorecard(sc, PDIR / "physiology_scorecard.png", args.top_k)
    print(sc.groupby("sex").verdict.value_counts().unstack().fillna(0).astype(int).to_string())

    # D. EGG cycles
    cyc_path = OUT / "dataset" / "egg_mean_cycles.csv"
    if cyc_path.exists():
        print("\nD. Average EGG cycles")
        plot_cycles(df, pd.read_csv(cyc_path), args.healthy_min_age, PDIR / "egg_mean_cycles.png")
    print(f"\nSaved in {PDIR}")


if __name__ == "__main__":
    main()
