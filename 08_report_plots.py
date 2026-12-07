"""
Figures for the report, made from what steps 5 and 6 already saved (no refitting).

  1. Pairwise separability: voice features (with and without the severity axis) vs age + sex
     only, per pair of diagnoses.
  2. Recall per diagnosis: age + sex baseline vs the final model (CV).
  3. Ablation with the age + sex baseline that the statistics actually use (LogReg),
     instead of the LightGBM one, which is close to chance.
"""
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lib.models import CLASSES, OUT, SHORT  # noqa: E402

FIG_DIR = OUT / "report"
VOICE, AGE_SEX, HOLDOUT = "#4b3f8f", "#e07b39", "#a99fd6"
BASE = "Age + sex baseline"
CHANCE = 1 / len(CLASSES)


def plot_pairwise(path):
    d = pd.read_csv(OUT / "physiology" / "pairwise_auc.csv").sort_values("auc_full").reset_index(drop=True)
    labels = [f"{SHORT[a]} vs {SHORT[b]}" for a, b in zip(d.class_a, d.class_b)]

    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(d) + 1.5))
    lo = d[["auc_age_sex", "auc_full", "auc_severity_removed"]].min(axis=1)
    hi = d[["auc_age_sex", "auc_full", "auc_severity_removed"]].max(axis=1)
    ax.hlines(d.index, lo, hi, color="lightgrey", lw=2, zorder=1)
    ax.scatter(d.auc_age_sex, d.index, color=AGE_SEX, label="Age + sex only", zorder=2)
    ax.scatter(d.auc_full, d.index, color=VOICE, label="Voice features", zorder=3)
    ax.scatter(d.auc_severity_removed, d.index, facecolors="none", edgecolors=VOICE, lw=1.3,
               label="Voice features, severity removed", zorder=4)
    ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_yticks(d.index, labels)
    ax.set_xlabel("AUC (CV); dotted line = chance")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_recall(res, final_set, path):
    base = res[(res.feature_set == BASE) & (res.model == "LogReg")].iloc[0]
    final = res[(res.feature_set == final_set) & (res.model == "LightGBM")].iloc[0]
    names = [SHORT[c] for c in CLASSES]
    x = range(len(names))
    w = 0.38

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar([i - w / 2 for i in x], [base[f"cv_recall_{n}"] for n in names], w, color=AGE_SEX,
           label=f"Age + sex (LogReg), UAR {base.cv_uar_mean:.2f}")
    ax.bar([i + w / 2 for i in x], [final[f"cv_recall_{n}"] for n in names], w, color=VOICE,
           label=f"{final_set} (LightGBM), UAR {final.cv_uar_mean:.2f}")
    ax.axhline(CHANCE, color="grey", ls=":", lw=1)
    ax.set_xticks(list(x), names)
    ax.set_ylabel("Recall (CV mean)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ablation(res, path):
    # Real feature sets from LightGBM, baseline from LogReg (the one the t-tests compare against)
    sets = res[(res.model == "LightGBM") & (res.feature_set != BASE)]
    base = res[(res.model == "LogReg") & (res.feature_set == BASE)].assign(feature_set="Age + sex (LogReg)")
    d = pd.concat([base, sets]).reset_index(drop=True)
    y = list(range(len(d)))[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.8))
    ax.axvline(base.cv_uar_mean.iloc[0], color=AGE_SEX, ls="--", lw=1, alpha=0.6)
    ax.axvline(CHANCE, color="grey", ls=":", lw=1)
    ax.errorbar(d.cv_uar_mean, y, xerr=d.cv_uar_sd, fmt="o", color=VOICE, capsize=3,
                label="CV mean ± sd over splits")
    ax.errorbar(d.holdout_uar, [v - 0.18 for v in y],
                xerr=[d.holdout_uar - d.holdout_ci_lo, d.holdout_ci_hi - d.holdout_uar],
                fmt="D", color=HOLDOUT, capsize=3, ms=4, label="Hold-out (bootstrap 95% CI)")
    ax.set_yticks(y, [f"{a}  ({int(n)} feat.)" for a, n in zip(d.feature_set, d.n_features_used)])
    ax.set_xlabel("UAR (balanced accuracy); dotted = chance, dashed = age + sex baseline")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(OUT / "model" / "ablation" / "ablation_results.csv")
    final_set = json.loads((OUT / "model" / "final" / "final_summary.json").read_text())["feature_set"]

    plot_pairwise(FIG_DIR / "pairwise_auc_vs_age_sex.png")
    plot_recall(res, final_set, FIG_DIR / "recall_per_diagnosis.png")
    plot_ablation(res, FIG_DIR / "ablation_vs_baseline.png")
    print(f"Saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
