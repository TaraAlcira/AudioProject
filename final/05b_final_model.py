"""
Step 5b - Final model on the feature set chosen in step 5a.

Fits on all CV speakers (folds 1-4), scores the hold-out (fold 0) once, then TreeSHAP per diagnosis and
sex, summed into physiological groups.

Usage:
    python 05b_final_model.py               # set = rule pick from outputs/ablation/ablation_summary.json
    python 05b_final_model.py --set "T+P"
Outputs in outputs/model/.
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score  # noqa: E402

from common import (CLASSES, HAVE_LGB, OUT, SHORT, FoldModel, bootstrap_uar_ci, feature_sets,  # noqa: E402
                    linear_shap, load_data, phys_group, pretty, shap_values)

warnings.filterwarnings("ignore")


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
    groups = shares.loc["w"].index
    vmax = np.nanmax(shares.values)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(groups) + 2.4), sharey=True)
    for ax, sex, ttl in zip(axes, ["w", "m"], ["Women", "Men"]):
        T = shares.loc[sex].reindex(groups)[CLASSES]
        im = ax.imshow(T.values, cmap="Purples", vmin=0, vmax=vmax, aspect="auto")
        for j, c in enumerate(CLASSES):
            n = counts.get((c, sex), 0)
            for i in range(len(groups)):
                if n >= min_n:
                    ax.text(j, i, f"{T.values[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if T.values[i, j] > 0.6 * vmax else "#1a1a1a")
            if n < min_n:
                ax.add_patch(plt.Rectangle((j - .5, -.5), 1, len(groups), color="#d9d9d9", zorder=2))
        ax.set_xticks(range(len(CLASSES)), [f"{SHORT[c]}\n(n={counts.get((c, sex), 0)})" for c in CLASSES],
                      rotation=35, ha="right", fontsize=9)
        ax.set_title(ttl)
    axes[0].set_yticks(range(len(groups)), groups, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.7, label="% of the model's evidence (mean |SHAP|)")
    fig.suptitle("Where the model's evidence for each diagnosis comes from, by physiological group", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help='e.g. "T+P" (default: the ablation rule pick)')
    ap.add_argument("--ablation", default=str(OUT / "ablation" / "ablation_summary.json"))
    ap.add_argument("--out", default=str(OUT / "model"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = json.loads(Path(args.ablation).read_text()) if Path(args.ablation).exists() else {}
    set_name = args.set or summary.get("rule_pick")
    if set_name is None:
        raise SystemExit("No ablation summary found: run 05a_ablation.py first, or pass --set.")
    if summary and set_name not in summary.get("equivalent_sets", {}):
        print(f"NOTE: the ablation found {set_name} significantly worse than {summary['best_cv_set']}.\n")

    df, cv, hold = load_data()
    sets = feature_sets([c for c in df.columns if c[:3] in ("T__", "C__", "P__", "S__")])
    final = FoldModel(sets[set_name]).fit(cv)
    print(f"Final model: {set_name}, LightGBM, fitted on {len(cv)} CV episodes; "
          f"{len(sets[set_name])} features -> {len(final.features)} after reduction")


    hp = final.predict(hold)
    proba = final.predict_proba(hold)
    uar = balanced_accuracy_score(hold.label, hp)
    lo, hi = bootstrap_uar_ci(hold.label, hp)
    rec = recall_score(hold.label, hp, labels=CLASSES, average=None, zero_division=0)
    print(f"Hold-out UAR {uar:.3f} (95% CI {lo:.3f}-{hi:.3f}), chance {1 / len(CLASSES):.3f}")
    for c, r in zip(CLASSES, rec):
        print(f"  recall {SHORT[c]:14s} {r:.2f}  (n={int((hold.label == c).sum())})")
    pd.DataFrame({"speaker_id": hold.speaker_id, "sex": hold.sex, "true": hold.label, "pred": hp,
                  **{f"p_{c}": proba[:, i] for i, c in enumerate(final.model.classes_)}}) \
        .round(4).to_csv(out / "holdout_predictions.csv", index=False)
    plot_cm(hold.label, hp, f"HOLD-OUT: {set_name}, LightGBM\nUAR {uar:.3f} (95% CI {lo:.2f}-{hi:.2f})",
            out / "confusion_holdout.png")
    joblib.dump({"model": final, "classes": list(final.model.classes_), "feature_set": set_name,
                 "cols": final.cols, "features": final.features}, out / "final_model.joblib")

    # SHAP on the speakers the model was fitted on
    Z = final.transform(cv)
    sv = shap_values(final.model, Z) if HAVE_LGB else linear_shap(Z, cv.label)
    long = []
    for k, c in enumerate(final.model.classes_):
        for sex in ("w", "m"):
            msk = ((cv.label == c) & (cv.sex == sex)).values
            if not msk.any():
                continue
            for f, v in zip(final.features, np.abs(sv[msk, k, :]).mean(0)):
                long.append({"diagnosis": c, "sex": sex, "n": int(msk.sum()), "feature": f,
                             "feature_label": pretty(f), "physiology_group": phys_group(f),
                             "source": f.split("__")[0], "mean_abs_shap": v})
    shap_long = pd.DataFrame(long)
    shap_long["rank"] = shap_long.groupby(["diagnosis", "sex"]).mean_abs_shap.rank(ascending=False)
    shap_long.round(5).to_csv(out / "shap_per_diagnosis_sex.csv", index=False)
    g = shap_long.groupby(["sex", "physiology_group", "diagnosis"]).mean_abs_shap.sum().unstack()
    shares = 100 * g / g.groupby(level="sex").transform("sum")
    shares.round(1).to_csv(out / "shap_share_by_physiology_group.csv")
    plot_group_shares(shares, cv.groupby(["label", "sex"]).size().to_dict(),
                      out / "shap_share_by_physiology_group.png")
    src = shap_long.groupby(["sex", "source", "diagnosis"]).mean_abs_shap.sum().unstack()
    (100 * src / src.groupby(level="sex").transform("sum")).round(1).to_csv(out / "shap_share_by_source.csv")

    (out / "final_summary.json").write_text(json.dumps(
        {"feature_set": set_name, "n_features_in": len(final.cols), "n_features_used": len(final.features),
         "holdout_uar": round(uar, 4), "holdout_ci": [round(lo, 4), round(hi, 4)],
         "holdout_recall": {SHORT[c]: round(float(r), 3) for c, r in zip(CLASSES, rec)}}, indent=2))

    print("\nTop 5 features per diagnosis (women | men):")
    for c in CLASSES:
        for sex in ("w", "m"):
            t = shap_long[(shap_long.diagnosis == c) & (shap_long.sex == sex)].nsmallest(5, "rank")
            print(f"  {SHORT[c]:14s} {sex}: " + "; ".join(t.feature_label))
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
