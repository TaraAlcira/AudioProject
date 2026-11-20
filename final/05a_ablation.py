"""
Step 5a - Ablation: which feature blocks help?

  T  Tara: eGeMAPS (88) + 5 Praat + 5 EGG measures, averaged over all of a speaker's recordings
  C  Tara: pitch contrasts, how those measures change from normal to high/low pitch on the same vowel
  P  Sheylle: EGG cycle shape (4, sustained vowels) + consistency across tasks (3)
  S  Sheylle: Praat, spectral and EGG measures kept per task, not averaged (step 3b; skipped until it exists)
Each set is normalised per sex against healthy speakers (Sheylle), then reduced as Tara did: features
with |Spearman| > 0.9 are grouped and the one with the highest ANOVA F per group is kept.

All sets use the same speakers, CV splits and model, with all fitting inside the training fold.
Differences use the corrected resampled t-test (Nadeau & Bengio 2003). "T + shuffled P" is a control.
--add-age-sex also gives every set age + sex, to check the voice features add something beyond age.

Usage:  python 05a_ablation.py [--repeats 1] [--add-age-sex]
Outputs in outputs/ablation/ (or outputs/ablation_age_sex/).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, recall_score  # noqa: E402

from common import (CLASSES, HAVE_LGB, OUT, SHORT, AgeSex, FoldModel, bootstrap_uar_ci,  # noqa: E402
                    corrected_ttest, feature_sets, holm, load_data, make_splits)

warnings.filterwarnings("ignore")

BASE = "Age + sex baseline"
CONTROL = "T + shuffled P"
PLANNED = [("T+P", "T", "Does physiology add to Tara's static features?"),
           ("T+C", "T", "Do Tara's pitch contrasts add?"),
           ("T+C+P", "T+C", "Does physiology add on top of all of Tara's features?"),
           ("T+P", CONTROL, "Control: is the P gain more than adding random columns?"),
           ("T", "Tara eGeMAPS", "Do Praat + EGG add to eGeMAPS?")]
PLANNED_S = [("S", "T", "Per task (Sheylle) vs averaged over tasks (Tara)?"),
             ("T+P+S", "T+P", "Do Sheylle's per-task features add to T+P?")]
KINDS = ("lgbm", "logreg")
NAME = {"lgbm": "LightGBM", "logreg": "LogReg"}


def configs(sets, add_age_sex):
    out = {name: dict(cols=cols, add_age_sex=add_age_sex) for name, cols in sets.items()}
    out[CONTROL] = dict(cols=sets["T+P"], add_age_sex=add_age_sex, shuffle=sets["P only"])
    return out


def one_split(name, cfg, train, test):
    m = (AgeSex(KINDS) if cfg is None else FoldModel(kinds=KINDS, **cfg)).fit(train)
    return {k: m.predict(test, k) for k in KINDS}, len(m.features)


def plot(res, path):
    d = res[res.model == "LightGBM"].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.8))
    ax.errorbar(d.cv_uar_mean, y, xerr=d.cv_uar_sd, fmt="o", color="#4b3f8f", capsize=3,
                label="CV mean ± sd over splits")
    ax.errorbar(d.holdout_uar, y - 0.18, xerr=[d.holdout_uar - d.holdout_ci_lo, d.holdout_ci_hi - d.holdout_uar],
                fmt="D", color="#e07b39", capsize=3, ms=4, label="Hold-out (bootstrap 95% CI)")
    ax.axvline(1 / len(CLASSES), color="grey", ls=":", lw=1)
    ax.set_yticks(y, [f"{a}  ({int(n)} feat.)" for a, n in zip(d.feature_set, d.n_features_used)])
    ax.set_xlabel("UAR (balanced accuracy); dotted line = chance")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Ablation (LightGBM): same speakers, same splits for every feature set", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(fold_uar, a, b, n_tr, n_te):
    m, lo, hi, p = corrected_ttest(fold_uar[a] - fold_uar[b], n_tr, n_te)
    return {"delta_uar": m, "ci_lo": lo, "ci_hi": hi, "p_corrected": p,
            "splits_better": f"{(fold_uar[a] > fold_uar[b]).sum()}/{len(fold_uar[a])}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--add-age-sex", action="store_true", help="give every feature set age + sex as well")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--data", default=None, help="dataset.csv (default: outputs/dataset/dataset.csv)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or OUT / ("ablation_age_sex" if args.add_age_sex else "ablation"))
    out.mkdir(parents=True, exist_ok=True)
    if not HAVE_LGB:
        print("WARNING: lightgbm not installed, results use a stand-in model.\n")

    df, cv, hold = load_data(args.data)
    sets = feature_sets([c for c in df.columns if c[:3] in ("T__", "C__", "P__", "S__")])
    cfgs = {BASE: None, **configs(sets, args.add_age_sex)}
    splits = make_splits(cv, args.repeats)
    n_tr = np.mean([len(tr) for _, _, tr, _ in splits])
    n_te = np.mean([len(te) for _, _, _, te in splits])
    print(f"{len(cv)} CV episodes, {len(hold)} hold-out, {args.repeats} x 5-fold CV = {len(splits)} splits; "
          f"chance UAR = {1 / len(CLASSES):.3f}; age+sex added to every set: {args.add_age_sex}")
    print("Sets:", {k: len(v["cols"]) for k, v in cfgs.items() if v}, "\n")

    # LightGBM and LogReg share each fold's preprocessing, so both are fitted in the same job
    t0 = time.time()
    jobs = [(name, i) for name in cfgs for i in range(len(splits))]
    res_cv = Parallel(n_jobs=args.jobs)(
        delayed(one_split)(name, cfgs[name], cv.iloc[splits[i][2]], cv.iloc[splits[i][3]]) for name, i in jobs)
    print(f"CV done in {(time.time() - t0) / 60:.1f} min")
    res_ho = Parallel(n_jobs=args.jobs)(delayed(one_split)(name, cfgs[name], cv, hold) for name in cfgs)

    fold_uar, rows, long = {}, [], []
    for name in cfgs:
        for kind in KINDS:
            uars, nfeat, oof = [], [], {}
            for (jn, i), (preds, nf) in zip(jobs, res_cv):
                if jn != name:
                    continue
                r, k, tr, te = splits[i]
                u = balanced_accuracy_score(cv.label.iloc[te], preds[kind])
                uars.append(u)
                nfeat.append(nf)
                long.append({"feature_set": name, "model": NAME[kind], "repeat": r, "fold": k, "uar": u})
                oof.setdefault(r, pd.Series(index=cv.index, dtype=object)).iloc[te] = preds[kind]
            recalls = [recall_score(cv.label, p, labels=CLASSES, average=None, zero_division=0)
                       for p in oof.values()]
            fold_uar[(name, kind)] = np.array(uars)

            hp = res_ho[list(cfgs).index(name)][0][kind]
            lo, hi = bootstrap_uar_ci(hold.label, hp)
            rows.append({"feature_set": name, "model": NAME[kind],
                         "n_features_in": 2 if cfgs[name] is None else len(cfgs[name]["cols"]),
                         "n_features_used": int(np.median(nfeat)),
                         "cv_uar_mean": np.mean(uars), "cv_uar_sd": np.std(uars, ddof=1),
                         "holdout_uar": balanced_accuracy_score(hold.label, hp),
                         "holdout_ci_lo": lo, "holdout_ci_hi": hi,
                         **{f"cv_recall_{SHORT[c]}": v for c, v in zip(CLASSES, np.mean(recalls, axis=0))}})

    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "ablation_results.csv", index=False)
    pd.DataFrame(long).round(4).to_csv(out / "ablation_fold_uar.csv", index=False)
    plot(res, out / "ablation_plot.png")

    # compare against the stronger of the two age + sex models
    base_kind = max(KINDS, key=lambda k: fold_uar[(BASE, k)].mean())
    comp = []
    for a, b, q in PLANNED + (PLANNED_S if "S" in sets else []):
        comp.append({"type": "planned", "question": q, "set": a, "vs": b,
                     **compare(fold_uar, (a, "lgbm"), (b, "lgbm"), n_tr, n_te)})
    for a in cfgs:
        if a != BASE:
            comp.append({"type": "vs baseline", "question": f"Does {a} beat age + sex ({NAME[base_kind]})?",
                         "set": a, "vs": f"{BASE} ({NAME[base_kind]})",
                         **compare(fold_uar, (a, "lgbm"), (BASE, base_kind), n_tr, n_te)})
    comp = pd.DataFrame(comp)
    planned = comp.type == "planned"
    comp.loc[planned, "p_holm"] = holm(comp.loc[planned, "p_corrected"])
    comp.round(4).to_csv(out / "ablation_comparisons.csv", index=False)

    # selection rule: of the sets not significantly worse than the best, take the one with fewest features
    real = [n for n in cfgs if n not in (BASE, CONTROL)]
    lg = res[(res.model == "LightGBM") & res.feature_set.isin(real)].set_index("feature_set")
    best = lg.cv_uar_mean.idxmax()
    equiv = {}
    for n in real:
        p = 1.0 if n == best else compare(fold_uar, (n, "lgbm"), (best, "lgbm"), n_tr, n_te)["p_corrected"]
        if p >= 0.05:
            equiv[n] = int(lg.loc[n, "n_features_used"])
    pick = min(equiv, key=equiv.get)
    summary = {"best_cv_set": best, "equivalent_sets": equiv, "rule_pick": pick, "repeats": args.repeats,
               "add_age_sex": args.add_age_sex}
    (out / "ablation_summary.json").write_text(json.dumps(summary, indent=2))

    show = res[res.model == "LightGBM"][["feature_set", "n_features_used", "cv_uar_mean", "cv_uar_sd",
                                         "holdout_uar", "holdout_ci_lo", "holdout_ci_hi"]]
    print("\nLightGBM:")
    print(show.round(3).to_string(index=False))
    b = res[res.feature_set == BASE].set_index("model").cv_uar_mean
    print(f"(age + sex baseline: LightGBM {b['LightGBM']:.3f}, LogReg {b['LogReg']:.3f})")
    print("\nPlanned comparisons (LightGBM, corrected t-test; delta = first set minus second):")
    for r in comp[planned].itertuples():
        print(f"  {r.set:8s} vs {r.vs:15s} delta {r.delta_uar:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  "
              f"p {r.p_corrected:.3f} (Holm {r.p_holm:.3f})  better in {r.splits_better} splits   {r.question}")
    print(f"\nBest CV set: {best}. Not significantly worse than it: {equiv}")
    print(f"Rule pick (fewest features among those): {pick}")
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
