"""
Can the diagnosis be predicted on unseen speakers, and which features does the model use?

  A. Ablation: every feature block on the same speakers, CV splits and model, all fitting inside the
     training fold. Differences use the corrected resampled t-test (Nadeau & Bengio 2003).
       T  voice quality (eGeMAPS + Praat + EGG)    C  pitch control (contrasts)
       P  physiology (EGG shape + consistency)     S  per-task detail (once step 3 --part detail ran)
     "T + shuffled P" is a control (same columns, rows permuted).
     Run twice: without and with age + sex added to every set, to see what the voice adds beyond age.
  C. Tasks: which recordings carry the information? Block S per task (each vowel task, the glide,
     the sentence) and grouped (sustained vowels vs sentence), same splits and model as in A.
  B. Final model: the chosen set, fitted on all CV speakers (folds 1-4), tested ONCE on the hold-out
     (fold 0), then TreeSHAP per diagnosis and sex, summed into physiological groups.
     Choice rule: of the sets not significantly worse than the best, the one with the fewest features.
"""
import argparse
import json
import time
import warnings
from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score  # noqa: E402
from lib.models import (CLASSES, HAVE_LGB, OUT, SHORT, AgeSex, FoldModel, bootstrap_uar_ci,  # noqa: E402
                        corrected_ttest, feature_sets, holm, linear_shap, load_data, make_splits,
                        phys_group, pretty, shap_values)

warnings.filterwarnings("ignore")
MODEL_DIR = OUT / "model"
BASE = "Age + sex baseline"
CONTROL = "T + shuffled P"
PLANNED = [("T+P", "T", "Does physiology add to the voice-quality features?"),
           ("T+C", "T", "Does pitch control add?"),
           ("T+C+P", "T+C", "Does physiology add on top of voice quality + pitch control?"),
           ("T+P", CONTROL, "Control: is the P gain more than adding random columns?"),
           ("T", "eGeMAPS only", "Do Praat + EGG add to eGeMAPS?")]
PLANNED_S = [("S", "T", "Per task vs averaged over tasks?"), ("T+P+S", "T+P", "Does per-task detail add to T+P?")]
KINDS = ("lgbm", "logreg")
NAME = {"lgbm": "LightGBM", "logreg": "LogReg"}


# A. Ablation
def configs(sets, add_age_sex):
    out = {name: dict(cols=cols, add_age_sex=add_age_sex) for name, cols in sets.items()}
    out[CONTROL] = dict(cols=sets["T+P"], add_age_sex=add_age_sex, shuffle=sets["P only"])
    return out

def one_split(cfg, train, test):
    m = (AgeSex(KINDS) if cfg is None else FoldModel(kinds=KINDS, **cfg)).fit(train)
    return {k: m.predict(test, k) for k in KINDS}, len(m.features)

def plot_ablation(res, path):
    d = res[res.model == "LightGBM"].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.8))
    ax.errorbar(d.cv_uar_mean, y, xerr=d.cv_uar_sd, fmt="o", color="#4b3f8f", capsize=3, label="CV mean ± sd over splits")
    ax.errorbar(d.holdout_uar, y - 0.18, xerr=[d.holdout_uar - d.holdout_ci_lo, d.holdout_ci_hi - d.holdout_uar], fmt="D", color="#e07b39", capsize=3, ms=4, label="Hold-out (bootstrap 95% CI)")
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
    return {"delta_uar": m, "ci_lo": lo, "ci_hi": hi, "p_corrected": p, "splits_better": f"{(fold_uar[a] > fold_uar[b]).sum()}/{len(fold_uar[a])}"}


def run_ablation(df, cv, hold, repeats, add_age_sex, jobs):
    out = MODEL_DIR / ("ablation_age_sex" if add_age_sex else "ablation")
    out.mkdir(parents=True, exist_ok=True)
    sets = feature_sets([c for c in df.columns if c[:3] in ("T__", "C__", "P__", "S__")])
    cfgs = {BASE: None, **configs(sets, add_age_sex)}
    splits = make_splits(cv, repeats)
    n_tr = np.mean([len(tr) for _, _, tr, _ in splits])
    n_te = np.mean([len(te) for _, _, _, te in splits])
    print(f"\n=== A. Ablation, age + sex added to every set: {add_age_sex} ===")
    print(f"{len(cv)} CV episodes, {len(hold)} hold-out, {repeats} x 5-fold CV = {len(splits)} splits; " f"chance UAR = {1 / len(CLASSES):.3f}")
    print("Sets:", {k: len(v["cols"]) for k, v in cfgs.items() if v})

    t0 = time.time()
    jl = [(name, i) for name in cfgs for i in range(len(splits))]
    res_cv = Parallel(n_jobs=jobs)(delayed(one_split)(cfgs[n], cv.iloc[splits[i][2]], cv.iloc[splits[i][3]]) for n, i in jl)
    res_ho = Parallel(n_jobs=jobs)(delayed(one_split)(cfgs[n], cv, hold) for n in cfgs)
    print(f"done in {(time.time() - t0) / 60:.1f} min")

    fold_uar, rows, long = {}, [], []
    for name in cfgs:
        for kind in KINDS:
            uars, nfeat, oof = [], [], {}
            for (jn, i), (preds, nf) in zip(jl, res_cv):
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
    plot_ablation(res, out / "ablation_plot.png")

    base_kind = max(KINDS, key=lambda k: fold_uar[(BASE, k)].mean())    # the stronger age + sex model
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

    real = [n for n in cfgs if n not in (BASE, CONTROL)]
    lg = res[(res.model == "LightGBM") & res.feature_set.isin(real)].set_index("feature_set")
    best = lg.cv_uar_mean.idxmax()
    equiv = {}
    for n in real:
        p = 1.0 if n == best else compare(fold_uar, (n, "lgbm"), (best, "lgbm"), n_tr, n_te)["p_corrected"]
        if p >= 0.05:
            equiv[n] = int(lg.loc[n, "n_features_used"])
    pick = min(equiv, key=equiv.get)
    (out / "ablation_summary.json").write_text(json.dumps(
        {"best_cv_set": best, "equivalent_sets": equiv, "rule_pick": pick, "repeats": repeats,
         "add_age_sex": add_age_sex}, indent=2))

    print(res[res.model == "LightGBM"][["feature_set", "n_features_used", "cv_uar_mean", "cv_uar_sd", "holdout_uar"]].round(3).to_string(index=False))
    b = res[res.feature_set == BASE].set_index("model").cv_uar_mean
    print(f"(age + sex baseline: LightGBM {b['LightGBM']:.3f}, LogReg {b['LogReg']:.3f})")
    print("Planned comparisons (LightGBM; delta = first set minus second):")
    for r in comp[planned].itertuples():
        print(f"  {r.set:8s} vs {r.vs:15s} delta {r.delta_uar:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  "
              f"p {r.p_corrected:.3f} (Holm {r.p_holm:.3f})   {r.question}")
    print(f"Best CV set: {best}; not significantly worse: {equiv}; rule pick: {pick}")
    return pick


# C. Which tasks carry the information? (vowels vs sentence)
TASK_LABEL = {"a_n": "/a/ normal pitch", "a_h": "/a/ high pitch", "a_l": "/a/ low pitch", "a_lhl": "/a/ pitch glide",
              "i_n": "/i/ normal pitch", "u_n": "/u/ normal pitch", "phrase": "Sentence"}
SUSTAINED_N = ["a_n", "a_h", "a_l", "i_n", "u_n"]
TASK_TESTS = [("Sustained vowels", "Sentence", "Do the sustained vowels carry more than the sentence?"),
              ("/a/ normal pitch", "Sentence", "One /a/ vs the sentence?"),
              ("All tasks", "Sustained vowels", "Does adding the sentence and glide help?")]


def task_sets(cols):
    S = [c for c in cols if c.startswith("S__")]
    by_task = {t: [c for c in S if c.split("__")[1] == t] for t in TASK_LABEL}
    sets = {TASK_LABEL[t]: v for t, v in by_task.items() if v}
    sets["Sustained vowels"] = [c for t in SUSTAINED_N for c in by_task.get(t, [])]
    sets["All tasks"] = S
    return {k: v for k, v in sets.items() if v}


def run_tasks(df, cv, repeats, jobs):
    out = MODEL_DIR / "tasks"
    out.mkdir(parents=True, exist_ok=True)
    sets = task_sets(df.columns)
    if not sets:
        print("\n C. Tasks: no S__ columns (run 03_features.py --part detail and 04_dataset.py), skipped")
        return
    cfgs = {BASE: None, **{n: dict(cols=c) for n, c in sets.items()}}
    splits = make_splits(cv, repeats)
    n_tr = np.mean([len(tr) for _, _, tr, _ in splits])
    n_te = np.mean([len(te) for _, _, _, te in splits])
    print(f"\n C. Which tasks carry the information? {len(sets)} task sets, {len(splits)} splits")
    t0 = time.time()
    jl = [(name, i) for name in cfgs for i in range(len(splits))]
    res = Parallel(n_jobs=jobs)(delayed(one_split)(cfgs[n], cv.iloc[splits[i][2]], cv.iloc[splits[i][3]])
                                for n, i in jl)
    print(f"done in {(time.time() - t0) / 60:.1f} min")

    fold_uar, rows = {}, []
    for name in cfgs:
        row = {"recordings": name, "n_features": 2 if cfgs[name] is None else len(cfgs[name]["cols"])}
        for kind in KINDS:
            uars = np.array([balanced_accuracy_score(cv.label.iloc[splits[i][3]], p[kind])
                             for (jn, i), (p, _) in zip(jl, res) if jn == name])
            fold_uar[(name, kind)] = uars
            row[f"{NAME[kind]}_uar_mean"], row[f"{NAME[kind]}_uar_sd"] = uars.mean(), uars.std(ddof=1)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(out / "task_comparison.csv", index=False)

    comp = [{"question": q, "set": a, "vs": b, **compare(fold_uar, (a, "lgbm"), (b, "lgbm"), n_tr, n_te)}
            for a, b, q in TASK_TESTS if a in sets and b in sets]
    comp = pd.DataFrame(comp)
    if len(comp):
        comp["p_holm"] = holm(comp.p_corrected)
    comp.round(4).to_csv(out / "task_comparisons.csv", index=False)

    d = tab[tab.recordings != BASE].sort_values("LightGBM_uar_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(d) + 1.8))
    y = np.arange(len(d))
    ax.errorbar(d.LightGBM_uar_mean, y, xerr=d.LightGBM_uar_sd, fmt="o", color="#4b3f8f", capsize=3, label="LightGBM")
    ax.errorbar(d.LogReg_uar_mean, y - 0.2, xerr=d.LogReg_uar_sd, fmt="s", color="#e07b39", capsize=3, ms=4,
                label="LogReg")
    base = tab[tab.recordings == BASE].iloc[0]
    ax.axvline(max(base.LightGBM_uar_mean, base.LogReg_uar_mean), color="#999", ls="--", lw=1, label="age + sex")
    ax.axvline(1 / len(CLASSES), color="grey", ls=":", lw=1, label="chance")
    ax.set_yticks(y, [f"{r}  ({n} feat.)" for r, n in zip(d.recordings, d.n_features)])
    ax.set_xlabel("CV UAR (mean ± sd over splits)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Which recordings carry the diagnosis? (per-task features, same splits)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "task_comparison.png", dpi=150)
    plt.close(fig)

    print(tab[["recordings", "n_features", "LightGBM_uar_mean", "LightGBM_uar_sd", "LogReg_uar_mean"]]
          .round(3).to_string(index=False))
    for r in comp.itertuples():
        print(f"  {r.set} vs {r.vs}: delta {r.delta_uar:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], "
              f"p {r.p_corrected:.3f} (Holm {r.p_holm:.3f})")


# B. Final model
def plot_cm(y, p, title, path):
    cm = confusion_matrix(y, p, labels=CLASSES, normalize="true")
    names = [SHORT[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if cm[i, j] > .55 else "#1a1a1a")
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
                    ax.text(j, i, f"{T.values[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if T.values[i, j] > 0.6 * vmax else "#1a1a1a")
            if n < min_n:
                ax.add_patch(plt.Rectangle((j - .5, -.5), 1, len(groups), color="#d9d9d9", zorder=2))
        ax.set_xticks(range(len(CLASSES)), [f"{SHORT[c]}\n(n={counts.get((c, sex), 0)})" for c in CLASSES], rotation=35, ha="right", fontsize=9)
        ax.set_title(ttl)
    axes[0].set_yticks(range(len(groups)), groups, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.7, label="% of the model's evidence (mean |SHAP|)")
    fig.suptitle("Where the model's evidence for each diagnosis comes from, by physiological group", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_final(df, cv, hold, set_name, equivalent=None):
    out = MODEL_DIR / "final"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== B. Final model: {set_name} ===")
    if equivalent is not None and set_name not in equivalent:
        print(f"NOTE: the ablation found {set_name} significantly worse than the best set.")
    sets = feature_sets([c for c in df.columns if c[:3] in ("T__", "C__", "P__", "S__")])
    final = FoldModel(sets[set_name]).fit(cv)
    print(f"LightGBM fitted on {len(cv)} CV episodes; {len(sets[set_name])} features -> " f"{len(final.features)} after reduction")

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

    Z = final.transform(cv)                          # SHAP on the speakers the model was fitted on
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
                             "block": f.split("__")[0], "mean_abs_shap": v})
    shap_long = pd.DataFrame(long)
    shap_long["rank"] = shap_long.groupby(["diagnosis", "sex"]).mean_abs_shap.rank(ascending=False)
    shap_long.round(5).to_csv(out / "shap_per_diagnosis_sex.csv", index=False)
    g = shap_long.groupby(["sex", "physiology_group", "diagnosis"]).mean_abs_shap.sum().unstack()
    shares = 100 * g / g.groupby(level="sex").transform("sum")
    shares.round(1).to_csv(out / "shap_share_by_physiology_group.csv")
    plot_group_shares(shares, cv.groupby(["label", "sex"]).size().to_dict(), out / "shap_share_by_physiology_group.png")
    src = shap_long.groupby(["sex", "block", "diagnosis"]).mean_abs_shap.sum().unstack()
    (100 * src / src.groupby(level="sex").transform("sum")).round(1).to_csv(out / "shap_share_by_block.csv")
    (out / "final_summary.json").write_text(json.dumps(
        {"feature_set": set_name, "n_features_in": len(final.cols), "n_features_used": len(final.features),
         "holdout_uar": round(uar, 4), "holdout_ci": [round(lo, 4), round(hi, 4)],
         "holdout_recall": {SHORT[c]: round(float(r), 3) for c, r in zip(CLASSES, rec)}}, indent=2))
    print("Top 5 features per diagnosis (women | men):")
    for c in CLASSES:
        for sex in ("w", "m"):
            t = shap_long[(shap_long.diagnosis == c) & (shap_long.sex == sex)].nsmallest(5, "rank")
            print(f"  {SHORT[c]:14s} {sex}: " + "; ".join(t.feature_label))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5, help="repeats of 5-fold CV in the ablation")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--skip-ablation", action="store_true", help="only the final model (needs --set or a summary)")
    ap.add_argument("--no-age-sex-check", action="store_true", help="skip the ablation with age + sex added")
    ap.add_argument("--set", default=None, help='final feature set, e.g. "T+P" (default: the ablation rule pick)')
    ap.add_argument("--skip-tasks", action="store_true", help="skip C (vowels vs sentence)")
    ap.add_argument("--tasks-only", action="store_true", help="only C (vowels vs sentence)")
    args = ap.parse_args()
    if not HAVE_LGB:
        print("WARNING: lightgbm not installed, results use a stand-in model.")
    df, cv, hold = load_data()
    if args.tasks_only:
        run_tasks(df, cv, args.repeats, args.jobs)
        print(f"\nSaved in {MODEL_DIR}")
        return

    summary_path = MODEL_DIR / "ablation" / "ablation_summary.json"
    if not args.skip_ablation:
        run_ablation(df, cv, hold, args.repeats, False, args.jobs)
        if not args.no_age_sex_check:
            run_ablation(df, cv, hold, args.repeats, True, args.jobs)
    if not args.skip_tasks and not args.skip_ablation:
        run_tasks(df, cv, args.repeats, args.jobs)
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    set_name = args.set or summary.get("rule_pick")
    if set_name is None:
        raise SystemExit("No ablation summary yet: run without --skip-ablation, or pass --set.")
    run_final(df, cv, hold, set_name, summary.get("equivalent_sets"))
    print(f"\nSaved in {MODEL_DIR}")


if __name__ == "__main__":
    main()
