"""
Step 6 - Do the acoustic differences match voice physiology?

Three analyses:

  A. Average EGG cycle per diagnosis and sex (needs the EGG WAVs from step 2).
     The EGG measures vocal-fold contact, so the average cycle shape shows how long and how
     firmly the folds close. Also adds one new measure per speaker:
       egg_shape_irreg = how much single cycles differ from the speaker's own average cycle.
  B. Consistency across tasks: does a speaker's voice quality change from task to task?
     A structural lesion (laryngitis, paralysis) is present in every task; a functional or
     psychogenic problem may come and go. Adds per speaker:
       inconsistency = SD across tasks of the z-scored voice-quality measures
       inconsistency_adj = the same, corrected for overall severity
       sentence_vowel_gap = how much worse the sentence is than the sustained vowels
  C. Physiology scorecard: predictions written down from physiology (table PREDICTIONS below)
     tested against the data with Cohen's d and a 95% CI, per sex.
     Verdict: confirmed / opposite / not found / too few speakers.

All three are descriptive (no model is trained), so they use every clean speaker
(healthy speakers aged 40+ by default), hold-out fold included.

Usage:
    python src/06_physiology.py --out outputs --wav data/wav
    python src/06_physiology.py --out outputs --no-egg        # skip A (no WAVs needed)
Outputs in outputs/physiology/.
"""
import argparse
import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import features_lib as fl  # noqa: E402

_spec = importlib.util.spec_from_file_location("step4", Path(__file__).with_name("04_model.py"))
step4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step4)
SHORT = step4.SHORT

N_POINTS = 100        # samples per normalised EGG cycle
MIN_N = 15            # fewer speakers in a group -> "too few"
COLORS = {"Funktionelle Dysphonie": "#E69F00", "Hyperfunktionelle Dysphonie": "#D55E00",
          "Laryngitis": "#009E73", "Psychogene Dysphonie": "#CC79A7", "Rekurrensparese": "#0072B2"}


# Physiology predictions: (group, reference, feature, expected direction, reason)
# direction: +1 higher than reference, -1 lower, 0 about the same (|d| < 0.3)
L, R, H, F, P = ("Laryngitis", "Rekurrensparese", "Hyperfunktionelle Dysphonie", "Funktionelle Dysphonie", "Psychogene Dysphonie")
PREDICTIONS = [
    (L, "healthy", "a_n__jitter_local", +1, "swollen folds vibrate irregularly"),
    (L, "healthy", "a_n__shimmer_local", +1, "swollen folds vibrate irregularly"),
    (L, "healthy", "a_n__hnr_db", -1, "irregular vibration adds noise"),
    (L, "healthy", "phrase__cpp_voiced_mean", -1, "less clear harmonic structure"),
    (L, "healthy", "a_n__f0_mean", -1, "heavier (oedematous) folds vibrate slower"),
    (L, "healthy", "a_n__lh_ratio_db_mean", -1, "more high-frequency noise"),
    (L, "healthy", "a_n__egg_shape_irreg", +1, "contact pattern changes cycle to cycle"),
    (R, "healthy", "a_n__egg_cq_mean", -1, "paralysed fold: incomplete closure"),
    (R, "healthy", "a_n__h1_h2_db", +1, "incomplete closure -> breathy"),
    (R, "healthy", "a_n__alpha_ratio_db", -1, "breathy: steeper spectral tilt"),
    (R, "healthy", "a_n__hnr_db", -1, "air leak adds noise"),
    (R, "healthy", "a_n__cpp_voiced_mean", -1, "air leak adds noise"),
    (R, "healthy", "a_lhl__f0_range_st", -1, "less control of fold tension -> smaller range"),
    (R, "healthy", "a_h__f0_mean", -1, "cannot stretch the paralysed fold for high pitch"),
    (R, "healthy", "phrase__voice_breaks_pct", +1, "weak closure -> voicing drops out"),
    (H, "healthy", "a_n__egg_cq_mean", +1, "pressed voice: folds squeezed together longer"),
    (H, "healthy", "a_n__h1_h2_db", -1, "pressed voice: weak fundamental"),
    (H, "healthy", "a_n__alpha_ratio_db", +1, "pressed voice: flatter spectral tilt"),
    (H, "healthy", "a_n__jitter_local", 0, "no structural lesion"),
    (F, "healthy", "a_n__jitter_local", 0, "no structural lesion"),
    (F, "healthy", "a_n__shimmer_local", 0, "no structural lesion"),
    (F, "healthy", "x__inconsistency_adj", +1, "functional problem varies between tasks"),
    (P, "healthy", "a_n__jitter_local", 0, "no structural lesion"),
    (P, "healthy", "x__inconsistency_adj", +1, "voice varies with task / situation"),
    (P, "healthy", "x__sentence_vowel_gap", +1, "worse in speech than in an isolated vowel"),
    (L, "healthy", "x__inconsistency_adj", 0, "lesion is present in every task"),
    (R, "healthy", "x__inconsistency_adj", 0, "lesion is present in every task"),
    # type, not severity: disorders compared with each other
    (R, H, "a_n__egg_cq_mean", -1, "breathy (open) vs pressed (closed)"),
    (R, H, "a_n__h1_h2_db", +1, "breathy vs pressed"),
    (L, R, "a_n__egg_cq_mean", +1, "swollen folds still close; paralysed fold does not"),
    (L, R, "a_n__h1_h2_db", -1, "rough vs breathy"),
]
ARROW = {1: "↑", -1: "↓", 0: "≈"}


# A. EGG cycles
def egg_mean_cycle(args):
    """Return (session_id, median normalised cycle, n cycles, shape irregularity)."""
    sid, egg_path, sex = args
    try:
        sr, e = fl.load_wav(egg_path)
    except Exception:
        return sid, None, 0, np.nan
    e = fl.trim_edges(e, sr)
    fmin, fmax = fl.pitch_range(sex, "a_n")
    b, a = signal.butter(2, [40, 3000], "band", fs=sr)
    ef = signal.filtfilt(b, a, e)
    d = np.gradient(ef)
    if abs(d.min()) > abs(d.max()):        # closing (fast contact increase) = positive dEGG peak
        ef, d = -ef, -d
    env = signal.filtfilt(*signal.butter(2, 30, fs=sr), np.abs(signal.hilbert(ef)))
    voiced = env > 0.15 * np.percentile(env, 99)
    pk, _ = signal.find_peaks(d, distance=int(sr / fmax))
    loc = signal.filtfilt(*signal.butter(2, 20, fs=sr), np.abs(d))
    pk = pk[voiced[pk] & (d[pk] > 2.0 * loc[pk])]
    grid = np.linspace(0, 1, N_POINTS, endpoint=False)
    cyc = []
    for s, t in zip(pk[:-1], pk[1:]):
        if not (1 / fmax < (t - s) / sr < 1 / fmin) or not voiced[s:t].all():
            continue
        c = ef[s:t]
        c = (c - c.min()) / (c.max() - c.min() + 1e-12)          # 0 = least, 1 = most contact
        cyc.append(np.interp(grid, np.linspace(0, 1, len(c), endpoint=False), c))
    if len(cyc) < 10:
        return sid, None, len(cyc), np.nan
    cyc = np.array(cyc)
    med = np.median(cyc, axis=0)
    irreg = float(np.median(np.sqrt(((cyc - med) ** 2).mean(axis=1))))
    return sid, med, len(cyc), irreg


def run_egg(df, wav_dir, workers):
    jobs = []
    for r in df.itertuples():
        p = Path(wav_dir) / r.label / str(r.session_id) / f"{r.session_id}-a_n-egg.wav"
        if p.exists():
            jobs.append((r.session_id, str(p), r.sex))
    print(f"   {len(jobs)} of {len(df)} speakers have an a_n EGG file")
    if not jobs:
        return pd.DataFrame(), pd.Series(dtype=float)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(egg_mean_cycle, jobs, chunksize=8))
    cycles = pd.DataFrame({sid: c for sid, c, _, _ in res if c is not None}).T
    cycles.columns = [f"p{i:02d}" for i in range(N_POINTS)]
    cycles.index.name = "session_id"
    irreg = pd.Series({sid: ir for sid, _, _, ir in res}, name="a_n__egg_shape_irreg")
    return cycles, irreg


def plot_cycles(df, cycles, classes, path):
    patients = [c for c in classes if c != "healthy"]
    x = np.linspace(0, 100, N_POINTS, endpoint=False)
    fig, axes = plt.subplots(2, len(patients), figsize=(3.1 * len(patients), 6.2), sharex=True, sharey=True)
    for i, sex in enumerate(["w", "m"]):
        ids = lambda lab: [s for s in df[(df.label == lab) & (df.sex == sex)].session_id if s in cycles.index]
        hc = cycles.loc[ids("healthy")].values
        for j, lab in enumerate(patients):
            ax = axes[i, j]
            if len(hc):
                lo, mid, hi = np.percentile(hc, [25, 50, 75], axis=0)
                ax.fill_between(x, lo, hi, color="#bbbbbb", alpha=.5, lw=0, label="healthy IQR")
                ax.plot(x, mid, color="#555555", lw=1.2, label=f"healthy (n={len(hc)})")
            pc = cycles.loc[ids(lab)].values
            if len(pc):
                ls = "-" if len(pc) >= MIN_N else ":"
                ax.plot(x, np.median(pc, axis=0), color=COLORS.get(lab, "C0"), lw=2.2, ls=ls, label=f"{SHORT.get(lab, lab)} (n={len(pc)})")
            ax.legend(fontsize=7, loc="upper right", frameon=False)
            if i == 0:
                ax.set_title(SHORT.get(lab, lab), fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{'Women' if sex == 'w' else 'Men'}\nvocal-fold contact (norm.)")
            if i == 1:
                ax.set_xlabel("% of cycle (0 = closing)")
    fig.suptitle("Average EGG cycle per diagnosis (sustained /a/). Wide hump = long closed phase; "
                 "narrow = folds open for longer", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# B. Consistency across tasks
CONS_TASKS = ["a_n", "a_h", "a_l", "i_n", "u_n", "phrase"]
CONS_FEATS = {"jitter_local": 1, "shimmer_local": 1, "hnr_db": -1, "cpp_voiced_mean": -1, "cpps_praat": -1}


def consistency(df):
    """z-score every task x feature vs healthy of the same sex; higher z = worse voice."""
    Z = {}
    for t in CONS_TASKS:
        for f, sign in CONS_FEATS.items():
            c = f"{t}__{f}"
            if c not in df:
                continue
            z = pd.Series(np.nan, index=df.index)
            for sex in ("w", "m"):
                m = df.sex == sex
                h = df.loc[m & (df.label == "healthy"), c]
                iqr = (h.quantile(.75) - h.quantile(.25)) or 1.0
                z[m] = sign * (df.loc[m, c] - h.median()) / iqr
            Z[(t, f)] = z.clip(-10, 10)
    Z = pd.DataFrame(Z)
    tasks = sorted({t for t, _ in Z.columns}, key=CONS_TASKS.index)
    if len(tasks) < 3:
        return None
    feats = sorted({f for _, f in Z.columns})
    sd = pd.concat([Z.xs(f, axis=1, level=1).std(axis=1).where(Z.xs(f, axis=1, level=1).notna().sum(axis=1) >= 3)
                    for f in feats], axis=1)
    out = pd.DataFrame(index=df.index)
    out["x__inconsistency"] = sd.mean(axis=1)
    out["x__level"] = Z.mean(axis=1)                      # overall "how bad" across tasks
    vow = [t for t in tasks if t != "phrase"]
    if "phrase" in tasks:
        out["x__sentence_vowel_gap"] = (Z.xs("phrase", axis=1, level=0).mean(axis=1)
                                        - pd.concat([Z.xs(t, axis=1, level=0) for t in vow], axis=1).mean(axis=1))
    # remove the part of inconsistency explained by severity (pooled linear fit within sex)
    out["x__inconsistency_adj"] = np.nan
    for sex in ("w", "m"):
        m = (df.sex == sex) & out[["x__inconsistency", "x__level"]].notna().all(axis=1)
        if m.sum() > 10:
            b = np.polyfit(out.loc[m, "x__level"], out.loc[m, "x__inconsistency"], 1)
            out.loc[m, "x__inconsistency_adj"] = out.loc[m, "x__inconsistency"] - np.polyval(b, out.loc[m, "x__level"])
    print(f"   tasks used: {tasks}; features: {feats}")
    return out


def plot_consistency(df, classes, path):
    cols = [c for c in ["x__inconsistency", "x__inconsistency_adj", "x__sentence_vowel_gap"] if c in df]
    titles = {"x__inconsistency": "Inconsistency across tasks",
              "x__inconsistency_adj": "Inconsistency, severity removed",
              "x__sentence_vowel_gap": "Sentence worse than vowels (z)"}
    fig, axes = plt.subplots(2, len(cols), figsize=(4.6 * len(cols), 7), squeeze=False)
    for i, sex in enumerate(["w", "m"]):
        for j, c in enumerate(cols):
            ax = axes[i, j]
            data = [df[(df.label == k) & (df.sex == sex)][c].dropna().values for k in classes]
            bp = ax.boxplot(data, showfliers=False, patch_artist=True)
            for patch, k in zip(bp["boxes"], classes):
                patch.set_facecolor(COLORS.get(k, "#cccccc"))
                patch.set_alpha(.7)
            ax.axhline(np.median(data[0]) if len(data[0]) else 0, color="grey", ls="--", lw=.8)
            ax.set_xticks(range(1, len(classes) + 1),
                          [f"{SHORT.get(k, k)}\n{len(v)}" for k, v in zip(classes, data)],
                          rotation=35, ha="right", fontsize=8)
            if i == 0:
                ax.set_title(titles[c], fontsize=10)
            if j == 0:
                ax.set_ylabel("Women" if sex == "w" else "Men")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# C. Scorecard
def cohens_d(a, b):
    a, b = a.dropna(), b.dropna()
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan, n1, n2
    sp = np.sqrt(((n1 - 1) * a.var() + (n2 - 1) * b.var()) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    se = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    return d, se, n1, n2


def verdict(d, se, pred, n1, n2):
    if n1 < MIN_N or n2 < MIN_N or not np.isfinite(d):
        return "too few"
    lo, hi = d - 1.96 * se, d + 1.96 * se
    if pred == 0:
        return "confirmed" if abs(d) < 0.3 else ("not found" if lo > 0 or hi < 0 else "unclear")
    if (pred > 0 and lo > 0) or (pred < 0 and hi < 0):
        return "confirmed"
    if (pred > 0 and hi < 0) or (pred < 0 and lo > 0):
        return "opposite"
    return "not found"


def scorecard(df):
    rows = []
    for grp, ref, feat, pred, why in PREDICTIONS:
        if feat not in df:
            continue
        for sex in ("w", "m"):
            d, se, n1, n2 = cohens_d(df[(df.label == grp) & (df.sex == sex)][feat], df[(df.label == ref) & (df.sex == sex)][feat])
            rows.append({"group": grp, "reference": ref, "feature": feat, "predicted": ARROW[pred],
                         "reason": why, "sex": sex, "n_group": n1, "n_ref": n2,
                         "d": d, "ci_low": d - 1.96 * se, "ci_high": d + 1.96 * se,
                         "verdict": verdict(d, se, pred, n1, n2)})
    return pd.DataFrame(rows)


VCOL = {"confirmed": "#1a9850", "opposite": "#d73027", "not found": "#999999", "unclear": "#999999", "too few": "#dddddd"}

def plot_scorecard(sc, path):
    keys = sc[["group", "reference", "feature", "predicted", "reason"]].drop_duplicates()
    labels = [f"{SHORT.get(r.group, r.group)} vs {SHORT.get(r.reference, r.reference)}: "
              f"{r.feature.split('__')[1]} [{r.feature.split('__')[0]}] {r.predicted}"
              for r in keys.itertuples()]
    y = np.arange(len(keys))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.33 * len(keys) + 1.8), sharey=True)
    for ax, sex, ttl in zip(axes, ["w", "m"], ["Women", "Men"]):
        s = sc[sc.sex == sex].set_index(["group", "reference", "feature"])
        for yi, r in zip(y, keys.itertuples()):
            k = (r.group, r.reference, r.feature)
            if k not in s.index:
                continue
            row = s.loc[k]
            c = VCOL[row.verdict]
            ax.plot([row.ci_low, row.ci_high], [yi, yi], color=c, lw=2)
            ax.plot(row.d, yi, "o", color=c, ms=6)
            if row.verdict == "too few":
                ax.text(0, yi, "too few", fontsize=7, va="center", ha="center", color="#888")
        ax.axvline(0, color="black", lw=.8)
        for v in (-0.3, 0.3):
            ax.axvline(v, color="grey", lw=.5, ls=":")
        ax.set_xlim(-2.2, 2.2)
        ax.set_xlabel("Cohen's d (group minus reference)")
        counts = sc[sc.sex == sex].verdict.value_counts()
        ax.set_title(f"{ttl}\n" + "   ".join(f"{k}: {counts.get(k, 0)}"
                                             for k in ["confirmed", "opposite", "not found"]), fontsize=10)
    axes[0].set_yticks(y, labels, fontsize=8)
    handles = [plt.Line2D([], [], color=VCOL[k], marker="o", lw=2, label=k)
               for k in ["confirmed", "opposite", "not found", "too few"]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.6, -.02))
    fig.suptitle("Physiology scorecard: predicted direction (arrow) vs measured effect (95% CI)", fontsize=12)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--wav", default="data/wav")
    ap.add_argument("--healthy-min-age", type=float, default=40)
    ap.add_argument("--no-egg", action="store_true", help="skip the EGG cycle analysis")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    pdir = out / "physiology"
    pdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out / "features.csv")
    for c in df.columns:
        if any(c.endswith("__" + z) for z in step4.ZERO_IF_NAN):
            df[c] = df[c].fillna(0)
    df = df[df.in_classifier.astype(bool)]
    df = df[(df.label != "healthy") | (df.age >= args.healthy_min_age)].reset_index(drop=True).copy()
    classes = ["healthy"] + sorted(c for c in df.label.unique() if c != "healthy")
    print(f"{len(df)} speakers (healthy aged {args.healthy_min_age:g}+)")
    print(df.groupby(["label", "sex"]).size().unstack().to_string())

    # A
    if not args.no_egg:
        print("\nA. Average EGG cycles ...")
        cycles, irreg = run_egg(df, args.wav, args.workers)
        if len(cycles):
            cycles.to_csv(pdir / "egg_mean_cycles.csv")
            df["a_n__egg_shape_irreg"] = df.session_id.map(irreg)
            plot_cycles(df, cycles, classes, pdir / "egg_mean_cycles.png")
            # closed-phase width of the average cycle (fraction above half contact)
            w = (cycles > 0.5).mean(axis=1)
            tab = df.assign(width=df.session_id.map(w)).groupby(["label", "sex"]).width.median().unstack()
            print("   Median closed-phase width of the average cycle (fraction of cycle):")
            print(tab.round(3).to_string())
        else:
            print("   no EGG files found - check --wav (skipping A)")

    # B
    print("\nB. Consistency across tasks ...")
    cons = consistency(df)
    if cons is None:
        print("   fewer than 3 tasks in features.csv - run steps 2-3 with all tasks (skipping B)")
    else:
        df = pd.concat([df, cons], axis=1)
        plot_consistency(df, classes, pdir / "task_consistency.png")
        t = df.groupby(["label", "sex"])[[c for c in cons.columns if c != "x__level"]].median().round(3)
        print(t.to_string())

    keep = ["session_id", "label", "sex", "age"] + [c for c in df.columns
                                                    if c.startswith("x__") or c == "a_n__egg_shape_irreg"]
    df[keep].to_csv(pdir / "physiology_measures_per_speaker.csv", index=False)

    # C
    print("\nC. Physiology scorecard")
    sc = scorecard(df)
    sc.round(3).to_csv(pdir / "physiology_scorecard.csv", index=False)
    plot_scorecard(sc, pdir / "physiology_scorecard.png")
    show = sc.assign(d=sc.d.round(2), who=sc.group.map(lambda g: SHORT.get(g, g)), ref=sc.reference.map(lambda g: SHORT.get(g, g)))
    piv = show.pivot_table(index=["who", "ref", "feature", "predicted"], columns="sex", values=["d", "verdict"], aggfunc="first")
    print(piv.to_string())
    print("\nVerdicts:", sc.groupby("sex").verdict.value_counts().unstack().to_string())
    print(f"\nSaved in {pdir}")


if __name__ == "__main__":
    main()
