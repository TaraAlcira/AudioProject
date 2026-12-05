"""
FOLDS demo: Feature-based Observation of Laryngeal Disorder Signatures.

Demo app. Pick a hold-out speaker the model has never seen and compare them with a
matched healthy speaker (same sex, similar age, a typical healthy voice):
  Row 1  physiology of the disorder | healthy vs this speaker: listen + spectrograms | model prediction
  Row 2  vocal-fold contact (EGG cycle) | key voice measures vs healthy | why (TreeSHAP per physiological group)
Quick links (buttons) open one example per diagnosis. Fixed speakers are set in GUIDED; for the
others the app picks the most confident hold-out speaker that is classified correctly and has an
EGG cycle and a recording.

Vocal-fold pictures: assets/folds/<diagnosis>.png, drawn by  python lib/larynx_art.py  (the app runs without them).

Landing page (assets/hero.png) -> explore an unseen speaker -> try your own voice -> key findings -> method.

"Try your own voice": the visitor records a sustained /a/, /i/ or /u/ and a small one-vowel model
(lib/quick_vowel.py, microphone features only) estimates healthy vs voice disorder.

Usage:  python 07_app.py                 local:   http://127.0.0.1:7860
        python 07_app.py --share         public:  a https://....gradio.live link (about 72 hours)
        python 07_app.py --host 0.0.0.0  other devices on the same network
On Hugging Face Spaces the host and port come from GRADIO_SERVER_NAME / GRADIO_SERVER_PORT.
"""
import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.io import wavfile  # noqa: E402

from lib.config import DATA, OUT, phys_group  # noqa: E402
from lib.models import CLASSES, SHORT, load_data  # noqa: E402
from lib.quick_vowel import BORDER, DISORDER, VOWELS, clean_recording, train_all  # noqa: E402

warnings.filterwarnings("ignore")
ASSETS = Path(__file__).absolute().parent / "assets" / "folds"
AGE_WINDOW, MIN_HEALTHY = 10, 15     # healthy reference: same sex, within 10 years, at least 15 speakers

# ----------------------------------------------------------------------------------------------
# Content (short on purpose: one screen, no paragraphs)
# ----------------------------------------------------------------------------------------------
COLOR = {"healthy": "#1E9E6A", "recurrent_laryngeal_paralysis": "#C8323C", "laryngitis": "#E07A1F",
         "hyperfunctional_dysphonia": "#7342B8", "functional_dysphonia": "#2F64C4",
         "psychogenic_dysphonia": "#13897F"}
INK, MUTED, GRID = "#0A2A5E", "#5B6478", "#E6E8F2"
BLUE, VIOLET = "#2F6FED", "#8B3FE0"
LONG = {"healthy": "Healthy", "recurrent_laryngeal_paralysis": "Recurrent laryngeal paralysis",
        "laryngitis": "Laryngitis", "hyperfunctional_dysphonia": "Hyperfunctional dysphonia",
        "functional_dysphonia": "Functional dysphonia", "psychogenic_dysphonia": "Psychogenic dysphonia"}
SEX = {"w": "woman", "m": "man"}
SEXES = {"w": "women", "m": "men"}

# Headline numbers (from 05_model.py and 06_physiology.py)
HEADLINE = [("0.92", "AUC", "Healthy vs paralysis", COLOR["recurrent_laryngeal_paralysis"]),
            ("0.83", "AUC", "Healthy vs laryngitis", COLOR["laryngitis"]),
            ("0.82", "AUC", "Paralysis vs hyperfunctional", COLOR["hyperfunctional_dysphonia"]),
            ("2×", "chance", "6 diagnoses, 156 unseen speakers", INK)]

# Per diagnosis: cause, what happens to the folds, what physiology predicts and our data confirmed
PHYS = {
    "recurrent_laryngeal_paralysis": dict(
        cause="Nerve damage: one vocal fold cannot move",
        folds="A gap stays open, so air leaks through",
        found=[("CPPS", "↓"), ("HNR", "↓"), ("Pitch range", "↓")],
        stat="Healthy vs paralysis: AUC 0.92"),
    "laryngitis": dict(
        cause="Inflammation: swollen, heavier folds",
        folds="Irregular, noisy vibration",
        found=[("Jitter", "↑"), ("Shimmer", "↑"), ("HNR", "↓"), ("CPP", "↓")],
        stat="Healthy vs laryngitis: AUC 0.83"),
    "hyperfunctional_dysphonia": dict(
        cause="Muscle overuse: folds pressed together too hard",
        folds="False folds squeeze in above the true folds",
        found=[], stat="Paralysis vs hyperfunctional: AUC 0.82"),
    "functional_dysphonia": dict(
        cause="Voice misuse, no structural damage", folds="Structurally normal folds", found=[],
        stat="Sounds close to healthy"),
    "psychogenic_dysphonia": dict(
        cause="Psychological origin", folds="Structurally normal folds", found=[],
        stat="Sounds close to healthy"),
    "healthy": dict(
        cause="Normal anatomy", folds="Full, regular closure every cycle", found=[],
        stat="The reference for every comparison"),
}

# Measures shown against healthy speakers, chosen per diagnosis (short labels so nothing is cut)
MEASURES = {"T__cpps": "CPPS (clarity)", "T__hnr_mean": "HNR (noise)", "T__jitter_local": "Jitter",
            "T__shimmer_local": "Shimmer", "C__range_MEAN": "Pitch range", "P__egg_shape_irreg": "EGG irregularity",
            "T__egg_cq_mean": "EGG contact", "P__inconsistency_adj": "Inconsistency"}
KEY_BY_DIAG = {
    "recurrent_laryngeal_paralysis": ["T__cpps", "T__hnr_mean", "C__range_MEAN", "P__egg_shape_irreg"],
    "laryngitis": ["T__jitter_local", "T__shimmer_local", "T__hnr_mean", "T__cpps"],
    "hyperfunctional_dysphonia": ["T__egg_cq_mean", "T__cpps", "T__hnr_mean", "P__egg_shape_irreg"],
    "functional_dysphonia": ["T__cpps", "T__hnr_mean", "T__jitter_local", "P__inconsistency_adj"],
    "psychogenic_dysphonia": ["T__cpps", "T__hnr_mean", "T__jitter_local", "P__inconsistency_adj"],
    "healthy": ["T__cpps", "T__hnr_mean", "T__jitter_local", "T__shimmer_local"],
}
TYPICAL = ["T__cpps", "T__hnr_mean", "T__jitter_local", "T__shimmer_local"]   # for picking a typical healthy voice

# Quick links: (diagnosis, button text, fixed speaker id or None = pick automatically)
GUIDED = [("recurrent_laryngeal_paralysis", "Paralysis", None),
          ("laryngitis", "Laryngitis", None),
          ("hyperfunctional_dysphonia", "Hyperfunctional", 1415),
          ("functional_dysphonia", "Functional", 714),
          ("psychogenic_dysphonia", "Psychogenic", 2323),
          ("healthy", "Healthy", None)]

TASKS = [("/a/ normal pitch", "a_n"), ("/a/ high pitch", "a_h"), ("/a/ low pitch", "a_l"),
         ("/a/ pitch glide", "a_lhl"), ("/i/ normal pitch", "i_n"), ("/u/ normal pitch", "u_n"),
         ("Sentence", "phrase")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK, "xtick.color": "#4B5563", "ytick.color": INK,
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none", "figure.dpi": 110})


# ----------------------------------------------------------------------------------------------
# Data and model (loaded once)
# ----------------------------------------------------------------------------------------------
class _Ref:
    """Stand-in speaker, used to pick a typical healthy example voice of one sex."""
    def __init__(self, sex, age=45):
        self.speaker_id, self.label, self.sex, self.age = -1, f"example_{sex}", sex, age


class Store:
    def __init__(self):
        path = OUT / "model" / "final" / "final_model.joblib"
        if not path.exists():
            raise SystemExit(f"No final model at {path}: run 05_model.py first.")
        bundle = joblib.load(path)
        self.fm, self.set_name = bundle["model"], bundle["feature_set"]
        summ = OUT / "model" / "final" / "final_summary.json"
        self.summary = json.loads(summ.read_text()) if summ.exists() else {}
        self.df, self.cv, self.hold = load_data()
        self.sessions = pd.read_csv(OUT / "cohort" / "sessions.csv")
        self._setup()

    def _setup(self):
        self.classes = list(self.fm.model.classes_)
        cyc = OUT / "dataset" / "egg_mean_cycles.csv"
        self.cycles = pd.read_csv(cyc).set_index(["speaker_id", "label"]) if cyc.exists() else None
        self.healthy = self.cv[self.cv.label == "healthy"]
        self.all_healthy = self.df[self.df.label == "healthy"]
        self.hold = self.hold.sort_values(["label", "speaker_id"]).reset_index(drop=True)
        self.proba = self.fm.predict_proba(self.hold)
        self._match = {}
        self.examples = self.pick_examples()
        rec = OUT / "features" / "features_recordings.csv"          # quick one-vowel models (your voice)
        self.vowels = train_all(rec) if rec.exists() else {}
        self.example_vowel = {(v, s): self.matched_healthy(_Ref(s), t)
                              for v, t in VOWELS.items() if v in self.vowels for s in ("w", "m")}

    def has_cycle(self, r):
        return self.cycles is not None and (r.speaker_id, r.label) in self.cycles.index

    def pick_examples(self):
        pred = np.array(self.classes)[self.proba.argmax(1)]
        conf = self.proba.max(1)
        out = {}
        for label, _, fixed in GUIDED:
            if fixed is not None:
                ok = (self.hold.speaker_id == fixed) & (self.hold.label == label)
                if ok.any():
                    out[label] = f"{fixed}|{label}"
                    continue
                print(f"Speaker {fixed} with {label} is not in the hold-out; picking automatically.")
            idx = [i for i in np.where((self.hold.label == label).values & (pred == label))[0]
                   if self.has_cycle(self.hold.iloc[i]) and self.wav(self.hold.iloc[[i]], "a_n") is not None]
            if idx:
                r = self.hold.iloc[max(idx, key=lambda i: conf[i])]
                out[label] = f"{r.speaker_id}|{r.label}"
        return out

    def healthy_ref(self, sex, age):
        h = self.healthy[self.healthy.sex == sex]
        near = h[(h.age - age).abs() <= AGE_WINDOW]
        return near if len(near) >= MIN_HEALTHY else h.loc[(h.age - age).abs().nsmallest(MIN_HEALTHY).index]

    def matched_healthy(self, r, task):
        """A typical healthy voice: same sex, within 10 years, closest to the healthy median on the
        clarity/noise/perturbation measures, with this recording available."""
        key = (r.speaker_id, r.label, task)
        if key not in self._match:
            h = self.all_healthy[(self.all_healthy.sex == r.sex) & (self.all_healthy.speaker_id != r.speaker_id)]
            near = h[(h.age - r.age).abs() <= AGE_WINDOW]
            h = near if len(near) >= 5 else h
            cols = [c for c in TYPICAL if c in h.columns]
            z = (h[cols] - h[cols].median()) / (h[cols].quantile(.75) - h[cols].quantile(.25)).replace(0, 1)
            score = z.abs().mean(axis=1) + 0.02 * (h.age - r.age).abs()
            self._match[key] = None
            for i in score.sort_values().index[:15]:
                cand = h.loc[[i]]
                p = self.wav(cand, task)
                if p is not None:
                    self._match[key] = (cand.iloc[0], p)
                    break
        return self._match[key]

    def choices(self, diagnosis="All"):
        h = self.hold if diagnosis == "All" else self.hold[self.hold.label == diagnosis]
        return [(f"Speaker {r.speaker_id}  ({SEX[r.sex]}, {r.age:.0f} y)", f"{r.speaker_id}|{r.label}")
                for r in h.itertuples()]

    def row(self, key):
        sid, label = key.split("|")
        return self.hold[(self.hold.speaker_id == int(sid)) & (self.hold.label == label)].iloc[[0]]

    def wav(self, row, task):
        r = row.iloc[0]
        s = self.sessions[(self.sessions.speaker_id == r.speaker_id) & (self.sessions.label == r.label)]
        for sid in s.sort_values("date").session_id:
            p = DATA / "wav" / str(sid) / f"{sid}-{task}.wav"
            if p.exists():
                return p
        return None


# ----------------------------------------------------------------------------------------------
# Panels (HTML strings and matplotlib figures; no Gradio needed)
# ----------------------------------------------------------------------------------------------
def head(num, text, colour=INK):
    return f'<div class="eyebrow" style="color:{colour}">{text}</div>'


def fold_image(label):
    p = ASSETS / f"{label}.png"
    return str(p) if p.exists() else None


def physiology_top(label):
    c, p = COLOR[label], PHYS[label]
    return (f'<div class="diag" style="color:{c}">{LONG[label]}</div>'
            f'<table class="facts"><tr><td>Cause</td><td>{p["cause"]}</td></tr>'
            f'<tr><td>Vocal folds</td><td>{p["folds"]}</td></tr></table>')


def physiology_bottom(label):
    c, p = COLOR[label], PHYS[label]
    chips = "".join(f'<span class="chip" style="border-color:{c};color:{c}">{m} {a} ✓</span>'
                    for m, a in p["found"])
    found = (f'<div class="small" style="margin-top:2px">Predicted from physiology, confirmed in our data</div>'
             f'<div>{chips}</div>' if chips else "")
    if ": AUC " in p["stat"]:                             # "Healthy vs paralysis: AUC 0.92" -> number + label
        what, auc = p["stat"].split(": AUC ")
        res = (f'<div class="rn" style="color:{c}">{auc}<span class="u">AUC</span></div>'
               f'<div class="rl">{what}</div>')
    else:
        res = f'<div class="rl">{p["stat"]}</div>'
    return f'{found}<div class="result" style="border-color:{c}">{res}</div>'


def verdict_html(r, proba, classes):
    i = int(np.argmax(proba))
    pred, p = classes[i], proba[i]
    badge = ('<span class="badge ok">✓ Correct</span>' if pred == r.label else
             f'<span class="badge no">True diagnosis: {LONG[r.label]}</span>')
    return (f'<div class="small" style="margin-top:0">Model prediction</div>'
            f'<div class="verdict"><div class="big" style="color:{COLOR[pred]}">{LONG[pred]}</div>'
            f'<div class="pct" style="color:{COLOR[pred]}">{p:.0%}</div></div>{badge}'
            f'<div class="small">Speaker {r.speaker_id}, {SEX[r.sex]}, {r.age:.0f} years<br>Never seen in training</div>')


def compare_html(r, match):
    who = (f"Speaker {match[0].speaker_id}, {SEX[match[0].sex]}, {match[0].age:.0f} years"
           if match else "no matched recording found")
    return (f'<div class="cmp"><span class="dot" style="background:{COLOR["healthy"]}"></span><b>Healthy</b>'
            f'<span class="muted">&nbsp;{who}</span></div>'
            f'<div class="cmp"><span class="dot" style="background:{COLOR[r.label]}"></span><b>This speaker</b>'
            f'<span class="muted">&nbsp;{LONG[r.label]}</span></div>')


def _spec(path, max_s=1.5):
    sr, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x[: int(max_s * sr)] / (np.abs(x).max() or 1)        # same maximum length for both
    f, t, S = signal.spectrogram(x, sr, nperseg=int(0.03 * sr), noverlap=int(0.025 * sr))
    keep = f <= 4000
    D = 10 * np.log10(S[keep] + 1e-12)
    return t, f[keep] / 1000, D - D.max()


def fig_compare(healthy_path, path, label, max_s=1.5, name_right="This speaker", colour_right=None):
    """Healthy vs this speaker: two spectrograms on the same colour scale."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.6), sharey=True, layout="constrained")
    for ax, p, name, col in [(axes[0], healthy_path, "Healthy", COLOR["healthy"]),
                             (axes[1], path, name_right, colour_right or COLOR[label])]:
        if p is None:
            ax.text(.5, .5, "recording not found", ha="center", va="center", transform=ax.transAxes, color=MUTED)
            ax.set_yticks([])
            continue
        t, f, D = _spec(p, max_s)
        ax.pcolormesh(t, f, D, shading="auto", cmap="magma", vmin=-65, vmax=0, rasterized=True)
        ax.set_xlabel("time (s)")
        ax.text(0.01, 0.93, name, transform=ax.transAxes, va="top", fontsize=10, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("kHz")
    return fig


def fig_proba(proba, classes, true):
    order = [c for c in CLASSES if c in classes][::-1]
    fig, ax = plt.subplots(figsize=(5.4, 2.9), layout="constrained")
    vals = [proba[classes.index(c)] for c in order]
    ax.barh(range(len(order)), [1] * len(order), color="#F3F4F6", height=.62)
    bars = ax.barh(range(len(order)), vals, color=[COLOR[c] for c in order], height=.62)
    for b, c in zip(bars, order):
        if c == true:
            b.set_edgecolor(INK)
            b.set_linewidth(1.8)
    for y, v in enumerate(vals):
        ax.text(1.02, y, f"{v:.0%}", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.set_yticks(range(len(order)), [SHORT[c] + ("  (true)" if c == true else "") for c in order])
    ax.set_xlim(0, 1.13)
    ax.set_xticks([])
    for s in ("bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fig


def fig_egg(store, r, match):
    colour = COLOR[r.label]
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    if not store.has_cycle(r):
        ax.text(.5, .5, "No EGG cycle for this speaker", ha="center", va="center", transform=ax.transAxes,
                color=MUTED)
        ax.axis("off")
        return fig
    pts = [c for c in store.cycles.columns if c.startswith("p")]
    x = np.linspace(0, 100, len(pts), endpoint=False)
    hk = [(s, "healthy") for s in store.healthy_ref(r.sex, r.age).speaker_id]
    hc = store.cycles.loc[[k for k in hk if k in store.cycles.index], pts].values
    if len(hc):
        lo, mid, hi = np.percentile(hc, [10, 50, 90], axis=0)
        ax.fill_between(x, lo, hi, color=COLOR["healthy"], alpha=.16, lw=0, label="healthy range")
        ax.plot(x, mid, color=COLOR["healthy"], lw=2, ls="--", label="healthy median")
    ax.plot(x, store.cycles.loc[(r.speaker_id, r.label), pts].values, color=colour, lw=3.2, label="this speaker")
    ax.set_xlabel("one vibration cycle (%)")
    ax.set_yticks([0, 1], ["open", "closed"])
    ax.set_ylim(-.05, 1.3)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.legend(fontsize=9, frameon=False, loc="upper center", ncol=3, handlelength=1.6, columnspacing=1.2)
    return fig


def fig_healthy(store, r):
    colour = COLOR[r.label]
    h = store.healthy_ref(r.sex, r.age)
    feats = [c for c in KEY_BY_DIAG[r.label] if c in store.df.columns][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    for i, c in enumerate(feats):
        q = h[c].quantile([.05, .25, .5, .75, .95]).values
        iqr = (q[3] - q[1]) or 1.0
        z = lambda v: np.clip((v - q[2]) / iqr, -6, 6)  # noqa: E731
        ax.plot([z(q[0]), z(q[4])], [i, i], color=COLOR["healthy"], alpha=.22, lw=13, solid_capstyle="round")
        ax.plot([z(q[1]), z(q[3])], [i, i], color=COLOR["healthy"], alpha=.5, lw=13, solid_capstyle="round")
        v = r[c]
        if pd.notna(v):
            ax.plot([0, z(v)], [i, i], color=colour, lw=2)
            ax.plot(z(v), i, "o", color=colour, ms=12, mec="white", mew=2, zorder=3)
    ax.axvline(0, color="#4B5563", lw=1)
    ax.set_yticks(range(len(feats)), [MEASURES[c] for c in feats])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-6.6, 6.6)
    ax.set_ylim(-.6, len(feats) - .4)
    ax.set_xticks([-6, 0, 6], ["lower", "healthy", "higher"])
    ax.spines["left"].set_visible(False)
    return fig


def contributions(store, row, k):
    """TreeSHAP for one speaker and class k (LightGBM pred_contrib), or None."""
    model = store.fm.model
    if not hasattr(model, "booster_"):
        return None
    X = store.fm.transform(row)
    c = np.asarray(model.predict(X, pred_contrib=True))
    F = X.shape[1]
    c = c.reshape(len(X), -1, F + 1)[0, :, :F]
    k = k if c.shape[0] > 1 else 0
    return pd.Series(c[k], index=X.columns)


GROUP_SHORT = {"Consistency across tasks": "Consistency", "Cost of pitch change": "Cost of pitch change",
               "Vocal-fold contact (EGG)": "Fold contact (EGG)", "Loudness / effort": "Loudness",
               "Formants / articulation": "Articulation", "Perturbation (jitter/shimmer)": "Jitter / shimmer",
               "Noise / cepstral (HNR, CPP)": "Noise (HNR, CPP)", "Spectral tilt (breathy/pressed)": "Spectral tilt",
               "Voicing / breaks": "Voice breaks", "Pitch level & control": "Pitch control"}


def fig_why(sv, cls):
    colour = COLOR[cls]
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    if sv is None:
        ax.text(.5, .5, "Needs LightGBM", ha="center", va="center", transform=ax.transAxes, color=MUTED)
        ax.axis("off")
        return fig
    g = sv.groupby(sv.index.map(phys_group)).sum()     # SHAP values add up per group
    g = g.drop("Not physiologically interpretable", errors="ignore")
    g = g.reindex(g.abs().sort_values().index).iloc[-5:]
    ax.barh(range(len(g)), g.values, color=[colour if v > 0 else "#CBD2DC" for v in g.values], height=.6)
    ax.set_yticks(range(len(g)), [GROUP_SHORT.get(n, n) for n in g.index])
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color="#4B5563", lw=1)
    ax.set_xticks([])
    for s in ("bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(f"← against      towards {SHORT[cls]} →", color=MUTED)
    return fig


def analyse(store, key):
    row = store.row(key)
    r = row.iloc[0]
    proba = store.fm.predict_proba(row)[0]
    pred = store.classes[int(np.argmax(proba))]
    wav_v, wav_s = store.wav(row, "a_n"), store.wav(row, "phrase")
    match = store.matched_healthy(r, "a_n")
    hv = match[1] if match else None
    hs = store.wav(match[0].to_frame().T, "phrase") if match else None
    figs = [fig_compare(hv, wav_v, r.label, 1.5), fig_compare(hs, wav_s, r.label, 3.5),
            fig_proba(proba, store.classes, r.label), fig_egg(store, r, match), fig_healthy(store, r),
            fig_why(contributions(store, row, store.classes.index(pred)), pred)]
    for f in figs:
        plt.close(f)
    h = store.healthy_ref(r.sex, r.age)
    c = COLOR[r.label]
    heads = [head(0, "What the disorder does", c), head(0, "Healthy vs this speaker", c),
             head(0, "What the model hears", c), head(0, "Vocal folds in action", c),
             head(0, f"Compared with healthy {SEXES[r.sex]} aged {h.age.min():.0f}-{h.age.max():.0f}", c),
             head(0, "Why the model decided", c)]
    p = lambda x: str(x) if x else None  # noqa: E731
    return (*heads, physiology_top(r.label), fold_image(r.label), physiology_bottom(r.label), compare_html(r, match),
            p(hv), p(wav_v), figs[0], p(hs), p(wav_s), figs[1],
            verdict_html(r, proba, store.classes), figs[2], figs[3], figs[4], figs[5])


# ----------------------------------------------------------------------------------------------
# Landing page and static sections (editorial layout: full-width bands, split sections, no boxes)
# ----------------------------------------------------------------------------------------------
HERO = Path(__file__).absolute().parent / "assets" / "hero.png"
TEAM = "Shéylle Green & Tara Splint"
COURSE = "Audio Processing and Indexing<br>Leiden University"
LAV = "#F1EEFB"            # soft lavender band
SHORT_NAME = {"recurrent_laryngeal_paralysis": "Paralysis", "laryngitis": "Laryngitis",
              "hyperfunctional_dysphonia": "Hyperfunctional", "healthy": "Healthy"}

# Pairwise separability: (pair, AUC with voice features, AUC with age + sex only) from 06_physiology.py
PAIRWISE = [("Healthy vs paralysis", 0.915, 0.759), ("Healthy vs laryngitis", 0.834, 0.612),
            ("Paralysis vs hyperfunctional", 0.816, 0.672), ("Paralysis vs functional", 0.769, 0.656),
            ("Laryngitis vs hyperfunctional", 0.705, 0.644)]


def _b64(path_or_fig, fmt="png"):
    import base64
    import io
    if isinstance(path_or_fig, Path):
        return base64.b64encode(path_or_fig.read_bytes()).decode()
    buf = io.BytesIO()
    path_or_fig.savefig(buf, format=fmt, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(path_or_fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img(path, alt=""):
    if not path.exists():
        return ""
    mime = "jpeg" if path.suffix in (".jpg", ".jpeg") else "png"
    return f'<img src="data:image/{mime};base64,{_b64(path)}" alt="{alt}">'


def fig_pairwise():
    fig, ax = plt.subplots(figsize=(7.0, 3.6), layout="constrained")
    for i, (pair, voice, base) in enumerate(PAIRWISE[::-1]):
        ax.plot([base, voice], [i, i], color="#D9DCEB", lw=5, solid_capstyle="round", zorder=1)
        ax.plot(base, i, "o", ms=10, color="#AEB6CC", zorder=2)
        ax.plot(voice, i, "o", ms=13, color=VIOLET, mec="white", mew=2, zorder=3)
        ax.text(voice + 0.014, i, f"{voice:.2f}", va="center", fontsize=11.5, fontweight="bold", color=INK)
    ax.axvline(0.5, color="#D5D9E6", lw=1, ls="--")
    ax.set_yticks(range(len(PAIRWISE)), [p for p, _, _ in PAIRWISE[::-1]], fontsize=11.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUC on unseen speakers  (grey = age + sex only, purple = voice)", color=MUTED)
    ax.spines["left"].set_visible(False)
    return fig

# ----------------------------------------------------------------------------------------------
# Your voice: record a sustained vowel and get a quick screening estimate
# ----------------------------------------------------------------------------------------------
YOU = VIOLET
# measure, label, unit, scale, which direction means a less healthy voice
YOU_MEASURES = [("cpps", "CPPS (clarity)", "dB", 1, "low"), ("hnr_mean", "HNR (harmonics vs noise)", "dB", 1, "low"),
                ("jitter_local", "Jitter (pitch wobble)", "%", 100, "high"),
                ("shimmer_local", "Shimmer (loudness wobble)", "%", 100, "high"),
                ("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "Pitch variation", "%", 100, "high"),
                ("f0_mean", "Pitch (F0)", "Hz", 1, None)]
VOWEL_HINT = {"a": '"aaaa" as in <i>father</i>', "i": '"eeee" as in <i>see</i>', "u": '"oooo" as in <i>food</i>'}
ZONE = {"healthy": ("Within the healthy range", COLOR["healthy"]),
        "borderline": ("Borderline", "#C98A0B"),
        "disorder": ("Signs of a voice disorder", "#C8323C")}

# Browsers clean up microphone audio by default (noise suppression, automatic gain, echo cancellation).
# That changes exactly the noise and perturbation measures we analyse, so switch it off.
MIC_JS = """<script>
(() => { const md = navigator.mediaDevices; if (!md || !md.getUserMedia || md.__folds) return;
  const orig = md.getUserMedia.bind(md);
  md.getUserMedia = (c) => { if (c && c.audio) { const a = typeof c.audio === 'object' ? c.audio : {};
      c = {...c, audio: {...a, echoCancellation: false, noiseSuppression: false, autoGainControl: false}}; }
    return orig(c); };
  md.__folds = true; })();
</script>"""


def you_band_html():
    return ('<div id="yourvoice" class="band dark center">'
            '<div class="kicker light">Your turn</div><h2 class="display light">Try your own voice</h2>'
            '<p class="lead light">Hold one vowel for a few seconds and see how it compares with healthy '
            'voices of your sex and age.</p></div>')


def you_steps_html(vowel, scores):
    sc = (f" On {scores['n_hold']} speakers it never saw, it recognises {scores['healthy_ok']:.0%} of healthy "
          f"voices as healthy and flags {scores['disorder_found']:.0%} of disordered voices "
          f"(AUC {scores['auc']:.2f})." if scores else "")
    return (f'<div class="caption" style="max-width:none"><h3>Record a sustained /{vowel}/</h3>'
            f'Listen to the example first. Then, in a quiet room about 20 cm from the microphone, hold '
            f'{VOWEL_HINT[vowel]} at a comfortable pitch and loudness for 3 seconds. Use headphones or '
            f'built-in speakers off, and avoid background noise.'
            f'<p class="small">A small model that uses only this vowel, your sex and your age, and only measures '
            f'that a different microphone hardly changes.{sc} A demonstration, not a medical test.</p></div>')


def you_verdict_html(res, vowel):
    head, col = ZONE[res["zone"]]
    pct = round(100 * res["pct_healthy"])
    line = (f'Disorder score at percentile <b>{pct}</b> of healthy speakers '
            f'(borderline from {round(100 * BORDER)}, flagged from {round(100 * DISORDER)}).')
    extra = (f'<div class="small">Closest pattern in the database: <b>{LONG[res["closest"]]}</b></div>'
             if res["zone"] != "healthy" else "")
    advice = ('<div class="small">Background noise, a cold or a tired voice also raise the score. If your voice '
              'has been hoarse for more than three weeks, see a doctor.</div>' if res["zone"] != "healthy" else "")
    return (f'<div class="small" style="margin-top:0">Quick /{vowel}/ model</div>'
            f'<div class="verdict"><div class="big" style="color:{col}">{head}</div></div>'
            f'<div class="small" style="font-size:15px;color:{INK}">{line}</div>{extra}{advice}')


def you_table_html(model, feats, sex, age):
    h = model.healthy_ref(sex, age)
    rows = ""
    for c, name, unit, k, bad in YOU_MEASURES:
        if c not in h.columns:
            continue
        lo, hi = h[c].quantile([.05, .95]).values * k
        fmt = lambda x, d={"Hz": 0, "dB": 1}.get(unit, 2): f"{x:.{d}f}"  # noqa: E731
        v = feats.get(c, np.nan)
        if pd.isna(v):
            val, status, col = "–", "not measured", MUTED
        else:
            v *= k
            val = fmt(v)
            side = "low" if v < lo else "high" if v > hi else None
            status = "typical" if side is None else ("lower" if side == "low" else "higher") + " than healthy"
            col = COLOR["healthy"] if side is None else ("#C8323C" if side == bad else "#C98A0B")
        rows += (f'<tr><td>{name}</td><td><b>{val}</b> {unit}</td><td>{fmt(lo)}–{fmt(hi)} {unit}</td>'
                 f'<td style="color:{col};font-weight:600">{status}</td></tr>')
    return (f'<table class="ytab"><tr><th>Measure</th><th>You</th><th>Healthy {SEXES[sex]} '
            f'{h.age.min():.0f}–{h.age.max():.0f} y (90% range)</th><th></th></tr>{rows}</table>')


def fig_you(model, feats, sex, age):
    h = model.healthy_ref(sex, age)
    meas = [(c, n) for c, n, *_ in YOU_MEASURES if c in h.columns and c != "f0_mean"][::-1]
    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
    for i, (c, _) in enumerate(meas):
        q = h[c].quantile([.05, .25, .5, .75, .95]).values
        iqr = (q[3] - q[1]) or 1.0
        z = lambda v: np.clip((v - q[2]) / iqr, -6, 6)  # noqa: E731
        ax.plot([z(q[0]), z(q[4])], [i, i], color=COLOR["healthy"], alpha=.22, lw=13, solid_capstyle="round")
        ax.plot([z(q[1]), z(q[3])], [i, i], color=COLOR["healthy"], alpha=.5, lw=13, solid_capstyle="round")
        v = feats.get(c, np.nan)
        if pd.notna(v):
            ax.plot([0, z(v)], [i, i], color=YOU, lw=2)
            ax.plot(z(v), i, "o", color=YOU, ms=12, mec="white", mew=2, zorder=3)
    ax.axvline(0, color="#4B5563", lw=1)
    ax.set_yticks(range(len(meas)), [n for _, n in meas])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-6.6, 6.6)
    ax.set_ylim(-.6, len(meas) - .4)
    ax.set_xticks([-6, 0, 6], ["lower", "healthy median", "higher"])
    ax.set_xlabel(f"green = healthy {SEXES[sex]} your age (50% / 90%),  purple = you", color=MUTED, fontsize=9.5)
    ax.spines["left"].set_visible(False)
    return fig


def analyse_voice(store, path, sex, vowel, age):
    """Returns (verdict html, measures table html, spectrogram fig, measures fig)."""
    msg = lambda t: (f'<div class="small" style="margin-top:0">{t}</div>', "", None, None)  # noqa: E731
    model = store.vowels.get(vowel)
    if model is None:
        return msg("The quick vowel model needs results/features/features_recordings.csv.")
    if not path:
        return msg(f"Record or upload a sustained /{vowel}/ first.")
    if age is None or not 18 <= age <= 100:
        return msg("Enter your age (18 to 100): the database only has adults.")
    clean, secs = clean_recording(path)
    if clean is None:
        return msg(f"The recording is too short or silent ({secs:.1f} s of voice). Hold the /{vowel}/ for 3 seconds.")
    try:
        res = model.predict(clean, sex, age)
    except Exception as e:                                   # missing openSMILE/Praat, unreadable audio, ...
        return msg(f"Could not analyse the recording: {e}")
    example = store.example_vowel.get((vowel, sex))
    figs = [fig_compare(example[1] if example else None, clean, "healthy", 1.5, "You", YOU),
            fig_you(model, res["features"], sex, age)]
    for f in figs:
        plt.close(f)
    return (you_verdict_html(res, vowel), you_table_html(model, res["features"], sex, age), *figs)


def nav_html():
    return ('<nav id="topnav"><a class="brand" href="#top">FOLDS</a>'
            '<div class="links"><a href="#question">Question</a><a href="#explore">Explore</a>'
            '<a href="#yourvoice">Your voice</a><a href="#findings">Findings</a><a href="#method">Method</a></div></nav>')


def hero_html():
    img = (f'<div class="heroimg">{_img(HERO, "FOLDS")}</div>' if HERO.exists() else
           '<div class="heroimg fallback"><h1>FOLDS</h1><p>Feature-based Observation of Laryngeal '
           'Disorder Signatures</p></div>')
    stats = "".join(f'<div class="stat"><div class="n">{n}<span class="u">{u}</span></div><div class="l">{lab}</div></div>'
                    for n, u, lab, _ in HEADLINE)
    quad = "".join(f'<figure>{_img(ASSETS / f"closeup_{lab}.png", LONG[lab])}<figcaption style="color:{COLOR[lab]}">'
                   f'{SHORT_NAME[lab]}</figcaption><p>{PHYS[lab]["folds"]}</p></figure>'
                   for lab in ["recurrent_laryngeal_paralysis", "laryngitis", "hyperfunctional_dysphonia", "healthy"])
    return (f'<div id="top">{img}</div>'
            f'<div class="glow"><div id="question" class="band center">'
            f'<div class="kicker">The research question</div>'
            f'<h2 class="display">Which acoustic features separate one voice disorder from another, '
            f'and do they match the physiology of the vocal folds?</h2>'
            f'<p class="lead">We listen to 775 speakers from the Saarbrücken Voice Database, recorded with a '
            f'microphone and an electroglottograph (EGG), and ask what their voices reveal about their vocal folds.</p>'
            f'<a class="btn" href="#explore">Explore a speaker</a>'
            f'<div class="stats">{stats}</div></div>'
            f'<div class="band split">'
            f'<div class="media"><div class="quad">{quad}</div></div>'
            f'<div class="text"><div class="kicker">Why physiology</div>'
            f'<h2>Every disorder changes the vocal folds in its own way</h2>'
            f'<p>Seen from above, healthy folds close fully every cycle. A paralysed fold leaves a gap, so air leaks. Inflamed folds swell and vibrate irregularly. '
            f'Overused muscles press the folds together. Functional voice problems leave the folds intact. '
            f'If acoustic features mean something, they should follow these mechanisms.</p></div></div></div>')


def explore_band_html():
    return ('<div id="explore" class="band dark center">'
            '<div class="kicker light">Try it</div><h2 class="display light">Explore an unseen speaker</h2>'
            '<p class="lead light">Choose a diagnosis. The model has never heard these speakers before.</p></div>')

def findings_html():
    items = [
        (COLOR["recurrent_laryngeal_paralysis"], "Paralysis: the air-leak signature",
         "The open gap adds noise: CPPS and HNR drop sharply (d ≈ −1 to −1.5). The model's top cues are EGG "
         "cycle irregularity and periodicity."),
        (COLOR["laryngitis"], "Laryngitis matches physiology",
         "Swollen folds vibrate irregularly: jitter and shimmer rise, HNR and CPP fall, in women and men."),
        (COLOR["functional_dysphonia"], "Normal folds, normal sound",
         "Functional and psychogenic dysphonia have structurally normal folds and stay acoustically close "
         "to healthy, exactly as physiology predicts."),
    ]
    lst = "".join(f'<div class="finding"><h3 style="color:{c}">{t}</h3><p>{d}</p></div>' for c, t, d in items)
    return (f'<div class="band quote center"><blockquote>“The voice hears what changes the vocal folds: '
            f'paralysis and laryngitis separate clearly from healthy voices, far beyond age and sex.”</blockquote>'
            f'<div class="cite">— Key finding, FOLDS</div></div>'
            f'<div id="findings" class="band split">'
            f'<div class="text"><div class="kicker">Findings</div><h2>Structural damage is audible</h2>{lst}</div>'
            f'<div class="media"><img src="data:image/png;base64,{_b64(fig_pairwise())}"></div></div>')


ICONS = {
    "mic": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/>',
    "wave": '<path d="M2 12h2l2-6 3 12 3-9 2 6 2-3h6"/>',
    "tree": '<circle cx="12" cy="4" r="2"/><circle cx="6" cy="12" r="2"/><circle cx="18" cy="12" r="2"/>'
            '<circle cx="3" cy="20" r="1.6"/><circle cx="9" cy="20" r="1.6"/><circle cx="18" cy="20" r="1.6"/>'
            '<path d="M11 5.5 7 10.5M13 5.5l4 5M5 13.8 3.6 18.5M7 13.8l1.4 4.7M18 14v4.4"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M7.5 12.5l3 3L16.5 9"/>',
}


def method_html():
    steps = [("mic", "Voice data", "775 speakers, 6 diagnoses<br>microphone + EGG, 13 recordings"),
             ("wave", "Features", "155 interpretable features<br>voice quality, pitch control, physiology"),
             ("tree", "LightGBM", "speaker-independent evaluation<br>156 speakers held out"),
             ("check", "Signatures", "SHAP per diagnosis<br>38 physiological predictions")]
    svg = lambda k: (f'<svg viewBox="0 0 24 24" width="64" height="64" fill="none" stroke="white" '  # noqa: E731
                     f'stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round">{ICONS[k]}</svg>')
    cols = "".join(f'<div class="mstep">{svg(i)}<h4>{t}</h4><p>{d}</p></div>' for i, t, d in steps)
    return (f'<div id="method" class="band dark center"><div class="kicker light">Method</div>'
            f'<h2 class="display light">How FOLDS works</h2>'
            f'<p class="lead light">Feature-based Observation of Laryngeal Disorder Signatures</p>'
            f'<div class="msteps">{cols}</div></div>'
            f'<footer><div><div class="brand">FOLDS</div><p>Feature-based Observation of<br>Laryngeal Disorder '
            f'Signatures</p></div><div><h5>Team</h5><p>{TEAM}</p><p>{COURSE}</p></div>'
            f'<div><h5>Data</h5><p>Saarbrücken Voice Database</p><p>microphone + EGG recordings</p></div>'
            f'<div class="flinks"><h5>Explore</h5><a href="#question">Question</a><a href="#explore">Explore</a>'
            f'<a href="#yourvoice">Your voice</a><a href="#findings">Findings</a><a href="#method">Method</a></div></footer>')


# ----------------------------------------------------------------------------------------------
# Gradio interface
# ----------------------------------------------------------------------------------------------
SERIF = "'Fraunces', 'Georgia', serif"
SANS = "'Inter', 'Helvetica Neue', Arial, sans-serif"
PAD = "max(32px, calc((100vw - 1200px) / 2))"
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,500&family=Inter:wght@400;500;600;700&display=swap');
html {{scroll-behavior: smooth;}}
body, .gradio-container, .main, .wrap, .contain {{background: white !important;}}
.gradio-container {{max-width: 100% !important; padding: 58px 0 0 0 !important; margin: 0 !important;
                    font-family: {SANS};}}
.gradio-container > .main > .wrap, .gradio-container .contain {{padding: 0 !important;}}
.gradio-container .gap, .gradio-container .form {{gap: 0;}}
footer.svelte-1rjryqp, .built-with, .show-api {{display: none !important;}}
.gradio-container main, .gradio-container .app, .gradio-container .fillable, .gradio-container .wrap,
.gradio-container .contain {{padding-left: 0 !important; padding-right: 0 !important; max-width: 100% !important;}}
.gradio-container .contain > .column, .gradio-container .contain > div > .column {{gap: 0 !important;}}
.bare, .bare > div, .bare .prose, .bare .html-container {{padding: 0 !important; margin: 0 !important;
       max-width: none !important; width: 100% !important; border: none !important;}}
.bare .prose {{font-size: inherit; line-height: inherit;}}
.bare .prose h1, .bare .prose h2, .bare .prose h3, .bare .prose h4, .bare .prose p {{margin-top: 0;}}


#topnav {{position: fixed; top: 0; left: 0; right: 0; z-index: 1000; height: 58px; display: flex;
          align-items: center; justify-content: space-between; padding: 0 {PAD};
          background: rgba(255,255,255,.94); backdrop-filter: blur(8px); border-bottom: 1px solid #EEF0F5;}}
#topnav a {{text-decoration: none; color: {INK};}}
.brand {{font-family: {SERIF}; font-weight: 500; font-size: 24px; letter-spacing: 3px; color: {INK};}}
#topnav .links a {{font-size: 14px; margin-left: 34px; letter-spacing: .3px;}}
#topnav .links a:hover {{color: {VIOLET};}}

.heroimg {{background: #EEF4FD;}}
.heroimg img {{display: block; width: 100%; max-width: 1500px; height: auto; margin: 0 auto;}}
.glow {{background: linear-gradient(180deg, #F2ECFD 0%, #EDF3FD 45%, #F6F8FE 100%);}}
.bg-lav {{background: #F5F2FD !important;}}
.bg-blue {{background: #F1F6FE !important;}}
.xsec.wide {{padding-top: 96px !important; padding-bottom: 96px !important;}}
.xsub {{font-family: {SERIF}; font-size: 24px; font-weight: 400; color: {INK}; margin: 26px 0 6px 0;}}
.caption {{font-size: 16px; line-height: 1.75; color: #4A5368; max-width: 460px;}}
.caption h3 {{font-family: {SERIF}; font-weight: 300; font-size: 34px; line-height: 1.2; color: {INK}; margin: 0 0 16px 0;}}
.vcenter {{justify-content: center !important;}}
.heroimg.fallback {{padding: 140px 40px; background: {INK}; color: white; text-align: center;}}

.band {{padding: 96px {PAD}; scroll-margin-top: 58px;}}
.band.center {{text-align: center;}}
.band.dark {{background: {INK};}}
#explore {{padding-top: 60px !important; padding-bottom: 40px !important;}}
.band.quote {{background: {LAV}; padding-top: 80px; padding-bottom: 80px;}}
.band.split {{display: grid; grid-template-columns: 1fr 1fr; gap: 72px; align-items: center;}}
.band.split .media img {{width: 100%; display: block;}}
.kicker {{font-size: 12.5px; letter-spacing: 2.2px; text-transform: uppercase; color: {VIOLET};
          font-weight: 600; margin-bottom: 14px;}}
.kicker.light {{color: #C7B5F5; font-size: 15px !important; letter-spacing: 2.6px;}}
.display, .band h2 {{font-family: {SERIF}; font-weight: 300; color: {INK}; letter-spacing: -.3px; margin: 0;}}
.band .display {{font-size: 44px; line-height: 1.2; max-width: 980px; margin: 0 auto;}}
.band.split h2 {{font-size: 40px; line-height: 1.15; margin-bottom: 20px;}}
.light, .display.light {{color: white !important;}}
.lead {{font-size: 17.5px; line-height: 1.7; color: {MUTED}; max-width: 720px; margin: 22px auto 0 auto;}}
.lead.light {{color: #C9D3EA !important;}}
#question .lead {{margin-top: 45px !important;}}
#question {{padding-bottom: 0px !important;}}
.band p {{font-size: 16.5px; line-height: 1.75; color: #4A5368;}}
.btn {{display: inline-block; margin-top: 34px; background: {INK}; color: white !important; text-decoration: none;
       font-size: 12.5px; letter-spacing: 1.8px; text-transform: uppercase; padding: 15px 30px; border-radius: 2px;}}
.btn:hover {{background: {VIOLET};}}
.stats {{display: grid; grid-template-columns: repeat(4, 1fr); margin-top: 80px; border-top: 1px solid #E6E8F0;}}
.stat {{padding: 30px 12px 0 12px;}}
.stat .n {{font-family: {SERIF}; font-weight: 300; font-size: 56px; color: {INK}; line-height: 1;}}
.stat .n .u {{font-family: {SANS}; font-size: 13px; font-weight: 600; letter-spacing: 1.6px; text-transform: uppercase;
              color: {MUTED}; margin-left: 8px;}}
.stat .l {{font-size: 13.5px; color: {MUTED}; margin-top: 10px; letter-spacing: .2px;}}
blockquote {{font-family: {SERIF}; font-weight: 300; font-size: 34px; line-height: 1.4; color: {INK};
             max-width: 900px; margin: 0 auto !important; quotes: none; text-align: center !important;
             padding: 0 !important; border: none !important;}}
.band.quote .cite {{text-align: center !important;}}
.cite {{margin-top: 22px; font-size: 12.5px; letter-spacing: 2px; text-transform: uppercase; color: {MUTED};}}
.finding {{padding: 18px 0; border-top: 1px solid #E6E8F0;}}
.finding h3 {{font-family: {SERIF}; font-weight: 400; font-size: 21px; margin: 0 0 6px 0;}}
.finding p {{margin: 0; font-size: 15.5px;}}
.quad {{display: grid; grid-template-columns: 1fr 1fr; gap: 28px 36px; text-align: center;}}
.quad img {{width: 64%; margin: 0 auto;}}
.quad figure {{margin: 0;}}
.quad figcaption {{font-family: {SERIF}; font-size: 20px; margin-top: 8px;}}
.quad p {{font-size: 13.5px !important; margin: 2px 0 0 0; color: {MUTED} !important; line-height: 1.4 !important;}}
.gallery {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 32px; margin-top: 56px; text-align: center;}}
.gallery img {{width: 100%; display: block;}}
.gallery figure {{margin: 0;}}
.gallery figcaption {{font-family: {SERIF}; font-size: 19px; margin-top: 14px;}}
.gallery p {{font-size: 14px; margin: 4px 0 0 0; color: {MUTED};}}
.msteps {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 40px; margin-top: 64px;}}
.mstep {{text-align: center;}}
.mstep svg {{display: block; margin: 0 auto !important;}}
.mstep h4 {{font-family: {SERIF}; font-weight: 400; font-size: 22px; color: white; margin: 18px 0 8px 0;}}
.mstep p {{color: #AFBBD6 !important; font-size: 14.5px; line-height: 1.6; margin: 0;}}
footer {{display: grid; grid-template-columns: 1.4fr 1fr 1fr 1fr; gap: 32px; padding: 56px {PAD} 64px {PAD};
         border-top: 1px solid #EEF0F5;}}
footer h5 {{font-size: 12px; letter-spacing: 1.8px; text-transform: uppercase; color: {INK}; margin: 4px 0 10px 0;}}
footer p {{font-size: 13.5px; color: {MUTED}; margin: 4px 0; line-height: 1.6;}}
footer a {{color: {VIOLET}; text-decoration: none;}}
footer .flinks, footer .flinks a {{text-align: left !important; justify-content: flex-start !important;}}
footer .flinks a {{display: block; font-size: 13.5px; line-height: 1.6; margin: 4px 0 !important; padding: 0 !important;}}
footer .flinks a:hover {{text-decoration: underline;}}

/* explorer: open layout, no boxes */
.xsec {{padding: 56px {PAD} 8px {PAD} !important; gap: 72px !important; background: white;}}
.xsec.tight {{padding-top: 24px !important;}}
.xsec.stack {{gap: 14px !important;}}
.pick {{align-items: flex-end !important; gap: 20px !important;}}
.pick .go, .pick button.go {{height: 42px !important; min-height: 42px !important; margin-bottom: 2px;
        font-weight: 600 !important; letter-spacing: .4px; border-radius: 6px !important;}}
.xsec.rule {{border-top: 1px solid #EEF0F5;}}
.xbtns {{background: {INK}; padding: 0 {PAD} 72px {PAD} !important; gap: 14px !important; margin-top: -1px;
          display: grid !important; grid-template-columns: repeat(3, 1fr);}}
.xbtns > * {{min-width: 0 !important; width: 100% !important;}}
button.ex, .ex button {{background: transparent !important; color: white !important; font-family: {SANS};
       font-size: 13px !important; font-weight: 600 !important; letter-spacing: 1.4px; text-transform: uppercase;
       border: 1px solid rgba(255,255,255,.45) !important; border-radius: 2px !important; min-height: 50px !important;
       box-shadow: none !important; transition: background .15s;}}
button.ex:hover, .ex button:hover {{background: rgba(255,255,255,.1) !important;}}
.xacc {{width: auto !important; max-width: none !important; box-sizing: border-box;
        margin: 28px {PAD} 0 {PAD} !important; border: none !important; border-bottom: 1px solid #EEF0F5 !important;
        border-radius: 0 !important;}}
.eyebrow {{font-size: 12px; letter-spacing: 2px; text-transform: uppercase; font-weight: 600; margin-bottom: 12px;}}
.diag {{font-family: {SERIF}; font-weight: 400; font-size: 36px; line-height: 1.15; margin: 0 0 14px 0;}}
.facts td {{padding: 3px 18px 3px 0; font-size: 16px; color: {INK}; border: none !important;
            background: none !important; vertical-align: top;}}
.facts td:first-child {{color: {MUTED}; white-space: nowrap; font-size: 13px; letter-spacing: 1.2px;
                        text-transform: uppercase; padding-top: 5px;}}
.facts, .facts tr {{border: none !important; background: none !important;}}
.small {{font-size: 12.5px; color: {MUTED}; margin-top: 14px; letter-spacing: .3px;}}
.muted {{color: {MUTED}; font-size: 14px;}}
.chip {{display: inline-block; border-bottom: 2px solid; padding: 2px 0; margin: 8px 18px 0 0;
        font-weight: 600; font-size: 15px;}}
.pill {{display: inline-block; width: fit-content; margin-top: 18px; font-size: 13px; letter-spacing: 1.5px; text-transform: uppercase;
        color: white; padding: 9px 16px; border-radius: 2px; font-weight: 600;}}
.result {{border-left: 3px solid; padding: 4px 0 4px 16px; margin-top: 22px;}}
.result .rn {{font-family: {SERIF}; font-weight: 300; font-size: 36px; line-height: 1.1;}}
.result .rn .u {{font-family: {SANS}; font-size: 12px; font-weight: 600; letter-spacing: 1.6px; color: {MUTED}; margin-left: 8px;}}
.result .rl {{font-size: 14.5px; color: #4A5368; margin-top: 4px;}}
.verdict {{display: block;}}
.big {{font-family: {SERIF}; font-weight: 400; font-size: 34px; line-height: 1.15;}}
.pct {{font-family: {SERIF}; font-weight: 300; font-size: 88px; line-height: 1; margin: 6px 0 4px 0;}}
.badge {{display: inline-block; width: fit-content; font-size: 12.5px; letter-spacing: 1.5px; text-transform: uppercase;
         font-weight: 700; padding: 6px 0; border-bottom: 2px solid;}}
.badge.ok {{color: #15803D;}}
.badge.no {{color: #B45309;}}
.ytab {{border-collapse: collapse; margin-top: 18px; width: 100%; font-size: 14px;}}
.ytab th {{text-align: left; font-size: 11.5px; letter-spacing: 1.2px; text-transform: uppercase; color: {MUTED};
           font-weight: 600; padding: 6px 10px 6px 0; border-bottom: 1px solid #E6E8F0; background: none !important;}}
.ytab td {{padding: 7px 10px 7px 0; border: none !important; border-bottom: 1px solid #EEF0F5 !important;
           color: {INK}; background: none !important;}}
.cmp {{display: inline-block; font-size: 15px; color: {INK}; margin: 0 28px 6px 0;}}
.dot {{display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px;}}
.gradio-container .block, .gradio-container .form {{border: none !important; box-shadow: none !important;
                                                   background: transparent !important;}}
@media (max-width: 1000px) {{ .band.split {{grid-template-columns: 1fr; gap: 36px;}}
  .gallery, .msteps, .stats {{grid-template-columns: repeat(2, 1fr);}} footer {{grid-template-columns: 1fr 1fr;}} }}
"""
for _lab, _col in COLOR.items():
    CSS += (f"button.ex-{_lab}::before, .ex-{_lab} button::before {{content: ''; display: inline-block; width: 9px;"
            f" height: 9px; border-radius: 50%; background: {_col}; margin-right: 10px;}}\n")


def build_ui(store):
    import gradio as gr
    diag_choices = [("All diagnoses", "All")] + [(LONG[c], c) for c in CLASSES]
    first = store.choices()
    style_kw = dict(theme=gr.themes.Base(primary_hue="violet", font=[gr.themes.GoogleFont("Inter"), "sans-serif"]),
                    css=CSS, head=MIC_JS)
    v6 = int(gr.__version__.split(".")[0]) >= 6          # Gradio 6 takes theme/css in launch()
    blocks_kw = dict(title="FOLDS – Feature-based Observation of Laryngeal Disorder Signatures",
                     **({} if v6 else style_kw))

    with gr.Blocks(**blocks_kw) as demo:
        gr.HTML(nav_html() + hero_html(), elem_classes="bare")
        ex_btns = []
        with gr.Column(elem_classes="navy"):                   # "Try it" band: heading + buttons, one block
                    gr.HTML(explore_band_html(), elem_classes="bare")
                    with gr.Row(elem_classes="xbtns"):
                        for label, name, _ in GUIDED:
                            if label in store.examples:
                                ex_btns.append((gr.Button(name, elem_classes=["ex", f"ex-{label}"]), label))
        with gr.Accordion("Or choose any unseen speaker yourself", open=False, elem_classes="xacc"):
            with gr.Row(elem_classes="pick"):
                diag = gr.Dropdown(diag_choices, value="All", label="True diagnosis", scale=2)
                spk = gr.Dropdown(first, value=first[0][1], label="Speaker", scale=3)
                btn = gr.Button("Analyse", variant="primary", scale=0, min_width=160, elem_classes="go")

        with gr.Row(elem_classes=["xsec", "wide"]):             # disorder | prediction
            with gr.Column(scale=6):
                h1 = gr.HTML()
                phys_top = gr.HTML()
                folds = gr.Image(show_label=False, interactive=False, height=280, container=False)
                phys = gr.HTML()
            with gr.Column(scale=5):
                h3 = gr.HTML()
                verdict = gr.HTML()
                proba = gr.Plot(show_label=False, container=False)

        with gr.Column(elem_classes=["xsec", "wide", "bg-lav", "stack"]):   # listen and look: vowel + sentence
            h2 = gr.HTML()
            gr.HTML('<div class="caption" style="max-width:760px"><h3>Listen and look</h3>A typical healthy '
                    'voice of the same sex and age next to this speaker. Clean harmonics show as horizontal '
                    'stripes; noise fills the gaps between them.</div>')
            cmp = gr.HTML()
            gr.HTML('<div class="xsub">Sustained vowel /a/</div>')
            with gr.Row():
                audio_hv = gr.Audio(type="filepath", label="Healthy", interactive=False)
                audio_v = gr.Audio(type="filepath", label="This speaker", interactive=False)
            spec_v = gr.Plot(show_label=False, container=False)
            gr.HTML('<div class="xsub">Sentence</div>')
            with gr.Row():
                audio_hs = gr.Audio(type="filepath", label="Healthy", interactive=False)
                audio_s = gr.Audio(type="filepath", label="This speaker", interactive=False)
            spec_s = gr.Plot(show_label=False, container=False)

        with gr.Row(elem_classes=["xsec", "wide"]):             # EGG: plot | text
            with gr.Column(scale=6):
                egg = gr.Plot(show_label=False, container=False)
            with gr.Column(scale=4, elem_classes="vcenter"):
                h4 = gr.HTML()
                gr.HTML('<div class="caption"><h3>How the vocal folds touch</h3>The electroglottograph measures '
                        'vocal-fold contact during every vibration. Healthy folds close quickly and open smoothly; '
                        'the coloured line is this speaker\'s average cycle.</div>')

        with gr.Row(elem_classes=["xsec", "wide", "bg-blue"]):  # measures: text | plot
            with gr.Column(scale=4, elem_classes="vcenter"):
                h5 = gr.HTML()
                gr.HTML('<div class="caption"><h3>How far from healthy?</h3>Each dot is this speaker. The green '
                        'band shows healthy speakers of the same sex and similar age: the further the dot, the '
                        'more unusual the voice.</div>')
            with gr.Column(scale=6):
                healthy = gr.Plot(show_label=False, container=False)

        with gr.Row(elem_classes=["xsec", "wide"]):             # why: plot | text
            with gr.Column(scale=6):
                why = gr.Plot(show_label=False, container=False)
            with gr.Column(scale=4, elem_classes="vcenter"):
                h6 = gr.HTML()
                gr.HTML('<div class="caption"><h3>What the model listened to</h3>Which aspects of the voice '
                        'pushed the model towards its answer, grouped by physiology. Longer coloured bars '
                        'mattered more.</div>')

        if store.vowels:                                         # your voice: dark band + recorder
            gr.HTML(you_band_html(), elem_classes="bare")
            first_v = next(iter(store.vowels))
            with gr.Row(elem_classes=["xsec", "wide", "bg-lav"]):
                with gr.Column(scale=5):
                    you_steps = gr.HTML(you_steps_html(first_v, store.vowels[first_v].scores))
                    with gr.Row():
                        you_vowel = gr.Radio([(f"/{v}/", v) for v in store.vowels], value=first_v, label="Vowel")
                        you_sex = gr.Radio([("Woman", "w"), ("Man", "m")], value="w", label="Sex")
                        you_age = gr.Number(value=30, minimum=18, maximum=100, precision=0, label="Age")
                    ex = store.example_vowel.get((first_v, "w"))
                    you_example = gr.Audio(value=str(ex[1]) if ex else None, type="filepath", interactive=False,
                                           label=f"Example: a healthy /{first_v}/ (woman)")
                    you_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your recording")
                    you_btn = gr.Button("Analyse my voice", variant="primary", elem_classes="go")
                with gr.Column(scale=5):
                    you_verdict = gr.HTML('<div class="small" style="margin-top:0">Your result appears here.</div>')
                    you_table = gr.HTML()
            with gr.Column(elem_classes=["xsec", "wide", "stack"]):
                gr.HTML('<div class="caption" style="max-width:760px"><h3>You vs a healthy voice</h3>The same '
                        'vowel from a typical healthy speaker next to yours, and your measures against healthy '
                        'speakers of your sex and age (dot inside the green band = typical).</div>')
                you_spec = gr.Plot(show_label=False, container=False)
                you_meas = gr.Plot(show_label=False, container=False)

        gr.HTML(findings_html() + method_html())

        outputs = [h1, h2, h3, h4, h5, h6, phys_top, folds, phys, cmp, audio_hv, audio_v, spec_v, audio_hs,
                   audio_s, spec_s, verdict, proba, egg, healthy, why]

        def update_speakers(d):
            ch = store.choices(d)
            return gr.Dropdown(choices=ch, value=ch[0][1] if ch else None)

        def run_example(label):
            key = store.examples[label]
            return (label, gr.Dropdown(choices=store.choices(label), value=key)) + analyse(store, key)

        for b, label in ex_btns:
            b.click(lambda lab=label: run_example(lab), None, [diag, spk] + outputs)
        diag.input(update_speakers, diag, spk)
        btn.click(lambda k: analyse(store, k), [spk], outputs)
        if store.vowels:
            def pick_vowel(vowel, sex):
                ex = store.example_vowel.get((vowel, sex))
                return (you_steps_html(vowel, store.vowels[vowel].scores),
                        gr.Audio(value=str(ex[1]) if ex else None,
                                 label=f"Example: a healthy /{vowel}/ ({SEX[sex]})"))

            for ctl in (you_vowel, you_sex):
                ctl.change(pick_vowel, [you_vowel, you_sex], [you_steps, you_example])
            you_btn.click(lambda p, s, v, a: analyse_voice(store, p, s, v, a), [you_audio, you_sex, you_vowel, you_age],
                          [you_verdict, you_table, you_spec, you_meas])
        if store.examples:                                   # open on the first example
            demo.load(lambda: run_example(next(iter(store.examples))), None, [diag, spk] + outputs)
    return demo, (style_kw if v6 else {})


def main():
    import argparse
    ap = argparse.ArgumentParser(description="FOLDS demo")
    ap.add_argument("--share", action="store_true", help="also create a public gradio.live link (about 72 h)")
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                    help="0.0.0.0 = reachable from other devices on your network")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    args = ap.parse_args()
    try:
        import gradio  # noqa: F401
    except ImportError:
        raise SystemExit("Gradio is not installed. Run:  python -m pip install gradio")
    store = Store()
    print(f"FOLDS: loaded final model ({store.set_name}) and {len(store.hold)} hold-out speakers.")
    print("Examples:", store.examples)
    missing = [c for c in COLOR if fold_image(c) is None]
    if missing:
        print(f"No vocal-fold picture in {ASSETS} for: {', '.join(missing)} (run python lib/larynx_art.py)")
    if not HERO.exists():
        print(f"No landing image at {HERO}; using a plain title instead.")
    for v, m in store.vowels.items():
        print(f"Quick /{v}/ model (hold-out):", {k: round(x, 3) for k, x in m.scores.items()})
    demo, launch_kw = build_ui(store)
    demo.launch(share=args.share, server_name=args.host, server_port=args.port, **launch_kw)


if __name__ == "__main__":
    main()
