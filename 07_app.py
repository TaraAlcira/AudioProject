"""
Demo app: pick a hold-out speaker the model has never seen, listen, and see
  * the recording: waveform and spectrogram
  * the model's two most likely diagnoses next to the true one, and healthy vs disorder
  * why: which aspects of the voice pushed the model towards its prediction
    (TreeSHAP of this speaker, summed per physiological group)
  * this speaker vs healthy speakers of the same sex and similar age: key voice measures
  * this speaker's average EGG cycle (vocal-fold contact) vs the healthy average
Guided examples pick hold-out speakers that show the main result: organic disorders are
recognised, functional ones are not.
Usage:  python 07_app.py            then open the link it prints (http://127.0.0.1:7860)
"""
import json
import warnings
import joblib
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from lib.config import DATA, OUT, phys_group, set_label  # noqa: E402
from lib.models import CLASSES, SHORT, load_data  # noqa: E402

warnings.filterwarnings("ignore")
AGE_WINDOW, MIN_HEALTHY = 10, 15     # healthy reference: same sex, within 10 years, at least 15 speakers
TASKS = [("/a/ normal pitch", "a_n"), ("/a/ high pitch", "a_h"), ("/a/ low pitch", "a_l"),
         ("/a/ pitch glide", "a_lhl"), ("/i/ normal pitch", "i_n"), ("/u/ normal pitch", "u_n"),
         ("Sentence", "phrase")]
KEY_FEATURES = [("T__cpps", "CPPS: voice clarity"), ("T__hnr_mean", "HNR: harmonics vs noise (dB)"),
                ("T__jitter_local", "Jitter: period irregularity"), ("T__shimmer_local", "Shimmer: amplitude irregularity"),
                ("T__f0_mean", "Mean pitch (Hz)"), ("C__range_MEAN", "Pitch range high vs low (st)"),
                ("T__egg_cq_mean", "EGG contact quotient"), ("P__egg_shape_irreg", "EGG cycle irregularity"),
                ("P__inconsistency_adj", "Inconsistency across tasks")]
LONG = {"healthy": "Healthy", "recurrent_laryngeal_paralysis": "Recurrent laryngeal paralysis",
        "laryngitis": "Laryngitis", "hyperfunctional_dysphonia": "Hyperfunctional dysphonia",
        "functional_dysphonia": "Functional dysphonia", "psychogenic_dysphonia": "Psychogenic dysphonia"}
SEX = {"w": "woman", "m": "man"}
SEXES = {"w": "women", "m": "men"}
# (true diagnosis, predicted diagnosis, what the example shows)
EXAMPLES = [("recurrent_laryngeal_paralysis", "recurrent_laryngeal_paralysis",
             "Paralysis: an organic disorder the model recognises"),
            ("laryngitis", "laryngitis", "Laryngitis: an organic disorder the model recognises"),
            ("healthy", "healthy", "Healthy speaker, for comparison"),
            ("functional_dysphonia", "healthy", "Functional dysphonia: to the model this voice sounds healthy")]

# Data and model (loaded once)
class Store:
    def __init__(self):
        path = OUT / "model" / "final" / "final_model.joblib"
        if not path.exists():
            raise SystemExit(f"No final model at {path}: run 05_model.py first.")
        bundle = joblib.load(path)
        self.fm, self.set_name = bundle["model"], bundle["feature_set"]
        self.classes = list(self.fm.model.classes_)
        summ = OUT / "model" / "final" / "final_summary.json"
        self.summary = json.loads(summ.read_text()) if summ.exists() else {}
        self.df, self.cv, self.hold = load_data()
        self.sessions = pd.read_csv(OUT / "cohort" / "sessions.csv")
        cyc = OUT / "dataset" / "egg_mean_cycles.csv"
        self.cycles = pd.read_csv(cyc).set_index(["speaker_id", "label"]) if cyc.exists() else None
        self.healthy = self.cv[self.cv.label == "healthy"]
        self.hold = self.hold.sort_values(["label", "speaker_id"]).reset_index(drop=True)
        self.proba = self.fm.predict_proba(self.hold)
        self.examples = self.pick_examples()

    def pick_examples(self):
        """For each example, the hold-out speaker with that true and predicted diagnosis the model is most sure of."""
        pred = np.array(self.classes)[self.proba.argmax(1)]
        out = []
        for label, predicted, note in EXAMPLES:
            ok = (self.hold.label == label) & (pred == predicted)
            if ok.any():
                i = self.proba.max(1)[ok.values].argmax()
                r = self.hold[ok].iloc[i]
                out.append((note, f"{r.speaker_id}|{r.label}"))
        return out

    def healthy_ref(self, sex, age):
        """Healthy speakers of the same sex and similar age (window widened if too few)."""
        h = self.healthy[self.healthy.sex == sex]
        near = h[(h.age - age).abs() <= AGE_WINDOW]
        return near if len(near) >= MIN_HEALTHY else h.loc[(h.age - age).abs().nsmallest(MIN_HEALTHY).index]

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


# Panels (each returns a matplotlib figure or text; no Gradio needed)
def fig_signal(path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    if path is None:
        a1.text(.5, .5, "WAV not found in data/wav/", ha="center", va="center", transform=a1.transAxes)
        return fig
    sr, x = wavfile.read(path)
    x = x.astype(float) / (np.abs(x).max() or 1)
    t = np.arange(len(x)) / sr
    a1.plot(t, x, lw=0.4, color="#4b3f8f")
    a1.set_ylabel("amplitude")
    a1.set_title(path.name, fontsize=9)
    f, tt, S = signal.spectrogram(x, sr, nperseg=int(0.03 * sr), noverlap=int(0.025 * sr))
    keep = f <= 5000
    a2.pcolormesh(tt, f[keep], 10 * np.log10(S[keep] + 1e-12), shading="auto", cmap="magma")
    a2.set_ylabel("frequency (Hz)")
    a2.set_xlabel("time (s)")
    fig.tight_layout()
    return fig


def fig_proba(proba, classes, true):
    order = [c for c in CLASSES if c in classes]
    p = {c: proba[classes.index(c)] for c in order}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    y = np.arange(len(order))[::-1]
    colors = ["#1a9850" if c == true else "#4b3f8f" for c in order]
    ax.barh(y, [p[c] for c in order], color=colors)
    for yi, c in zip(y, order):
        ax.text(p[c] + 0.01, yi, f"{p[c]:.0%}", va="center", fontsize=9)
    ax.set_yticks(y, [SHORT[c] + ("  (true)" if c == true else "") for c in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("model probability")
    ax.set_title("Predicted diagnosis (green = true diagnosis)", fontsize=10)
    fig.tight_layout()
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
    return pd.Series(c[k], index=X.columns), X.iloc[0]


def fig_contrib(res, cls):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    if res is None:
        ax.text(.5, .5, "Needs LightGBM (pip install lightgbm)", ha="center", va="center", transform=ax.transAxes)
        return fig
    sv, _ = res
    # SHAP values add up, so summing per group gives each aspect's share of the push
    g = sv.groupby(sv.index.map(phys_group)).sum()
    g = g.reindex(g.abs().sort_values().index)
    ax.barh(range(len(g)), g.values, color=["#d73027" if v > 0 else "#4575b4" for v in g.values])
    ax.set_yticks(range(len(g)), g.index, fontsize=9)
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlabel(f"push towards '{SHORT[cls]}' (log-odds); red = towards, blue = against")
    ax.set_title(f"Why the model says {SHORT[cls]}: which aspects of this voice it used", fontsize=10)
    fig.tight_layout()
    return fig


def fig_healthy(store, row):
    r = row.iloc[0]
    h = store.healthy_ref(r.sex, r.age)
    feats = [(c, n) for c, n in KEY_FEATURES if c in store.df.columns]
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(feats) + 1.3))
    for i, (c, name) in enumerate(feats[::-1]):
        q = h[c].quantile([.05, .25, .5, .75, .95]).values
        iqr = (q[3] - q[1]) or 1.0
        z = lambda v: np.clip((v - q[2]) / iqr, -6, 6)  # noqa: E731
        ax.plot([z(q[0]), z(q[4])], [i, i], color="#d9d9d9", lw=9, solid_capstyle="butt")
        ax.plot([z(q[1]), z(q[3])], [i, i], color="#9e9e9e", lw=9, solid_capstyle="butt")
        ax.plot([0, 0], [i - .3, i + .3], color="black", lw=1)
        v = r[c]
        if pd.notna(v):
            ax.plot(z(v), i, "o", color="#d73027", ms=9, zorder=3)
            ax.text(6.3, i, f"{v:.3g}", va="center", fontsize=8)
    ax.set_yticks(range(len(feats)), [n for _, n in feats[::-1]], fontsize=9)
    ax.set_xlim(-6.2, 7.5)
    ax.set_xlabel("distance from the healthy median (in healthy IQRs)\nlight grey = healthy 5-95%, dark grey = 25-75%")
    ax.set_title(f"This speaker (red) vs healthy {SEXES[r.sex]} aged {h.age.min():.0f}-{h.age.max():.0f} "
                 f"(n={len(h)})", fontsize=10)
    fig.tight_layout()
    return fig


def fig_egg(store, row):
    r = row.iloc[0]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    if store.cycles is None or (r.speaker_id, r.label) not in store.cycles.index:
        ax.text(.5, .5, "No EGG cycle for this speaker", ha="center", va="center", transform=ax.transAxes)
        return fig
    pts = [c for c in store.cycles.columns if c.startswith("p")]
    x = np.linspace(0, 100, len(pts), endpoint=False)
    hk = [(s, "healthy") for s in store.healthy_ref(r.sex, r.age).speaker_id]
    hc = store.cycles.loc[[k for k in hk if k in store.cycles.index], pts].values
    if len(hc):
        lo, mid, hi = np.percentile(hc, [25, 50, 75], axis=0)
        ax.fill_between(x, lo, hi, color="#bbbbbb", alpha=.5, lw=0, label="healthy 25-75%")
        ax.plot(x, mid, color="#555555", lw=1.2, label="healthy median")
    ax.plot(x, store.cycles.loc[(r.speaker_id, r.label), pts].values, color="#d73027", lw=2.2, label="this speaker")
    ax.set_xlabel("% of one vibration cycle (0 = folds close)")
    ax.set_ylabel("vocal-fold contact (norm.)")
    ax.set_title("Average EGG cycle, sustained /a/", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def analyse(store, key, task):
    row = store.row(key)
    r = row.iloc[0]
    proba = store.fm.predict_proba(row)[0]
    ranked = [store.classes[i] for i in np.argsort(proba)[::-1]]
    k = store.classes.index(ranked[0])
    rank = ranked.index(r.label) + 1
    verdict = {1: "the model's first guess", 2: "the model's second guess"}.get(rank, f"ranked {rank} of {len(ranked)}")
    says_disorder = proba[store.classes.index("healthy")] < 0.5
    is_disorder = r.label != "healthy"
    text = (f"### Most likely: **{LONG[ranked[0]]}**, then {LONG[ranked[1]]}\n"
            f"True diagnosis: **{LONG[r.label]}** ({verdict})  \n"
            f"Healthy or voice disorder: model says **{'disorder' if says_disorder else 'healthy'}** "
            f"({'correct' if says_disorder == is_disorder else 'not correct'})  \n"
            f"Speaker {r.speaker_id}, {SEX[r.sex]}, {r.age:.0f} years. Never seen during training.")
    wav = store.wav(row, task)
    figs = [fig_signal(wav), fig_proba(proba, store.classes, r.label),
            fig_contrib(contributions(store, row, k), ranked[0]), fig_healthy(store, row), fig_egg(store, row)]
    for f in figs:
        plt.close(f)
    return (str(wav) if wav else None, figs[0], text, figs[1], figs[2], figs[3], figs[4])


# Gradio interface
def build_ui(store):
    import gradio as gr
    s = store.summary
    intro = (f"# Voice disorder explorer\n"
             f"Saarbrücken Voice Database. Final model: **{set_label(store.set_name)}** (LightGBM), hold-out UAR "
             f"**{s.get('holdout_uar', float('nan')):.3f}** on {len(store.hold)} speakers it never saw "
             f"(chance {1 / len(CLASSES):.3f}). Start with a guided example, or pick any speaker, choose a "
             f"recording and press *Analyse*. The model tends to be overconfident, so read the probabilities "
             f"as a ranking rather than as certainty.")
    diag_choices = [("All diagnoses", "All")] + [(LONG[c], c) for c in CLASSES]
    first = store.choices()
    with gr.Blocks(title="Voice disorder explorer") as demo:
        gr.Markdown(intro)
        tour = gr.Radio([note for note, _ in store.examples], label="Guided examples")
        with gr.Row():
            diag = gr.Dropdown(diag_choices, value="All", label="Filter by true diagnosis")
            spk = gr.Dropdown(first, value=first[0][1], label="Hold-out speaker")
            task = gr.Dropdown(TASKS, value="a_n", label="Recording")
            btn = gr.Button("Analyse", variant="primary")
        audio = gr.Audio(type="filepath", label="Listen")
        sig = gr.Plot(label="Waveform and spectrogram")
        with gr.Row():
            result = gr.Markdown()
            proba = gr.Plot(label="Prediction")
        contrib = gr.Plot(label="Why: features behind this prediction")
        with gr.Row():
            healthy = gr.Plot(label="Compared with healthy speakers")
            egg = gr.Plot(label="Vocal-fold contact")

        def update_speakers(d):
            ch = store.choices(d)
            return gr.Dropdown(choices=ch, value=ch[0][1] if ch else None)

        def pick_example(note):
            key = dict(store.examples)[note]
            label = key.split("|")[1]
            return label, gr.Dropdown(choices=store.choices(label), value=key)

        outputs = [audio, sig, result, proba, contrib, healthy, egg]
        diag.input(update_speakers, diag, spk)
        tour.input(pick_example, tour, [diag, spk]).then(lambda k, t: analyse(store, k, t), [spk, task], outputs)
        btn.click(lambda k, t: analyse(store, k, t), [spk, task], outputs)
    return demo


def main():
    try:
        import gradio  # noqa: F401
    except ImportError:
        raise SystemExit("Gradio is not installed. Run:  python -m pip install gradio")
    store = Store()
    print(f"Loaded final model ({store.set_name}) and {len(store.hold)} hold-out speakers.")
    build_ui(store).launch()


if __name__ == "__main__":
    main()
