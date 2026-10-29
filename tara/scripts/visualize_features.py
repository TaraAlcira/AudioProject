"""
Quick exploratory plots over results/features_subset1.csv, run before
writing up Results. Produces:

  1. results/figures/class_balance.png       -- recordings per diagnosis, by sex
  2. results/figures/feature_distributions.png -- box plots of the five
     Praat-derived measures (f0, jitter, shimmer, HNR, CPPS) per diagnosis
  3. results/figures/correlation_heatmap.png -- Spearman correlation among
     a curated set of features, to sanity-check the 0.9 clustering threshold
  4. results/figures/vowel_vs_sentence.png   -- same five measures, vowels
     vs. the sentence recording, to see which carries more signal

Usage:
    python scripts/visualize_features.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PATHOLOGIES, RESULTS_DIR

FEATURES_CSV = RESULTS_DIR / "features_subset1.csv"
FIG_DIR = RESULTS_DIR / "figures"

sns.set_theme(style="white", context="notebook", rc={
    "axes.edgecolor": "#444444",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "font.size": 11,
})

# Diagnoses in a fixed, consistent order across every plot (healthy last,
# since it is the reference class, not one of the six target diagnoses).
LABEL_ORDER = [k for k in PATHOLOGIES if k != "spasmodic_dysphonia"] + ["healthy"]
LABEL_ORDER = [l for l in LABEL_ORDER if l in PATHOLOGIES or l == "healthy"]

# Snake_case keys -> readable display names, used on every axis/legend.
LABEL_DISPLAY = {
    "recurrent_laryngeal_paralysis": "Recurrent laryngeal\nparalysis",
    "laryngitis": "Laryngitis",
    "functional_dysphonia": "Functional\ndysphonia",
    "hyperfunctional_dysphonia": "Hyperfunctional\ndysphonia",
    "psychogenic_dysphonia": "Psychogenic\ndysphonia",
    "healthy": "Healthy",
}

# One consistent colour per diagnosis, used across every plot that breaks
# down by diagnosis, so the same disease is always the same colour.
_PALETTE = sns.color_palette("Set2", n_colors=len(LABEL_ORDER))
DIAG_COLORS = dict(zip(LABEL_ORDER, _PALETTE))

PRAAT_FEATURES = {
    "f0_mean": "Mean F0 (Hz)",
    "jitter_local": "Local jitter",
    "shimmer_local": "Local shimmer",
    "hnr_mean": "Mean HNR (dB)",
    "cpps": "CPPS",
}

# A curated subset spanning the near-duplicate clusters found in the
# Spearman check (mfcc, spectralFlux, F0 and loudness pairs), kept small
# enough that the heatmap stays readable.
CORR_FEATURES = {
    "f0_mean": "F0",
    "jitter_local": "jitter",
    "shimmer_local": "shimmer",
    "hnr_mean": "HNR",
    "cpps": "CPPS",
    "F0semitoneFrom27.5Hz_sma3nz_amean": "F0 (eGeMAPS)",
    "loudness_sma3_amean": "loudness",
    "mfcc1_sma3_amean": "MFCC1",
    "mfcc2_sma3_amean": "MFCC2",
    "spectralFlux_sma3_amean": "spectral flux",
    "alphaRatioUV_sma3nz_amean": "alpha ratio",
    "hammarbergIndexUV_sma3nz_amean": "Hammarberg index",
    "VoicedSegmentsPerSec": "voiced segs/sec",
    "MeanVoicedSegmentLengthSec": "mean voiced seg length",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data() -> pd.DataFrame:
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"{FEATURES_CSV} not found -- run scripts/download_subset1.py first."
        )
    df = pd.read_csv(FEATURES_CSV)
    present_labels = [l for l in LABEL_ORDER if l in df["label"].unique()]
    df["label"] = pd.Categorical(df["label"], categories=present_labels, ordered=True)
    return df


def _diag_xticklabels(ax, labels, rotate=False):
    """Two-line horizontal labels when there's room (one wide plot);
    rotated single-line labels when panels are narrow (small multiples)."""
    ax.set_xticks(range(len(labels)))
    if rotate:
        flat = [LABEL_DISPLAY.get(l, l).replace("\n", " ") for l in labels]
        ax.set_xticklabels(flat, rotation=38, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticklabels([LABEL_DISPLAY.get(l, l) for l in labels], rotation=0, ha="center")


def plot_class_balance(df: pd.DataFrame) -> None:
    present = [l for l in LABEL_ORDER if l in df["label"].unique()]
    counts = df.groupby(["label", "sex"], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(present)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sex_colors = {"m": "#5B8FA8", "w": "#E8956B"}
    bottom = np.zeros(len(counts))
    for sex in counts.columns:
        ax.bar(
            range(len(counts)), counts[sex], bottom=bottom,
            label={"m": "male", "w": "female"}.get(sex, sex),
            color=sex_colors.get(sex, "#999999"), width=0.62,
        )
        for i, (b, v) in enumerate(zip(bottom, counts[sex])):
            if v > 0:
                ax.text(i, b + v / 2, str(int(v)), ha="center", va="center",
                        fontsize=9, color="white", fontweight="bold")
        bottom += counts[sex].values

    for i, total in enumerate(bottom):
        ax.text(i, total + 8, str(int(total)), ha="center", va="bottom",
                 fontsize=10, color="#222222", fontweight="bold")

    _diag_xticklabels(ax, present)
    ax.set_ylabel("recordings")
    ax.set_title("Recordings per diagnosis, by sex", fontsize=14, fontweight="bold", pad=14)
    ax.legend(title=None, frameon=False, loc="upper right")
    ax.set_ylim(0, bottom.max() * 1.12)
    sns.despine(ax=ax)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = FIG_DIR / "class_balance.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    log(f"  wrote {out}")


def plot_feature_distributions(df: pd.DataFrame) -> None:
    present = [l for l in LABEL_ORDER if l in df["label"].unique()]
    fig, axes = plt.subplots(1, len(PRAAT_FEATURES), figsize=(4.2 * len(PRAAT_FEATURES), 5.5))
    for ax, (col, title) in zip(axes, PRAAT_FEATURES.items()):
        sns.boxplot(
            data=df, x="label", y=col, order=present, ax=ax,
            hue="label", hue_order=present, palette=DIAG_COLORS, legend=False,
            width=0.65, fliersize=2.5, linewidth=1.1,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        _diag_xticklabels(ax, present, rotate=True)
        ax.tick_params(axis="x", labelsize=9)
        sns.despine(ax=ax)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
    fig.suptitle("Acoustic measures by diagnosis", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "feature_distributions.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {out}")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = list(CORR_FEATURES.keys())
    corr = df[cols].corr(method="spearman")
    corr.index = corr.columns = list(CORR_FEATURES.values())
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(
        corr, ax=ax, mask=mask, cmap="vlag", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7.5}, square=True,
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Spearman r", "shrink": 0.8},
    )
    ax.set_title("Feature correlation (curated subset)", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out = FIG_DIR / "correlation_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {out}")


def plot_vowel_vs_sentence(df: pd.DataFrame) -> None:
    """Median +/- IQR per diagnosis, vowel vs. sentence, as a dumbbell plot.
    A full boxplot here (6 diagnoses x 2 recording types x outlier dots,
    per panel) was too busy to read at a glance -- this keeps the same
    per-diagnosis comparison but drops the visual noise."""
    present = [l for l in LABEL_ORDER if l in df["label"].unique()]
    # recording_type is already "vowel" / "sentence" in the features CSV.
    group_colors = {"vowel": "#5B8FA8", "sentence": "#E8956B"}
    y_offset = {"vowel": 0.17, "sentence": -0.17}

    fig, axes = plt.subplots(1, len(PRAAT_FEATURES), figsize=(4.0 * len(PRAAT_FEATURES), 5.5))
    for ax, (col, title) in zip(axes, PRAAT_FEATURES.items()):
        for i, label in enumerate(present):
            stats = {}
            for group in ("vowel", "sentence"):
                vals = df.loc[(df["label"] == label) & (df["recording_type"] == group), col].dropna()
                if len(vals) == 0:
                    continue
                stats[group] = (vals.quantile(0.25), vals.median(), vals.quantile(0.75))

            if "vowel" in stats and "sentence" in stats:
                ax.plot([i, i], [stats["vowel"][1], stats["sentence"][1]],
                         color="#bbbbbb", linewidth=1.2, zorder=1)

            for group, (q1, med, q3) in stats.items():
                y = i + y_offset[group]
                ax.errorbar(
                    y, med, yerr=[[med - q1], [q3 - med]],
                    fmt="o", color=group_colors[group], ecolor=group_colors[group],
                    elinewidth=1.6, capsize=3, capthick=1.6, markersize=6, zorder=2,
                )

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xlim(-0.6, len(present) - 0.4)
        _diag_xticklabels(ax, present, rotate=True)
        ax.tick_params(axis="x", labelsize=9)
        sns.despine(ax=ax)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)

    handles = [plt.Line2D([0], [0], marker="o", color=c, linestyle="", markersize=7)
               for c in group_colors.values()]
    fig.legend(handles, group_colors.keys(), loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=11)
    fig.suptitle("Vowel vs. sentence recordings, by diagnosis (median ± IQR)",
                 fontsize=15, fontweight="bold", y=1.0)
    plt.tight_layout()
    out = FIG_DIR / "vowel_vs_sentence.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Loading {FEATURES_CSV}")
    df = load_data()
    log(f"  {len(df)} recordings, {df['label'].nunique()} labels")

    log("Plotting class balance...")
    plot_class_balance(df)

    log("Plotting feature distributions by diagnosis...")
    plot_feature_distributions(df)

    log("Plotting correlation heatmap...")
    plot_correlation_heatmap(df)

    log("Plotting vowel vs. sentence comparison...")
    plot_vowel_vs_sentence(df)

    log(f"ALL DONE -- figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
