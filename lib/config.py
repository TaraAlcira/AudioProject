"""
All settings and decisions of the project, in one place.

Feature blocks (column prefixes in results/dataset/dataset.csv):
  T  Voice quality   eGeMAPS (88) + 5 Praat + 5 EGG measures, averaged over a speaker's recordings
  C  Pitch control   how those measures change from normal to high/low pitch on the same vowel
  P  Physiology      EGG cycle shape (4 measures) + consistency of the voice across tasks (3)
  S  Per-task detail Praat, spectral and EGG measures kept per task instead of averaged
"""
import re
from pathlib import Path

LIB = Path(__file__).absolute().parent            # .../AudioProject/lib
ROOT = LIB.parent                                  # .../AudioProject
OUT = ROOT / "results"                             # results, pushed to GitHub
DATA = ROOT / "data"                               # raw zips + WAVs, NOT pushed (.gitignore)

# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------
# English key -> German SVD pathology name
PATHOLOGIES = {
    "recurrent_laryngeal_paralysis": "Rekurrensparese",
    "laryngitis": "Laryngitis",
    "functional_dysphonia": "Funktionelle Dysphonie",
    "hyperfunctional_dysphonia": "Hyperfunktionelle Dysphonie",
    "psychogenic_dysphonia": "Psychogene Dysphonie",
}
LABEL_EN = {v: k for k, v in PATHOLOGIES.items()} | {"healthy": "healthy"}
LABEL_DE = {v: k for k, v in LABEL_EN.items()}
# Spasmodic dysphonia (12 usable speakers) stays out of the whole pipeline.

COHORT_BASE = LIB / "cohort_base.csv"      # base batch of episodes (speaker_id, label), incl. the healthy age batching
ADD_MISSING_PATIENTS = True                # add patients that pass the rules but are not in the base batch
MIN_AGE = 18
N_FOLDS, SEED = 5, 42                      # fold 0 = demo hold-out, never trained on

# ---------------------------------------------------------------------------
# Recordings
# ---------------------------------------------------------------------------
RECORDING_TYPES = [f"{v}_{p}" for p in ("n", "h", "l", "lhl") for v in ("a", "i", "u")] + ["phrase"]
SUSTAINED = {f"{v}_{p}" for v in "aiu" for p in ("n", "h", "l")}     # steady vowels (no glides)
# A session must have these files to be used at all
CORE_FILES = ["a_n_audio", "a_n_egg", "phrase_audio"]

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
# Block T, per recording: eGeMAPS (openSMILE) + 5 Praat + 5 EGG columns
T_PRAAT = ["f0_mean", "jitter_local", "shimmer_local", "hnr_mean", "cpps"]
T_EGG = ["egg_cq_mean", "egg_cq_stddev", "egg_f0_mean", "egg_period_cv", "egg_n_cycles"]
# Block P, per recording (EGG-based)
PHYSIO_RECORDING = ["egg_rise_frac", "egg_periodicity_med", "mic_egg_agreement", "egg_shape_irreg"]
# Block P, per speaker (consistency across tasks, built in step 4)
CONSISTENCY_TASKS = ["a_n", "a_h", "a_l", "i_n", "i_h", "i_l", "u_n", "u_h", "u_l", "phrase"]
CONSISTENCY_FEATURES = {"jitter_local": 1, "shimmer_local": 1, "hnr_mean": -1, "cpps": -1}  # sign: + = worse
EGG_CYCLE_POINTS = 100
# Block S: one S__<task>__<feature> column per task
DETAIL_TASKS = ["a_n", "a_h", "a_l", "a_lhl", "i_n", "u_n", "phrase"]

# Physiological grouping of every feature (first matching rule wins); used later for SHAP shares
PHYS_GROUPS = [
    ("Not physiologically interpretable", r"mfcc|spectralflux"),
    ("Consistency across tasks", r"inconsistency|sentence_vowel_gap|^(range|up|down|glide_sd|cpps_cost_up|cq_shift_up)_cv$"),
    ("Cost of pitch change", r"_cost_"),
    ("Vocal-fold contact (EGG)", r"egg|cq_shift"),
    ("Loudness / effort", r"loudness|equivalentsoundlevel"),
    ("Formants / articulation", r"(^|_)f[123](frequency|bandwidth|amplitude)|(^|_)f[12]_(mean|sd)$"),
    ("Perturbation (jitter/shimmer)", r"jitter|shimmer"),
    ("Noise / cepstral (HNR, CPP)", r"hnr|cpp|periodicity"),
    ("Spectral tilt (breathy/pressed)", r"alpha|hammarberg|slope|h1-h2|h1_h2|h1-a3|lh_ratio"),
    ("Voicing / breaks", r"voicedsegment|unvoicedsegment|unvoiced_frac|voice_breaks|failed_f0"),
    ("Pitch level & control", r"f0|semitone|range|(^|_)up_|down_|glide|updown"),
]


# Readable names of the feature blocks, for the demo and the report figures
BLOCK_NAMES = {"T": "voice quality", "C": "pitch control", "P": "physiology", "S": "per-task detail"}
SET_NAMES = {"P only": "Physiology only (P)",
             "T + shuffled P": "Voice quality + shuffled physiology (control)"}


def set_label(name):
    """'T+C+P' -> 'Voice quality + pitch control + physiology (T+C+P)'; other names are kept."""
    if name in SET_NAMES:
        return SET_NAMES[name]
    parts = name.split("+")
    if not all(p in BLOCK_NAMES for p in parts):
        return name
    words = " + ".join(BLOCK_NAMES[p] for p in parts)
    return f"{words[0].upper()}{words[1:]} ({name})"


def phys_group(col):
    name = col.split("__", 1)[1] if "__" in col else col
    for g, pat in PHYS_GROUPS:
        if re.search(pat, name.lower()):
            return g
    return "Other"
