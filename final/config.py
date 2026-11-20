"""
Shared settings for the combined pipeline (Sheylle + set1).

Everything that is a decision lives here, so both of us change it in one place.
"""
import re
from pathlib import Path

FINAL = Path(__file__).absolute().parent          # .../AudioProject/final
ROOT = FINAL.parent                                # .../AudioProject
OUT = FINAL / "outputs"                            # small CSVs, pushed to GitHub
DATA = ROOT / "data"                               # raw zips + WAVs, NOT pushed (.gitignore)

# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------
# English key -> German SVD pathology name (set1's config.py)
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

set1_COHORT = FINAL / "Cohort.csv"   
ADD_MISSING_PATIENTS = True                # add patients that pass the rules but were not in set1's batch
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
# set1's per-recording features: eGeMAPS (openSMILE) + 5 Praat + 5 EGG columns
set1_PRAAT = ["f0_mean", "jitter_local", "shimmer_local", "hnr_mean", "cpps"]
set1_EGG = ["egg_cq_mean", "egg_cq_stddev", "egg_f0_mean", "egg_period_cv", "egg_n_cycles"]
# Sheylle's physiology additions (per recording, EGG-based)
PHYSIO_RECORDING = ["egg_rise_frac", "egg_periodicity_med", "mic_egg_agreement", "egg_shape_irreg"]
# Sheylle's physiology additions (per speaker, built in step 4)
CONSISTENCY_TASKS = ["a_n", "a_h", "a_l", "i_n", "i_h", "i_l", "u_n", "u_h", "u_l", "phrase"]
CONSISTENCY_FEATURES = {"jitter_local": 1, "shimmer_local": 1, "hnr_mean": -1, "cpps": -1}  # sign: + = worse
EGG_CYCLE_POINTS = 100
# Sheylle's per-task features (step 3b): one S__<task>__<feature> column per task
SHEYLLE_TASKS = ["a_n", "a_h", "a_l", "a_lhl", "i_n", "u_n", "phrase"]

# Physiological grouping of every feature (first matching rule wins); used later for SHAP shares
PHYS_GROUPS = [
    ("Not physiologically interpretable", r"mfcc|spectralflux"),
    ("Consistency across tasks", r"inconsistency|sentence_vowel_gap|^(range|up|down|glide_sd|cpps_cost_up|cq_shift_up)_cv$"),
    ("Cost of pitch change", r"_cost_"),
    ("Vocal-fold contact (EGG)", r"egg|cq_shift"),
    ("Loudness / effort", r"loudness|equivalentsoundlevel"),
    ("Formants / articulation", r"(^|_)f[123](frequency|bandwidth|amplitude)"),
    ("Perturbation (jitter/shimmer)", r"jitter|shimmer"),
    ("Noise / cepstral (HNR, CPP)", r"hnr|cpp|periodicity"),
    ("Spectral tilt (breathy/pressed)", r"alpha|hammarberg|slope|h1-h2|h1-a3"),
    ("Pitch level & control", r"f0|semitone|range|(^|_)up_|down_|glide|updown"),
    ("Voicing / breaks", r"voicedsegment|unvoicedsegment"),
]


def phys_group(col):
    name = col.split("__", 1)[1] if "__" in col else col
    for g, pat in PHYS_GROUPS:
        if re.search(pat, name.lower()):
            return g
    return "Other"
