"""
Shared config: the six target diagnoses, the recording set, and paths.

The German pathology names were checked against the database with
scripts/list_pathologies.py. A wrong string silently drops a whole class
rather than raising, so re-run that script if cohort counts look off.
"""

import os
from pathlib import Path

# -- Paths -------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

# Raw SVD downloads run to tens of GB, so they belong on an external
# drive. SVD_CACHE_DIR_OVERRIDE points there, see assert_safe_to_download().
SVD_CACHE_DIR = (
    Path(os.environ["SVD_CACHE_DIR_OVERRIDE"])
    if os.environ.get("SVD_CACHE_DIR_OVERRIDE")
    else DATA_DIR / "svd_cache"
)

# SVD_CACHE_DIR is deliberately not created here. Creating it on import
# meant any script that merely reads results/ would recreate a cache
# folder inside the project, on the laptop disk. It is created in
# assert_safe_to_download() instead, once the target has been checked.
for d in (DATA_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# -- Target diagnoses ---------------------------------------------------
# display name -> SVD pathology name (German, as stored in the database)

PATHOLOGIES = {
    "recurrent_laryngeal_paralysis": "Rekurrensparese",
    "laryngitis": "Laryngitis",
    "functional_dysphonia": "Funktionelle Dysphonie",
    "hyperfunctional_dysphonia": "Hyperfunktionelle Dysphonie",
    "psychogenic_dysphonia": "Psychogene Dysphonie",
    "spasmodic_dysphonia": "Spasmodische Dysphonie",
}

INCLUDE_HEALTHY = True

# -- Recording selection ------------------------------------------------
# SVD offers /a/ /i/ /u/ at normal, high, low and low-high-low pitch, plus
# a sentence. The "iau" sequence is left out: it is not a steady-state
# segment, so it would need different feature extraction than the
# sustained-vowel path.
#
# The pitch-varied vowels were added after the normal-pitch set alone left
# functional, hyperfunctional and psychogenic dysphonia mutually
# inseparable (pairwise AUC 0.43-0.54).

VOWELS_NORMAL = ["a_n", "i_n", "u_n"]
VOWELS_HIGH = ["a_h", "i_h", "u_h"]
VOWELS_LOW = ["a_l", "i_l", "u_l"]
VOWELS_GLIDE = ["a_lhl", "i_lhl", "u_lhl"]
SENTENCE = "phrase"
RECORDING_TYPES = VOWELS_NORMAL + VOWELS_HIGH + VOWELS_LOW + VOWELS_GLIDE + [SENTENCE]

# -- Cohort scoping -----------------------------------------------------

ADULTS_ONLY = True
MIN_ADULT_AGE = 18

# Keep only single-diagnosis speakers, so "what separates diagnosis X" is
# not muddied by speakers who also carry diagnosis Y.
SINGLE_DIAGNOSIS_ONLY = True

# -- Disk-space safety guard --------------------------------------------

MIN_FREE_GB_FOR_DOWNLOAD = 10.0


def assert_safe_to_download(min_free_gb: float = MIN_FREE_GB_FOR_DOWNLOAD) -> None:
    """
    Refuse to start a download that would land on the laptop's own disk,
    or on a volume with less than min_free_gb spare.

    Call this at the top of scripts that trigger downloads, not at import
    time: scripts that only read results/ import this module too and
    should not need the drive connected.
    """
    import shutil

    if not os.environ.get("SVD_CACHE_DIR_OVERRIDE"):
        raise RuntimeError(
            "SVD_CACHE_DIR_OVERRIDE is not set, so SVD_CACHE_DIR would "
            f"resolve to {DATA_DIR / 'svd_cache'}, inside the project, on "
            "the laptop's own disk. Point it at the external drive first, "
            "e.g.:\n\n"
            "    export SVD_CACHE_DIR_OVERRIDE=/Volumes/PRO-G40/svd_cache\n"
        )

    SVD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(SVD_CACHE_DIR)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Only {free_gb:.1f} GB free on the volume holding "
            f"{SVD_CACHE_DIR}, below the {min_free_gb:.0f} GB safety "
            "margin. Free up space before downloading more SVD data."
        )
    print(f"[config] Download target: {SVD_CACHE_DIR}  ({free_gb:.1f} GB free)")
