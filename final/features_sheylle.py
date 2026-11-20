"""
Sheylle's per-task measures, used by 03b_extract_sheylle.py.

PLACEHOLDER: copy the measuring code from Sheylle's features_lib.py into this file, make measure()
return the features below, then set PLACEHOLDER = False.

measure() gets one recording and returns {feature: value}. Step 4 turns each one into a column
S__<task>__<feature>, so use the names from her old features.csv. Don't add egg_rise_frac,
egg_periodicity_med or mic_egg_agreement: those are already in the P block (step 4 drops them anyway).
"""
PLACEHOLDER = True

# what her old features.csv had per task (minus the three P measures)
FEATURES = [
    "f0_mean", "f0_sd_st", "f0_range_st",
    "jitter_local", "jitter_rap", "jitter_ppq5",
    "shimmer_local", "shimmer_apq3", "shimmer_apq11",
    "hnr_db", "cpps_praat", "unvoiced_frac_pct", "voice_breaks_n", "voice_breaks_pct",
    "f1_mean", "f1_sd", "f2_mean", "f2_sd",
    "duration_s", "voiced_frames", "failed_f0_frac", "periodicity_med",
    "alpha_ratio_db", "lh_ratio_db_mean", "lh_ratio_db_sd", "cpp_voiced_mean", "cpp_voiced_sd", "h1_h2_db",
    "egg_cycles", "egg_f0_mean", "egg_jitter_pct", "egg_cq_mean", "egg_cq_sd",
]


def measure(mic, egg, sex, task, sustained):
    """mic, egg: WAV paths (egg is None if missing). sustained: steady vowel (trim edges, formants, H1-H2)."""
    raise NotImplementedError("features_sheylle.measure() is still a placeholder")
