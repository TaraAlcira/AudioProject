# final / combined pipeline (Sheylle + Tara)

One pipeline from the raw SVD zips to the final results, built from both of our work:

- **Cohort:** Tara's batch (her age batching of healthy speakers + her patients), plus the
  patients missing from her batch that pass the same rules (about 111, mostly laryngitis and
  hyperfunctional dysphonia). Unit = diagnostic episode (speaker, diagnosis); fold 0 = demo hold-out.
- **Features:** Tara's feature set (88 eGeMAPS + 5 Praat + 5 EGG per recording, her pitch
  contrasts per speaker), plus only Sheylle's physiology features (EGG closing speed, EGG
  periodicity, mic-EGG agreement, EGG cycle-shape irregularity, consistency across tasks).

## Setup

```bash
pip install -r final/requirements.txt
```
ffmpeg must be on the PATH (step 2). The raw zips, `Metadata.xlsx` and the WAVs stay out of git (`data/`).

## Pipeline

| Step | Script | Who | Output (`final/outputs/`) |
|---|---|---|---|
| 1 | `01_cohort.py` | Sheylle | `cohort/episodes.csv`, `cohort/sessions.csv`, availability + summary |
| 2 | `02_convert.py` | Sheylle | WAVs in `data/wav/<session>/` (not pushed) |
| 3 | `03_extract_features.py` | Sheylle | `features/features_recordings.csv` (Tara's format, one row per recording), `features/egg_cycles.csv` |
| 4 | `04_build_dataset.py` | Sheylle | `dataset/dataset.csv`, `dataset/feature_info.csv`, `dataset/egg_mean_cycles.csv` |
| 5 | `05_model.py` | **Tara** | model, CV + hold-out results, SHAP (see contract below) |
| 6 | `06_physiology.py` | Sheylle | physiology scorecard, EGG cycle figure, consistency |
| 7 | app | both | demo on hold-out speakers |

```bash
python final/01_cohort.py --raw "<folder with the SVD zips>" --metadata "<path>/Metadata.xlsx"
python final/02_convert.py
python final/03_extract_features.py --test 10      # quick check first
python final/03_extract_features.py --workers 8    # full run (long: about 10,000 recordings)
python final/04_build_dataset.py
```

`config.py` holds every decision (cohort rules, recordings, feature lists, folds), so both of us
change things in one place. `tara_cohort.csv` is Tara's batch (from `features_subset1.csv`).

## Step 5 contract (for Tara)

**Input:** `final/outputs/dataset/dataset.csv`, one row per episode.
- Meta columns: `speaker_id, label, sex, age, fold, demo_holdout, source, n_sessions, n_recordings`.
- Feature columns by prefix:
  - `T__`: Tara's features, averaged over recordings.
  - `C__`: Tara's pitch contrasts.
  - `P__`: Sheylle's physiology features.
- `feature_info.csv` gives each feature's source and physiology group.

For a recording-level model, use `final/outputs/features/features_recordings.csv`. It has the same column names as `features_subset1.csv`, plus `session_id`, `fold` and the 4 EGG physiology columns.

**Rules (so the physiology step and the app can trust the results):**
1. **The hold-out stays unseen.** Never train or tune on `fold == 0`. Test on it once at the end.
2. **Group cross-validation by speaker.** CV runs only on `fold != 0`, with `groups=speaker_id`, because a speaker can have two episodes.
3. **Fit everything that learns from data inside each training fold.** This covers within-sex normalisation, imputation and the correlation clustering/feature selection.
4. **Report an age + sex baseline.** The healthy batch includes speakers under 40, and age alone separates healthy speakers from patients.
5. **Run an ablation:** `T__` only, `T__ + C__`, and `T__ + C__ + P__`. This shows what each part adds.

**Outputs needed for step 6 (in `final/outputs/model/`):**
- `shap_per_diagnosis_sex.csv` with columns `diagnosis, sex, feature, mean_abs_shap, rank`. Use mean |TreeSHAP| of the diagnosis's own class, over that diagnosis's speakers of that sex. Rank 1 is the most important feature.
- `ablation_results.csv`: feature set, model, CV UAR (mean, SD), hold-out UAR, recall per class.
- `final_model.joblib`: the model plus everything needed to apply it to a new row (normaliser, feature list, classes). The app uses it.
- `oof_predictions.csv`: out-of-fold predictions with `speaker_id, label`.

## Git

`data/`, raw audio and `inventory_files.csv` (local paths) are ignored. Everything else in
`final/outputs/` is small enough to push. Steps 5 and 6 read from it.
