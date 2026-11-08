# combined pipeline

## Pipeline

| Step | Script | Output (`final/outputs/`) |
|---|---|---|
| 1 | `01_cohort.py` | `cohort/episodes.csv`, `cohort/sessions.csv`, availability + summary |
| 2 | `02_convert.py` | WAVs in `data/wav/<session>/` (not pushed) |
| 3 | `03_extract_features.py` | `features/features_recordings.csv` (Tara's format, one row per recording), `features/egg_cycles.csv` |
| 4 | `04_build_dataset.py` |  `dataset/dataset.csv`, `dataset/feature_info.csv`, `dataset/egg_mean_cycles.csv` |
| 5 | `05_model.py` |  model, CV + hold-out results, SHAP (see contract below) |
| 6 | `06_physiology.py` |  physiology scorecard, EGG cycle figure, consistency |
| 7 | app | demo on hold-out speakers |
| 8 | report | The Final report |

## Git

`data/`, raw audio and `inventory_files.csv` (local paths) are ignored. Everything else in
`final/outputs/` is small enough to push. Steps 5 and 6 read from it.
