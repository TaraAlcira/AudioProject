# Which acoustic features separate one voice disorder from another, and do they match voice physiology?

Audio Processing and Indexing (Leiden University), Shéylle Green and Tara Splint.

We use the Saarbrücken Voice Database (SVD): microphone + electroglottograph (EGG) recordings of
sustained /a/, /i/, /u/ at normal, high, low and gliding pitch, plus one sentence. Five diagnoses plus healthy:
recurrent laryngeal paralysis (Rekurrensparese), laryngitis, hyperfunctional, functional and
psychogenic dysphonia.

## Project structure

```
01_cohort.py       who is in the study, which sessions, folds (fold 0 = hold-out, never trained on)
02_convert.py      SVD zips (.nsp / .egg) -> 50 kHz WAV
03_features.py     features per recording (eGeMAPS, Praat, EGG, physiology, per-task detail)
04_dataset.py      one row per speaker episode -> results/dataset/dataset.csv
05_model.py        ablation of feature blocks + final model, hold-out test, SHAP
06_physiology.py   severity vs type, pairwise separability, physiology scorecard, EGG cycles
lib/               shared code: config.py (all settings), features.py, features_detail.py, models.py,
                   cohort_base.csv (base batch of speakers)
results/           everything the scripts produce (pushed to GitHub)
data/              SVD zips, Metadata.xlsx, WAVs (NOT in git)
```

Feature blocks (column prefixes in `dataset.csv`):

| Block | What it measures |
|---|---|
| **T** voice quality | 88 eGeMAPS + 5 Praat (F0, jitter, shimmer, HNR, CPPS) + 5 EGG, averaged over the speaker's recordings |
| **C** pitch control | how those measures change from normal to high and low pitch on the same vowel |
| **P** physiology | EGG cycle shape (closing speed, periodicity, mic-EGG agreement, cycle irregularity) + consistency across tasks |
| **S** per-task detail | Praat, spectral and EGG measures kept per task instead of averaged |

## How to run

```bash
pip install -r requirements.txt          # ffmpeg must be on PATH for step 2
python 01_cohort.py --raw data/raw --metadata data/raw/Metadata.xlsx
python 02_convert.py
python 03_features.py --test 10          # quick check first
python 03_features.py --workers 8        # skips parts that are already done
python 04_dataset.py
python 05_model.py
python 06_physiology.py
```

Every step reads the previous step's output from `results/`, so you can start at any step.

## Research questions and where they are answered

| Question | Answered by | Main output |
|---|---|---|
| Can the diagnosis be predicted on unseen speakers? | `05_model.py` | `results/model/final/confusion_holdout.png`, hold-out UAR |
| Does each feature block add anything, beyond age and sex? | `05_model.py` | `results/model/ablation*/ablation_plot.png` |
| Which features drive each diagnosis, in women and men? | `05_model.py` | `results/model/final/shap_share_by_physiology_group.png` |
| Do the features measure *how* dysphonic, or *which* disorder? | `06_physiology.py` | `results/physiology/severity_by_diagnosis.png`, `pairwise_auc.png` |
| Do the differences match voice physiology? | `06_physiology.py` | `results/physiology/physiology_scorecard.png`, `egg_mean_cycles.png` |

## Methods in short

- **Cohort:** 775 episodes (speaker × diagnosis), 156 of them in the hold-out. The base batch includes healthy speakers batched by age, plus all patients that pass the inclusion rules.
- **Evaluation:**
  - Speaker-grouped, stratified 5-fold CV, repeated 5 times, on folds 1–4. The hold-out is tested once.
  - UAR (balanced accuracy) is the main metric; chance is 0.167.
  - Every set is compared with an age + sex baseline, because the healthy speakers are younger on average.
- **No leakage:** within-sex normalisation against healthy speakers, the consistency measures and the correlation-based feature reduction (|Spearman| > 0.9) are all fitted inside each training fold.
- **Statistics:** feature sets are compared with the corrected resampled t-test (Nadeau & Bengio 2003) and Holm correction.

## Results so far (LightGBM, before block S)

- **Classification is modest.**
  - The best set (T+P) reaches CV UAR 0.335 and hold-out UAR 0.327, with chance at 0.167.
  - Age + sex alone reach 0.313. No feature set beats age + sex significantly, and no block adds significantly to another.
- **The features mainly measure severity.**
  - On the severity axis, recurrent laryngeal paralysis lies furthest from healthy, then laryngitis.
  - Functional, hyperfunctional and psychogenic dysphonia lie close to healthy.
- **Physiology partly matches:**
  - **Laryngitis:** higher jitter and shimmer and lower HNR, in both sexes, as swollen folds predict.
  - **Paralysis:** lower HNR and CPPS and a smaller pitch range, as an air leak and loss of fold control predict.
  - **EGG contact:** the contact quotient of paralysis is *higher*, not lower. The average EGG cycle shows why: the cycle of a paralysed larynx never fully opens.
  - **Hyperfunctional dysphonia:** the "pressed voice" markers (contact quotient, H1–H2, spectral tilt) are not found, or go the other way.

Rerunning `05_model.py` and `06_physiology.py` updates these numbers.

## Who did what

- **Tara:** first eGeMAPS + LightGBM pipeline, pitch-contrast features, speaker-level model, ablation design and statistics.
- **Shéylle:** cohort selection and folds, conversion and feature extraction (Praat, EGG), physiology features, severity analysis, physiology scorecard.
- **Together:** research question, combined pipeline, report and demo.
