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
05_model.py        ablation of feature blocks, vowels vs sentence, final model, hold-out test, SHAP
06_physiology.py   severity vs type, pairwise separability, physiology scorecard, EGG cycles
07_app.py          demo: pick an unseen speaker, listen, see the prediction and why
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
python 05_model.py --set "T+C+P"
python 06_physiology.py
python 07_app.py                         # opens the demo at http://127.0.0.1:7860
```

Every step reads the previous step's output from `results/`, so you can start at any step.

## Research questions and where they are answered

| Question | Answered by | Main output |
|---|---|---|
| Can the diagnosis be predicted on unseen speakers? | `05_model.py` | `results/model/final/confusion_holdout.png`, hold-out UAR |
| Does each feature block add anything, beyond age and sex? | `05_model.py` | `results/model/ablation*/ablation_plot.png` |
| Which features drive each diagnosis, in women and men? | `05_model.py` | `results/model/final/shap_share_by_physiology_group.png` |
| Do the sustained vowels or the sentence carry the information? | `05_model.py` | `results/model/tasks/task_comparison.png` |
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

## Results

Final model: T+C+P (voice quality + pitch control + physiology), LightGBM. No feature set was
significantly better than another, so the set was chosen to answer the physiology question.

- **Classification on unseen speakers is modest.**
  - Hold-out UAR is 0.318 (95% CI 0.26–0.38); chance is 0.167. CV UAR of all real feature sets is 0.32–0.34.
  - Age + sex alone reach 0.313. Per-task detail (S) adds nothing on top of the averaged features.
  - Recall: healthy 0.64, recurrent laryngeal paralysis 0.64, hyperfunctional 0.40, laryngitis 0.19, functional 0.05, psychogenic 0.
- **Organic disorders separate well, functional ones do not** (pairwise AUC, voice features vs age + sex only):

  | Pair | Voice features | Age + sex |
  |---|---|---|
  | Healthy vs paralysis | 0.92 | 0.76 |
  | Healthy vs laryngitis | 0.83 | 0.61 |
  | Paralysis vs hyperfunctional | 0.82 | 0.67 |
  | Functional vs psychogenic vs hyperfunctional | 0.58–0.63 | 0.62–0.65 |

  The organic separations remain after removing the severity axis.
- **Laryngitis matches physiology:** jitter and shimmer are up, and HNR and sentence CPP are down, in both sexes and with both extraction methods. HNR and shimmer are among the model's top features.
- **Recurrent laryngeal paralysis shows the air-leak signature:** CPPS and HNR are much lower (d ≈ −1 to −1.5) and the pitch range is smaller. EGG cycle irregularity and EGG periodicity are its top model features.
- **Recurrent laryngeal paralysis does not look breathy:** H1–H2 and spectral tilt are unchanged.
- **The EGG contact quotient is higher in paralysis, not lower.** The average EGG cycle never fully opens, which is either compensation by the healthy fold or an artefact of a relative EGG measure.
- **Hyperfunctional dysphonia shows no "pressed voice" signature.** In men, the contact quotient and spectral tilt even go the opposite way.
- **Functional and psychogenic dysphonia** differ little from healthy. The model uses inconsistency across tasks for psychogenic dysphonia, but the group difference is not significant.
- **Vowels vs sentence:** any single recording gives CV UAR 0.25–0.28; one /a/ at normal pitch equals the sentence
  (0.274 vs 0.281). The five sustained vowels together reach 0.318, a trend over the sentence (+0.037, p = 0.05,
  not significant after Holm correction), and adding the sentence and glide adds nothing (+0.002).

Limitations: small hold-out classes (9 psychogenic speakers); severity is removed as one linear axis only;
the EGG contact quotient is relative to each cycle's amplitude.

## Who did what

- **Tara:** first eGeMAPS + LightGBM pipeline, pitch-contrast features, speaker-level model, ablation design and statistics.
- **Shéylle:** cohort selection and folds, conversion and feature extraction (Praat, EGG), physiology features, severity analysis, physiology scorecard.
- **Together:** research question, combined pipeline, report and demo.
