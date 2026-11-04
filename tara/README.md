# tara / voice-disorder analysis

Which acoustic features separate one voice-disorder diagnosis from another,
split by sex, and do they match what voice physiology predicts? Five
pathologies plus healthy controls from the Saarbrücken Voice Database (SVD).

Everything here is self-contained: the extracted feature data is included,
so nothing needs downloading from SVD unless you want to rebuild it.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Start here

```bash
python scripts/speaker_level_model.py
```

That is the primary model. It reads `results/features_subset1.csv` and
reproduces the headline numbers below.

## Which dataset is which

**This matters, it caused confusion once already.**

| File | Rows | What it is |
|---|---|---|
| `results/features_subset1.csv` | 9,619 | **Primary.** 5 EGG features. All reported numbers come from this. |
| `results/features_subset1_egg.csv` | 9,605 | Variant with 14 EGG features, from the EGG-enrichment experiment. |

The scripts default to the primary file. The enriched variant is kept only
because its results are reported as a negative finding. Running the model on
it gives slightly different numbers (hyperfunctional vs psychogenic 0.574
rather than 0.601), which is the finding, not a bug.

## Layout

```
src/                 config, cohort selection, SVD download, feature extraction
scripts/             the pipeline, in run order below
scripts/archive/     superseded experiments, kept for the record
experiments/         the exploratory work behind the report's claims
results/             feature data, model outputs, figures
```

## Run order, if rebuilding from scratch

Steps 1 to 3 need the raw SVD audio and an external drive, and take about
35 minutes. Skip them unless you want to rebuild the feature data.

| Step | Command | Output |
|---|---|---|
| 1 | `python scripts/list_pathologies.py` | checks `config.PATHOLOGIES` against the database |
| 2 | `python -m src.cohort_counts` | speakers per diagnosis and sex |
| 3 | `python scripts/download_subset1.py` | `results/features_subset1.csv` |
| 4 | `python scripts/speaker_level_model.py` | **primary**: 15-pair separability matrix |
| 5 | `python scripts/train_model.py` | recording-level model, for comparison |
| 6 | `python scripts/pairwise_separability.py` | recording-level pairwise matrix |
| 7 | `python scripts/visualize_features.py` | exploratory figures |

Downloads must target an external drive:

```bash
export SVD_CACHE_DIR_OVERRIDE=/Volumes/YOUR-DRIVE/svd_cache
```

`assert_safe_to_download()` refuses to run without it, so nothing can
accidentally fill up the laptop disk.

## Results

Organic pathologies separate well. The three non-organic dysphonias
(functional, hyperfunctional, psychogenic) form one overlapping cluster and
only begin to separate under within-speaker pitch contrasts. Functional
against hyperfunctional stays at chance under every representation tried.

Three experiments, two of them nulls:

| Experiment | Effect on pairwise AUC |
|---|---|
| More recording types (4 → 13) | median −0.002 |
| Within-speaker pitch contrasts | hardest pairs +0.054, +0.101 |
| Richer EGG features (14 vs 5) | median −0.001 |

Six-class UAR stayed between 0.302 and 0.317 across every configuration, so
the pairwise separability matrix rather than the classifier is the result
that answers the research question.

## Two details needed to reproduce this

**Unit of analysis is the diagnostic episode, not the speaker.** Seventeen
speakers appear under two diagnoses from separate recording sessions. Keying
on speaker alone averages a healthy voice together with a pathological one.
Cross-validation still groups by speaker so nobody spans a train/test split.

**Features are z-scored within sex.** Semitone pitch range differs
substantially between men and women, so in a mixed-sex cohort that variance
swamps the contrast features. The un-normalised matrix is written out
alongside the primary one so the choice stays auditable.

## Key decisions

- Spasmodic dysphonia excluded: too few speakers for per-sex analysis.
- Multi-diagnosis speakers dropped (`SINGLE_DIAGNOSIS_ONLY`).
- Healthy controls age and sex matched. The healthy pool skews young while
  every pathology skews 40 to 70, and `egg_cq_stddev` correlates with age at
  r ≈ 0.44, so an age-blind sample would separate partly on age.
- `N_HEALTHY = 200`, near recording-count parity with the largest class.
- All 13 recordings per session: /a/ /i/ /u/ at four pitch conditions plus
  the sentence. "iau" excluded, not a steady-state segment.

## Open questions

- Do functional and psychogenic dysphonia differ acoustically at all, or is
  the distinction clinical? They sit at chance under every representation.
- Psychogenic dysphonia has 47 speakers, 13 of them men, so the per-sex
  analysis is underpowered for the non-organic classes.
- Class balance was tested and is not the explanation, see
  `experiments/merge_test_results.json`. Undersampling lifts the two weak
  classes to roughly chance level (0.17 against a 0.167 baseline), meaning it
  changes the model's willingness to predict them rather than its ability to
  recognise them. That test undersamples, which also halves the training
  data, so oversampling or SMOTE would be a cleaner confirmation.
