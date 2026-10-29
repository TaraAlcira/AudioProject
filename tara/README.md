# tara / voice-disorder modelling

Modelling and visualisation code for the SVD voice-disorder analysis.
Feature extraction and cohort selection are not here, so these scripts expect
`results/features_subset1.csv` to already exist.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Scripts

| Script | What it does |
|---|---|
| `scripts/speaker_level_model.py` | **Primary result.** Episode-level model with within-speaker pitch contrasts, plus the 15-pair separability matrix. |
| `scripts/train_model.py` | Recording-level baseline, kept for comparison. Also provides the feature-reduction functions the other two import. |
| `scripts/pairwise_separability.py` | Recording-level pairwise matrix and heatmap. |
| `scripts/visualize_features.py` | Exploratory figures: class balance, feature distributions, correlation heatmap, vowel vs sentence. |

Run `speaker_level_model.py` for the headline numbers. It imports from
`train_model.py`, so both need to stay together.

## What the numbers say

Organic pathologies separate well: recurrent laryngeal paralysis against
healthy reaches 0.925 AUC. The three non-organic dysphonias (functional,
hyperfunctional, psychogenic) overlap heavily and only begin to separate
once within-speaker pitch contrasts are added. Functional against
hyperfunctional stays at chance under every representation tried.

Six-class UAR stayed between 0.302 and 0.317 across all configurations,
so the pairwise separability matrix, not the classifier, is the result
that answers the research question.

## Two details that matter for reproducing this

Unit of analysis is the diagnostic episode, not the speaker. Seventeen
speakers appear under two diagnoses from separate recording sessions, and
keying on speaker alone would average a healthy voice together with a
pathological one. Cross-validation still groups by speaker so nobody
spans a train/test split.

Features are z-scored within sex. Semitone pitch range differs
substantially between men and women, so in a mixed-sex cohort that
variance swamps the contrast features. The un-normalised matrix is
written out alongside the primary one so the choice stays auditable.
