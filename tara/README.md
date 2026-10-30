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
