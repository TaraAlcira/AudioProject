# sheylle / voice-disorder features & physiology

Cohort selection, feature extraction (microphone + EGG) and the physiology analyses
for the SVD voice-disorder project. Starts from the raw SVD zips and `Metadata.xlsx`
(not in the repo, download from the SVD site) and writes everything to `outputs/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

ffmpeg must be on the PATH (step 2 converts `.nsp`/`.egg` to WAV).

## Scripts

| Script | What it does |
|---|---|
| `src/01_inventory.py` | Lists every file in the zips and matches each session to `Metadata.xlsx`. Picks one clean session per adult speaker and assigns speaker-level folds stratified by diagnosis × sex. **Fold 0 is the demo hold-out.** |
| `src/02_extract_convert.py` | Converts the selected tasks (`a/i/u` normal, high, low, glide + `phrase`) from `.nsp`/`.egg` to 50 kHz WAV. |
| `src/03_extract_features.py` | One row per speaker, ~240 features: Praat (jitter, shimmer, HNR, CPPS, voice breaks, formants), spectral (alpha ratio, L/H ratio, H1–H2, voiced-only CPP) and EGG (contact quotient, closing rise, EGG jitter, mic–EGG agreement). Uses `src/features_lib.py`. |
| `src/04_model.py` | Classifier per task and per feature set (logistic regression, random forest). Normalises each feature against healthy speakers of the same sex and uses age-matched healthy speakers (40+). Reports CV and hold-out UAR, an age + sex baseline, confusion matrices and pairwise separability. Saves the model and the healthy reference ranges for the app. |
| `src/05_analysis.py` | **Severity vs type.** Severity score (PC1) per diagnosis; classification with full features, severity only and severity removed (5×5 repeated CV); pairwise matrix before vs after removing severity; per-sex effect-size and SHAP heatmaps. |
| `src/06_physiology.py` | **Does it match physiology?** Scorecard of physiology predictions vs measured effect sizes, per sex; average EGG cycle per diagnosis; consistency across tasks. |

## Run order

```bash
python src/01_inventory.py --raw <folder with SVD zips> --out outputs
python src/02_extract_convert.py --out outputs --wav data/wav --tasks a_n a_h a_l a_lhl i_n u_n phrase
python src/03_extract_features.py --out outputs --wav data/wav
python src/04_model.py --out outputs
python src/05_analysis.py --out outputs
python src/06_physiology.py --out outputs --wav data/wav
```

## Key outputs

| File | Used for |
|---|---|
| `outputs/speakers_clean.csv` | Shared cohort: speakers, labels, folds, demo hold-out |
| `outputs/features.csv` | Speaker-level feature table (input for the merged dataset) |
| `outputs/model/results.csv` | UAR per task / feature set, vowels vs sentence |
| `outputs/model/healthy_reference.csv` | Healthy ranges per sex for the app's comparison panel |
| `outputs/analysis/` | Severity vs type results and per-sex heatmaps |
| `outputs/physiology/` | Physiology scorecard, average EGG cycles, task consistency |