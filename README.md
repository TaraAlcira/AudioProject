# FOLDS: which acoustic features separate one voice disorder from another, and do they match voice physiology?

Audio Processing and Indexing (Leiden University), Shéylle Green and Tara Splint.
FOLDS = Feature-based Observation of Laryngeal Disorder Signatures.

We use the Saarbrücken Voice Database (SVD): microphone + electroglottograph (EGG) recordings of
sustained /a/, /i/, /u/ at normal, high, low and gliding pitch, plus one sentence. Five diagnoses plus healthy:
recurrent laryngeal paralysis (Rekurrensparese), laryngitis, hyperfunctional, functional and
psychogenic dysphonia.

**Just want to see the demo?** Go to [Run the demo](#run-the-demo-about-10-minutes-the-first-time).

## Run the demo (about 10 minutes the first time)

The repository contains everything the demo needs: the trained model (`results/`), the pictures (`assets/`)
and the voice recordings it plays (`demo_wav/`, 1,316 short WAV files of the 156 unseen speakers and all
healthy speakers). You do **not** need the Saarbrücken Voice Database or the `data/` folder.

### Step 1: get the code with the recordings

Either with Git (recommended, the recordings come with it):

```
git clone <repository URL>
cd AudioProject
```

or on GitHub: green **Code** button → **Download ZIP**, unzip it and open a terminal in the unzipped folder
(Windows: open the folder in File Explorer, type `powershell` in the address bar and press Enter).

Check that the recordings are there: the folder `demo_wav` should contain 329 numbered folders.

### Step 2: start the demo

**Easiest: double-click the start script** in the project folder:

| Windows | Mac / Linux |
|---|---|
| `run_demo.bat` | `run_demo.sh` (in a terminal: `bash run_demo.sh`) |

The first time it creates a private Python environment (`.venv`) and installs the packages (a few minutes);
after that it starts straight away.

**Or by hand**, in a terminal in the project folder:

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python 07_app.py
```

Mac / Linux:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python 07_app.py
```

Next time only the last line is needed.

### Step 3: open it

Wait until the terminal prints

```
Running on local URL:  http://127.0.0.1:7860
```

(about a minute: the quick vowel models train at start-up), then open **http://127.0.0.1:7860** in your browser.
Keep the terminal open while you use the demo; close it or press `Ctrl+C` to stop.

### Step 4: use it

1. **Explore an unseen speaker:** in the dark *Try it* band, click a diagnosis (Paralysis, Laryngitis, …).
   The page fills with that speaker: the disorder, the model's prediction, their vowel and sentence next to a
   matched healthy voice (press ▶ to listen), the EGG vocal-fold cycle, how far they are from healthy, and
   why the model decided. *Or choose any unseen speaker yourself* opens all 156.
2. **Try your own voice:** scroll to *Try your own voice*.
   1. Choose a vowel (/a/ works best), your sex and your age.
   2. Press ▶ on the example to hear what to do.
   3. Under *Your recording* press the microphone button, **allow microphone access** when the browser asks,
      hold the vowel steadily for about 3 seconds, and press stop.
   4. Press **Analyse my voice**. You get *within the healthy range*, *borderline* or *signs of a voice
      disorder*, a table of your measures next to healthy speakers of your sex and age, and your spectrogram
      next to a healthy one. You can also upload a WAV/MP3 file instead of recording.

   Record in a quiet room, about 20 cm from the microphone, at a normal pitch and loudness.

### Showing it to others

| Start it with | Who can open it |
|---|---|
| `python 07_app.py` | only this computer |
| `python 07_app.py --share` | anyone, via the printed `https://….gradio.live` link, for up to 72 hours while this computer keeps running the app (microphone works too) |
| `python 07_app.py --host 0.0.0.0` | other devices on the same Wi-Fi, at `http://<this computer's IP>:7860` (no microphone: browsers only allow it on `localhost` or `https`) |

(With the start script: `run_demo.bat --share` or `bash run_demo.sh --share`.)

### If something goes wrong

| What you see | What to do |
|---|---|
| `python` is not recognised | install Python with "Add to PATH" ticked, then open a new terminal (on Windows `py` also works) |
| `No final model at results/model/final/...` | the model is missing: `git pull` (or download the ZIP again) |
| "recording not found" under a spectrogram, no ▶ audio | `demo_wav/` is missing or empty: `git pull`, or download the ZIP again |
| `Gradio is not installed` | run the install line of step 2 again |
| *Could not analyse the recording* | `.\.venv\Scripts\python -m pip install opensmile praat-parselmouth` (Mac: `.venv/bin/python -m pip ...`) |
| The microphone button does nothing | allow the microphone for 127.0.0.1 in the browser's site settings (lock icon next to the address) |
| `address already in use` / port 7860 busy | the demo is already running in another terminal; or start with `--port 7861` |
| A healthy voice comes out *borderline* | look at the measures table: low HNR or CPPS means background noise; record closer, in a quieter room |

## Project structure

```
01_cohort.py            who is in the study, which sessions, folds (fold 0 = hold-out, never trained on)
02_convert.py           SVD zips (.nsp / .egg) -> 50 kHz 16-bit WAV
03_features.py          features per recording (eGeMAPS, Praat, EGG, physiology, per-task detail)
04_dataset.py           one row per speaker episode -> results/dataset/dataset.csv
05_model.py             ablation of feature blocks, vowels vs sentence, final model, hold-out test, SHAP
06_physiology.py        severity vs type, pairwise separability, physiology scorecard, EGG cycles
run_demo.bat / .sh      start the demo (creates .venv and installs packages the first time)
07_app.py               FOLDS demo (Gradio): landing page, explore unseen speakers, record your own /a/, /i/ or /u/
export_demo_audio.py    copies the audio the demo needs into demo_wav/ (hold-out + healthy, /a/ /i/ /u/, sentence)
lib/                    shared code:
                          config.py (all settings), features.py, features_detail.py, models.py,
                          quick_vowel.py (the demo's one-vowel models), larynx_art.py (vocal-fold drawings),
                          cohort_base.csv (base batch of speakers)
assets/                 demo images: hero.png, folds/*.png (drawn by python lib/larynx_art.py)
results/                everything the scripts produce (pushed to GitHub)
demo_wav/               small 16 kHz audio copy so the demo runs from a fresh clone (pushed to GitHub)
data/                   SVD zips, Metadata.xlsx, WAVs (NOT in git)
```

Feature blocks (column prefixes in `dataset.csv`):

| Block | What it measures |
|---|---|
| **T** voice quality | 88 eGeMAPS + 5 Praat (F0, jitter, shimmer, HNR, CPPS) + 4 EGG (mean and SD of contact quotient, EGG F0, period variation), averaged over the speaker's recordings (97 features) |
| **C** pitch control | how those measures change from normal to high and low pitch on the same vowel (51) |
| **P** physiology | EGG cycle shape (closing speed, cycle irregularity, EGG periodicity, mic–EGG agreement) + consistency across tasks (7) |
| **S** per-task detail | Praat, spectral and EGG measures kept per task instead of averaged (198) |

## Run the full pipeline (only with the database)

```bash
pip install -r requirements.txt          # ffmpeg must be on PATH for step 2
python 01_cohort.py --raw data/raw --metadata data/raw/Metadata.xlsx
python 02_convert.py
python 03_features.py --test 10          # quick check first
python 03_features.py --workers 8        # skips parts that are already done
python 04_dataset.py
python 05_model.py --set "T+C+P"
python 06_physiology.py
python export_demo_audio.py              # refresh demo_wav/ for the demo, then commit it
python 07_app.py
```

Every step reads the previous step's output from `results/`, so you can start at any step. The demo uses
`data/wav/` when it exists and `demo_wav/` otherwise.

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

- **Cohort:** 775 episodes (speaker × diagnosis) from 758 speakers, 156 episodes in the hold-out. Healthy speakers are batched by age (30 under 30, 65 aged 30–39, 100 aged 40+), plus all patients that pass the inclusion rules.
- **Evaluation:**
  - Speaker-grouped, stratified 5-fold CV, repeated 5 times, on folds 1–4 (25 splits). The hold-out is tested once.
  - UAR (balanced accuracy) is the main metric; chance is 0.167.
  - Every set is compared with an age + sex baseline, because the healthy speakers are younger on average.
- **No leakage:** within-sex normalisation against healthy speakers, the consistency measures and the correlation-based feature reduction (|Spearman| > 0.9) are all fitted inside each training fold.
- **Statistics:** feature sets are compared with the corrected resampled t-test (Nadeau & Bengio 2003) and Holm correction.

## Results

Final model: T+C+P (voice quality + pitch control + physiology), LightGBM. No feature set was significantly
better than another (best: T+S, CV UAR 0.340), so T+C+P was chosen for interpretability: it is the smallest set
that contains block P, needed to test whether the model uses the physiology features.

- **Classification on unseen speakers is modest.**
  - Hold-out UAR is 0.318 (95% CI 0.26–0.38); chance is 0.167. CV UAR of all acoustic feature sets is 0.32–0.34.
  - Age + sex alone reach 0.313, and no feature set beats this significantly. The two succeed on different classes.
  - Hold-out recall: healthy 0.64, recurrent laryngeal paralysis 0.64, hyperfunctional 0.40, laryngitis 0.19, functional 0.05, psychogenic 0.
- **Organic disorders separate from healthy voices, functional ones do not** (pairwise AUC, binary LightGBM on
  T+C+P vs an age + sex baseline; the baseline is logistic regression, as in the six-class comparison, because
  LightGBM is clearly weaker on two features):

  | Pair | Voice features | Age + sex | Gain |
  |---|---|---|---|
  | Healthy vs paralysis | 0.92 | 0.80 | +0.11 |
  | Healthy vs laryngitis | 0.83 | 0.64 | +0.19 |
  | Laryngitis vs functional | 0.71 | 0.57 | +0.14 |
  | Paralysis vs functional | 0.77 | 0.64 | +0.13 |
  | Paralysis vs hyperfunctional | 0.82 | 0.75 | +0.07 |
  | Paralysis vs laryngitis | 0.72 | 0.72 | 0.00 |
  | Healthy vs functional / psychogenic | 0.70 / 0.74 | 0.68 / 0.78 | +0.02 / −0.04 |
  | Pairs among functional, psychogenic, hyperfunctional | 0.58–0.63 | 0.53–0.72 | none |

  Paralysis and laryngitis separate from healthy speakers and from functional dysphonia well beyond age and sex,
  but not from each other. The separations remain after removing the severity axis (largest change 0.07).
  All 15 pairs: `results/physiology/pairwise_auc.csv`.
- **Laryngitis matches physiology:** jitter and shimmer are up, and HNR and sentence CPP are down, in both sexes. HNR and shimmer are among the model's top features.
- **Recurrent laryngeal paralysis shows the air-leak signature:** CPPS and HNR are much lower (d ≈ −1 to −1.5) and the pitch range is smaller. EGG cycle irregularity and EGG periodicity are its top model features.
- **Recurrent laryngeal paralysis does not look breathy:** H1–H2 and the Hammarberg index are unchanged.
- **The EGG contact quotient is higher in paralysis, not lower.** The average EGG cycle does not return to the healthy baseline during the open phase, which points to compensation or to an artefact of a threshold-based CQ.
- **Hyperfunctional dysphonia shows no "pressed voice" signature.** In men, the contact quotient and spectral tilt even go the opposite way.
- **Functional and psychogenic dysphonia** differ little from healthy. The model uses inconsistency across tasks for psychogenic dysphonia, but the group difference is not significant.
- **Vowels vs sentence:** any single recording gives CV UAR 0.25–0.28; one /a/ at normal pitch equals the sentence
  (0.274 vs 0.281). The five sustained vowels together reach 0.318, a trend over the sentence (+0.037, p = 0.05,
  not significant after Holm correction), and adding the sentence and glide adds nothing (+0.002).
- **Physiology scorecard:** 23 of 76 tests (38 predictions × sex) found, 12 opposite; laryngitis 15 of 18 found.

Limitations: one database of German speakers; small hold-out classes (9 psychogenic, 22 functional); severity is
removed as one linear axis only; the EGG contact quotient uses a fixed 25% threshold relative to each cycle.

## Demo: "Try your own voice"

The visitor chooses a vowel (/a/, /i/ or /u/), sex and age, listens to a typical healthy example, records
3 seconds (or uploads a file) and gets: *within the healthy range*, *borderline* or *signs of a voice disorder*;
a table of their CPPS, HNR, jitter, shimmer, pitch variation and F0 next to the 90% range of healthy speakers
of the same sex and age (±10 years); the same as a plot; and a spectrogram next to the healthy example.

The main model needs 13 microphone + EGG recordings, so `lib/quick_vowel.py` trains one small model per vowel
at start-up (folds 1–4). It is built to survive a laptop or phone microphone:

- **Microphone-robust features only (15):** Praat CPPS, HNR, jitter, shimmer and F0, plus the eGeMAPS
  jitter, shimmer and HNR, pitch and loudness *variation* and H1–H2 / H1–A3. Absolute loudness, sound level,
  MFCCs, spectral slopes and formant amplitudes are left out: another microphone shifts them, which made
  healthy visitors look disordered.
- **Age and sex as inputs**, features normalised within sex against healthy speakers; logistic regression.
- **Threshold set on healthy speakers:** borderline above the 85th percentile of healthy speakers'
  out-of-fold scores, flagged above the 95th. The result is shown as that percentile, not as an
  overconfident probability.
- **Browser audio processing off:** noise suppression, automatic gain and echo cancellation would change
  the noise and perturbation measures, so the page asks the browser for unprocessed microphone audio.

On the 156 hold-out speakers (age + sex alone: AUC 0.75):

| Vowel | AUC | Healthy called healthy | Disorders flagged (borderline or above) |
|---|---|---|---|
| /a/ | 0.84 | 94% | 54% |
| /u/ | 0.78 | 91% | 47% |
| /i/ | 0.77 | 85% | 46% |

It is a demonstration, not a medical test: background noise, a cold or a tired voice also raise the score.

## Who did what

- **Tara:** first eGeMAPS + LightGBM pipeline, pitch-contrast features, speaker-level model, ablation design and statistics.
- **Shéylle:** cohort selection and folds, conversion and feature extraction (Praat, EGG), physiology features, severity analysis, physiology scorecard.
- **Together:** research question, combined pipeline, report and demo.