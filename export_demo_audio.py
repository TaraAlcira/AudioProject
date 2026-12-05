"""
Copy only the audio the demo needs into demo_wav/, so the demo runs from a fresh clone of the
repository without the full Saarbrücken Voice Database:
  * every hold-out speaker (fold 0), all six classes  (the speakers you explore)
  * every healthy speaker                              (the matched healthy voice and the examples)
and only the sustained /a/, /i/, /u/ at normal pitch and the sentence.

The audio is resampled to 16 kHz to keep the repository small. This changes nothing the demo shows:
the explorer's features come from results/, the spectrograms show 0-4 kHz, and recordings made in
"Try your own voice" are analysed as recorded.

Layout: demo_wav/<session_id>/<session_id>-<task>.wav  (same as data/wav/)

Usage (once, by whoever has the full database in data/wav/):
    python export_demo_audio.py
    git add demo_wav && git commit -m "Add demo audio" && git push
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly

from lib.config import DATA, DEMO_WAV, OUT

TASKS = ["a_n", "i_n", "u_n", "phrase"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEMO_WAV), help="output folder (default: demo_wav/)")
    ap.add_argument("--sr", type=int, default=16000, help="sample rate in Hz (0 = keep the original 50 kHz)")
    args = ap.parse_args()

    ds = pd.read_csv(OUT / "dataset" / "dataset.csv", usecols=["speaker_id", "label", "fold"])
    sessions = pd.read_csv(OUT / "cohort" / "sessions.csv")
    wanted = pd.concat([ds[ds.fold == 0], ds[ds.label == "healthy"]]).drop_duplicates(["speaker_id", "label"])
    sess = sessions.merge(wanted[["speaker_id", "label"]], on=["speaker_id", "label"])

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    copied, missing = 0, []
    for sid in sess.session_id.unique():
        for task in TASKS:
            src = DATA / "wav" / str(sid) / f"{sid}-{task}.wav"
            if not src.exists():
                missing.append(str(src))
                continue
            dst = out / str(sid) / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            sr, x = wavfile.read(src)
            if args.sr and sr != args.sr:
                g = np.gcd(sr, args.sr)
                y = resample_poly(x.astype(float), args.sr // g, sr // g)
                wavfile.write(dst, args.sr, np.clip(y, -32768, 32767).astype(np.int16))
            else:
                shutil.copy2(src, dst)
            copied += 1

    if not copied:
        raise SystemExit(f"No WAVs found in {DATA / 'wav'}: run 02_convert.py first.")
    size = sum(f.stat().st_size for f in out.rglob("*.wav")) / 1e6
    hold = ds[ds.fold == 0]
    print(f"Hold-out episodes: {len(hold)} ({hold.label.value_counts().to_dict()})")
    print(f"Healthy episodes: {(ds.label == 'healthy').sum()}")
    print(f"Sessions: {sess.session_id.nunique()} | WAV files: {copied} | missing: {len(missing)} | {size:.0f} MB")
    if missing:
        print("First missing files:", *missing[:5], sep="\n  ")
    print(f"Folder: {out}\nNext:  git add demo_wav && git commit -m 'Add demo audio' && git push")


if __name__ == "__main__":
    main()
