"""
Silence detection on a separated vocal stem (Section 3.2, "Silence detection").

The paper detected silent intervals with the Auto trim/split function of REAPER
(v7.53; hysteresis 0 dB, no minimum length for non-silent clips, no padding).
This script is the re-implementation described there: a silent interval is a
stretch in which the absolute sample value of all channels stays below -20 dBFS
for at least 75 ms. It reproduced all 3,323 split points stored in the REAPER
projects of the 18 songs to within 0.3 ms. Silences at the very start and end of
the file are not counted.

The detected intervals are candidates only: each was auditioned and classified
by ear (Section 3.2, "Break classification"), and data/breaks.csv holds the
result of that manual step.

Input : a vocal stem WAV (e.g. from `demucs --two-stems vocals`; not distributed)
Output: CSV with start_sec, end_sec, duration_ms of each interior silent interval

Usage: python code/preprocessing/03_silence_detection.py vocals.wav [-o out.csv]
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import soundfile as sf

THRESHOLD = 10 ** (-20 / 20)  # -20 dBFS, sample peak
MIN_SILENCE_SEC = 0.075
TOL_SEC = 3e-4


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def detect(path):
    x, sr = sf.read(path, always_2d=True)
    peak = np.abs(x).max(axis=1)
    s, e = runs(peak < THRESHOLD)
    keep = (e - s) >= MIN_SILENCE_SEC * sr
    s, e = s[keep] / sr, e[keep] / sr
    dur = len(peak) / sr
    interior = (s > TOL_SEC) & (e < dur - TOL_SEC)
    s, e = s[interior], e[interior]
    return pd.DataFrame({"start_sec": s.round(4), "end_sec": e.round(4), "duration_ms": ((e - s) * 1000).round(1)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("wav", type=pathlib.Path)
    ap.add_argument("-o", "--out", type=pathlib.Path)
    a = ap.parse_args()
    df = detect(a.wav)
    if a.out:
        df.to_csv(a.out, index=False)
    else:
        print(df.to_csv(index=False), end="")
    print(f"# {len(df)} interior silent intervals", flush=True)


if __name__ == "__main__":
    main()
