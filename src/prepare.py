# src/prepare.py
"""Build clip metadata and propose active segments with review flags."""
import numpy as np
import pandas as pd
import librosa
from scipy import signal, ndimage

from src.config import (DATASET_DIR, ALL_FOLDERS, ANIMALS, SR, FRAME_LENGTH,
                        HOP_LENGTH, OUTPUTS_DIR, ESC50_TARGETS, HP_CUTOFF_HZ,
                        SMOOTH_FRAMES, FLOOR_PCT, HIGH_DB, LOW_DB,
                        MIN_EVENT_S, MERGE_GAP_S, SNAP_END_S,
                        MAX_ACTIVE_FRAC, MAX_EVENT_S, MIN_CONTRAST_DB)

OUTPUTS_DIR.mkdir(exist_ok=True)
HP_SOS = signal.butter(4, HP_CUTOFF_HZ, btype="highpass", fs=SR, output="sos")


def parse_name(fname):
    """ESC-50 name 'fold-source-take-target.wav' -> (fold, source, take, target)."""
    fold, source, take, target = fname.replace(".wav", "").split("-")
    return int(fold), source, take, int(target)


def to_intervals(mask, fps):
    """Boolean frame mask -> list of [start_s, end_s]."""
    diff = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    return [[s / fps, e / fps] for s, e in zip(starts, ends)]


def hysteresis(db, low, high):
    """Keep connected regions above `low` that reach `high` at least once."""
    labels, _ = ndimage.label(db > low)
    keep = np.unique(labels[db > high])
    return np.isin(labels, keep[keep > 0])


def trailing_silence_start(y, eps=1e-4):
    """Time (s) where trailing digital silence starts, or None if no padding."""
    nz = np.flatnonzero(np.abs(y) > eps)
    if len(nz) == 0:
        return None
    end = nz[-1] + 1
    return end / SR if (len(y) - end) / SR > 0.1 else None


def detect_segments(y):
    """Return (segments in seconds, info dict used for review flags)."""
    pad_start = trailing_silence_start(y)
    content_s = pad_start if pad_start else len(y) / SR

    yf = signal.sosfilt(HP_SOS, y)
    rms = librosa.feature.rms(y=yf, frame_length=FRAME_LENGTH,
                              hop_length=HOP_LENGTH)[0]
    db = 20 * np.log10(rms + 1e-9)
    valid = db > -80                      # ignore digital silence
    if valid.sum() < 10:
        return [], dict(contrast=0.0, active_frac=0.0)

    db = ndimage.median_filter(db, size=SMOOTH_FRAMES)
    floor = np.percentile(db[valid], FLOOR_PCT)
    contrast = np.percentile(db[valid], 95) - floor
    active = hysteresis(db, floor + LOW_DB, floor + HIGH_DB) & valid

    segs = to_intervals(active, SR / HOP_LENGTH)

    # Merge close blobs, then drop very short ones
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < MERGE_GAP_S:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = [[s, e] for s, e in merged if e - s >= MIN_EVENT_S]

    # If padding follows shortly after the last event, the event ends there
    if pad_start and merged and 0 < pad_start - merged[-1][1] < SNAP_END_S:
        merged[-1][1] = pad_start

    active_frac = sum(e - s for s, e in merged) / max(content_s, 1e-6)
    out = [(round(s, 2), round(e, 2)) for s, e in merged]
    return out, dict(contrast=contrast, active_frac=active_frac)


def make_flags(segs, info):
    flags = []
    if not segs:
        flags.append("no_segment")
    if info["active_frac"] > MAX_ACTIVE_FRAC:
        flags.append("mostly_active")
    if any(e - s > MAX_EVENT_S for s, e in segs):
        flags.append("long_event")
    if info["contrast"] < MIN_CONTRAST_DB:
        flags.append("low_contrast")
    return "|".join(flags)


def main():
    meta, rows = [], []
    for folder in ALL_FOLDERS:
        for f in sorted((DATASET_DIR / folder).glob("*.wav")):
            y, _ = librosa.load(f, sr=SR, mono=True)
            fold, source, take, target = parse_name(f.name)

            segs, flags = [], ""
            if folder in ANIMALS:          # 'others' is background: no segments
                segs, info = detect_segments(y)
                flags = make_flags(segs, info)

            meta.append(dict(folder=folder, file=f.name, fold=fold,
                source=source, take=take, target=target,
                esc_name=ESC50_TARGETS[target],
                zero_frac=float(np.mean(y == 0)),
                peak=float(np.abs(y).max()),
                n_segments=len(segs), review_flags=flags))
            rows += [dict(folder=folder, file=f.name, start=s, end=e)
                for s, e in segs]

    meta = pd.DataFrame(meta)
    meta.to_csv(OUTPUTS_DIR / "clips_meta.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUTS_DIR / "segments_auto.csv", index=False)

    animals = meta[meta.folder.isin(ANIMALS)]
    print("Clips flagged per class (to review):")
    print(animals.assign(flagged=animals["review_flags"].ne(""))
                 .groupby("folder").flagged.agg(["sum", "count"]), "\n")
    print("Flag counts:")
    print(animals["review_flags"].str.split("|").explode()
                 .replace("", np.nan).value_counts().to_string())

if __name__ == "__main__":
    main()
