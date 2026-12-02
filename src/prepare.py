"""Build clip metadata and propose active segments for every seed clip."""
import numpy as np
import pandas as pd
import librosa

from src.config import (DATASET_DIR, ALL_FOLDERS, SR, FRAME_LENGTH,
                        HOP_LENGTH, OUTPUTS_DIR, ESC50_TARGETS,
                        MARGIN_DB, MIN_EVENT_S, MERGE_GAP_S)

OUTPUTS_DIR.mkdir(exist_ok=True)


def parse_name(fname):
    """ESC-50 name 'fold-source-take-target.wav' -> (fold, source, take, target)."""
    fold, source, take, target = fname.replace(".wav", "").split("-")
    return int(fold), source, take, int(target)


def detect_segments(y):
    """Propose active segments (seconds) using a noise-floor-relative threshold."""
    rms = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH,
                              hop_length=HOP_LENGTH)[0]
    db = 20 * np.log10(rms + 1e-9)

    # Ignore digital silence (zero padding) when estimating the noise floor
    valid = db > -80
    if not valid.any():
        return []
    floor = np.percentile(db[valid], 10)
    active = valid & (db > floor + MARGIN_DB)

    # Frames -> (start, end) intervals in seconds
    fps = SR / HOP_LENGTH
    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start / fps, i / fps])
            start = None
    if start is not None:
        segs.append([start / fps, len(active) / fps])

    # Merge close blobs, then drop very short ones
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < MERGE_GAP_S:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(round(s, 2), round(e, 2)) for s, e in merged
            if e - s >= MIN_EVENT_S]


def main():
    meta, segs = [], []
    for folder in ALL_FOLDERS:
        for f in sorted((DATASET_DIR / folder).glob("*.wav")):
            y, _ = librosa.load(f, sr=SR, mono=True)
            fold, source, take, target = parse_name(f.name)
            proposed = detect_segments(y)
            meta.append(dict(
                folder=folder, file=f.name, fold=fold, source=source,
                take=take, target=target, esc_name=ESC50_TARGETS[target],
                zero_frac=float(np.mean(y == 0)),   # share of digital silence
                peak=float(np.abs(y).max()),
                n_proposed=len(proposed),
            ))
            for s, e in proposed:
                segs.append(dict(folder=folder, file=f.name, start=s, end=e,
                                 reviewed=0))

    meta = pd.DataFrame(meta)
    meta.to_csv(OUTPUTS_DIR / "clips_meta.csv", index=False)
    pd.DataFrame(segs).to_csv(OUTPUTS_DIR / "segments_proposed.csv",
                              index=False)

    print("Clips with zero padding (>10% exact zeros):")
    print(meta.assign(padded=meta.zero_frac > 0.1)
              .groupby("folder").padded.mean().round(2), "\n")
    print("Sources shared by several clips (leakage risk):")
    dup = meta.groupby("source").size()
    print(f"{(dup > 1).sum()} sources have >1 clip\n")
    print("What is inside 'others':")
    print(meta[meta.folder == "others"].esc_name.value_counts().to_string())


if __name__ == "__main__":
    main()