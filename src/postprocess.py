# src/postprocess.py
"""Frame probabilities -> list of events (smoothing, hysteresis, gap filling, min duration)."""
import numpy as np
from scipy.ndimage import median_filter, label

from src.config import ANIMALS, LABEL_HOP_S, LOW_RATIO


def mask_to_segments(mask):
    """Boolean frame mask -> list of [start_frame, end_frame) pairs."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return [[s, e] for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def probs_to_events(P, thr, smooth_s, gap_s, min_dur_s,
                    low_ratio=LOW_RATIO, hop=LABEL_HOP_S):
    """P: (n_frames, 5) probabilities. thr: per-class thresholds (array of 5).
    Returns events as dicts with float times (seconds)."""
    w = max(int(round(smooth_s / hop)), 1)
    w += (w % 2 == 0)                                   # odd kernel size
    Ps = median_filter(P, size=(w, 1), mode="nearest") if w > 1 else P

    events = []
    for j, animal in enumerate(ANIMALS):
        gap_j = gap_s[j] if np.ndim(gap_s) else gap_s         
        min_j = min_dur_s[j] if np.ndim(min_dur_s) else min_dur_s
        p, t = Ps[:, j], thr[j]
        labels, _ = label(p >= t * low_ratio)           # hysteresis: low threshold...
        keep = np.unique(labels[p >= t])                # ...regions reaching the high one
        mask = np.isin(labels, keep[keep > 0])

        merged = []
        for s, e in mask_to_segments(mask):
            if merged and (s - merged[-1][1]) * hop <= gap_j:   # gap filling
                merged[-1][1] = e
            else:
                merged.append([s, e])
        for s, e in merged:
            if (e - s) * hop >= min_j:                      # minimum duration
                events.append(dict(event_start=s * hop, event_end=e * hop, animal=animal))
    return sorted(events, key=lambda d: d["event_start"])


def to_json_events(events):
    """Project output format: times as strings, 2 decimals."""
    return [dict(event_start=f"{e['event_start']:.2f}",
                 event_end=f"{e['event_end']:.2f}",
                 animal=e["animal"]) for e in events]