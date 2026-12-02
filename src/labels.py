"""Conversion between event lists and frame-level multi-label matrices."""
import numpy as np

from src.config import ANIMALS, LABEL_HOP_S


def events_to_matrix(events, dur, hop=LABEL_HOP_S):
    """Events (dicts with event_start, event_end, animal) -> (n_frames, 5) 0/1 matrix.
    A frame is active if its center falls inside an event."""
    n = int(np.ceil(dur / hop))
    centers = (np.arange(n) + 0.5) * hop
    M = np.zeros((n, len(ANIMALS)), dtype=np.uint8)
    for ev in events:
        j = ANIMALS.index(ev["animal"])
        s, e = float(ev["event_start"]), float(ev["event_end"])
        M[(centers >= s) & (centers < e), j] = 1
    return M