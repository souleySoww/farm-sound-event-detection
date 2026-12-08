"""Load synthetic scenes as (features, frame labels), with a disk cache."""
import json
import numpy as np
import soundfile as sf
from tqdm import tqdm
from src.features_dl import logmel
from src.config import SYNTH_DIR, LABEL_HOP_S, SR
from src.features import scene_features
from src.labels import events_to_matrix


def _save_cache(path, X, Y):
    """Store ragged per-scene arrays as one concatenated array + lengths
    (no pickle needed)."""
    lengths = np.array([len(x) for x in X])
    np.savez(path, X=np.vstack(X), Y=np.vstack(Y), lengths=lengths)


def _load_cache(path):
    z = np.load(path)
    idx = np.cumsum(z["lengths"])[:-1]
    return list(np.split(z["X"], idx)), list(np.split(z["Y"], idx))


def load_split(split, feature_fn=scene_features, cache_key="classic"):
    """Return X list, Y list (one entry per scene). Cached in data_synth/."""
    cache = SYNTH_DIR / f"cache_{cache_key}_{split}.npz"
    if cache.exists():
        return _load_cache(cache)

    X, Y = [], []
    for wav in tqdm(sorted((SYNTH_DIR / split).glob("*.wav")), desc=f"features {split}"):
        y, sr = sf.read(wav, dtype="float32")
        events = json.loads(wav.with_suffix(".json").read_text())
        if sr != SR or y.ndim != 1:
            raise ValueError(f"Expected mono {SR} Hz scene: {wav}")
        F = feature_fn(y)
        M = events_to_matrix(events, len(y) / sr, LABEL_HOP_S)
        n = min(len(F), len(M))
        X.append(F[:n])
        Y.append(M[:n])
    if not X:
        raise ValueError(f"No {split} scenes. Run python -m src.synth first.")
    _save_cache(cache, X, Y)
    return X, Y


def load_split_dl(split):
    """Log-mel version of load_split (same alignment with the labels)."""
    cache = SYNTH_DIR / f"cache_dl_{split}.npz"
    if cache.exists():
        return _load_cache(cache)

    X, Y = [], []
    for wav in tqdm(sorted((SYNTH_DIR / split).glob("*.wav")), desc=f"logmel {split}"):
        y, sr = sf.read(wav, dtype="float32")
        events = json.loads(wav.with_suffix(".json").read_text())
        L = logmel(y)
        M = events_to_matrix(events, len(y) / sr, LABEL_HOP_S)
        n = min(len(L), len(M))
        X.append(L[:n])
        Y.append(M[:n])
    _save_cache(cache, X, Y)
    return X, Y