# src/features_dl.py
"""Log-mel features for the deep model, on the same 20 ms grid as the labels."""
import numpy as np
import librosa

from src.config import SR, LABEL_HOP_S, N_FFT, N_MELS

HOP = int(round(LABEL_HOP_S * SR))


def logmel(y):
    """Return (n_frames, N_MELS), median-normalized per scene."""
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                         n_mels=N_MELS)
    L = librosa.power_to_db(mel, top_db=None).T
    L = L - np.median(L, axis=0, keepdims=True)
    return L.astype(np.float32)