"""Frame-level features for the classic pipeline, aligned on the label grid."""
import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d

from src.config import SR, LABEL_HOP_S, N_FFT, N_MFCC, CONTEXT_S

HOP = int(round(LABEL_HOP_S * SR))   # 441 samples = 20 ms


def center_audio(y):
    """Align the first analysis center with the first 20 ms label cell."""
    shifted = y[HOP // 2:]
    return np.pad(shifted, (0, max(0, N_FFT - len(shifted))))


def base_features(y):
    """Return (n_frames, D) per-frame features."""
    y = center_audio(y)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) + 1e-10
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=64)
    logmel = librosa.power_to_db(mel)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc, mode="nearest")
    rms_db = 20 * np.log10(librosa.feature.rms(S=S, frame_length=N_FFT) + 1e-9)
    feats = [
        mfcc, delta,
        librosa.feature.spectral_centroid(S=S, sr=SR),
        librosa.feature.spectral_bandwidth(S=S, sr=SR),
        librosa.feature.spectral_rolloff(S=S, sr=SR),
        librosa.feature.spectral_flatness(S=S),
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP),
        rms_db,
        librosa.feature.spectral_contrast(S=S, sr=SR),
    ]
    return np.vstack(feats).T.astype(np.float32)


def add_context(F):
    """Append rolling mean and std over CONTEXT_S seconds."""
    w = max(int(round(CONTEXT_S / LABEL_HOP_S)), 1)
    mean = uniform_filter1d(F, size=w, axis=0, mode="nearest")
    sq = uniform_filter1d(F ** 2, size=w, axis=0, mode="nearest")
    std = np.sqrt(np.maximum(sq - mean ** 2, 0))
    return np.hstack([F, mean, std]).astype(np.float32)


def scene_features(y):
    """Full feature matrix of a recording: (n_frames, 3 * D)."""
    F = base_features(y)[: (len(y) + HOP - 1) // HOP]
    F = F - np.median(F, axis=0, keepdims=True)   # per-scene normalization (like CMN)
    return add_context(F)
