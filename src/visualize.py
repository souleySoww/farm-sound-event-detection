"""Mel spectrogram on top, one lane per animal class below with event bars."""
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

from src.config import ANIMALS, SR

COLORS = {"dog": "tab:blue", "cat": "tab:orange", "sheep": "tab:green",
          "cow": "tab:red", "rooster": "tab:purple"}


def plot_events(y, events, out_path, sr=SR, title=None):
    dur = len(y) / sr
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(16, 7), sharex=True,
        gridspec_kw=dict(height_ratios=[3, 2]))

    S = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, n_mels=96), ref=np.max)
    librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="mel", ax=ax0)
    ax0.set_xlabel("")
    if title:
        ax0.set_title(title)

    for j, animal in enumerate(ANIMALS):
        ax1.axhline(j, color="lightgray", lw=0.5, zorder=0)
        for ev in events:
            if ev["animal"] != animal:
                continue
            s, e = float(ev["event_start"]), float(ev["event_end"])
            ax1.barh(j, e - s, left=s, height=0.6, color=COLORS[animal],
                     alpha=0.85, edgecolor="black", linewidth=0.5)
    ax1.set_yticks(range(len(ANIMALS)))
    ax1.set_yticklabels(ANIMALS)
    ax1.set_ylim(-0.6, len(ANIMALS) - 0.4)
    ax1.set_xlim(0, dur)
    ax1.set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)