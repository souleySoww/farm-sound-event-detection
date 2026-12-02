# src/review.py
"""Plot spectrograms with proposed segments to check them visually."""
import sys
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

from src.config import DATASET_DIR, SR, OUTPUTS_DIR

PER_PAGE = 12  # 4 rows x 3 cols


def main(cls):
    segs = pd.read_csv(OUTPUTS_DIR / "segments_proposed.csv")
    files = sorted((DATASET_DIR / cls).glob("*.wav"))
    out_dir = OUTPUTS_DIR / "review"
    out_dir.mkdir(exist_ok=True)

    for p in range(0, len(files), PER_PAGE):
        fig, axes = plt.subplots(4, 3, figsize=(16, 12))
        for ax, f in zip(axes.ravel(), files[p:p + PER_PAGE]):
            y, _ = librosa.load(f, sr=SR, mono=True)
            S = librosa.power_to_db(
                librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64),
                ref=np.max)
            librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="mel",
                                     ax=ax)
            s = segs[(segs.folder == cls) & (segs.file == f.name)]
            for _, r in s.iterrows():
                ax.axvline(r.start, color="lime", lw=1.5)
                ax.axvline(r.end, color="red", lw=1.5)
            ax.set_title(f.name, fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{cls}_{p // PER_PAGE}.png", dpi=90)
        plt.close(fig)
    print(f"Saved sheets in {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1])