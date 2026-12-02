"""Plot spectrograms with proposed segments.
Usage: python -m src.review <class> [flagged]"""
import sys
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

from src.config import DATASET_DIR, SR, OUTPUTS_DIR

PER_PAGE = 12  # 4 rows x 3 cols


def main(cls, flagged_only=False):
    meta = pd.read_csv(OUTPUTS_DIR / "clips_meta.csv", keep_default_na=False)
    segs = pd.read_csv(OUTPUTS_DIR / "segments_auto.csv")
    m = meta[meta.folder == cls]
    if flagged_only:
        m = m[m["review_flags"] != ""]
    files = m.file.tolist()
    if not files:
        print("Nothing to review.")
        return

    out_dir = OUTPUTS_DIR / "review"
    out_dir.mkdir(exist_ok=True)
    tag = "flagged" if flagged_only else "all"

    for p in range(0, len(files), PER_PAGE):
        fig, axes = plt.subplots(4, 3, figsize=(16, 12))
        axes = axes.ravel()
        for ax in axes:
            ax.axis("off")
        for ax, fname in zip(axes, files[p:p + PER_PAGE]):
            ax.axis("on")
            y, _ = librosa.load(DATASET_DIR / cls / fname, sr=SR, mono=True)
            S = librosa.power_to_db(
                librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64),
                ref=np.max)
            librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="mel",
                                     ax=ax)
            s = segs[(segs.folder == cls) & (segs.file == fname)]
            for _, r in s.iterrows():
                ax.axvspan(r.start, r.end, color="lime", alpha=0.25)
                ax.axvline(r.start, color="lime", lw=1.2)
                ax.axvline(r.end, color="red", lw=1.2)
            flags = m[m.file == fname]["review_flags"].iloc[0]
            ax.set_title(f"{fname}  [{flags}]", fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{cls}_{tag}_{p // PER_PAGE}.png", dpi=90)
        plt.close(fig)
    print(f"Saved {tag} sheets for {cls} in {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], flagged_only=len(sys.argv) > 2 and sys.argv[2] == "flagged")