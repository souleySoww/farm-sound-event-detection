import numpy as np
import pandas as pd
import librosa 
import matplotlib.pyplot as plt

from src.config import (DATASET_DIR, ALL_FOLDERS, SR, TOP_DB,
                        FRAME_LENGTH, HOP_LENGTH, OUTPUTS_DIR)

OUTPUTS_DIR.mkdir(exist_ok=True)


def active_intervals(y):
    """Return non-silent intervals (in samples) of a signal."""
    return librosa.effects.split(
        y, top_db=TOP_DB, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH
    )


def main():
    rows = []
    for cls in ALL_FOLDERS:
        files = sorted((DATASET_DIR / cls).glob("*.wav"))
        for f in files:
            y, _ = librosa.load(f, sr=SR, mono=True)
            iv = active_intervals(y)
            active = sum(e - s for s, e in iv) / SR
            rows.append(dict(
                cls=cls,
                file=f.name,
                dur=len(y) / SR,
                active=active,
                first=iv[0][0] / SR if len(iv) else np.nan,
                last=iv[-1][1] / SR if len(iv) else np.nan,
                n_seg=len(iv),
                rms_db=20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9),
                peak=float(np.abs(y).max()),
            ))

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS_DIR / "seed_stats.csv", index=False)

    print("Files per class:")
    print(df.cls.value_counts(), "\n")
    print("Summary per class (mean):")
    print(df.groupby("cls")[["dur", "active", "n_seg", "rms_db", "peak"]]
            .mean().round(2), "\n")
    print("Example file names:")
    for cls in ALL_FOLDERS:
        print(cls, df[df.cls == cls].file.head(3).tolist())

    # Plot 3 examples per class with detected active segments
    fig, axes = plt.subplots(len(ALL_FOLDERS), 3, figsize=(15, 13))
    for i, cls in enumerate(ALL_FOLDERS):
        files = sorted((DATASET_DIR / cls).glob("*.wav"))[:3]
        for j, f in enumerate(files):
            y, _ = librosa.load(f, sr=SR, mono=True)
            t = np.arange(len(y)) / SR
            ax = axes[i, j]
            ax.plot(t, y, lw=0.5)
            for s, e in active_intervals(y):
                ax.axvspan(s / SR, e / SR, color="red", alpha=0.2)
            ax.set_title(f"{cls} - {f.name}", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "seed_overview.png", dpi=120)
    print("\nSaved outputs/seed_stats.csv and outputs/seed_overview.png")


if __name__ == "__main__":
    main()