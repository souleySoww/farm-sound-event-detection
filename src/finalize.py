# src/finalize.py
"""Apply manual fixes to auto segments and build the source-wise split."""
import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR, ANNOT_DIR, SPLIT_RATIOS, SEED

FIXES_PATH = ANNOT_DIR / "fixes.csv"


def apply_fixes(auto, fixes, meta):
    """Per-file override: a file listed in fixes.csv gets exactly the rows
    given there. A row with empty start/end drops the clip entirely."""
    if fixes.empty:
        return auto, set()
    folder_of = dict(zip(meta.file, meta.folder))
    dropped = set(fixes[fixes.start.isna() | fixes.end.isna()].file)
    manual = fixes.dropna(subset=["start", "end"]).copy()
    manual["folder"] = manual.file.map(folder_of)
    kept = auto[~auto.file.isin(set(fixes.file))]
    out = pd.concat([kept, manual[["folder", "file", "start", "end"]]])
    return out.sort_values(["folder", "file", "start"]), dropped


def split_by_source(meta):
    """Assign whole sources to train/val/test, per class, to avoid leakage."""
    assert meta.groupby("source").folder.nunique().max() == 1
    rng = np.random.default_rng(SEED)
    r_train, r_val = SPLIT_RATIOS[0], SPLIT_RATIOS[0] + SPLIT_RATIOS[1]
    assign = {}
    for _, g in meta.groupby("folder"):
        counts = g.groupby("source").size()
        counts = counts.iloc[rng.permutation(len(counts))]
        total, cum = counts.sum(), 0
        for src, n in counts.items():
            frac = cum / total
            assign[src] = ("train" if frac < r_train
                           else "val" if frac < r_val else "test")
            cum += n
    return meta.source.map(assign)


def main():
    ANNOT_DIR.mkdir(exist_ok=True)
    if not FIXES_PATH.exists():
        FIXES_PATH.write_text("file,start,end\n")

    meta = pd.read_csv(OUTPUTS_DIR / "clips_meta.csv", keep_default_na=False,
                       dtype={"source": str})
    auto = pd.read_csv(OUTPUTS_DIR / "segments_auto.csv")
    fixes = pd.read_csv(FIXES_PATH)

    segs, dropped = apply_fixes(auto, fixes, meta)
    meta = meta[~meta.file.isin(dropped)].copy()
    segs = segs[segs.file.isin(meta.file)]
    meta["split"] = split_by_source(meta)

    # Safety check: a source must never appear in two splits
    assert meta.groupby("source").split.nunique().max() == 1

    segs.to_csv(ANNOT_DIR / "segments.csv", index=False)
    meta[["folder", "file", "source", "split"]].to_csv(
        ANNOT_DIR / "split.csv", index=False)

    print(f"Dropped clips: {len(dropped)}")
    print(pd.crosstab(meta.folder, meta.split))


if __name__ == "__main__":
    main()