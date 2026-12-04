"""Synthetic scene generator: animal events mixed over a background, with exact labels.
Usage: python -m src.synth --n_train 100 --n_val 20 --n_test 20"""
import argparse
import json

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from tqdm import tqdm

from src.config import (ANIMALS, BACKGROUND, SR, SEED, SPLITS, DATASET_DIR,
                        ANNOT_DIR, SYNTH_DIR, OUTPUTS_DIR, SCENE_DUR_S,
                        EVENTS_PER_SCENE, P_EMPTY_SCENE, OVERLAP_PROBS,
                        MIN_SAME_CLASS_GAP_S, MAX_CONCURRENT, BG_DB_RANGE,
                        SNR_RANGE_DB, MAX_EVENT_RMS_DB, FADE_S, BG_XFADE_S,
                        PINK_REL_DB, BG_OTHERS_GAIN_DB)
from src.labels import events_to_matrix
from src.visualize import plot_events


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def trim_trailing_zeros(y, eps=1e-4):
    nz = np.flatnonzero(np.abs(y) > eps)
    return y[: nz[-1] + 1] if len(nz) else y


def load_pools():
    """Return (event pools[split][animal], background pools[split]).
    Events are cut exactly on the annotated segments."""
    seg = pd.read_csv(ANNOT_DIR / "segments.csv")
    split = pd.read_csv(ANNOT_DIR / "split.csv", dtype={"source": str})
    split_of = dict(zip(split.file, split.split))

    cache = {}

    def get(folder, fname):
        if fname not in cache:
            y, _ = librosa.load(DATASET_DIR / folder / fname, sr=SR, mono=True)
            cache[fname] = y
        return cache[fname]

    events = {s: {a: [] for a in ANIMALS} for s in SPLITS}
    for r in seg.itertuples():
        s = split_of.get(r.file)
        if s is None:
            continue
        clip = get(r.folder, r.file)[int(r.start * SR): int(r.end * SR)]
        if len(clip) >= int(0.1 * SR):
            events[s][r.folder].append(dict(audio=clip, file=r.file))

    backgrounds = {s: [] for s in SPLITS}
    for r in split[split.folder == BACKGROUND].itertuples():
        y = trim_trailing_zeros(get(r.folder, r.file))
        if len(y) > int(0.5 * SR):
            backgrounds[r.split].append(y)
    return events, backgrounds


def pink_noise(rng, n):
    F = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    F[1:] /= np.sqrt(f[1:])
    F[0] = 0
    x = np.fft.irfft(F, n)
    return x / rms(x)


def make_background(rng, pool, n):
    """Concatenate random background clips with crossfades, add a pink noise floor
    (so there is never digital silence), return a unit-RMS signal."""
    out = np.zeros(n)
    fade = int(BG_XFADE_S * SR)
    pos = 0
    while pos < n:
        y = pool[rng.integers(len(pool))]
        y = y / rms(y) * 10 ** (rng.uniform(-6, 6) / 20)
        f = min(fade, len(y) // 2)
        env = np.ones(len(y))
        env[:f] = np.linspace(0, 1, f)
        env[-f:] = np.linspace(1, 0, f)
        seg = (y * env)[: n - pos]
        out[pos: pos + len(seg)] += seg
        pos += max(len(y) - f, 1)
    out = out / rms(out) * 10 ** (rng.uniform(*BG_OTHERS_GAIN_DB) / 20)
    out += pink_noise(rng, n) * 10 ** (PINK_REL_DB / 20)
    return out / rms(out)


def can_place(placed, animal, s, e):
    n_over = 0
    for p in placed:
        if p["animal"] == animal:
            if s < p["end"] + MIN_SAME_CLASS_GAP_S and e > p["start"] - MIN_SAME_CLASS_GAP_S:
                return False
        elif s < p["end"] and e > p["start"]:
            n_over += 1
    return n_over < MAX_CONCURRENT - 1


def place_events(rng, pools, dur):
    overlap_prob = rng.choice(OVERLAP_PROBS)
    n_events = rng.integers(EVENTS_PER_SCENE[0], EVENTS_PER_SCENE[1] + 1)
    placed = []
    for _ in range(n_events):
        animal = ANIMALS[rng.integers(len(ANIMALS))]
        if not pools[animal]:
            continue
        clip = pools[animal][rng.integers(len(pools[animal]))]
        L = len(clip["audio"]) / SR
        if L >= dur - 1:
            continue
        for _try in range(30):
            if placed and rng.random() < overlap_prob:
                a = placed[rng.integers(len(placed))]
                start = a["start"] + rng.uniform(-0.5 * L, 0.8 * (a["end"] - a["start"]))
            else:
                start = rng.uniform(0, dur - L)
            start = float(np.clip(start, 0, dur - L))
            if can_place(placed, animal, start, start + L):
                placed.append(dict(animal=animal, start=start, end=start + L,
                                   audio=clip["audio"], file=clip["file"]))
                break
    return placed


def make_scene(rng, pools, bg_pool, dur=SCENE_DUR_S):
    n = int(dur * SR)
    bg_db = rng.uniform(*BG_DB_RANGE)
    mix = make_background(rng, bg_pool, n) * 10 ** (bg_db / 20)

    events = []
    if rng.random() >= P_EMPTY_SCENE:
        ramp = int(FADE_S * SR)
        for ev in place_events(rng, pools, dur):
            snr = rng.uniform(*SNR_RANGE_DB)
            target_db = min(bg_db + snr, MAX_EVENT_RMS_DB)
            seg = ev["audio"].copy()
            if len(seg) > 2 * ramp:
                seg[:ramp] *= np.linspace(0, 1, ramp)
                seg[-ramp:] *= np.linspace(1, 0, ramp)
            seg = seg / rms(seg) * 10 ** (target_db / 20)
            i0 = int(round(ev["start"] * SR))
            i1 = min(i0 + len(seg), n)
            mix[i0:i1] += seg[: i1 - i0]
            events.append(dict(event_start=round(ev["start"], 3),
                               event_end=round(ev["end"], 3),
                               animal=ev["animal"], source=ev["file"],
                               snr_db=round(float(target_db - bg_db), 1)))

    peak = np.abs(mix).max()
    if peak > 0.99:
        mix *= 0.99 / peak
    events.sort(key=lambda d: d["event_start"])
    return mix.astype(np.float32), events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_val", type=int, default=20)
    ap.add_argument("--n_test", type=int, default=20)
    ap.add_argument("--dur", type=float, default=SCENE_DUR_S)
    args = ap.parse_args()
    if args.dur < 2 or min(args.n_train, args.n_val, args.n_test) < 1:
        ap.error("Use a duration of at least two seconds and positive split counts.")
    counts = dict(train=args.n_train, val=args.n_val, test=args.n_test)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    event_pools, bg_pools = load_pools()

    for k, split in enumerate(SPLITS):
        out_dir = SYNTH_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for cache in SYNTH_DIR.glob(f"cache_*_{split}.npz"):
            cache.unlink()
        for old in out_dir.iterdir():
            prefix, _, index = old.stem.partition("_")
            if (prefix == "scene" and index.isdecimal()
                    and old.suffix in {".wav", ".json"} and int(index) >= counts[split]):
                old.unlink()
        rng = np.random.default_rng(SEED + k)   # one reproducible stream per split
        all_events, overlap_frames, active_frames = [], 0, 0

        for i in tqdm(range(counts[split]), desc=split):
            y, events = make_scene(rng, event_pools[split], bg_pools[split], args.dur)
            name = f"scene_{i:04d}"
            sf.write(out_dir / f"{name}.wav", y, SR, subtype="PCM_16")
            (out_dir / f"{name}.json").write_text(json.dumps(events, indent=1))
            all_events += events
            M = events_to_matrix(events, args.dur)
            n_act = M.sum(axis=1)
            active_frames += int((n_act >= 1).sum())
            overlap_frames += int((n_act >= 2).sum())

            if i == 0:   # preview of the first scene of each split
                plot_events(y, events, OUTPUTS_DIR / f"synth_preview_{split}.png",
                            title=f"{name} ({split}) - ground truth")

        per_class = pd.Series([e["animal"] for e in all_events]).value_counts()
        print(f"\n[{split}] {counts[split]} scenes, {len(all_events)} events")
        print(per_class.to_string())
        if active_frames:
            print(f"overlap: {overlap_frames / active_frames:.0%} of active frames "
                  f"have >=2 animals\n")


if __name__ == "__main__":
    main()