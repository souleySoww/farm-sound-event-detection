# src/tune_postprocess.py
"""Grid-search post-processing parameters on val, then (optionally) evaluate on another split.
Usage: python -m src.tune_postprocess            # tune on val, save best
       python -m src.tune_postprocess --eval test  # evaluate saved params once on test"""
import argparse
import itertools
import json

import joblib
import numpy as np

from src.config import SYNTH_DIR, MODELS_DIR, POST_PATH
from src.dataset import load_split
from src.evaluate import event_counts, add_counts, counts_to_df
from src.model_classic import MODEL_PATH, predict_proba
from src.postprocess import probs_to_events


def load_probs_and_refs(split, bundle):
    X, _ = load_split(split)
    files = sorted((SYNTH_DIR / split).glob("*.wav"))
    refs = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    probs = [predict_proba(bundle, x) for x in X]
    return probs, refs


def evaluate(probs, refs, thr, params, onset_only=False):
    total = {}
    for P, ref in zip(probs, refs):
        est = probs_to_events(P, thr, **params)
        add_counts(total, event_counts(ref, est, onset_only=onset_only))
    return counts_to_df(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=None, help="split to evaluate with saved params")
    args = ap.parse_args()
    bundle = joblib.load(MODEL_PATH)
    tuned = np.array(bundle["thresholds"])
    thr_options = {"tuned": tuned, "half": np.full(5, 0.5),
                   "clipped": np.clip(tuned, 0.25, 0.75)}

    if args.eval:
        cfg = json.loads(POST_PATH.read_text())
        probs, refs = load_probs_and_refs(args.eval, bundle)
        thr = np.array(cfg["thr"])
        print(f"Split: {args.eval}, params: {cfg}")
        print("\nStrict (onset AND offset within +/-0.5 s):")
        print(evaluate(probs, refs, thr, cfg["params"]))
        print("\nOnset only:")
        print(evaluate(probs, refs, thr, cfg["params"], onset_only=True))
        return

    probs, refs = load_probs_and_refs("val", bundle)

    # Baseline: raw thresholding, no smoothing / gap filling / min duration
    naive = dict(smooth_s=0.0, gap_s=0.0, min_dur_s=0.0)
    print("Baseline (no post-processing), tuned thresholds, strict:")
    print(evaluate(probs, refs, tuned, naive), "\n")

    results = []
    grid = itertools.product(thr_options, [0.1, 0.2, 0.4], [0.2, 0.35, 0.5], [0.1, 0.2, 0.3])
    for name, smooth, gap, mind in grid:
        params = dict(smooth_s=smooth, gap_s=gap, min_dur_s=mind)
        df = evaluate(probs, refs, thr_options[name], params)
        results.append((df.loc["macro_f1", "f1"], name, params))
    results.sort(key=lambda r: -r[0])

    print("Top 5 configurations (macro event F1, strict):")
    for score, name, params in results[:5]:
        print(f"  {score:.3f}  thr={name}  {params}")

    score, name, params = results[0]
    MODELS_DIR.mkdir(exist_ok=True)
    POST_PATH.write_text(json.dumps(
        dict(thr=thr_options[name].tolist(), thr_mode=name, params=params), indent=1))
    print(f"\nBest: thr={name} {params}  -> saved {POST_PATH}")
    print("\nBest config, strict:")
    print(evaluate(probs, refs, thr_options[name], params))
    print("\nBest config, onset only:")
    print(evaluate(probs, refs, thr_options[name], params, onset_only=True))


if __name__ == "__main__":
    main()