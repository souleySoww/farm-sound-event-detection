# src/tune_postprocess.py
"""Tune post-processing on val for a given model, or evaluate it once on another split.
Usage: python -m src.tune_postprocess --model classic|dl
       python -m src.tune_postprocess --model dl --eval test"""
import argparse
import itertools
import json

import joblib
import numpy as np

from src.config import SYNTH_DIR, MODELS_DIR
from src.dataset import load_split, load_split_dl
from src.evaluate import event_counts, add_counts, counts_to_df
from src.postprocess import probs_to_events


def get_probs(name, split):
    """Return (probs per scene, reference events per scene, model thresholds)."""
    if name == "classic":
        from src.model_classic import MODEL_PATH, predict_proba
        bundle = joblib.load(MODEL_PATH)
        X, _ = load_split(split)
    else:
        from src.model_dl import load_bundle, predict_proba
        bundle = load_bundle()
        X, _ = load_split_dl(split)
    files = sorted((SYNTH_DIR / split).glob("*.wav"))
    refs = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    return [predict_proba(bundle, x) for x in X], refs, np.array(bundle["thresholds"])


def evaluate(probs, refs, thr, params, onset_only=False):
    total = {}
    for P, ref in zip(probs, refs):
        est = probs_to_events(P, thr, **params)
        add_counts(total, event_counts(ref, est, onset_only=onset_only))
    return counts_to_df(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["classic", "dl"], required=True)
    ap.add_argument("--eval", default=None, help="split to evaluate with saved params")
    args = ap.parse_args()
    path = MODELS_DIR / f"postprocess_{args.model}.json"

    if args.eval:
        cfg = json.loads(path.read_text())
        probs, refs, _ = get_probs(args.model, args.eval)
        thr = np.array(cfg["thr"])
        print(f"Model: {args.model}, split: {args.eval}, params: {cfg}")
        print("\nStrict (onset AND offset within +/-0.5 s):")
        print(evaluate(probs, refs, thr, cfg["params"]))
        print("\nOnset only:")
        print(evaluate(probs, refs, thr, cfg["params"], onset_only=True))
        return

    probs, refs, tuned = get_probs(args.model, "val")
    thr_options = {"tuned": tuned, "half": np.full(5, 0.5),
                   "clipped": np.clip(tuned, 0.25, 0.75)}

    print("Baseline (no post-processing), tuned thresholds, strict:")
    print(evaluate(probs, refs, tuned, dict(smooth_s=0.0, gap_s=0.0, min_dur_s=0.0)), "\n")

    results = []
    for name, sm, gap, md in itertools.product(
            thr_options, [0.1, 0.2, 0.4], [0.2, 0.35, 0.5], [0.1, 0.2, 0.3, 0.4]):
        params = dict(smooth_s=sm, gap_s=gap, min_dur_s=md)
        score = evaluate(probs, refs, thr_options[name], params).loc["macro_f1", "f1"]
        results.append((score, name, params))
    results.sort(key=lambda r: -r[0])

    print("Top 5 configurations (macro event F1, strict):")
    for score, name, params in results[:5]:
        print(f"  {score:.3f}  thr={name}  {params}")

    score, name, params = results[0]
    path.write_text(json.dumps(dict(thr=thr_options[name].tolist(), thr_mode=name,
                                    params=params), indent=1))
    print(f"\nBest: thr={name} {params} -> saved {path}")
    print("\nBest config, strict:")
    print(evaluate(probs, refs, thr_options[name], params))
    print("\nBest config, onset only:")
    print(evaluate(probs, refs, thr_options[name], params, onset_only=True))


if __name__ == "__main__":
    main()