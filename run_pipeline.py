# run_pipeline.py
"""Day-J entry point: wav -> JSON events + visualization.
Usage: python run_pipeline.py recording.wav [--model classic|dl|both] [--out outputs]"""
import argparse
import json
import time
from pathlib import Path

import joblib
import librosa
import numpy as np

from src.config import SR, MODELS_DIR, OUTPUTS_DIR
from src.postprocess import probs_to_events, to_json_events
from src.visualize import plot_events


def run_classic(y):
    from src.features import scene_features
    from src.model_classic import MODEL_PATH, predict_proba
    return predict_proba(joblib.load(MODEL_PATH), scene_features(y))


def run_dl(y):
    from src.features_dl import logmel
    from src.model_dl import load_bundle, predict_proba
    return predict_proba(load_bundle(), logmel(y))


RUNNERS = {"classic": run_classic, "dl": run_dl}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--model", choices=["classic", "dl", "both"], default="both")
    ap.add_argument("--out", default=str(OUTPUTS_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    y, _ = librosa.load(args.wav, sr=SR, mono=True)   # any rate / stereo -> 22.05 kHz mono
    dur = len(y) / SR
    print(f"{args.wav}: {dur:.1f} s")

    names = list(RUNNERS) if args.model == "both" else [args.model]
    for name in names:
        t0 = time.time()
        cfg = json.loads((MODELS_DIR / f"postprocess_{name}.json").read_text())
        P = RUNNERS[name](y)
        events = probs_to_events(P, np.array(cfg["thr"]), **cfg["params"])
        for e in events:
            e["event_end"] = min(e["event_end"], dur)
        report = to_json_events(events)

        stem = f"{Path(args.wav).stem}_{name}"
        (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2))
        plot_events(y, report, out_dir / f"{stem}.png",
                    title=f"{Path(args.wav).name} - {name} model")
        counts = {a: sum(r["animal"] == a for r in report)
                  for a in sorted({r["animal"] for r in report})}
        print(f"[{name}] {len(report)} events {counts} in {time.time() - t0:.1f} s "
              f"-> {out_dir / stem}.json / .png")


if __name__ == "__main__":
    main()