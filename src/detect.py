"""Detect animal events in a WAV and write JSON and a timeline PNG."""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import median_filter

from src.config import ANIMALS, LABEL_HOP_S, OUTPUTS_DIR, SR
from src.prepare import to_intervals


def decode(probabilities, thresholds, duration):
    """Smooth each class independently, bridge short gaps and drop tiny blips."""
    smooth = median_filter(probabilities, size=(5, 1), mode="nearest")
    events = []
    for j, animal in enumerate(ANIMALS):
        merged = []
        for start, end in to_intervals(smooth[:, j] >= thresholds[j], 1 / LABEL_HOP_S):
            if merged and start - merged[-1][1] <= 0.180001:
                merged[-1][1] = end
            else:
                merged.append([start, end])
        for start, end in merged:
            end = min(end, duration)
            if end - start >= 0.119999:
                events.append(dict(animal=animal, event_start=round(start, 6),
                                   event_end=round(end, 6)))
    return sorted(events, key=lambda e: (e["event_start"], e["animal"]))


def load_detector(kind):
    if kind == "classic":
        import joblib
        from src.features import scene_features
        from src.model_classic import MODEL_PATH, predict_proba

        bundle = joblib.load(MODEL_PATH)
        return lambda y: predict_proba(bundle, scene_features(y)), bundle["thresholds"]

    import torch
    from src.model_deep import CRNN, MODEL_PATH, logmel, predict_proba

    torch.set_num_threads(4)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = CRNN()
    model.load_state_dict(checkpoint["weights"])
    return lambda y: predict_proba(model, logmel(y)), np.array(checkpoint["thresholds"])


def detect(y, predictor, thresholds):
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected a nonempty WAV with finite samples")
    duration = len(y) / SR
    probabilities = predictor(y)
    # Reject digital silence even if the classifier assigns it a high score.
    hop = round(SR * LABEL_HOP_S)
    padded = np.pad(y, (0, len(probabilities) * hop - len(y)))
    audible = np.max(np.abs(padded.reshape(-1, hop)), axis=1) > 1e-5
    probabilities[~audible] = 0
    return probabilities, decode(probabilities, thresholds, duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", choices=["classic", "deep"], default="deep")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    args = parser.parse_args()
    from src.visualize import plot_events

    try:
        predictor, thresholds = load_detector(args.model)
    except FileNotFoundError as error:
        parser.error(f"Missing trained model ({error.filename}). See README.md.")
    y, _ = librosa.load(args.wav, sr=SR, mono=True)
    _, events = detect(y, predictor, thresholds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"{args.wav.stem}_{args.model}"
    json_path, plot_path = (stem.parent / f"{stem.name}{ext}" for ext in (".json", ".png"))
    json_path.write_text(json.dumps(events, indent=2) + "\n")
    plot_events(y, events, plot_path, title=f"{args.wav.name} · {args.model} detections")
    print(f"{len(events)} events\n{json_path}\n{plot_path}")


if __name__ == "__main__":
    main()
