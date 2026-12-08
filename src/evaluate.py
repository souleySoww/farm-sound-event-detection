"""Frame-level metrics for multi-label predictions."""
import numpy as np
import pandas as pd
from src.config import EVAL_COLLAR_S
from src.config import ANIMALS


def frame_metrics(Y, P):
    """Y, P: (n_frames, 5) binary arrays. Returns a per-class DataFrame."""
    Y, P = Y.astype(bool), P.astype(bool)
    rows = []
    for j, a in enumerate(ANIMALS):
        tp = (Y[:, j] & P[:, j]).sum()
        fp = (~Y[:, j] & P[:, j]).sum()
        fn = (Y[:, j] & ~P[:, j]).sum()
        tn = (~Y[:, j] & ~P[:, j]).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        rows.append(dict(cls=a, precision=prec, recall=rec, f1=f1,
                         false_alarm_rate=fp / max(fp + tn, 1)))
    return pd.DataFrame(rows).set_index("cls").round(3)

def tune_thresholds(Y, P):
    """Pick, per class, the threshold maximizing frame-level F1."""
    grid = np.arange(0.05, 0.96, 0.05)
    best = []
    for j in range(Y.shape[1]):
        scores = []
        for t in grid:
            pred = P[:, j] >= t
            tp = (pred & (Y[:, j] == 1)).sum()
            prec = tp / max(pred.sum(), 1)
            rec = tp / max((Y[:, j] == 1).sum(), 1)
            scores.append(2 * prec * rec / max(prec + rec, 1e-9))
        best.append(float(grid[int(np.argmax(scores))]))
    return np.array(best)


def event_counts(truth, predicted, tolerance=0.5):
    """Count TP, FP and FN via one-to-one matching of both boundaries."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    counts = []
    for animal in ANIMALS:
        reference = np.array([[e["event_start"], e["event_end"]]
                              for e in truth if e["animal"] == animal], dtype=float).reshape(-1, 2)
        detections = np.array([[e["event_start"], e["event_end"]]
                               for e in predicted if e["animal"] == animal], dtype=float).reshape(-1, 2)
        eligible = np.all(np.abs(reference[:, None] - detections[None, :])
                          <= tolerance + 1e-9, axis=2)
        matched = maximum_bipartite_matching(csr_matrix(eligible), perm_type="column")
        tp = int((matched >= 0).sum())
        counts.append([tp, len(detections) - tp, len(reference) - tp])
    return np.array(counts)


def main():
    import argparse
    import json

    import soundfile as sf

    from src.config import OUTPUTS_DIR, SR, SYNTH_DIR
    from src.detect import detect, load_detector
    from src.labels import events_to_matrix

    parser = argparse.ArgumentParser(description="Evaluate held-out synthetic recordings.")
    parser.add_argument("--model", choices=["classic", "deep"], required=True)
    args = parser.parse_args()

    predictor, thresholds = load_detector(args.model)
    counts = np.zeros((len(ANIMALS), 3), dtype=int)
    reference_frames, predicted_frames = [], []
    paths = sorted((SYNTH_DIR / "test").glob("scene_*.wav"))
    if not paths:
        parser.error("No test scenes. Run python -m src.synth first.")
    for path in paths:
        y, sr = sf.read(path, dtype="float32")
        if sr != SR or y.ndim != 1:
            raise ValueError(f"Expected mono {SR} Hz scene: {path}")
        truth = json.loads(path.with_suffix(".json").read_text())
        probabilities, events = detect(y, predictor, thresholds)
        counts += event_counts(truth, events)
        reference_frames.append(events_to_matrix(truth, len(y) / sr))
        predicted_frames.append(probabilities >= thresholds)
    frames = frame_metrics(np.concatenate(reference_frames), np.concatenate(predicted_frames))
    event = pd.DataFrame(counts, columns=["tp", "fp", "fn"], index=ANIMALS)
    event["precision"] = event.tp / (event.tp + event.fp).clip(lower=1)
    event["recall"] = event.tp / (event.tp + event.fn).clip(lower=1)
    event["f1"] = 2 * event.tp / (2 * event.tp + event.fp + event.fn).clip(lower=1)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    frames.to_csv(OUTPUTS_DIR / f"{args.model}_frame_metrics.csv")
    event.to_csv(OUTPUTS_DIR / f"{args.model}_event_metrics.csv")
    print(f"Test scenes: {len(paths)}")
    print(event.round(3).to_string())
    print(f"Macro event F1: {event.f1.mean():.3f}")


# --- Event-level evaluation ---------------------------------------------------

def event_counts(ref, est, collar=EVAL_COLLAR_S, onset_only=False):
    """Greedy per-class matching of estimated to reference events.
    A match needs onset (and offset unless onset_only) within +/- collar.
    Returns {animal: [tp, fp, fn]}."""
    out = {}
    for a in ANIMALS:
        R = [(float(r["event_start"]), float(r["event_end"])) for r in ref if r["animal"] == a]
        E = [(float(e["event_start"]), float(e["event_end"])) for e in est if e["animal"] == a]
        used, tp = set(), 0
        for es, ee in sorted(E):
            best, best_d = None, None
            for k, (rs, re_) in enumerate(R):
                if k in used or abs(es - rs) > collar:
                    continue
                if not onset_only and abs(ee - re_) > collar:
                    continue
                d = abs(es - rs)
                if best is None or d < best_d:
                    best, best_d = k, d
            if best is not None:
                used.add(best)
                tp += 1
        out[a] = [tp, len(E) - tp, len(R) - tp]
    return out


def add_counts(total, new):
    for a, v in new.items():
        total.setdefault(a, [0, 0, 0])
        total[a] = [x + y for x, y in zip(total[a], v)]
    return total


def counts_to_df(total):
    rows = []
    for a in ANIMALS:
        tp, fp, fn = total.get(a, [0, 0, 0])
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append(dict(cls=a, tp=tp, fp=fp, fn=fn, precision=p, recall=r,
                         f1=2 * p * r / max(p + r, 1e-9)))
    df = pd.DataFrame(rows).set_index("cls")
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    df.loc["micro"] = [tp, fp, fn, p, r, 2 * p * r / max(p + r, 1e-9)]
    df.loc["macro_f1"] = [np.nan] * 5 + [df.loc[ANIMALS, "f1"].mean()]
    return df.round(3)



if __name__ == "__main__":
    main()
