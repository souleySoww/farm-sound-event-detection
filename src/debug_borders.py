"""Why are detections of one class counted wrong in strict mode?
Usage: python -m src.debug_borders classic|dl [animal]"""
import json
import sys
from collections import Counter

import numpy as np

from src.config import MODELS_DIR
from src.postprocess import probs_to_events
from src.tune_postprocess import get_probs
from src.analyze import match, overlap


def main(model, animal):
    cfg = json.loads((MODELS_DIR / f"postprocess_{model}.json").read_text())
    probs, refs, _ = get_probs(model, "val")
    thr = np.array(cfg["thr"])
    kinds, lines, durs = Counter(), [], []
    for si, (P, ref) in enumerate(zip(probs, refs)):
        est = probs_to_events(P, thr, **cfg["params"])
        used, _ = match(ref, est)
        for k, r in enumerate(ref):
            if r["animal"] != animal:
                continue
            rs, re_ = float(r["event_start"]), float(r["event_end"])
            durs.append(re_ - rs)
            if k in used:
                continue
            det = [e for e in est if e["animal"] == animal
                   and overlap((rs, re_), (e["event_start"], e["event_end"]))]
            if not det:
                kinds["missed"] += 1
                continue
            if len(det) > 1:
                kind = "fragmented"
            else:
                ds, de = det[0]["event_start"] - rs, det[0]["event_end"] - re_
                kind = ("end too early" if de < -0.5 else "end too late" if de > 0.5
                        else "start too late" if ds > 0.5 else "start too early")
            kinds[kind] += 1
            lines.append(f"scene {si:02d} ref {rs:5.1f}-{re_:5.1f} ({re_ - rs:3.1f}s) -> "
                         + ", ".join(f"{e['event_start']:.1f}-{e['event_end']:.1f}" for e in det)
                         + f"  [{kind}]")
    print(f"{model} / {animal}: reference duration median {np.median(durs):.1f}s, "
          f"90th pct {np.percentile(durs, 90):.1f}s")
    print(dict(kinds), "\n")
    print("\n".join(lines[:15]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dog")