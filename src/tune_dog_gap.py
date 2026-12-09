"""Per-class gap filling for dog only (dogs bark in bursts).
Usage: python -m src.tune_dog_gap classic|dl [--save]"""
import json
import sys

import numpy as np

from src.config import MODELS_DIR, ANIMALS
from src.tune_postprocess import get_probs, evaluate

CANDIDATES = [0.5, 0.75, 1.0]   # capped at 1.0 s on purpose (see discussion)


def main(model, save):
    path = MODELS_DIR / f"postprocess_{model}.json"
    cfg = json.loads(path.read_text())
    probs, refs, _ = get_probs(model, "val")
    thr = np.array(cfg["thr"])
    j = ANIMALS.index("dog")

    g = cfg["params"]["gap_s"]
    base = list(g) if isinstance(g, list) else [g] * len(ANIMALS)

    best = None
    print(f"{model}: dog gap_s (current {base[j]}), val, dog only")
    print("gap   strict_f1  onset_f1   tp  fp  fn")
    for gap in sorted(set([base[j]] + CANDIDATES)):
        gaps = list(base)
        gaps[j] = gap
        params = dict(cfg["params"], gap_s=gaps)
        s = evaluate(probs, refs, thr, params).loc["dog"]
        o = evaluate(probs, refs, thr, params, onset_only=True).loc["dog"]
        print(f"{gap:4.2f}  {s.f1:9.3f}  {o.f1:8.3f}  {int(s.tp):3d} {int(s.fp):3d} {int(s.fn):3d}")
        if best is None or s.f1 > best[0]:
            best = (s.f1, gaps)

    if save and best[1][j] != base[j]:
        cfg["params"]["gap_s"] = best[1]
        path.write_text(json.dumps(cfg, indent=1))
        print(f"\nSaved dog gap_s = {best[1][j]} in {path}")


if __name__ == "__main__":
    main(sys.argv[1], "--save" in sys.argv)