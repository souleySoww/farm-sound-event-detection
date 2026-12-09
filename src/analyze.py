"""Failure analysis: where and why events are missed or invented.
Usage: python -m src.analyze --model classic|dl [--split val|test]"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, EVAL_COLLAR_S
from src.postprocess import probs_to_events
from src.tune_postprocess import get_probs


def overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def match(ref, est, collar=EVAL_COLLAR_S):
    """Strict greedy matching (same rule as event_counts). Returns matched ref / est indices."""
    used, m_est = set(), set()
    for i, e in sorted(enumerate(est), key=lambda t: t[1]["event_start"]):
        best, bd = None, None
        for k, r in enumerate(ref):
            if k in used or r["animal"] != e["animal"]:
                continue
            ds = abs(e["event_start"] - float(r["event_start"]))
            de = abs(e["event_end"] - float(r["event_end"]))
            if ds > collar or de > collar:
                continue
            if best is None or ds < bd:
                best, bd = k, ds
        if best is not None:
            used.add(best)
            m_est.add(i)
    return used, m_est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["classic", "dl"], required=True)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    cfg = json.loads((MODELS_DIR / f"postprocess_{args.model}.json").read_text())
    probs, refs, _ = get_probs(args.model, args.split)
    thr = np.array(cfg["thr"])

    ref_rows, fp_rows = [], []
    for P, ref in zip(probs, refs):
        est = probs_to_events(P, thr, **cfg["params"])
        used, m_est = match(ref, est)

        for k, r in enumerate(ref):
            rs, re_ = float(r["event_start"]), float(r["event_end"])
            same = [e for e in est if e["animal"] == r["animal"]
                    and overlap((rs, re_), (e["event_start"], e["event_end"]))]
            others = [o for j, o in enumerate(ref) if j != k and
                      overlap((rs, re_), (float(o["event_start"]), float(o["event_end"])))]
            row = dict(animal=r["animal"], snr=r["snr_db"], strict=k in used,
                       loose=bool(same), overlapped=bool(others))
            if same:   # best-overlapping detection: how far are its borders?
                e = max(same, key=lambda e: min(e["event_end"], re_) - max(e["event_start"], rs))
                row["onset_err"] = e["event_start"] - rs
                row["offset_err"] = e["event_end"] - re_
            ref_rows.append(row)

        for i, e in enumerate(est):
            if i in m_est:
                continue
            span = (e["event_start"], e["event_end"])
            same = [r for r in ref if r["animal"] == e["animal"] and
                    overlap(span, (float(r["event_start"]), float(r["event_end"])))]
            other = [r["animal"] for r in ref if r["animal"] != e["animal"] and
                     overlap(span, (float(r["event_start"]), float(r["event_end"])))]
            kind = ("border error" if same else "confusion" if other else "background")
            fp_rows.append(dict(animal=e["animal"], kind=kind,
                                confused_with=other[0] if other else ""))

    R, F = pd.DataFrame(ref_rows), pd.DataFrame(fp_rows)
    print(f"Model: {args.model}, split: {args.split}, {len(R)} reference events\n")

    R["snr_bin"] = pd.cut(R.snr, [0, 6, 10, 15, 25])
    for title, key in [("SNR bin", "snr_bin"), ("overlapped with another animal", "overlapped"),
                       ("animal", "animal")]:
        g = R.groupby(key, observed=True).agg(n=("strict", "size"),
                                              strict_recall=("strict", "mean"),
                                              loose_recall=("loose", "mean")).round(2)
        print(f"Recall by {title} (loose = any overlapping detection of the right class):")
        print(g, "\n")

    L = R[R.loose]
    if len(L):
        print("Border errors on detected events (seconds):")
        print(pd.DataFrame({"onset": L.onset_err.abs().describe(percentiles=[.5, .9]),
                            "offset": L.offset_err.abs().describe(percentiles=[.5, .9])})
              .loc[["50%", "90%", "max"]].round(2), "\n")

    if len(F):
        print("Why strict false positives happen:")
        print(F.kind.value_counts().to_string(), "\n")
        print(pd.crosstab(F.animal, F.kind), "\n")
        conf = F[F.kind == "confusion"]
        if len(conf):
            print("Confusions (predicted -> truly present):")
            print(conf.groupby(["animal", "confused_with"]).size().to_string())


if __name__ == "__main__":
    main()