"""Classic pipeline: per-class XGBoost on hand-crafted frame features.
Usage: python -m src.model_classic"""
import joblib
import numpy as np
from xgboost import XGBClassifier

from src.config import ANIMALS, MODELS_DIR, SEED, TRAIN_STRIDE
from src.dataset import load_split
from src.evaluate import frame_metrics, tune_thresholds

MODEL_PATH = MODELS_DIR / "classic.joblib"


def predict_proba(bundle, F):
    """F: (n_frames, D) -> (n_frames, 5) probabilities."""
    return np.stack([m.predict_proba(F)[:, 1] for m in bundle["models"]], axis=1)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    Xtr, Ytr = load_split("train")
    Xva, Yva = load_split("val")

    Xt = np.vstack([x[::TRAIN_STRIDE] for x in Xtr])
    Yt = np.vstack([y[::TRAIN_STRIDE] for y in Ytr])
    Xv, Yv = np.vstack(Xva), np.vstack(Yva)
    print(f"train frames: {Xt.shape}, val frames: {Xv.shape}")

    models = []
    for j, a in enumerate(ANIMALS):
        pos = Yt[:, j].mean()
        if not 0 < pos < 1:
            raise ValueError(f"{a} needs both positive and negative training frames")
        weights = np.where(Yt[:, j], np.sqrt((1 - pos) / pos), 1)
        clf = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            n_jobs=4, random_state=SEED)
        clf.fit(Xt, Yt[:, j], sample_weight=weights)
        models.append(clf)
        print(f"trained {a} (positive rate {pos:.1%})")

    bundle = dict(models=models)
    P = predict_proba(bundle, Xv)
    print("\nVal, threshold 0.5:")
    print(frame_metrics(Yv, P >= 0.5))

    thr = tune_thresholds(Yv, P)
    bundle["thresholds"] = thr
    print("\nVal, tuned thresholds", dict(zip(ANIMALS, thr.round(2))))
    print(frame_metrics(Yv, P >= thr))
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH}")


if __name__ == "__main__":
    main()
