"""CRNN (CNN on log-mel + bidirectional GRU), multi-label per frame.
Usage: python -m src.model_dl"""
import numpy as np
import torch
import torch.nn as nn

from src.config import (MODELS_DIR, DL_PATH, DL_EPOCHS, DL_PATIENCE, DL_BATCH,
                        DL_CROP_S, DL_CROPS_PER_SCENE, DL_LR, LABEL_HOP_S,
                        N_MELS, SEED)
from src.dataset import load_split_dl
from src.evaluate import frame_metrics
from src.model_classic import tune_thresholds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CRNN(nn.Module):
    def __init__(self, n_mels=N_MELS, n_out=5):
        super().__init__()

        def block(i, o): # pools frequency only: time resolution stays at 20 ms
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d((1, 2)), nn.Dropout(0.1))

        self.bn_in = nn.BatchNorm2d(1)
        self.cnn = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.gru = nn.GRU(64 * (n_mels // 8), 96, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3) 
        self.out = nn.Linear(192, n_out)


    def forward(self, x):
        x = self.cnn(self.bn_in(x.unsqueeze(1)))
        B, C, T, F = x.shape
        x, _ = self.gru(x.permute(0, 2, 1, 3).reshape(B, T, C * F))
        return self.out(self.drop(x))



@torch.no_grad()
def predict_proba(bundle, L):
    """L: (n_frames, N_MELS) log-mel -> (n_frames, 5) probabilities."""
    model = bundle["model"]
    model.eval()
    x = torch.from_numpy(L).unsqueeze(0).to(DEVICE)
    return torch.sigmoid(model(x))[0].cpu().numpy()


def load_bundle(path=DL_PATH):
    ck = torch.load(path, map_location=DEVICE)
    model = CRNN().to(DEVICE)
    model.load_state_dict(ck["state"])
    model.eval()
    return dict(model=model, thresholds=np.array(ck["thresholds"]))


def augment(x, rng):
    """Frequency masking + small level offset (time masks could erase labelled events)."""
    x = x.copy()
    w = int(rng.integers(0, 9))
    f0 = int(rng.integers(0, N_MELS - w))
    x[:, f0:f0 + w] = 0
    return x + rng.normal(0, 0.5)



def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    Xtr, Ytr = load_split_dl("train")
    Xva, Yva = load_split_dl("val")
    Yv = np.vstack(Yva)


    p = np.vstack(Ytr).mean(axis=0)
    pos_weight = torch.tensor(np.sqrt((1 - p) / p), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = CRNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=DL_LR, weight_decay=1e-2)
    T = int(DL_CROP_S / LABEL_HOP_S)
    print(f"device: {DEVICE}, parameters: {sum(q.numel() for  q in model.parameters()):,}")

    best, bad, best_state = -1.0, 0, None
    for ep in  range(DL_EPOCHS):
        model.train()
        xs, ys = [], []
        for x, y in zip (Xtr, Ytr):
            for _ in range(DL_CROPS_PER_SCENE):
                s = int(rng.integers(0, len(x) - T + 1))
                xs.append(augment(x[s:s + T], rng))
                ys.append(y[s:s + T])
        order, tot = rng.permutation(len(xs)), 0.0
        for b in range(0, len(order), DL_BATCH):
            idx = order [b:b + DL_BATCH]
            xb = torch.from_numpy(np.stack([xs[i] for i in idx])).to(DEVICE)
            yb = torch.from_numpy(np.stack([ys[i] for i in idx]).astype(np.float32)).to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)

        P = np.vstack([predict_proba(dict(model=model), x) for x in Xva])
        f1 = float(frame_metrics(Yv, P >= 0.5).f1.mean())
        print(f"epoch {ep + 1:02d}  train loss {tot / len(xs):.4f}  val macro F1 {f1:.3f}")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= DL_PATIENCE:
                print("early stopping")
                break

        model.load_state_dict(best_state)
        P = np.vstack([predict_proba(dict(model=model), x) for x in Xva])
        print("\nVal, threshold 0.5:")
        print(frame_metrics(Yv, P >= 0.5))
        thr = tune_thresholds(Yv, P)
        print("\nVal, tuned thresholds:", thr.round(2))
        print(frame_metrics(Yv, P >= thr))
        torch.save(dict(state=best_state, thresholds=[float(t) for t in thr]), DL_PATH)
        print(f"\nSaved {DL_PATH}")


if __name__ == "__main__":
    main()

