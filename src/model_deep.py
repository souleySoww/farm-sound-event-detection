"""Train a convolutional recurrent detector on log-mel sequences."""
import argparse

import librosa
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import ANIMALS, MODELS_DIR, N_FFT, SEED, SR
from src.dataset import load_split
from src.features import HOP, center_audio
from src.evaluate import tune_thresholds

MODEL_PATH = MODELS_DIR / "deep.pt"
N_MELS = 64
CHUNK = 250


def logmel(y):
    mel = librosa.feature.melspectrogram(y=center_audio(y), sr=SR,
                                        n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    db = librosa.power_to_db(mel, top_db=None)
    frames = db.T[: (len(y) + HOP - 1) // HOP]
    return (frames - np.median(frames, axis=0)) / 20


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d((1, 4)),
            nn.Conv2d(16, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.MaxPool2d((1, 4)),
        )
        self.gru = nn.GRU(24 * (N_MELS // 16), 32, batch_first=True, bidirectional=True)
        self.output = nn.Linear(64, len(ANIMALS))

    def forward(self, x):
        x = self.conv(x.unsqueeze(1)).transpose(1, 2).flatten(2)
        x, _ = self.gru(x)
        return self.output(x)


@torch.inference_mode()
def predict_proba(model, features):
    model.eval()
    probabilities = []
    for start in range(0, len(features), CHUNK):
        end = min(start + CHUNK, len(features))
        left = max(0, start - 50)
        right = min(len(features), end + 50)
        x = torch.from_numpy(features[left:right]).float().unsqueeze(0)
        probabilities.append(model(x).sigmoid()[0, start-left:end-left].numpy())
    return np.concatenate(probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train_x, train_y = load_split("train", logmel, "deep")
    val_x, val_y = load_split("val", logmel, "deep")
    chunks_x, chunks_y, lengths = [], [], []
    for x, y in zip(train_x, train_y):
        for start in range(0, len(x), CHUNK):
            sx, sy = x[start:start+CHUNK], y[start:start+CHUNK]
            pad = ((0, CHUNK - len(sx)), (0, 0))
            chunks_x.append(np.pad(sx, pad))
            chunks_y.append(np.pad(sy, pad))
            lengths.append(len(sx))

    batches = DataLoader(TensorDataset(torch.tensor(np.stack(chunks_x)).float(),
                                        torch.tensor(np.stack(chunks_y)).float(),
                                        torch.tensor(lengths)),
                         batch_size=16, shuffle=True)
    positives = np.concatenate(train_y).mean(axis=0)
    if np.any((positives <= 0) | (positives >= 1)):
        raise ValueError("Every animal needs both positive and negative training frames")
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(np.sqrt((1 - positives) / positives)).float(),
        reduction="none")
    model = CRNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y, lengths in batches:
            optimizer.zero_grad()
            valid = torch.arange(CHUNK) < lengths[:, None]
            loss = loss_fn(model(x)[valid], y[valid]).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs}: loss={total / len(batches):.4f}", flush=True)

    probabilities = np.concatenate([predict_proba(model, x) for x in val_x])
    thresholds = tune_thresholds(np.concatenate(val_y), probabilities)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save({"weights": model.state_dict(), "thresholds": thresholds.tolist()}, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
