# Farm sound event detection

Detect dog, cat, sheep, cow and rooster calls in a continuous WAV recording. Several animals can be active at the same time. For each recording the pipeline writes a JSON event list (`event_start`, `event_end`, `animal`, in seconds from the start of the file) and a PNG with the mel spectrogram on top and one timeline lane per animal below. "Background" is simply the absence of any active animal.

Two independent systems are provided:

- **Classic**: hand-crafted frame features + one XGBoost classifier per animal.
- **Deep learning**: CRNN (CNN on log-mel + bidirectional GRU) with 5 sigmoid outputs.

Both share the same post-processing (frames to events) and the same evaluation code. See [the assignment](project_description.md) for the deliverables.

## Quick start (day J)

```bash
source .venv/bin/activate
python run_pipeline.py path/to/recording.wav                # both models
python run_pipeline.py path/to/recording.wav --model dl     # CRNN only
python run_pipeline.py path/to/recording.wav --model classic
```

Outputs go to `outputs/<recording>_<model>.json` and `outputs/<recording>_<model>.png` (use `--out DIR` to change the folder). Any sample rate or channel count is accepted (resampled to 22.05 kHz mono). A 60 s file takes about 2 to 3 seconds per model on a laptop CPU.

The pipeline needs these files, which are committed so that no retraining is needed: `models/classic.joblib`, `models/dl.pt`, `models/postprocess_classic.json`, `models/postprocess_dl.json`.

Example JSON:

```json
[
  {"event_start": "2.40", "event_end": "3.10", "animal": "sheep"},
  {"event_start": "2.80", "event_end": "5.50", "animal": "dog"}
]
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Repository layout

```
dataset/             seed dataset (ESC-50 subset: 5 animal classes + "others")
annotations/         segments.csv (event boundaries), split.csv (train/val/test by source), fixes.csv (manual corrections)
src/                 config, data preparation, scene generator, features, models, post-processing, evaluation
models/              trained models and post-processing parameters
run_pipeline.py      wav -> JSON + figure
data_synth/          generated scenes and feature caches (git-ignored)
outputs/             generated reports and figures (git-ignored)
```

## Rebuild everything

```bash
python -m src.prepare                                   # propose event boundaries for the seed clips
python -m src.finalize                                  # apply annotations/fixes.csv + split by source
python -m src.synth --n_train 100 --n_val 20 --n_test 20
python -m src.model_classic                             # train XGBoost (cache of features in data_synth/)
python -m src.model_dl                                  # train CRNN
python -m src.tune_postprocess --model classic          # tune post-processing on val
python -m src.tune_postprocess --model dl
```

If the scenes are regenerated, delete `data_synth/cache_*.npz` first, otherwise the feature caches are stale. All random seeds are fixed (`SEED = 42` in `src/config.py`).

Final evaluation, to run **once** after everything is frozen:

```bash
python -m src.tune_postprocess --model classic --eval test
python -m src.tune_postprocess --model dl --eval test
python -m src.analyze --model classic --split test      # failure analysis (descriptive only)
python -m src.analyze --model dl --split test
```

## Method

**Data.** The seed (40 clips per animal, 80 background clips) is too small and its clips are 5 s long, often padded with digital silence. Event boundaries were detected with a high-passed RMS envelope and a hysteresis threshold, then reviewed on spectrograms and corrected by hand (`annotations/fixes.csv`). The train/val/test split (70/15/15) is made **per recording source**, so two clips from the same recording never end up in different splits.

**Synthetic scenes.** 60 s scenes are generated per split with exact labels: a background made of crossfaded `others` clips plus a pink-noise floor (never digital silence), 4 to 12 animal events cut on their annotated boundaries, SNR between 3 and 20 dB, at most 3 simultaneous animals, about 16 to 20 % of active frames with 2 or more animals, and 10 % of scenes with no animal ("say nothing"). Events and backgrounds only come from clips of the same split.

**Classic model.** 20 MFCC and deltas, spectral centroid, bandwidth, rolloff, flatness, spectral contrast, zero-crossing rate and RMS on 46 ms windows with a 20 ms hop, plus rolling mean and standard deviation over 0.5 s (159 features). Each feature is median-normalized per scene to remove the level and timbre of the background. One XGBoost per animal, so overlapping calls are handled naturally.

**CRNN.** Log-mel (64 bands, 20 ms hop, median-normalized per scene), three convolution blocks that pool along frequency only (time resolution stays at 20 ms), a bidirectional GRU and 5 sigmoid outputs (375k parameters). Trained on random 10 s crops with frequency masking and gain jitter, `BCEWithLogits` with class weights, early stopping on validation F1. Inference runs on the whole recording.

**From frame probabilities to events** (`src/postprocess.py`, applied per animal independently, parameters tuned on validation):

1. median filter on the probabilities (removes isolated blips),
2. hysteresis threshold: an event starts when the probability reaches the threshold and extends down to 0.6 x threshold (keeps the decaying tail of calls),
3. gap filling: two detections of the same animal closer than `gap_s` are merged,
4. minimum duration: shorter detections are dropped.

| | thresholds (dog, cat, sheep, cow, rooster) | median filter | gap filling | min duration |
|---|---|---|---|---|
| Classic | 0.25, 0.25, 0.75, 0.70, 0.45 | 0.2 s | 0.35 s | 0.4 s |
| CRNN | 0.15, 0.45, 0.80, 0.90, 0.70 | 0.4 s | 0.2 s | 0.4 s |

Gap filling stays below 0.6 s because the generator keeps two events of the same animal at least 0.6 s apart. This is a bias of the synthetic data.

**Event metric.** A predicted event is a true positive if it matches an unused reference event of the same animal with its onset **and** its offset within +/- 0.5 s (greedy one-to-one matching, `src/evaluate.py`). The "onset only" score relaxes the offset condition.

## Results

Macro F1 over the five animals, at event level, on the 20 held-out synthetic scenes. Post-processing was tuned on validation; test was evaluated once with frozen parameters (git tag `frozen-before-test`).

| | Val strict | Test strict | Test onset only |
|---|---|---|---|
| Classic | 0.435 | 0.463 | 0.583 |
| CRNN | 0.505 | 0.603 | 0.654 |

Without post-processing, the validation macro F1 is 0.207 (classic) and 0.413 (CRNN): post-processing matters most for the classic model, which produces many isolated false detections.

Per-class event F1 on test (strict):

| | dog | cat | sheep | cow | rooster |
|---|---|---|---|---|---|
| Classic | 0.52 | 0.14 | 0.71 | 0.36 | 0.57 |
| CRNN | 0.39 | 0.45 | 0.80 | 0.53 | 0.85 |

**Read these numbers with care.** The test split holds only 3 to 6 recording sources per animal and 142 events, and per-class scores swing a lot between validation and test (cow is the best class on validation and the weakest on test for the classic model). What is consistent across both splits is the ranking of the models on most classes: the CRNN is more stable and places event boundaries better, while XGBoost is slightly better on dog.

## Where the system fails

From `src/analyze.py` on validation and test:

- **Low SNR and overlap.** For the classic model, strict recall is 0.22 below 6 dB SNR against 0.68 above 15 dB. For the CRNN the effect of SNR is weaker, but overlapping animals still cost about 10 points of strict recall.
- **Event boundaries.** Most detected events are well located (median onset error under 0.1 s), but a tail of badly placed offsets (90th percentile about 0.5 to 0.7 s on test) turns detections into strict errors. Offsets are harder than onsets because calls fade out.
- **Dog.** Dog is well recognized but often badly segmented: many reference events are 5 s clips of several barks annotated as one block, while the models split the bursts. A wider gap-filling for dog was tested and gave no useful gain, so it was not kept.
- **Confusions.** The classic model often predicts rooster when a dog is present; the CRNN predicts dog next to sheep or cow events. Only 8 of 70 false detections of the CRNN on test are pure background, so the system mostly knows when to say nothing.
- **Cow on test.** The CRNN misses about half of the cow events; its cow threshold (0.9) is very high and was tuned on only 6 sources.

## Limitations

- Training and evaluation use synthetic mixtures of the seed recordings (about 25 recording sources per animal). A real farm has different microphones, wind, quieter calls and sounds absent from the seed, so real-world performance is likely lower than the numbers above. This is the main unknown.
- No external recordings were added. A Freesound sourcing was planned (CC0 / CC-BY only, with a source registry), but the material delivered was derived from the seed itself and was not used, to avoid duplicates and a domain mismatch.
- Validation and test are small, so scores are noisy and not comparable at the level of a few points.

## Attribution

The seed dataset is a subset of [ESC-50](https://github.com/karolpiczak/ESC-50) (see its page for licensing and attribution).