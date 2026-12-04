# Farm sound event detection

Detect dog, cat, sheep, cow and rooster calls in a continuous WAV recording. Both models support simultaneous calls and output a JSON event list and a PNG spectrogram with a timeline for each animal. Event timestamps are in seconds from the beginning of the file. Background is represented by frames with no active animal.

## Run the 25-call demo

Clone the `farm-sound-defense` branch to get the combined WAV and all 25 individual clips.

```bash
git clone --branch farm-sound-defense https://github.com/souleySoww/farm-sound-event-detection.git
cd farm-sound-event-detection
```

On macOS or Linux, install Python 3.12 and run these setup and training commands once per checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.synth
python -m src.model_deep
```

With the environment active, run detection on all 25 calls in a single recording:

```bash
python -m src.detect demo/farm_25_calls.wav --model deep --output-dir outputs/team_demo
```

The command creates `farm_25_calls_deep.json` and `farm_25_calls_deep.png` under `outputs/team_demo/`. The [reference JSON](demo/farm_25_calls_reference.json) contains five call placements per animal. The tested model returned 53 detections for the 25 placements. The [individual clips ZIP](demo/selected-animal-calls.zip) includes the cleaned WAVs and their source registry. See the [demo guide](demo/README.md) for Windows setup.

## Run both models on a held-out scene

Train both models using the rebuild steps below before running the comparisons.

On macOS, XGBoost requires the OpenMP runtime. Install it with `brew install libomp`, or, if your environment already contains scikit-learn’s OpenMP library, expose it in the current shell:

```bash
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

```bash
source .venv/bin/activate
python -m src.detect data_synth/test/scene_0000.wav --model deep
python -m src.detect data_synth/test/scene_0000.wav --model classic
```

Replace the demo WAV path with your recording. Results go to `outputs/<recording>_<model>.json` and `outputs/<recording>_<model>.png`. Use `--output-dir` to choose another folder.

## Rebuild and evaluate

Use Python 3.12 and set up OpenMP as shown above if needed. The commands below use the committed `annotations/segments.csv` and `annotations/split.csv` and the supplied ESC-50 subset.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.synth
python -m src.model_classic
python -m src.model_deep
python -m src.evaluate --model classic
python -m src.evaluate --model deep
```

The generator creates 100 train, 20 validation and 20 test recordings of one minute each. It replaces its numbered scenes and invalidates the feature caches on reruns. If editing the seed annotations, run `python -m src.prepare` to propose energy-based segments, review them and record overrides in `annotations/fixes.csv`, then run `python -m src.finalize` before rebuilding. See [the assignment](project_description.md) for the deliverables and [ESC-50](https://github.com/karolpiczak/ESC-50) for the seed dataset’s attribution and licensing.

Generated scenes, checkpoints and reports are ignored by Git. Rebuild them after a fresh clone.

## How it works

- The classic detector uses MFCCs, spectral measurements and 500 ms rolling context with five independently trained XGBoost classifiers.
- The CRNN uses log-mel features, convolutional frequency pooling and a bidirectional GRU with five sigmoid outputs. It processes five-second chunks with extra context at inference boundaries.
- The split preserves disjoint recording sources. Validation frames set the per-animal score thresholds. The decoder uses a five-frame median filter, bridges gaps of up to 180 ms and drops detections shorter than 120 ms. Each animal is decoded independently.
- Event scoring matches each prediction at most once to a same-class reference. Both onset and offset must be within 500 ms. The evaluation commands save per-class frame and event scores to CSV.

Training and testing use synthetic mixtures of seed recordings. The held-out sources test generalization within that dataset. A real farm may have quieter calls, different microphones, wind and overlapping sources absent from the seed. The Freesound sourcing brief describes a separate collection task. No external recordings have been added to this run.

## Local test results

On the 20 held-out synthetic recordings, macro event F1 was **0.436 for XGBoost** and **0.489 for the CRNN**, using the 500 ms tolerance at both boundaries. Cow was the weakest class at the event level for both models. Dog produced the most false detections. See the per-class CSVs in `outputs/` after evaluation.
