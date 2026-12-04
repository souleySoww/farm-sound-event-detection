# Run the 25-call demo

Run these commands from the repository root with Python 3.12. On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.synth
python -m src.model_deep
python -m src.detect demo/farm_25_calls.wav --model deep --output-dir outputs/team_demo
```

On Windows, use `py -3.12 -m venv .venv` and activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The remaining commands are the same.

Training uses the original seed dataset and its existing split. Run the first five commands once per checkout. To score another WAV, rerun the last command with its path. The output folder contains `farm_25_calls_deep.json` and `farm_25_calls_deep.png`. Compare the predictions with `farm_25_calls_reference.json`, which lists the 25 reference call placements. Predictions can contain extra or missed events.

The demo WAV contains five denoised call excerpts per animal. The ZIP contains the 25 individual WAVs and their source registry. The original filenames and split assignments are identified in its `sources.json`. These excerpts derive from the project's [ESC-50](https://github.com/karolpiczak/ESC-50) seed audio. Their original source and attribution information can be traced through the ESC-50 metadata.
