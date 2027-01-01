# HARMONIA

AI-powered VST parameter generator for JUCE/C++ plugins.

Harmonia turns a text prompt (for example, `"Soft Piano"` or `"Aggressive Bass"`) into the parameters of a synthesizer preset. v1 and v2 answer with 20 normalized parameters (`0.0` to `1.0`), v3 and v4 with the parameters of the current plugin.

## Features

- **v2 model (`harmonia_v2`)**: multilingual prompts (French/English), presets selected by *listening* to the synth with CLAP, ONNX-only inference. See [V2.md](V2.md).
- **v3 (`harmonia_v3`, prerelease `ai-v3.3.0`)**: real human-made presets (DX7, Surge XT, OB-Xf) and imitations of real recordings, 46-parameter analog engine plus a DX7 mode, presets generated and refined from text. Served next to the v1 models; needs the plugin with the v3 engine. See [V3.md](V3.md).
- **v4 (`harmonia_v4`)**: the v3 run time and plugin, with weights trained on the uploaders' own descriptions of real recordings (French and English) and 879 imitations of real recordings; better than v3.3 for an independent judge at the same speed. See [V4.md](V4.md).
- **v1**: text-to-parameter inference with a lightweight BERT encoder (`prajjwal1/bert-tiny`). Its weights are in the repository.
- Flask API for realtime plugin integration
- API health endpoint (`GET /health`) + payload validation on `POST /generate`
- Latest evaluation endpoint (`GET /metrics/latest`)
- Synthetic dataset generator, and dataset preparation from raw text dumps
- Native training support for large `.npy` datasets (numpy object arrays)
- Manual training + benchmark history + validation metrics reports
- Optional auto-training watchdog pipeline

## Project layout

```text
HARMONIA/
├── benchmarks/          Prompts and evaluation reports
├── charter/             Description of the plugin parameters
├── data/                Raw and processed datasets
├── metrics_dashboard/   Old online dashboard
├── models/              v2, v3 and v4 models, once downloaded
├── native/              DX7 renderer (C++)
├── samples/             Catalog of the recorded instruments
├── saved_models/        v1 models
├── scripts/             Server, training, generation, downloads
├── src/                 Models, synth engine, preset readers
└── tests/               Pytest tests
```

## Installation

You need Python 3.12, the version that the CI uses. Every command below runs from `HARMONIA/`.

```bash
cd HARMONIA
make setup
source .venv/bin/activate
```

`make setup` creates `.venv` and installs `requirements-ci.txt` and `requirements-dev.txt`. The Makefile expects Linux, macOS or WSL. Without `make`, or on Windows:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-ci.txt -r requirements-dev.txt
```

To run the server only, `requirement.txt` is enough.

## Tests

```bash
make check
```

It is the same as the three commands that the CI runs (`.github/workflows/harmonia-ci.yml`, on every pull request and on every push to `dev` and `main`):

```bash
python -m pytest -q
python -m bandit -q -r scripts src
python -m compileall scripts src tests
```

To run a single file: `python -m pytest -q tests/test_server.py`.

## Use the v4 model

A fresh clone serves the v1 models. The others are downloaded from the GitHub releases of this repository, and checked against the sha256 in `models/release.json`:

```bash
python scripts/v2/fetch_model.py --model harmonia_v4     # 613 MB, in models/harmonia_v4/
python scripts/samples/fetch_pack.py --pack listen       # 0.14 GB, the recorded instruments it listens to
HARMONIA_DEFAULT_MODEL=harmonia_v4 python scripts/server.py
```

`harmonia_v2` and `harmonia_v3` install the same way. You can also keep the default model and send `"model_name": "harmonia_v4"` in a request. Sounds of the DX7 mode need one more build, described in [native/dx7/README.md](native/dx7/README.md). The [Dockerfile](Dockerfile) does all of this. Settings and request format: [DOC.md](DOC.md).

`scripts/generate.py` only uses the v1 models.

## Quickstart (v1)

Generating and serving work right after the installation: steps 1 and 2 are only needed to train a new model.

### 1) Prepare a dataset

The repository does not contain the original training data. To build a synthetic dataset:

```bash
make synthesize-dataset          # data/processed/synthetic_dataset.charter.npy
```

If you have your own raw dump, place it in `data/raw/my_raw_dump.txt`, then run `python scripts/prepare_dataset.py`. It writes `data/processed/presets.json`.

### 2) Train a model

```bash
make train-fast                  # smoke test: 1 epoch
make train-good                  # better quality baseline: 20 epochs
```

Both use the synthetic dataset. With another dataset (`.json`, or `.npy` holding a list of dicts):

```bash
HARMONIA_DATASET_PATH=/absolute/path/to/your_presets.npy python scripts/train.py
```

The script asks for a model name: leave it empty for an automatic one.

Outputs:
- `saved_models/<model_name>.pth`
- `saved_models/<model_name>.meta.json`
- the previous model, moved to `saved_models/archive/`
- `saved_models/latest_model.json`
- `benchmarks/history.json`
- `benchmarks/reports/eval_*.json`

### 3) Generate via CLI

```bash
python scripts/generate.py "Soft Piano" --output preset.json
```

### 4) Run API server

```bash
python3 scripts/server.py
```

Endpoint: `POST http://127.0.0.1:5000/generate`

Refine: `POST http://127.0.0.1:5000/refine-preset` with the current `parameters` and the `locked_params` to keep (see `DOC.md`)

Health check: `GET http://127.0.0.1:5000/health`

Latest metrics: `GET http://127.0.0.1:5000/metrics/latest`

Request body:

```json
{
  "prompt": "Dark Reese Bass"
}
```

Validation rules:
- `prompt` is required and must be a string
- empty/whitespace prompt returns `400`
- prompt length is capped to `512` chars
- prompts exceeding model token context (default `32` tokens) are rejected with `400`
- if model weights are unavailable, API returns `503`

`/health` and `/generate` expose `model_version` and `model_hash`.
`/metrics/latest` exposes the latest benchmark entry and latest evaluation report payload.

### 5) View benchmark history

```bash
python3 scripts/benchmark_viewer.py
```

## Reproducible training

Training now uses a deterministic seed (`HARMONIA_SEED`, default `42`).

```bash
HARMONIA_SEED=123 python3 scripts/train.py
```

Validation split can be configured with `HARMONIA_VAL_SPLIT` (default `0.2`):

```bash
HARMONIA_SEED=123 HARMONIA_VAL_SPLIT=0.25 python3 scripts/train.py
```

You can also tune training speed/quality:

```bash
source .venv/bin/activate
HARMONIA_DATASET_PATH=data/cleaned_dataset.npy HARMONIA_EPOCHS=120 HARMONIA_BATCH_SIZE=16 python scripts/train.py
```

### How long will training take?

From the latest observed local run on `data/cleaned_dataset.npy`:
- `1 epoch` on `52,763` presets took about `25s`.

Rough estimate on the same machine/profile:
- `1 epochs` -> about `1-2 min`
- `10 epochs` -> about `10-15 min`
- `20 epochs` -> about `15-20 min`

Actual time can vary with CPU load, batch size, and model cache state.

Benchmark entries include dataset split and evaluation metadata. Per-parameter MAE/MSE are written to `benchmarks/reports/`.

You can force a model version name with `HARMONIA_MODEL_VERSION`; otherwise training auto-generates one.

Trained metadata now carries `param_keys`, `plugin_param_count`, and `tokenizer_max_length`, and the API/CLI read these dynamically at inference time.
For `.npy` datasets, `param_keys` are auto-extracted from `continuous + binary + categorical` and ordered deterministically.

## Metrics at every step

Local metrics after each training run:

```bash
make metrics-local
```

One-command local pipeline (checks + fast train + metrics + generation):

```bash
make pipeline-local
```

Run one CLI generation test:

```bash
make generate-cli
make generate-cli PROMPT="Huge dark bass with short release" OUTPUT=data/processed/presets/bass_test.json
```

Estimate expected training duration from your benchmark history:

```bash
make estimate-train-time
```

API metrics (when server is running):

```bash
make metrics-api
```

Automatic metrics push is enabled after training when a report exists.
It uses `metrics_dashboard/.env` or the `METRICS_TOKEN` environment variable.
Without a token, nothing is sent. Set `HARMONIA_PUSH_METRICS=0` to turn it off. The CI does not send anything.

### Dashboard live (harmonia.mcoet.com)

```bash
make dashboard-stats     # snapshot complet + push
make dashboard-snapshot  # snapshot local only
make dashboard-serve
```

`train.py`, `generate.py`, `prepare_dataset.py` and `server.py` store their events in `metrics_dashboard/events/`. `make push-metrics` sends them to the dashboard, with a token. To record another command:

```bash
scripts/harmonia.sh make check
scripts/harmonia.sh python scripts/train.py
```

Read `metrics_dashboard/README.md` for details.

Test the generation endpoint, with the server running:

```bash
curl -sS -X POST http://127.0.0.1:5000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Huge dark bass with short release"}' | python -m json.tool
```

## Auto-training (optional)

Run watcher:

```bash
python3 scripts/auto_trainer.py
```

Drop `.txt` files into `data/raw/drop_zone/`.

## Production serving (recommended)

```bash
gunicorn --bind 127.0.0.1:5000 --workers 2 --threads 4 scripts.server:app
```

## Current limitations

- No model registry service yet (metadata is local JSON files only).
- `scripts/server.py` starts the Flask development server: use gunicorn in production.

