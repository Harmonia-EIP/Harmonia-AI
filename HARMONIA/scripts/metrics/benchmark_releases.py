#!/usr/bin/env python3
"""Public metrics, step 1: the first models on the same prompts as V3 and V4.

scripts/v3/benchmark_v3.py runs the generative models (V3, V4). This script runs the older ones, which answer a
20-parameter preset, on the same prompts and writes their sounds in the same layout, so that
scripts/v3/benchmark_judge_v3.py can score every released model together. Their presets are converted by the
charter's rules and played by the current engine, as today's plugin does when it loads them. `random` draws the
20 parameters uniformly: the floor any model has to beat.

    python scripts/metrics/benchmark_releases.py --v2-dir models/harmonia_v2
    .venv-judge/bin/python scripts/v3/benchmark_judge_v3.py v4 v3 v2 v1 v1_charter random --dir data/v3/bench_releases
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from scripts.v3 import benchmark_v3  # noqa: E402
from src import charter_v3  # noqa: E402
from src.charter import PARAM_NAMES, normalise_vector  # noqa: E402

OUT_DIR = BASE_DIR / "data" / "v3" / "bench_releases"
SETS = ("malo", "fsd", "desc", "desc_fr")


def v1_generator(model_key: str):
    import torch
    from scripts import server

    runtime = server._get_runtime(model_key)
    if not runtime.ready:
        raise RuntimeError(f"{model_key} unavailable: {runtime.error}")

    def generate(prompt: str):
        inputs = runtime.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=runtime.tokenizer_max_length)
        with torch.no_grad():
            return normalise_vector(runtime.model(inputs["input_ids"], inputs["attention_mask"])[0].tolist())

    return generate


def v2_generator(model_dir: Path):
    from src.v2.inference import HarmoniaV2

    model = HarmoniaV2(model_dir)
    return lambda prompt: model.generate(prompt).values


def random_values(prompt: str):
    seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
    return normalise_vector(list(np.random.default_rng(seed).uniform(size=len(PARAM_NAMES))))


def as_v3_preset(values) -> dict:
    """The charter-v3 preset the plugin makes of a 20-parameter one."""
    physical = charter_v3.upgrade_v2_normalized(dict(zip(PARAM_NAMES, values)))
    return charter_v3.make_preset("analog", physical, "benchmark")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, default=BASE_DIR / "models" / "harmonia_v2")
    parser.add_argument("--fsd50k", type=Path, default=Path.home() / "Datasets" / "FSD50K")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    systems = {"v1": v1_generator("synthetic_v1"), "v1_charter": v1_generator("charter_v1"),
               "v2": v2_generator(args.v2_dir), "random": random_values}
    todo = benchmark_v3.prompts(args.fsd50k, sets=SETS)
    for name, generate in systems.items():
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, row in enumerate(todo):
            start = time.perf_counter()
            values = generate(row["prompt"])
            seconds = time.perf_counter() - start
            preset = as_v3_preset(values)
            audio = np.nan_to_num(benchmark_v3.play(preset)).astype(np.float32)
            sf.write(folder / f"{i:04d}.wav", audio, benchmark_v3.SR)
            rows.append({**row, "wav": f"{i:04d}.wav", "engine": "analog", "similarity": float("nan"),
                         "seconds": round(seconds, 4), "peak": float(np.abs(audio).max()),
                         "parameters": preset["parameters"]})
        (folder / "generations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        silent = sum(r["peak"] < 1e-3 for r in rows)
        print(f"{name}: {len(rows)} prompts, {silent} silent", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
