#!/usr/bin/env python3
"""Public metrics, step 2: load time, seconds per prompt and memory of every released model.

Each model runs in its own process, one after the other, limited to --threads cores (the VPS has 2), without the
server's time budget, so every model does its full work. Nothing else should run on the machine meanwhile.

    python scripts/metrics/time_releases.py --v2-dir models/harmonia_v2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess  # nosec B404 - fixed commands only
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

OUT = BASE_DIR / "data" / "v3" / "bench_releases" / "speed.json"
MODELS = ("v1", "v2", "v3", "v4")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes on macOS, kB on Linux


def measure(model: str, v2_dir: Path, threads: int, repeat: int) -> dict:
    import numpy as np
    import torch

    from scripts.v4.time_models import PROMPTS

    torch.set_num_threads(threads)
    start = time.perf_counter()
    if model == "v1":
        from scripts.metrics.benchmark_releases import v1_generator

        generate = v1_generator("synthetic_v1")
    elif model == "v2":
        from src.v2.inference import HarmoniaV2

        v2 = HarmoniaV2(v2_dir, threads=threads)

        def generate(prompt, variation=0):
            return v2.generate(prompt, variation=variation)
    else:
        from src.v3.inference import HarmoniaV3

        v3 = HarmoniaV3(BASE_DIR / "models" / f"harmonia_{model}")
        v3.warm_up()

        def generate(prompt, variation=0):
            return v3.generate(prompt, variation=variation)
    generate(PROMPTS[0])
    load_seconds = time.perf_counter() - start

    seconds, heard = [], []
    for variation in range(repeat):
        for prompt in PROMPTS:
            t = time.perf_counter()
            result = generate(prompt) if model == "v1" else generate(prompt, variation=variation)
            seconds.append(time.perf_counter() - t)
            heard.append(getattr(result, "info", {}).get("heard", 0))
    return {"load_seconds": load_seconds, "mean_seconds": float(np.mean(seconds)),
            "median_seconds": float(np.median(seconds)), "p95_seconds": float(np.percentile(seconds, 95)),
            "generations": len(seconds), "sounds_per_prompt": float(np.mean(heard)), "peak_memory_mb": peak_memory_mb()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, default=BASE_DIR / "models" / "harmonia_v2")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=4, help="passes over the 12 prompts")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", choices=MODELS, default=None, help=argparse.SUPPRESS)  # the child process
    args = parser.parse_args()

    if args.only:
        print(json.dumps(measure(args.only, args.v2_dir, args.threads, args.repeat)))
        return 0

    env = {**os.environ, **{var: str(args.threads) for var in THREAD_VARS}}
    chip = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        chip = subprocess.run(command, capture_output=True, text=True).stdout.strip()  # nosec B603 - fixed command
    report = {"machine": chip, "threads": args.threads, "date": time.strftime("%Y-%m-%d"), "models": {}}
    for model in MODELS:
        command = [sys.executable, __file__, "--only", model, "--v2-dir", str(args.v2_dir), "--threads",
                   str(args.threads), "--repeat", str(args.repeat)]
        done = subprocess.run(command, env=env, capture_output=True, text=True)  # nosec B603 - this script itself
        if done.returncode:
            raise SystemExit(f"{model} failed:\n{done.stderr[-2000:]}")
        report["models"][model] = json.loads(done.stdout.strip().splitlines()[-1])
        print(model, json.dumps(report["models"][model]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
