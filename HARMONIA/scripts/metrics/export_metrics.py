#!/usr/bin/env python3
"""Public metrics, step 3: everything measured -> the files of the website's metrics page.

Reads the judge's scores and the speed of the released models (steps 1 and 2), the team's blind listening rounds,
the deploy's smoke check, the charter and the sample catalogue, and writes `metrics.json` plus one short clip per
model for a few prompts. Nothing is typed by hand except FACTS below, each with its source.

    python scripts/metrics/export_metrics.py --web ~/Harmonia-Web/harmonia-web
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess  # nosec B404 - fixed command only
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src import charter_v3  # noqa: E402

BENCH = BASE_DIR / "data" / "v3" / "bench_releases"
MODELS = ("v1", "v2", "v3", "v4")
SYSTEMS = ("random", *MODELS)
# (measure, prompt set or None for all, score key)
MEASURES = (("real_classes", "fsd", "real_score"), ("text_all", None, "text_score"),
            ("real_descriptions_en", "desc", "real_score"), ("real_descriptions_fr", "desc_fr", "real_score"))
# Blind rounds: key file, ratings folder (one JSON per sound), prompt sets counted, {system: label}
ROUNDS = (
    ("data/v4/listening/key_p5.json", "data/v4/listening/db/ratings", "2026-11-25", None,
     {"v3.3all": "V3", "v4full": "V4.0"}),
    ("data/samples/listening/key_p6.json", "data/samples/listening/db/ratings", "2026-11-25", ("malo", "fsd"),
     {"p6-v4": "V4.0", "p6-s2": "V4.1"}),
)
# Clips of the page: gains and a failure, not the best scores
CLIPS = ("Soft Piano", "Minimoog bass", "church bell", "Glass breaking", "Porte qui claque")
FACTS = {
    # First request after the deploy of 2026-12-07 (model loading included): Actions run 47809492986, smoke_models.py
    "server_first_request_seconds": {"v2": 3.3, "v3": 16.8, "v4": 12.8},
    "server": {"cores": 2, "memory_gb": 7.6, "date": "2026-12-07"},
    # Tests passed in the last CI run of each repository: Actions runs 47809016220, 47837718673, 47531189360,
    # 47845388420
    "tests": [{"part": "AI models", "repo": "Harmonia-AI", "passed": 305},
              {"part": "Plugin and audio engine", "repo": "Harmonia-App", "passed": 212},
              {"part": "API", "repo": "Harmonia-Backend", "passed": 582},
              {"part": "Website", "repo": "Harmonia-Web", "passed": 200}],
    "tests_date": "2026-12-07",
    "released": {"v1": "2026-07-01", "v2": "2026-10-05", "v3": "2026-11-12", "v4": "2026-12-02"},
    # Plugin against the Python reference engine: V3.md, "Le moteur v3 dans le plugin"
    "engine_parity": {"analog_presets": 80, "analog_within_spread": 80, "dx7_voices": 300, "dx7_max_db": -90},
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_ci(values) -> dict:
    """Mean and 95 % bootstrap interval."""
    x = np.asarray(values, dtype=float)
    boot = np.random.default_rng(0).choice(x, size=(4000, len(x))).mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(float(x.mean()), 4), "low": round(float(low), 4), "high": round(float(high), 4), "n": len(x)}


def scores() -> dict:
    runs = {name: load(BENCH / name / "scores.json") for name in SYSTEMS}
    prompts = [r["prompt"] for r in runs["v4"]]
    for name, rows in runs.items():
        if [r["prompt"] for r in rows] != prompts:
            raise SystemExit(f"{name} was run on other prompts than v4")
    measures = {}
    for measure, part, key in MEASURES:
        pick = [i for i, r in enumerate(runs["v4"]) if part is None or r["set"] == part]
        values = {name: np.array([rows[i][key] for i in pick]) for name, rows in runs.items()}
        measures[measure] = {
            "models": {name: mean_ci(v) for name, v in values.items()},
            "gain": {f"{a}_{b}": mean_ci(values[b] - values[a]) for a, b in zip(SYSTEMS, SYSTEMS[1:])},
        }
    real = np.load(BENCH / "judge_classes.npz", allow_pickle=True)
    spread = dict(zip(real["classes"], real["clip_to_centroid"]))
    sounds = []
    for i, row in enumerate(runs["v4"]):
        if row["set"] == "fsd":
            # A class with a single recording has nothing to be compared with: the judge's script gives it 1.0
            alone = spread[row["fsd_class"]] > 0.9999
            sounds.append({"name": row["prompt"], "real": None if alone else round(float(spread[row["fsd_class"]]), 3),
                           **{name: round(runs[name][i]["real_score"], 3) for name in SYSTEMS}})
    measures["real_classes"]["recordings"] = round(float(np.mean([s["real"] for s in sounds if s["real"] is not None])), 4)
    sets = [r["set"] for r in runs["v4"]]
    return {"measures": measures, "sounds": sounds, "prompts": {s: sets.count(s) for s in dict.fromkeys(sets)}}


def listening() -> list:
    rounds = []
    for key, ratings, date, sets, labels in ROUNDS:
        key, notes = load(BASE_DIR / key), {}
        for path in sorted((BASE_DIR / ratings).glob("*.json")):
            item, score = key.get(path.stem), load(path).get("score")
            if item and score and item["system"] in labels and (sets is None or item.get("set") in sets):
                notes.setdefault(item["prompt"], {})[labels[item["system"]]] = score
        pairs = [n for n in notes.values() if len(n) == len(labels)]
        old, new = labels.values()
        diff = [n[new] - n[old] for n in pairs]
        rounds.append({"date": date, "prompts": len(pairs), "old": old, "new": new,
                       "old_mean": round(float(np.mean([n[old] for n in pairs])), 2),
                       "new_mean": round(float(np.mean([n[new] for n in pairs])), 2), "gain": mean_ci(diff),
                       "wins": sum(d > 0 for d in diff), "losses": sum(d < 0 for d in diff),
                       "ties": sum(d == 0 for d in diff)})
    return rounds


def clips(folder: Path) -> list:
    """AAC clips at the same loudness (-20 dBFS RMS over the loudest second, peaks under -1 dBFS)."""
    folder.mkdir(parents=True, exist_ok=True)
    runs = {name: load(BENCH / name / "scores.json") for name in MODELS}
    out = []
    for prompt in CLIPS:
        i = next(i for i, r in enumerate(runs["v4"]) if r["prompt"] == prompt)
        slug = prompt.lower().replace(" ", "-")
        item = {"prompt": prompt, "files": {}, "scores": {}}
        for name in MODELS:
            row = runs[name][i]
            audio, rate = sf.read(BENCH / name / row["wav"], dtype="float32")
            power = np.convolve(audio ** 2, np.ones(rate // 4) / (rate // 4), mode="valid")
            gain = 0.1 / max(np.sqrt(power.max()), 1e-6)
            audio = audio * min(gain, 0.89 / max(float(np.abs(audio).max()), 1e-6))
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "clip.wav"
                sf.write(wav, audio, rate)
                command = ["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", "-b", "96000", str(wav),
                           str(folder / f"{slug}-{name}.m4a")]
                subprocess.run(command, check=True)  # nosec B603 - macOS's own encoder, our own files
            item["files"][name] = f"{slug}-{name}.m4a"
            item["scores"][name] = round(row["text_score"], 3)
        out.append(item)
    return out


def training() -> dict:
    inventory = load(BASE_DIR / "data" / "limits" / "inventory.json")
    catalog = load(BASE_DIR / "samples" / "instruments.json")["instruments"]
    accuracy = load(BASE_DIR / "data" / "samples" / "accuracy" / "all_names5.json")
    return {"dx7_voices": inventory["dx7_voices"], "text_sound_pairs": sum(inventory["prior_pairs"].values()),
            "recordings_imitated": len(load(BASE_DIR / "models" / "harmonia_v4" / "ATTRIBUTION.json")),
            "instruments": len(catalog), "recorded_notes": sum(i["regions"] for i in catalog),
            "instrument_family": {"right": accuracy["right"], "titles": accuracy["titles"]}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", type=Path, required=True, help="the website's package (harmonia-web/)")
    args = parser.parse_args()

    releases = load(BASE_DIR / "models" / "release.json")
    charter = charter_v3.load()
    size = {"v1": (BASE_DIR / "saved_models" / "model_synthetic_v1.pth").stat().st_size,
            **{m: releases[f"harmonia_{m}"]["bytes"] for m in MODELS[1:]}}
    analog, dx7 = len(charter.engine_params("analog")), len(charter.engine_params("dx7"))
    speed = load(BENCH / "speed.json")
    report = {
        "date": datetime.date.today().isoformat(),
        "models": [{"id": m, "released": FACTS["released"][m], "download_mb": round(size[m] / 1e6),
                    "seconds": round(speed["models"][m]["mean_seconds"], 4),
                    "p95_seconds": round(speed["models"][m]["p95_seconds"], 4),
                    "memory_gb": round(speed["models"][m]["peak_memory_mb"] / 1000, 2),
                    "server_first_request": FACTS["server_first_request_seconds"].get(m)} for m in MODELS],
        "speed": {k: speed[k] for k in ("machine", "threads", "date")} | {"generations": speed["models"]["v4"]["generations"]},
        "server": FACTS["server"],
        **scores(),
        "listening": listening(),
        "training": training(),
        "charter": {"version": charter.version, "parameters": len(charter.params), "analog": analog, "dx7": dx7},
        "engine_parity": FACTS["engine_parity"],
        "tests": FACTS["tests"], "tests_date": FACTS["tests_date"],
    }
    report["clips"] = clips(args.web / "public" / "metrics-audio")
    target = args.web / "src" / "features" / "metrics" / "metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
