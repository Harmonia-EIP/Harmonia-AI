#!/usr/bin/env python3
"""What limits Harmonia's training: data, model size, the synth engine or the listener? (#49)

Each part retrains a piece of the model in several ways, or compares measures that already exist, so that a
new batch of data or a bigger machine can be judged before it is paid for. LIMITS.md tells how to read it.

- `generator`: the analog generator, s2's recipe (bank presets, imitations of recordings, the prior's aims for
  their texts), trained on a part of its data, smaller or larger, shorter or longer, with other seeds. Measured
  on 15 % of the imitated recordings, kept out of every run: its denoising loss there and on as many training
  recordings (the gap says whether it learns by heart), how close its drawn presets sound to each recording next
  to the search's own imitation of it (the ceiling), and how often it plays an instrument of the right family for
  the titles of the eval split (as scripts/samples/instrument_accuracy.py, from the recording's sound and from
  its title).
- `prior`: the text -> sound prior trained on a part of its pairs, smaller or larger, longer. Split by
  recording: a held-out text is about a sound never seen. Cosine and recall@10 there and on training pairs.
- `engine`: how close the imitation search came to each recording, next to how close other real recordings of
  the same class are to it. Where the search stays far below them, the engine is what fails, not the AI.
- `inventory`: what the model learnt from, and FSD50K's free recordings never imitated yet.
- `ear`: does the automatic judge (MS-CLAP, scripts/v3/benchmark_judge_v3.py) agree with a blind listening
  round, and what is the smallest difference such a round can tell apart.
- `report`: the verdicts, from what the other parts wrote.

Results go to data/limits/<part>.json, one entry per run, saved as each run ends; a run already measured is
skipped (--force measures it again).

    python scripts/v3/learning_curves.py generator
    python scripts/v3/learning_curves.py generator --runs base,imit50 --force
    python scripts/v3/learning_curves.py prior
    python scripts/v3/learning_curves.py engine
    python scripts/v3/learning_curves.py inventory
    python scripts/v3/learning_curves.py ear --key data/samples/listening/key_p6.json \\
        --ratings data/samples/listening/db/ratings
    python scripts/v3/learning_curves.py report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

OUT = BASE_DIR / "data" / "limits"
S2 = BASE_DIR / "data" / "samples" / "models" / "all_names5"  # the model whose recipe is measured
RECORDINGS = (BASE_DIR / "data" / "v3" / "matched_fsd" / "fsd.jsonl",
              BASE_DIR / "data" / "samples" / "matched_fsd" / "fsd.jsonl")
PRIOR = BASE_DIR / "data" / "samples" / "prior" / "names5.pt"
INSTRUMENT_PAIRS = BASE_DIR / "data" / "samples" / "instrument_pairs.npz"
TEXT_STUDENT = BASE_DIR / "data" / "v4" / "text_student"
DESCRIPTIONS = BASE_DIR / "data" / "v4" / "descriptions.jsonl"
FSD50K = Path.home() / "Datasets" / "FSD50K"
BENCH = BASE_DIR / "data" / "v3" / "bench"
HELD_OUT = 0.15  # generator: share of the imitated recordings no run learns from
PRIOR_HELD_OUT = 0.08  # prior: share of the sounds (recordings, presets) no run learns from
DRAWS = 8
EVAL = 2000  # pairs the prior is measured on (one per sound)

GENERATOR = {"imitations": 1.0, "bank": 1.0, "width": 512, "depth": 4, "steps": 15000, "seed": 42}
GENERATOR_RUNS = {
    "base": {}, "seed1": {"seed": 1}, "seed2": {"seed": 2},
    "imit0": {"imitations": 0.0}, "imit25": {"imitations": 0.25}, "imit50": {"imitations": 0.5},
    "bank25": {"bank": 0.25}, "bank50": {"bank": 0.5},
    "width256": {"width": 256}, "width1024": {"width": 1024}, "depth8": {"depth": 8},
    "steps5k": {"steps": 5000}, "steps45k": {"steps": 45000}, "steps90k": {"steps": 90000},
    "steps180k": {"steps": 180000},
    "width1024_steps45k": {"width": 1024, "steps": 45000},
}
PRIOR_SETUP = {"data": 1.0, "width": 1024, "depth": 3, "epochs": 12, "seed": 42}
PRIOR_RUNS = {
    "base": {}, "seed1": {"seed": 1}, "seed2": {"seed": 2},
    "data12": {"data": 0.125}, "data25": {"data": 0.25}, "data50": {"data": 0.5},
    "width512": {"width": 512}, "width2048": {"width": 2048}, "depth6": {"depth": 6}, "epochs36": {"epochs": 36},
}


# --- pure helpers (tests/test_learning_curves.py) -------------------------------------------------------------

def split_groups(groups: np.ndarray, held_out: float, seed: int = 0):
    """(train rows, held-out rows): every row of a group (one recording, one preset) falls on the same side."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    out = np.random.default_rng(seed).permutation(unique)[:int(round(held_out * len(unique)))]
    mask = np.isin(groups, out)
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def nested_part(items: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """The first `fraction` of `items` in one fixed shuffled order (sorted): a quarter lies inside the half, the
    half inside the whole, so a curve compares more data, not other data."""
    order = np.random.default_rng(seed).permutation(np.asarray(items))
    return np.sort(order[:int(round(fraction * len(order)))])


def audio_groups(audio: np.ndarray) -> np.ndarray:
    """One id per distinct sound: pairs that share a sound (a recording's title, label, descriptions) share it."""
    seen: dict = {}
    return np.array([seen.setdefault(row.tobytes(), len(seen)) for row in np.asarray(audio, dtype=np.float16)])


def one_per_group(rows: np.ndarray, groups: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """Up to `count` rows, at most one per group (a recall among them has a single right answer)."""
    rows = np.random.default_rng(seed).permutation(rows)
    _, first = np.unique(groups[rows], return_index=True)
    return np.sort(rows[np.sort(first)][:count])


def setup_of(defaults: dict, change: dict) -> dict:
    unknown = set(change) - set(defaults)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    return {**defaults, **change}


def spearman(a, b) -> float:
    """Rank correlation (ties share their mean rank)."""
    def ranks(x):
        x = np.asarray(x, dtype=float)
        order = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(len(x), dtype=float)
        for v in np.unique(x):
            r[x == v] = r[x == v].mean()
        return r
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pairwise_agreement(items) -> tuple:
    """items: [(prompt, ear score, judge score)]. For two sounds of one prompt that the ear rated differently, does
    the judge prefer the same one? Returns (share agreeing, pairs counted)."""
    by_prompt = defaultdict(list)
    for prompt, ear, judge in items:
        by_prompt[prompt].append((ear, judge))
    agree = total = 0
    for sounds in by_prompt.values():
        for i in range(len(sounds)):
            for j in range(i + 1, len(sounds)):
                (e1, j1), (e2, j2) = sounds[i], sounds[j]
                if e1 == e2:
                    continue
                total += 1
                agree += (e1 - e2) * (j1 - j2) > 0
    return (agree / total if total else float("nan")), total


def detectable(sd: float, prompts: int, z_alpha: float = 1.96, z_power: float = 0.84) -> float:
    """Smallest mean difference between two systems a round of `prompts` paired prompts detects (5 %, 80 %)."""
    return (z_alpha + z_power) * sd / np.sqrt(prompts)


def prompts_needed(sd: float, difference: float, z_alpha: float = 1.96, z_power: float = 0.84) -> int:
    return int(np.ceil(((z_alpha + z_power) * sd / difference) ** 2))


def verdict(gain: float, noise: float) -> str:
    """A change is real when it moves the measure by more than twice the spread between seeds."""
    if not np.isfinite(gain):
        return "n/a"
    threshold = 2 * max(noise, 1e-6)
    if gain > threshold:
        return "helps"
    if gain < -threshold:
        return "hurts"
    return "no effect"


# --- shared pieces ---------------------------------------------------------------------------------------------

def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def load_results(part: str) -> dict:
    path = OUT / f"{part}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_result(part: str, name: str, result: dict) -> None:
    results = load_results(part)
    results[name] = result
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{part}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def eval_targets():
    """(titles of the eval split's instrument recordings, CLAP of each recording) for the instrument measure."""
    from scripts.samples.instrument_accuracy import eval_titles

    titles = eval_titles(FSD50K, 30)
    z = np.load(BASE_DIR.parent / ".worktrees" / "ai-v2" / "HARMONIA" / "data" / "v2" / "fsd50k_eval.npz")
    heard = {str(f): e for f, e in zip(z["fname"], normalize(z["emb"].astype(np.float32)))}
    return titles, heard


def instrument_share(model, titles, targets) -> float:
    """Mean over classes of the share of draws playing a recorded instrument of the class's family."""
    from scripts.samples.instrument_accuracy import CLASS_FAMILY
    from src.samples.player import instrument_ids
    from src.v3 import codecs

    family = {i["id"]: i["family"] for i in
              json.loads((BASE_DIR / "samples" / "instruments.json").read_text(encoding="utf-8"))["instruments"]}
    ids = instrument_ids()
    per_class = defaultdict(list)
    for k, ((_, leaf, _), target) in enumerate(zip(titles, targets)):
        drawn = model._draw("analog", target, DRAWS, seed=k)
        choices = [int(codecs.analog_decode(v, model.timbres)[codecs.INSTRUMENT]) for v in drawn]
        per_class[leaf].append(np.mean([c > 0 and family[ids[c]] == CLASS_FAMILY[leaf] for c in choices]))
    return float(np.mean([np.mean(v) for v in per_class.values()]))


def load_model():
    from src.v3.inference import HarmoniaV3, Settings

    return HarmoniaV3(S2, settings=Settings(), listener=object())


class Ears:
    """Plays presets as the imitation search did (one note) and hears them with CLAP."""

    def __init__(self):
        from src.v2.clap_audio import ClapEmbedder

        self.clap = ClapEmbedder(half=True)

    def __call__(self, physical: np.ndarray):
        from scripts.v3.match_recordings import HOLD_SECONDS, NOTE, SR, TOTAL_SECONDS
        from src.synth.engine_v3 import render_batch

        audio = np.nan_to_num(render_batch(physical, np.array([NOTE]), 100 / 127, HOLD_SECONDS, TOTAL_SECONDS,
                                           SR, 7))[:, 0].astype(np.float32)
        emb = normalize(self.clap.embed_audio(list(audio), batch_size=64))
        return emb, np.abs(audio).max(axis=1) >= 1e-3


# --- generator -------------------------------------------------------------------------------------------------

def generator_data() -> dict:
    """Everything s2's analog generator learnt from, played and heard once (cached)."""
    cache = OUT / "generator_data.npz"
    if cache.exists():
        return dict(np.load(cache))
    from scripts.v3.train_generator_v3 import load_bank, load_recordings, recording_conditions, text_conditions
    from src.v2.clap_audio import best_device
    from src.v3 import codecs

    z, _, emb = load_bank()
    analog = np.flatnonzero(z["kind"] == "analog")
    x_bank = np.stack([codecs.analog_encode(z["analog"][i].astype(np.float64)) for i in analog]).astype(np.float32)
    x_rec, own, rows = load_recordings(RECORDINGS, 0.45, 30.0)
    owners, aims = text_conditions(rows, PRIOR, TEXT_STUDENT, DESCRIPTIONS, best_device())
    data = {"x_bank": x_bank, "cond_bank": emb[analog].astype(np.float32), "x_rec": x_rec.astype(np.float32),
            "own": own, "heard": recording_conditions(rows)[:, 0].astype(np.float32), "owners": owners,
            "aims": aims, "fname": np.array([r["fname"] for r in rows]),
            "labels": np.array([r["labels"] for r in rows])}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    return data


def generator_training_set(data: dict, recordings: np.ndarray, bank: np.ndarray):
    """s2's composition (`--recording-cond all`): bank presets heard; each imitation heard as itself and as its
    recording; the imitation again for each of its recording's texts, aimed at by the prior."""
    notes = data["cond_bank"].shape[1]
    texts = np.flatnonzero(np.isin(data["owners"], recordings))
    x = np.concatenate([data["x_bank"][bank], data["x_rec"][recordings], data["x_rec"][recordings],
                        data["x_rec"][data["owners"][texts]]])
    cond = np.concatenate([data["cond_bank"][bank], data["own"][recordings],
                           np.repeat(data["heard"][recordings][:, None], notes, axis=1),
                           np.repeat(data["aims"][texts][:, None], notes, axis=1)])
    return x.astype(np.float32), cond.astype(np.float32)


def denoising_loss(diffusion, x: np.ndarray, cond: np.ndarray, repeats: int = 16, seed: int = 0) -> float:
    """The training loss on given presets, with the same noise and noise levels for every run."""
    import torch

    from src.v3.diffusion import STEPS

    if not len(x):
        return float("nan")
    g = torch.Generator().manual_seed(seed)
    model = diffusion.model.eval()
    x0, c = torch.from_numpy(x).float(), torch.from_numpy(cond).float()
    ac = diffusion.alphas_cumprod
    total = 0.0
    with torch.no_grad():
        for _ in range(repeats):
            t = torch.randint(0, STEPS, (len(x),), generator=g)
            noise = torch.randn(x0.shape, generator=g)
            a = ac[t][:, None]
            total += ((model(a.sqrt() * x0 + (1 - a).sqrt() * noise, t, c) - noise) ** 2).mean().item()
    return total / repeats


def sound_match(model, ears: Ears, targets: np.ndarray) -> dict:
    """Draws for each recording's sound, played and heard: CLAP cosine to the recording (silent draws: 0)."""
    drawn = np.concatenate([model._draw("analog", t, DRAWS, seed=k) for k, t in enumerate(targets)])
    emb, audible = ears(np.stack([model._physical(v) for v in drawn]))
    cos = np.einsum("ndk,nk->nd", emb.reshape(len(targets), DRAWS, -1), targets)
    cos = np.where(audible.reshape(len(targets), DRAWS), cos, 0.0)
    return {"match_best": float(cos.max(axis=1).mean()), "match_mean": float(cos.mean()),
            "silent": float(1 - audible.mean())}


def run_generator(names, force: bool) -> None:
    import torch

    from scripts.v3.train_generator_v3 import SoundConditions, train_diffusion
    from src.v2.clap_audio import best_device

    data = generator_data()
    train_rec, held = split_groups(data["fname"], HELD_OUT)
    model, ears, device = load_model(), Ears(), best_device()
    titles, heard = eval_targets()
    oracle = [heard[fname] for _, _, fname in titles]
    text = [model.target(title) for title, _, _ in titles]  # s2's prior: the same for every generator run
    targets = data["heard"][held]
    ceiling = np.einsum("nk,nk->n", ears(np.stack([model._physical(v) for v in data["x_rec"][held]]))[0], targets)
    print(f"{len(train_rec)} imitated recordings to learn from, {len(held)} kept out; the search's own imitations "
          f"of those reach {ceiling.mean():.3f}", flush=True)
    done = load_results("generator")
    for name in names:
        if name in done and not force:
            continue
        setup = setup_of(GENERATOR, GENERATOR_RUNS[name])
        recordings = nested_part(train_rec, setup["imitations"])
        bank = nested_part(np.arange(len(data["x_bank"])), setup["bank"])
        x, cond = generator_training_set(data, recordings, bank)
        started = time.time()
        diffusion = train_diffusion(f"{name} analog", x, SoundConditions(cond, device), setup["steps"], 256, device,
                                    setup["seed"], width=setup["width"], depth=setup["depth"])
        seconds = time.time() - started
        model.models["analog"] = diffusion
        seen = np.random.default_rng(1).permutation(recordings)[:len(held)]
        result = {"setup": setup, "training_rows": int(len(x)), "imitated_recordings": int(len(recordings)),
                  "bank_presets": int(len(bank)), "train_seconds": round(seconds, 1),
                  "parameters": int(sum(p.numel() for p in diffusion.model.parameters())),
                  "loss_held_out": denoising_loss(diffusion, data["x_rec"][held], data["heard"][held]),
                  "loss_train": denoising_loss(diffusion, data["x_rec"][seen], data["heard"][seen]),
                  **sound_match(model, ears, targets), "ceiling": float(ceiling.mean()),
                  "instrument_oracle": instrument_share(model, titles, oracle),
                  "instrument_text": instrument_share(model, titles, text)}
        save_result("generator", name, result)
        print(f"{name}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()
                                        if k != "setup"}), flush=True)
        torch.mps.empty_cache() if device.type == "mps" else None


# --- prior -----------------------------------------------------------------------------------------------------

def prior_data() -> dict:
    """names5's pairs (train_prior_v4.py --free-only --min-agreement 0.10 --instruments ... --instrument-repeat 5),
    their texts embedded once (cached)."""
    cache = OUT / "prior_data.npz"
    if cache.exists():
        return dict(np.load(cache))
    from scripts.v4.train_prior_v4 import pairs
    from src.v2.clap_audio import ClapEmbedder

    texts, audio, kinds = pairs(True, True, FSD50K, INSTRUMENT_PAIRS, 5)
    unique = sorted(set(texts))
    embedder = ClapEmbedder(half=True)
    table = dict(zip(unique, normalize(embedder.embed_text(unique).astype(np.float32))))
    text_emb = np.stack([table[t] for t in texts]).astype(np.float32)
    keep = (kinds != "description") | ((text_emb * audio).sum(1) >= 0.10)
    data = {"text": text_emb[keep], "audio": audio[keep], "kinds": kinds[keep], "texts": np.array(texts)[keep],
            "groups": audio_groups(audio[keep])}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    return data


def prior_scores(prior, text, audio, device) -> dict:
    import torch

    with torch.no_grad():
        pred = prior(torch.from_numpy(text).to(device))
        target = torch.from_numpy(audio).to(device)
        cos = (pred * target).sum(-1).mean().item()
        top = (pred @ target.T).topk(10, dim=1).indices
        recall = (top == torch.arange(len(text), device=device)[:, None]).any(1).float().mean().item()
    return {"cos": cos, "recall10": recall}


def run_prior(names, force: bool) -> None:
    import torch

    from src.v2.clap_audio import best_device
    from src.v3.prior import Prior, prior_loss

    data = prior_data()
    groups = data["groups"]
    train_rows, held = split_groups(groups, PRIOR_HELD_OUT)
    val = one_per_group(held, groups, EVAL)
    train_groups = np.unique(groups[train_rows])
    model, device = load_model(), best_device()
    titles, _ = eval_targets()
    print(f"{len(train_rows)} pairs ({len(train_groups)} sounds) to learn from, {len(held)} kept out "
          f"({len(np.unique(groups[held]))} sounds)", flush=True)
    done = load_results("prior")
    for name in names:
        if name in done and not force:
            continue
        setup = setup_of(PRIOR_SETUP, PRIOR_RUNS[name])
        part = train_rows[np.isin(groups[train_rows], nested_part(train_groups, setup["data"]))]
        fit = one_per_group(part, groups, EVAL, seed=1)
        steps = setup["epochs"] * len(train_rows) // 512  # as many steps as the whole data's epochs: same compute
        every = max(1, steps // 12)
        torch.manual_seed(setup["seed"])
        rng = np.random.default_rng(setup["seed"])
        prior = Prior(width=setup["width"], depth=setup["depth"]).to(device)
        opt = torch.optim.AdamW(prior.parameters(), lr=5e-4, weight_decay=1e-4)
        tt, at = torch.from_numpy(data["text"]).to(device), torch.from_numpy(data["audio"]).to(device)
        history, started, stream = [], time.time(), np.array([], dtype=int)
        for step in range(1, steps + 1):
            if len(stream) < 512:
                stream = np.concatenate([stream, rng.permutation(part)])
            idx, stream = torch.from_numpy(stream[:512]).to(device), stream[512:]
            loss = prior_loss(prior(tt[idx]), at[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % every == 0 or step == steps:
                prior.eval()
                held_out = prior_scores(prior, data["text"][val], data["audio"][val], device)
                seen = prior_scores(prior, data["text"][fit], data["audio"][fit], device)
                prior.train()
                history.append({"step": step, "epochs_of_part": round(step * 512 / len(part), 1),
                                "cos_held_out": held_out["cos"], "recall10_held_out": held_out["recall10"],
                                "cos_train": seen["cos"], "recall10_train": seen["recall10"]})
        seconds = time.time() - started
        best = max(history, key=lambda h: h["cos_held_out"])
        model.prior = prior.cpu().eval()
        text = [model.target(title) for title, _, _ in titles]
        result = {"setup": setup, "pairs": int(len(part)), "sounds": int(len(np.unique(groups[part]))),
                  "steps": steps, "train_seconds": round(seconds, 1),
                  "parameters": int(sum(p.numel() for p in prior.parameters())),
                  "final": history[-1], "best": best, "history": history,
                  "instrument_text": instrument_share(model, titles, text)}
        save_result("prior", name, result)
        print(f"{name}: {len(part)} pairs, held-out cos {history[-1]['cos_held_out']:.4f} (best {best['cos_held_out']:.4f}"
              f" at {best['epochs_of_part']} epochs), recall@10 {history[-1]['recall10_held_out']:.3f}, train cos "
              f"{history[-1]['cos_train']:.4f}, instrument from text {result['instrument_text']:.3f}", flush=True)


# --- engine ----------------------------------------------------------------------------------------------------

def run_engine() -> None:
    """The search's best imitation of each recording, next to other real recordings of its class."""
    from scripts.samples.instrument_accuracy import CLASS_FAMILY
    from scripts.v3.match_recordings import read_imitations
    from scripts.v3.train_generator_v3 import FSD50K_DEV

    fsd = np.load(FSD50K_DEV)
    emb = normalize(fsd["emb"].astype(np.float32))
    leaves = np.array([str(lab).split(",")[0] for lab in fsd["labels"]])
    index = {str(f): i for i, f in enumerate(fsd["fname"])}
    by_leaf = defaultdict(list)
    for i, leaf in enumerate(leaves):
        by_leaf[leaf].append(i)
    rng = np.random.default_rng(0)
    rows = []
    for r in read_imitations(RECORDINGS):
        i = index[r["fname"]]
        others = np.array([j for j in by_leaf[leaves[i]] if j != i])
        if len(others) < 5:
            continue
        others = rng.choice(others, min(400, len(others)), replace=False)
        sims = emb[others] @ emb[i]
        rows.append({"fname": r["fname"], "class": leaves[i], "search": r["cos"], "instrument": leaves[i] in CLASS_FAMILY,
                     "typical_real": float(np.median(sims)), "nearest_real": float(sims.max())})
    per_class = {}
    for leaf in sorted({r["class"] for r in rows}):
        sub = [r for r in rows if r["class"] == leaf]
        per_class[leaf] = {"recordings": len(sub), "instrument": sub[0]["instrument"],
                           "search": float(np.median([r["search"] for r in sub])),
                           "typical_real": float(np.median([r["typical_real"] for r in sub])),
                           "nearest_real": float(np.median([r["nearest_real"] for r in sub])),
                           "beats_typical": float(np.mean([r["search"] >= r["typical_real"] for r in sub]))}
    summary = {}
    for kind, flag in (("instruments", True), ("other sounds", False)):
        sub = [r for r in rows if r["instrument"] == flag]
        summary[kind] = {"recordings": len(sub), "search": float(np.median([r["search"] for r in sub])),
                         "typical_real": float(np.median([r["typical_real"] for r in sub])),
                         "nearest_real": float(np.median([r["nearest_real"] for r in sub])),
                         "beats_typical": float(np.mean([r["search"] >= r["typical_real"] for r in sub]))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "engine.json").write_text(json.dumps({"summary": summary, "per_class": per_class}, indent=1),
                                     encoding="utf-8")
    for kind, s in summary.items():
        print(f"{kind}: {s['recordings']} recordings, search {s['search']:.3f}, a typical real one of the class "
              f"{s['typical_real']:.3f}, the closest real one {s['nearest_real']:.3f}, imitation at least as close as "
              f"a typical real one {s['beats_typical']:.0%}")
    worst = sorted(per_class.items(), key=lambda kv: kv[1]["search"] - kv[1]["typical_real"])[:8]
    print("farthest behind real recordings: " + ", ".join(f"{k} ({v['search']:.2f} vs {v['typical_real']:.2f})"
                                                          for k, v in worst))


# --- inventory -------------------------------------------------------------------------------------------------

def run_inventory() -> None:
    """What the model learnt from, and the real recordings still unused in FSD50K's development split (CC0 and
    CC BY, the licences the imitations keep): more data that needs no download, only search time."""
    import csv

    from scripts.samples.instrument_accuracy import CLASS_FAMILY
    from scripts.v3.match_recordings import LICENSES, read_imitations

    imitated = {r["fname"] for r in read_imitations(RECORDINGS)}
    kept = read_imitations(RECORDINGS, 0.45, 30.0)
    info = json.loads((FSD50K / "FSD50K.metadata" / "dev_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    free, used = defaultdict(int), defaultdict(int)
    with open(FSD50K / "FSD50K.ground_truth" / "dev.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if any(k in info.get(row["fname"], {}).get("license", "") for k in LICENSES):
                leaf = row["labels"].split(",")[0]
                free[leaf] += 1
                used[leaf] += row["fname"] in imitated
    meta = json.loads((S2 / "generator" / "meta.json").read_text(encoding="utf-8"))
    prior = json.loads(PRIOR.with_suffix(".json").read_text(encoding="utf-8"))
    result = {"dx7_voices": meta["dx7_presets"], "analog_rows": meta["analog_presets"],
              "imitated_recordings": len(imitated), "imitations_kept": len(kept), "prior_pairs": prior["pairs"],
              "fsd_free_clips": sum(free.values()), "fsd_free_unused": sum(free.values()) - sum(used.values()),
              "instrument_classes": {c: {"free": free[c], "imitated": used[c]} for c in sorted(CLASS_FAMILY)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inventory.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"generator: {result['dx7_voices']} DX7 voices, {result['analog_rows']} analog rows; "
          f"{result['imitations_kept']} of {result['imitated_recordings']} imitated recordings kept")
    print(f"prior: {sum(prior['pairs'].values())} pairs {json.dumps(prior['pairs'])}")
    print(f"FSD50K development split, CC0 / CC BY: {result['fsd_free_clips']} recordings, "
          f"{result['fsd_free_unused']} never imitated")
    for c, v in result["instrument_classes"].items():
        print(f"  {c:42s} {v['free']:5d} free, {v['imitated']:4d} imitated")


# --- ear -------------------------------------------------------------------------------------------------------

def run_ear(key_path: Path, ratings_dir: Path, bench: Path) -> None:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    ratings = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in ratings_dir.glob("*.json")}
    scores = {}
    for system in sorted({k["system"] for k in key.values()}):
        path = bench / system / "scores.json"
        if not path.exists():
            raise SystemExit(f"{path} missing: run scripts/v3/benchmark_judge_v3.py {system}")
        for r in json.loads(path.read_text(encoding="utf-8")):
            scores[(system, r["set"], r["prompt"])] = r["text_score"]
    items = []
    for item, k in key.items():
        score = ratings.get(item, {}).get("score")
        if score:
            items.append({"prompt": f"{k['set']}:{k['prompt']}", "set": k["set"], "system": k["system"],
                          "kind": k["kind"], "ear": float(score), "judge": scores[(k["system"], k["set"], k["prompt"])]})
    if not items:
        raise SystemExit("no ratings")
    share, pairs = pairwise_agreement([(i["prompt"], i["ear"], i["judge"]) for i in items])
    by_prompt = defaultdict(dict)
    for i in items:
        by_prompt[i["prompt"]][i["system"]] = i["ear"]
    systems = sorted({i["system"] for i in items})
    diffs = [p[b] - p[a] for p in by_prompt.values() for x, a in enumerate(systems) for b in systems[x + 1:]
             if a in p and b in p]
    sd = float(np.std(diffs, ddof=1))
    prompts = len(by_prompt)
    kinds = {kind: {"ear": float(np.mean([i["ear"] for i in items if i["kind"] == kind])),
                    "judge": float(np.mean([i["judge"] for i in items if i["kind"] == kind])),
                    "sounds": sum(i["kind"] == kind for i in items)} for kind in sorted({i["kind"] for i in items})}
    per_set = {}
    for part in sorted({i["set"] for i in items}):
        sub = [i for i in items if i["set"] == part]
        agreement, counted = pairwise_agreement([(i["prompt"], i["ear"], i["judge"]) for i in sub])
        per_set[part] = {"sounds": len(sub), "pairwise_agreement": agreement, "pairs": counted,
                         "spearman": spearman([i["ear"] for i in sub], [i["judge"] for i in sub])}
    result = {"round": key_path.stem, "sounds": len(items), "prompts": prompts,
              "spearman": spearman([i["ear"] for i in items], [i["judge"] for i in items]),
              "pairwise_agreement": share, "pairs": pairs, "per_set": per_set, "kinds": kinds,
              "sd_of_differences": sd, "detectable_now": float(detectable(sd, prompts)),
              "prompts_for": {str(d): prompts_needed(sd, d) for d in (0.3, 0.5, 1.0)}}
    save_result("ear", key_path.stem, result)
    print(f"{len(items)} rated sounds of {prompts} prompts: rank correlation ear / judge {result['spearman']:+.2f}; "
          f"between two sounds of one prompt rated differently, the judge prefers the same one "
          f"{share:.0%} of {pairs} times (chance 50 %)")
    for part, v in per_set.items():
        print(f"  prompts {part}: judge prefers the same sound {v['pairwise_agreement']:.0%} of {v['pairs']} times, "
              f"rank correlation {v['spearman']:+.2f}")
    for kind, v in kinds.items():
        print(f"  {kind}: ear {v['ear']:.2f}/5, judge {v['judge']:.3f} ({v['sounds']} sounds)")
    print(f"spread of the per-prompt differences between two systems {sd:.2f} points: with {prompts} prompts a round "
          f"detects {result['detectable_now']:.2f} points; 0.3 needs {result['prompts_for']['0.3']} prompts, "
          f"0.5 needs {result['prompts_for']['0.5']}")


# --- report ----------------------------------------------------------------------------------------------------

def gains(results: dict, metric, pairs) -> dict:
    """metric(result) of each named change against its reference, with the verdict against the seeds' spread."""
    seeds = [metric(results[n]) for n in ("base", "seed1", "seed2") if n in results]
    noise = float(np.std(seeds, ddof=1)) if len(seeds) >= 2 else float("nan")
    out = {"noise": noise}
    for label, (run, reference) in pairs.items():
        if run in results and reference in results:
            gain = metric(results[run]) - metric(results[reference])
            out[label] = {"gain": gain, "verdict": verdict(gain, noise if np.isfinite(noise) else 0.0)}
    return out


def run_report() -> None:
    report = {}
    generator = load_results("generator")
    if generator:
        changes = {"imitations 0 -> 25 %": ("imit25", "imit0"), "imitations 25 -> 50 %": ("imit50", "imit25"),
                   "imitations 50 -> 100 %": ("base", "imit50"), "bank 25 -> 50 %": ("bank50", "bank25"),
                   "bank 50 -> 100 %": ("base", "bank50"), "width 256 -> 512": ("base", "width256"),
                   "width 512 -> 1024": ("width1024", "base"), "depth 4 -> 8": ("depth8", "base"),
                   "steps 5k -> 15k": ("base", "steps5k"), "steps 15k -> 45k": ("steps45k", "base"),
                   "steps 45k -> 90k": ("steps90k", "steps45k"), "steps 90k -> 180k": ("steps180k", "steps90k"),
                   "width 1024 at 45k steps": ("width1024_steps45k", "steps45k")}
        report["generator"] = {
            "sound match (best of 8)": gains(generator, lambda r: r["match_best"], changes),
            "instrument from the sound": gains(generator, lambda r: r["instrument_oracle"], changes),
            "instrument from the title": gains(generator, lambda r: r["instrument_text"], changes)}
        # no verdict on the denoising loss: a smaller or shorter-trained generator hedges between the presets that
        # could fit a recording, which lowers the loss on held-out recordings while its draws sound farther off
        base = generator.get("base")
        if base:
            report["generator"]["base"] = {k: base[k] for k in ("match_best", "ceiling", "loss_held_out", "loss_train",
                                                                 "instrument_oracle", "instrument_text", "train_seconds")}
    prior = load_results("prior")
    if prior:
        changes = {"pairs 12.5 -> 25 %": ("data25", "data12"), "pairs 25 -> 50 %": ("data50", "data25"),
                   "pairs 50 -> 100 %": ("base", "data50"), "width 512 -> 1024": ("base", "width512"),
                   "width 1024 -> 2048": ("width2048", "base"), "depth 3 -> 6": ("depth6", "base"),
                   "epochs 12 -> 36": ("epochs36", "base")}
        # the prior learns by heart after a few epochs: its cosine is read at its best point (early stopping);
        # no verdict on the instrument measure, too noisy here (s2's generator learnt names5's aims, not these)
        report["prior"] = {
            "held-out cosine, best point": gains(prior, lambda r: r["best"]["cos_held_out"], changes),
            "held-out recall@10": gains(prior, lambda r: r["final"]["recall10_held_out"], changes)}
        base = prior.get("base")
        if base:
            report["prior"]["base"] = {"final": base["final"], "best": base["best"],
                                       "instrument_text": base["instrument_text"], "train_seconds": base["train_seconds"]}
    for part in ("engine", "inventory", "ear"):
        path = OUT / f"{part}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            report[part] = data.get("summary", data)
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for part in ("generator", "prior"):
        for measure, table in report.get(part, {}).items():
            if measure == "base":
                continue
            print(f"{part} · {measure} (seed spread {table['noise']:.4f})")
            for label, v in table.items():
                if label != "noise":
                    print(f"    {label:24s} {v['gain']:+.4f}  {v['verdict']}")
    print(f"-> {OUT / 'report.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("generator", "prior", "engine", "inventory", "ear", "report"))
    parser.add_argument("--runs", default=None, help="comma-separated run names (default: all of the part)")
    parser.add_argument("--force", action="store_true", help="measure runs already measured again")
    parser.add_argument("--key", type=Path, help="ear: a listening round's key (which system made each sound)")
    parser.add_argument("--ratings", type=Path, help="ear: the round's ratings, one JSON file per sound")
    parser.add_argument("--bench", type=Path, default=BENCH, help="ear: where the judge wrote scores.json")
    args = parser.parse_args()
    if args.part in ("generator", "prior"):
        runs = GENERATOR_RUNS if args.part == "generator" else PRIOR_RUNS
        names = args.runs.split(",") if args.runs else list(runs)
        unknown = [n for n in names if n not in runs]
        if unknown:
            raise SystemExit(f"unknown runs {unknown}; known: {', '.join(runs)}")
        (run_generator if args.part == "generator" else run_prior)(names, args.force)
    elif args.part == "engine":
        run_engine()
    elif args.part == "inventory":
        run_inventory()
    elif args.part == "ear":
        if not args.key or not args.ratings:
            raise SystemExit("ear needs --key and --ratings")
        run_ear(args.key, args.ratings, args.bench)
    else:
        run_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
