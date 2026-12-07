import gc
import hashlib
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import os
import json
import math
import threading

import torch
from flask import Flask, jsonify, request

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src import charter_v3
from src.charter import PARAM_NAMES, charter_metadata, normalise_vector
from src.dashboard_events import publish_generation
from src.model import TextToParams, load_tokenizer
from src.artifact_registry import resolve_latest_model

app = Flask(__name__)

# --- CONFIG ---
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
LEGACY_MODEL_PATH = SAVED_MODELS_DIR / "my_plugin_ai.pth"
LEGACY_METADATA_PATH = SAVED_MODELS_DIR / "my_plugin_ai.meta.json"
BENCHMARK_FILE = BASE_DIR / "benchmarks" / "history.json"
MAX_PROMPT_LENGTH = 512
TOKENIZER_MAX_LENGTH = 32
TOKENIZER_MODEL_ID = os.environ.get("HARMONIA_MODEL_ID", "prajjwal1/bert-tiny")
TOKENIZER_MODEL_REVISION = os.environ.get("HARMONIA_MODEL_REVISION", "main")
PARAM_KEYS = list(PARAM_NAMES)
PLUGIN_PARAM_COUNT = len(PARAM_KEYS)

DEFAULT_MODEL_KEY = "default"
V2_MODEL_KEY = "harmonia_v2"
V2_MODEL_DIR = Path(os.environ.get("HARMONIA_V2_MODEL_DIR", str(BASE_DIR / "models" / V2_MODEL_KEY)))
V2_MODES = ("retrieval", "hybrid", "neural")

V3_MODEL_KEY = "harmonia_v3"
V3_MODEL_DIR = Path(os.environ.get("HARMONIA_V3_MODEL_DIR", str(BASE_DIR / "models" / V3_MODEL_KEY)))
V4_MODEL_KEY = "harmonia_v4"
V4_MODEL_DIR = Path(os.environ.get("HARMONIA_V4_MODEL_DIR", str(BASE_DIR / "models" / V4_MODEL_KEY)))
# Models run by src/v3/inference.py (text -> generators -> listening), newest last; they answer charter-v3
# presets. harmonia_v4 is the same run time with weights trained on more human text and imitations (V4.md).
GENERATIVE_KEYS = (V3_MODEL_KEY, V4_MODEL_KEY)
GENERATIVE_NAMES = {V3_MODEL_KEY: "Harmonia V3", V4_MODEL_KEY: "Harmonia V4"}

# Seuls ces mots désignent le modèle par défaut (le dernier déployé).
# Tous les autres modèles sont découverts dans saved_models/.
DEFAULT_ALIASES = {"default", "latest"}
# HARMONIA_DEFAULT_MODEL=harmonia_v3 (or harmonia_v2) makes that model the default one instead of the latest
# .pth of saved_models/, when its files are installed.
DEFAULT_MODEL_OVERRIDE = os.environ.get("HARMONIA_DEFAULT_MODEL", "").strip().lower()

# Values the app's model selector has sent for the harmonia_v2 model, which is not a .pth of
# saved_models/ but an ONNX directory (V2_MODEL_DIR).
V2_ALIASES = {V2_MODEL_KEY, "model-3", "v2", "3"}
# harmonia_v3 is a directory of torch weights (V3_MODEL_DIR); it answers with charter-v3 presets.
V3_ALIASES = {V3_MODEL_KEY, "model-4", "v3", "4"}
V4_ALIASES = {V4_MODEL_KEY, "model-5", "v4", "5"}
# One v3 / v4 request at a time in a process: each model is loaded once and the engine is not re-entrant.
_V3_LOCK = threading.Lock()


def _load_json_file(path):
    if path is None or not Path(path).exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
            if isinstance(payload, dict):
                return payload
    except (json.JSONDecodeError, OSError):
        return {}
    return {}


def _discover_models() -> dict:
    """Scanne saved_models/ : chaque .pth devient un modèle, l'id est le nom du fichier.
    Le modèle harmonia_v2 s'y ajoute quand ses fichiers sont téléchargés (scripts/v2/fetch_model.py)."""
    models = {}
    for f in sorted(SAVED_MODELS_DIR.glob("*.pth")):
        key = f.stem.removeprefix("model_")
        meta_path = f.with_suffix(".meta.json")
        meta = _load_json_file(meta_path)
        models[key] = {
            "id": key,
            "name": meta.get("display_name") or key.replace("_", " ").title(),
            "model_path": f,
            "metadata_path": meta_path,
            "model_version": meta.get("model_version", "unknown"),
            "model_hash": meta.get("model_hash", "unknown"),
        }
    manifest_path = V2_MODEL_DIR / "manifest.json"
    manifest = _load_json_file(manifest_path)
    if manifest:
        models[V2_MODEL_KEY] = {
            "id": V2_MODEL_KEY,
            "name": manifest.get("display_name") or "Harmonia V2",
            "model_path": manifest_path,
            "metadata_path": manifest_path,
            "model_version": str(manifest.get("model_version", V2_MODEL_KEY)),
            "model_hash": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }
    for key in GENERATIVE_KEYS:
        manifest_path = _generative_dir(key) / "manifest.json"
        manifest = _load_json_file(manifest_path)
        if manifest:
            models[key] = {
                "id": key,
                "name": manifest.get("display_name") or GENERATIVE_NAMES[key],
                "model_path": manifest_path,
                "metadata_path": manifest_path,
                "model_version": str(manifest.get("model_version", key)),
                "model_hash": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            }
    return models


def _generative_dir(model_key: str) -> Path:
    """Folder of a v3-family model (read at call time: the tests point these at temporary folders)."""
    return V4_MODEL_DIR if model_key == V4_MODEL_KEY else V3_MODEL_DIR


def _default_model_key() -> str:
    """The model behind "default" / "latest": HARMONIA_DEFAULT_MODEL when it is installed, else the latest .pth."""
    if DEFAULT_MODEL_OVERRIDE in (V2_MODEL_KEY, *GENERATIVE_KEYS) and DEFAULT_MODEL_OVERRIDE in _discover_models():
        return DEFAULT_MODEL_OVERRIDE
    return DEFAULT_MODEL_KEY


def _latest_path():
    try:
        art = resolve_latest_model(
            SAVED_MODELS_DIR,
            legacy_model_path=LEGACY_MODEL_PATH,
            legacy_metadata_path=LEGACY_METADATA_PATH,
        )
        return Path(art["model_path"]).resolve() if art.get("model_path") else None
    except Exception:
        return None


def _resolve_model_key(data: dict) -> str:
    raw = data.get("model_name") or data.get("model") or data.get("model_id")
    if raw is None:
        return _default_model_key()
    raw = str(raw).strip().lower()
    if raw in DEFAULT_ALIASES:
        return _default_model_key()
    if raw in V2_ALIASES:
        return V2_MODEL_KEY
    if raw in V3_ALIASES:
        return V3_MODEL_KEY
    if raw in V4_ALIASES:
        return V4_MODEL_KEY
    if raw in _discover_models():
        return raw
    return _default_model_key()  # id inconnu -> modèle par défaut


@dataclass
class InferenceRuntime:
    model: Optional[TextToParams]
    tokenizer: Optional[object]
    ready: bool
    error: str = ""
    model_version: str = "unknown"
    model_hash: str = "unknown"
    model_path: str = ""
    model_metadata_path: str = ""
    param_keys: Tuple[str, ...] = tuple(PARAM_KEYS)
    tokenizer_max_length: int = TOKENIZER_MAX_LENGTH
    v2: Optional[object] = None
    v3: Optional[object] = None


def _build_v2_runtime() -> InferenceRuntime:
    manifest_path = V2_MODEL_DIR / "manifest.json"
    manifest = _load_json_file(manifest_path)
    if not manifest:
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error="v2 model files not found. Run scripts/v2/fetch_model.py.",
            model_version=V2_MODEL_KEY,
            model_path=str(V2_MODEL_DIR),
        )
    model_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    try:
        from src.v2.inference import HarmoniaV2

        engine = HarmoniaV2(V2_MODEL_DIR)
    except Exception as exc:  # missing runtime dependency or corrupt files
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error=f"Invalid v2 model: {exc}",
            model_version=str(manifest.get("model_version", V2_MODEL_KEY)),
            model_hash=model_hash,
            model_path=str(V2_MODEL_DIR),
        )
    return InferenceRuntime(
        model=None,
        tokenizer=None,
        ready=True,
        model_version=str(manifest.get("model_version", V2_MODEL_KEY)),
        model_hash=model_hash,
        model_path=str(V2_MODEL_DIR),
        model_metadata_path=str(manifest_path),
        tokenizer_max_length=engine.max_tokens,
        v2=engine,
    )


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, default)))
    except ValueError:
        return default


# CLAP's audio tower, shared by the v3-family models that ship the same one (about 140 MB each in memory).
_LISTENERS: dict = {}


def _shared_listener(model_dir: Path, manifest: dict):
    """The listener of `model_dir`, or the one already loaded from identical files."""
    from src.v3.listener import ClapListener

    files = manifest.get("files", {})
    key = files.get("clap_audio/model.safetensors", {}).get("sha256") or str(model_dir)
    if key not in _LISTENERS:
        _LISTENERS[key] = ClapListener(model_dir)
    return _LISTENERS[key]


def _build_v3_runtime(model_key: str = V3_MODEL_KEY) -> InferenceRuntime:
    model_dir = _generative_dir(model_key)
    manifest_path = model_dir / "manifest.json"
    manifest = _load_json_file(manifest_path)
    if not manifest:
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error=f"{model_key} model files not found. Run scripts/v2/fetch_model.py --model {model_key}.",
            model_version=model_key,
            model_path=str(model_dir),
        )
    model_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    model_version = str(manifest.get("model_version", model_key))
    if manifest.get("samples"):
        from src.samples.player import default_bank

        bank, problem = default_bank(), None
        if bank is None:  # it would hear its recorded instruments as silence and choose blindly
            problem = ("install the listen sample pack (python scripts/samples/fetch_pack.py --pack listen, or set "
                       "HARMONIA_SAMPLES_DIR)")
        else:
            try:
                bank.check()
            except Exception as exc:  # no decoder, missing or damaged file: say so now, not at the first piano
                problem = f"the sample pack cannot be read ({exc})"
        if problem:
            app.logger.error("%s not ready: %s", model_key, problem)
            return InferenceRuntime(
                model=None,
                tokenizer=None,
                ready=False,
                error=f"{model_key} plays recorded instruments: {problem}.",
                model_version=model_version,
                model_hash=model_hash,
                model_path=str(model_dir),
            )
    try:
        from src.v3.inference import HarmoniaV3, Settings

        defaults = Settings()
        engine = HarmoniaV3(
            model_dir,
            listener=_shared_listener(model_dir, manifest),
            settings=Settings(
                candidates=max(1, _env_int("HARMONIA_V3_CANDIDATES", defaults.candidates)),
                polish_rounds=_env_int("HARMONIA_V3_POLISH_ROUNDS", defaults.polish_rounds),
                refine_rounds=max(1, _env_int("HARMONIA_V3_REFINE_ROUNDS", defaults.refine_rounds)),
                population=max(2, _env_int("HARMONIA_V3_POPULATION", defaults.population)),
                time_budget=_env_float("HARMONIA_V3_TIME_BUDGET", defaults.time_budget),
                recorded_margin=_env_float("HARMONIA_V3_RECORDED_MARGIN", defaults.recorded_margin),
            ),
        )
    except Exception as exc:  # missing runtime dependency or corrupt files
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error=f"Invalid {model_key} model: {exc}",
            model_version=model_version,
            model_hash=model_hash,
            model_path=str(model_dir),
        )
    return InferenceRuntime(
        model=None,
        tokenizer=None,
        ready=True,
        model_version=model_version,
        model_hash=model_hash,
        model_path=str(model_dir),
        model_metadata_path=str(manifest_path),
        param_keys=tuple(p.id for p in charter_v3.load().params),
        tokenizer_max_length=engine.max_tokens,
        v3=engine,
    )


def _build_runtime(model_key: str = DEFAULT_MODEL_KEY) -> InferenceRuntime:
    if model_key == V2_MODEL_KEY:
        return _build_v2_runtime()
    if model_key in GENERATIVE_KEYS:
        return _build_v3_runtime(model_key)
    try:
        if model_key == DEFAULT_MODEL_KEY:
            artifact = resolve_latest_model(
                SAVED_MODELS_DIR,
                legacy_model_path=LEGACY_MODEL_PATH,
                legacy_metadata_path=LEGACY_METADATA_PATH,
            )
        else:
            artifact = _discover_models()[model_key]
    except Exception as exc:
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error=f"Model lookup failed: {exc}",
        )

    model_path = artifact.get("model_path")
    metadata_path = artifact.get("metadata_path")
    if not model_path:
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error="Model file not found.",
            model_version="unknown",
            model_hash="unknown",
        )

    print(f"Loading AI model from {model_path}...")
    device = torch.device("cpu")
    metadata = _load_json_file(metadata_path)
    model_version = str(metadata.get("model_version", artifact.get("model_version", "unknown")))
    model_hash = str(metadata.get("model_hash", artifact.get("model_hash", "unknown")))
    metadata_param_keys = metadata.get("param_keys")
    runtime_param_keys = PARAM_KEYS
    if isinstance(metadata_param_keys, list) and metadata_param_keys:
        runtime_param_keys = [str(k) for k in metadata_param_keys]
    plugin_param_count = int(metadata.get("plugin_param_count", len(runtime_param_keys)))
    tokenizer_max_length = int(metadata.get("tokenizer_max_length", TOKENIZER_MAX_LENGTH))
    model = TextToParams(num_plugin_parameters=plugin_param_count)

    try:
        try:
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
        except TypeError as exc:
            raise RuntimeError(
                "Unsafe model loading blocked: this PyTorch version does not support weights_only=True. "
                "Please upgrade PyTorch."
            ) from exc
        model.load_state_dict(state_dict)
        model.eval()
    except FileNotFoundError:
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error="Model file not found.",
            model_version=model_version,
            model_hash=model_hash,
            model_path=str(model_path),
            model_metadata_path=str(metadata_path) if metadata_path else "",
            param_keys=tuple(runtime_param_keys),
            tokenizer_max_length=tokenizer_max_length,
        )
    except RuntimeError as exc:
        return InferenceRuntime(
            model=None,
            tokenizer=None,
            ready=False,
            error=f"Invalid model weights: {exc}",
            model_version=model_version,
            model_hash=model_hash,
            model_path=str(model_path),
            model_metadata_path=str(metadata_path) if metadata_path else "",
            param_keys=tuple(runtime_param_keys),
            tokenizer_max_length=tokenizer_max_length,
        )

    tokenizer = load_tokenizer(TOKENIZER_MODEL_ID, TOKENIZER_MODEL_REVISION)
    return InferenceRuntime(
        model=model,
        tokenizer=tokenizer,
        ready=True,
        model_version=model_version,
        model_hash=model_hash,
        model_path=str(model_path),
        model_metadata_path=str(metadata_path) if metadata_path else "",
        param_keys=tuple(runtime_param_keys),
        tokenizer_max_length=tokenizer_max_length,
    )


class _RuntimeCache:
    """Built runtimes, by (model, file date). The small models (.pth, ONNX) all stay loaded. Of the v3-family
    models, which each hold about 0.5 GB besides the listener they share, only the last `limit` used stay
    (HARMONIA_LOADED_MODELS, 1 by default): every model stays listed and served, and switching to another one
    costs its loading once, not the memory of all of them at the same time."""

    def __init__(self, build, limit: int):
        self._build = build
        self._limit = limit
        self._entries: "OrderedDict[Tuple[str, float], InferenceRuntime]" = OrderedDict()
        self._lock = threading.Lock()

    def __call__(self, model_key: str, mtime: float) -> InferenceRuntime:
        key = (model_key, mtime)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
            if model_key in GENERATIVE_KEYS and self._limit > 0:
                loaded = [k for k in self._entries if k[0] in GENERATIVE_KEYS]
                for old in loaded[: max(0, len(loaded) - self._limit + 1)]:  # oldest first, before loading
                    del self._entries[old]
                if loaded:
                    gc.collect()
        runtime = self._build(model_key)
        with self._lock:
            self._entries[key] = runtime
        return runtime

    def loaded(self) -> list:
        with self._lock:
            return [k[0] for k in self._entries]

    def cache_clear(self) -> None:
        with self._lock:
            self._entries.clear()


_get_runtime_cached = _RuntimeCache(lambda key: _build_runtime(key), _env_int("HARMONIA_LOADED_MODELS", 1))


def _get_runtime(model_key: str = DEFAULT_MODEL_KEY) -> InferenceRuntime:
    """Le mtime du fichier fait partie de la clé de cache : un nouveau .pth est rechargé tout seul."""
    if model_key in GENERATIVE_KEYS:
        with _V3_LOCK:  # un seul chargement, même si le préchauffage et une requête arrivent ensemble
            return _get_runtime_unlocked(model_key)
    return _get_runtime_unlocked(model_key)


def _get_runtime_unlocked(model_key: str) -> InferenceRuntime:
    if model_key == DEFAULT_MODEL_KEY:
        path = _latest_path()
    else:
        entry = _discover_models().get(model_key)
        path = entry["model_path"] if entry else None
    mtime = Path(path).stat().st_mtime if path and Path(path).exists() else 0.0
    return _get_runtime_cached(model_key, mtime)


def _validate_prompt(payload: dict) -> Tuple[Optional[str], Optional[str]]:
    prompt = payload.get("prompt")

    if not isinstance(prompt, str):
        return None, "'prompt' must be a string."

    prompt = prompt.strip()
    if not prompt:
        return None, "No prompt provided."

    if len(prompt) > MAX_PROMPT_LENGTH:
        return None, f"'prompt' is too long (max {MAX_PROMPT_LENGTH} chars)."

    return prompt, None


def _validate_current_parameters(payload: dict) -> Tuple[Optional[dict], Optional[str]]:
    """Preset courant envoyé par le plugin : {id: valeur normalisée 0..1}."""
    parameters = payload.get("parameters")
    if not isinstance(parameters, dict):
        return None, "'parameters' must be an object."

    current = {}
    for key, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None, f"'parameters.{key}' must be a number."
        current[str(key)] = round(min(1.0, max(0.0, float(value))), 6)
    return current, None


def _validate_locked_params(payload: dict) -> Tuple[Optional[list], Optional[str]]:
    locked = payload.get("locked_params", [])
    if not isinstance(locked, list) or not all(isinstance(key, str) for key in locked):
        return None, "'locked_params' must be a list of parameter ids."
    return locked, None


def _predict_parameters(
    runtime: InferenceRuntime, prompt: str, options: Optional[dict] = None
) -> Tuple[Optional[dict], Optional[dict], Optional[str]]:
    """Renvoie ({id: valeur 0..1} prédit pour le prompt, infos de génération v2 ou None, message d'erreur ou None).

    options : le corps de la requête ; harmonia_v2 y lit 'mode' et 'variation'."""
    options = options or {}
    generation_info = None
    if getattr(runtime, "v2", None) is not None:
        mode = options.get("mode")
        variation = options.get("variation")
        if mode is not None and mode not in V2_MODES:
            return None, None, f"'mode' must be one of {', '.join(V2_MODES)}."
        if variation is not None and (not isinstance(variation, int) or isinstance(variation, bool)):
            return None, None, "'variation' must be an integer."
        result = runtime.v2.generate(prompt, mode=mode, variation=variation)
        param_list = result.values
        generation_info = {"mode": result.mode, "bank_index": result.bank_index, "similarity": result.similarity}
    else:
        # 1. Prepare text
        tokenized = runtime.tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
        token_count = int(tokenized["input_ids"].shape[1])
        if token_count > runtime.tokenizer_max_length:
            return None, None, (
                "Prompt exceeds model token context. "
                f"Got {token_count} tokens, max {runtime.tokenizer_max_length}."
            )

        inputs = runtime.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=runtime.tokenizer_max_length,
        )

        # 2. Predict
        with torch.no_grad():
            prediction = runtime.model(inputs['input_ids'], inputs['attention_mask'])
        param_list = prediction[0].tolist()

    # 3. Format output
    if _is_charter(runtime):
        param_list = normalise_vector(param_list)

    named_parameters = {}
    for i, key in enumerate(runtime.param_keys):
        if i < len(param_list):
            value = float(param_list[i])
            named_parameters[key] = round(min(1.0, max(0.0, value)), 6)
    return named_parameters, generation_info, None


def _is_charter(runtime: InferenceRuntime) -> bool:
    return tuple(runtime.param_keys) == tuple(PARAM_NAMES)


def _preset_response(
    runtime: InferenceRuntime, prompt: str, named_parameters: dict, generation_info: Optional[dict] = None
) -> dict:
    """Format charte lu par le PresetLoader du plugin."""
    is_charter = _is_charter(runtime)
    response = {
        "metadata": {
            "name": prompt,
            "generated_by": "Harmonia-Server",
            "model_version": runtime.model_version,
            "model_hash": runtime.model_hash,
            "charter_version": "1.0" if is_charter else None,
        },
        "parameters": named_parameters,
    }

    if is_charter:
        response["values"] = [named_parameters[name] for name in PARAM_NAMES]
        response["charter"] = charter_metadata()
    if generation_info is not None:
        response["generation"] = generation_info
    return response


def _publish_preset(runtime: InferenceRuntime, prompt: str, response: dict, source: str) -> None:
    try:
        publish_generation(
            prompt,
            response["parameters"],
            response.get("values"),
            model_version=runtime.model_version,
            model_hash=runtime.model_hash,
            charter_version=response["metadata"]["charter_version"],
            source=source,
        )
    except Exception as exc:  # pragma: no cover - best effort
        app.logger.warning("dashboard publish failed: %s", exc)


def _v3_options(payload: dict) -> Tuple[int, Optional[float], Optional[str]]:
    """(variation, strength, message d'erreur) lus dans le corps d'une requête harmonia_v3."""
    variation = payload.get("variation", 0)
    if variation is None:
        variation = 0
    if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
        return 0, None, "'variation' must be a non-negative integer."
    strength = payload.get("strength")
    if strength is not None and (
        isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0.0 <= float(strength) <= 1.0
    ):
        return 0, None, "'strength' must be a number between 0 and 1."
    return variation, None if strength is None else float(strength), None


def _v3_response(runtime: InferenceRuntime, result, exact: Tuple[str, ...] = ()) -> dict:
    """Preset charte v3 (metadata + parameters) ; `exact` : ids rendus sans arrondi (paramètres verrouillés)."""
    preset = result.preset
    metadata = dict(preset["metadata"])
    metadata.update(generated_by="Harmonia-Server", model_version=runtime.model_version, model_hash=runtime.model_hash)
    parameters = {
        key: float(value) if key in exact else round(float(value), 6) for key, value in preset["parameters"].items()
    }
    return {"metadata": metadata, "parameters": parameters, "generation": result.info}


def _generate_v3(runtime: InferenceRuntime, prompt: str, data: dict):
    variation, _, error = _v3_options(data)
    if error:
        return jsonify({"error": error}), 400
    try:
        with _V3_LOCK:
            result = runtime.v3.generate(prompt, variation=variation)
    except RuntimeError as exc:
        return jsonify({"error": f"Generation failed: {exc}"}), 500
    response = _v3_response(runtime, result)
    _publish_preset(runtime, prompt, response, source="http")
    return jsonify(response)


def _refine_v3(runtime: InferenceRuntime, prompt: str, data: dict, locked_params: list):
    """Affinage v3 : part du preset courant et le rapproche du prompt ; les verrous restent en place."""
    _, strength, error = _v3_options(data)
    if error:
        return jsonify({"error": error}), 400
    # valeurs telles qu'envoyées (bornées à [0, 1], sans arrondi) : un paramètre verrouillé revient à l'identique
    current = {str(key): min(1.0, max(0.0, float(value))) for key, value in data["parameters"].items()}
    try:
        with _V3_LOCK:
            result = runtime.v3.refine(prompt, current, locked=locked_params, strength=strength)
    except RuntimeError as exc:
        return jsonify({"error": f"Refine unavailable: {exc}"}), 503
    response = _v3_response(runtime, result, exact=tuple(locked_params))
    _publish_preset(runtime, prompt, response, source="http-refine")
    return jsonify(response)


@app.route("/health", methods=["GET"])
def health():
    runtime = _get_runtime(_default_model_key())
    status = "ok" if runtime.ready else "degraded"
    return jsonify(
        {
            "status": status,
            "model_ready": runtime.ready,
            "model_path": runtime.model_path,
            "model_metadata_path": runtime.model_metadata_path,
            "model_version": runtime.model_version,
            "model_hash": runtime.model_hash,
            "plugin_param_count": len(runtime.param_keys),
            "tokenizer_max_length": runtime.tokenizer_max_length,
            "error": runtime.error,
        }
    )


@app.route("/models", methods=["GET"])
@app.route("/ai/models", methods=["GET"], endpoint="list_models_alias")
def list_models():
    latest = _latest_path()
    default_key = _default_model_key()

    def is_latest(m: dict) -> bool:
        if default_key != DEFAULT_MODEL_KEY:
            return m["id"] == default_key
        return latest is not None and m["model_path"].resolve() == latest

    models = [
        {
            "id": m["id"],
            "name": m["name"],
            "is_latest": is_latest(m),
            "model_version": m["model_version"],
            "model_hash": m["model_hash"],
        }
        for m in _discover_models().values()
    ]
    return jsonify({"count": len(models), "models": models})


@app.route("/metrics/latest", methods=["GET"])
def latest_metrics():
    if not BENCHMARK_FILE.exists():
        return jsonify({"error": "No benchmark history found."}), 404

    try:
        with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
    except (json.JSONDecodeError, OSError):
        return jsonify({"error": "Benchmark history is unreadable."}), 500

    if not isinstance(history, list) or not history:
        return jsonify({"error": "No benchmark runs available."}), 404

    latest = history[-1]
    report_payload = {}
    report_path = latest.get("evaluation_report_path")
    if report_path:
        report_payload = _load_json_file(report_path)

    return jsonify(
        {
            "status": "ok",
            "latest_benchmark": latest,
            "latest_evaluation_report": report_payload,
        }
    )


@app.route('/generate', methods=['POST'])
@app.route('/ai/generate-preset', methods=['POST'], endpoint='generate_preset_alias')
def generate():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON body."}), 400

    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object."}), 400
    prompt, validation_error = _validate_prompt(data)
    if validation_error:
        return jsonify({"error": validation_error}), 400

    runtime = _get_runtime(_resolve_model_key(data))
    if not runtime.ready:
        return jsonify({"error": "Model unavailable. Train and save model first."}), 503

    print(f"Received request for: '{prompt}'")

    if getattr(runtime, "v3", None) is not None:
        return _generate_v3(runtime, prompt, data)

    named_parameters, generation_info, prediction_error = _predict_parameters(runtime, prompt, data)
    if prediction_error:
        return jsonify({"error": prediction_error}), 400

    response = _preset_response(runtime, prompt, named_parameters, generation_info)
    _publish_preset(runtime, prompt, response, source="http")
    return jsonify(response)


@app.route("/refine-preset", methods=["POST"])
@app.route("/ai/refine-preset", methods=["POST"], endpoint="refine_preset_alias")
def refine_preset():
    """v1 / v2 : génère pour le prompt, puis remet les paramètres verrouillés à leur valeur actuelle.
    harmonia_v3 : part du preset courant et le rapproche du prompt (src/v3/inference.py)."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON body."}), 400

    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object."}), 400
    prompt, validation_error = _validate_prompt(data)
    if validation_error:
        return jsonify({"error": validation_error}), 400

    current_parameters, validation_error = _validate_current_parameters(data)
    if validation_error:
        return jsonify({"error": validation_error}), 400

    locked_params, validation_error = _validate_locked_params(data)
    if validation_error:
        return jsonify({"error": validation_error}), 400

    runtime = _get_runtime(_resolve_model_key(data))
    if not runtime.ready:
        return jsonify({"error": "Model unavailable. Train and save model first."}), 503

    print(f"Received refine request for: '{prompt}' ({len(locked_params)} locked)")

    if getattr(runtime, "v3", None) is not None:
        return _refine_v3(runtime, prompt, data, locked_params)

    named_parameters, generation_info, prediction_error = _predict_parameters(runtime, prompt, data)
    if prediction_error:
        return jsonify({"error": prediction_error}), 400

    # Un id verrouillé inconnu du modèle ou absent du preset courant est ignoré.
    for key in locked_params:
        if key in named_parameters and key in current_parameters:
            named_parameters[key] = current_parameters[key]

    response = _preset_response(runtime, prompt, named_parameters, generation_info)
    _publish_preset(runtime, prompt, response, source="http-refine")
    return jsonify(response)


@app.route("/charter", methods=["GET"])
def charter():
    return jsonify({"version": "1.0", "parameters": charter_metadata()})


@app.route("/charter/v3", methods=["GET"])
def charter_v3_route():
    """La charte v3 complète (charter/harmonia_v3.json) : les 192 paramètres des presets harmonia_v3."""
    return jsonify(charter_v3.load().raw)


def _warm_up_key() -> Optional[str]:
    """The newest installed v3-family model: the one prepared at start-up (the others load on first use)."""
    installed = _discover_models()
    return next((key for key in reversed(GENERATIVE_KEYS) if key in installed), None)


def _warm_up_v3(model_key: Optional[str] = None) -> None:
    """Charge le modèle et joue quelques sons : la première requête ne paie ni le chargement ni la compilation."""
    model_key = model_key or _warm_up_key() or V3_MODEL_KEY
    try:
        runtime = _get_runtime(model_key)
        if runtime.ready:
            with _V3_LOCK:
                cost = runtime.v3.warm_up()
            app.logger.warning("%s ready: %.0f ms per sound on this machine", model_key, 1000 * cost)
        else:
            app.logger.warning("%s not ready: %s", model_key, runtime.error)
    except Exception as exc:  # pragma: no cover - never stop the server for a warm-up
        app.logger.warning("%s warm-up failed: %s", model_key, exc)


# HARMONIA_V3_WARMUP=1 (set in the Docker image): prepare the newest v3-family model in the background when
# the server starts.
if os.environ.get("HARMONIA_V3_WARMUP", "").strip() in ("1", "true", "yes") and _warm_up_key():
    threading.Thread(target=_warm_up_v3, name="harmonia-v3-warm-up", daemon=True).start()


if __name__ == '__main__':
    print("Server is running on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000)
