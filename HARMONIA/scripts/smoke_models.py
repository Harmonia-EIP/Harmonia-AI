#!/usr/bin/env python3
"""Ask the models of a running server for one real preset each: /health only looks at the default model.

The prompt asks for a piano, so that a model with recorded instruments has to read its sample pack.
Exits with 1 when a model does not answer a preset, or answers after --timeout (the backend waits 30 s).

    python scripts/smoke_models.py                                      # every model of the local server
    python scripts/smoke_models.py --models harmonia_v3 harmonia_v4     # these ones, which must be listed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def call(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310 - http(s) url of our own server
        return json.load(response)


def check(url: str, model: str, prompt: str, timeout: float) -> str | None:
    """None when `model` answers a preset, else what went wrong."""
    try:
        answer = call(f"{url}/generate", {"prompt": prompt, "model_name": model}, timeout)
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}: {exc.read(300).decode('utf-8', 'replace')}"
    except (OSError, ValueError) as exc:
        return str(exc) or type(exc).__name__
    return None if answer.get("parameters") else "the answer holds no parameters"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--prompt", default="soft grand piano")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--models", nargs="+", default=None, help="check these only (default: every listed model)")
    args = parser.parse_args()

    listed = [m["id"] for m in call(f"{args.url}/models", timeout=args.timeout)["models"]]
    wanted = args.models or listed
    failures = [f"{m}: not listed" for m in wanted if m not in listed]
    for model in (m for m in wanted if m in listed):
        start = time.monotonic()
        error = check(args.url, model, args.prompt, args.timeout)
        print(f"{model}: {error or 'ok'} ({time.monotonic() - start:.1f} s)", flush=True)
        if error:
            failures.append(f"{model}: {error}")
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
