"""The Docker image installs requirement.txt and nothing else: whatever the server imports has to be in it.

harmonia_v4 answered 500 on the VPS for want of soundfile, which every development machine had."""

import ast
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts import smoke_models

BASE = Path(__file__).resolve().parents[1]
OPTIONAL = {"psutil"}  # imported in a try, the server works without it


def module_file(name: str):
    path = BASE.joinpath(*name.split("."))
    return next((c for c in (path.with_suffix(".py"), path / "__init__.py") if c.exists()), None)


def third_party_imports(start: Path) -> dict:
    """{package: a file importing it} for everything reachable from `start`, imports inside functions included."""
    seen, found, todo = set(), {}, [start]
    while todo:
        file = todo.pop()
        if file in seen:
            continue
        seen.add(file)
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top in ("src", "scripts"):
                    todo += [f for f in [module_file(name)] if f]
                elif top not in sys.stdlib_module_names:
                    found.setdefault(top, file.relative_to(BASE))
    return found


def test_the_image_installs_everything_the_server_imports():
    lines = (BASE / "requirement.txt").read_text(encoding="utf-8").splitlines()
    installed = {re.split(r"[=<>~\[ ]", line)[0].lower() for line in lines if line.strip() and line[0] != "#"}
    imports = third_party_imports(BASE / "scripts" / "server.py")
    assert {"flask", "torch", "soundfile"} <= set(imports)  # the walk does reach the models
    missing = {name: str(file) for name, file in imports.items() if name.lower() not in installed | OPTIONAL}
    assert not missing


def test_smoke_check_fails_when_one_model_fails(monkeypatch, capsys):
    class Server(BaseHTTPRequestHandler):
        def reply(self, code, body):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.reply(200, {"models": [{"id": "good"}, {"id": "bad"}]})

        def do_POST(self):
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model_name"]
            self.reply(200, {"parameters": {"osc_mix": 0.5}}) if model == "good" else self.reply(500, {"error": "boom"})

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        def run(*args):
            monkeypatch.setattr(sys, "argv", ["smoke", "--url", f"http://127.0.0.1:{http.server_port}", *args])
            return smoke_models.main()

        assert run("--models", "good") == 0
        assert run() == 1
        assert "FAILED bad: HTTP 500" in capsys.readouterr().err
        assert run("--models", "good", "absent") == 1
    finally:
        http.shutdown()
