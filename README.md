# Harmonia-AI

Harmonia turns a text ("Soft Piano", "Dark Reese Bass") into a synthesizer preset. This repository holds the models, their training scripts and the Flask server that the Harmonia plugin uses through [Harmonia-Backend](https://github.com/Harmonia-EIP/Harmonia-Backend).

It generates the settings of a synthesizer, which you can edit afterwards. It does not generate audio.

- Try it: https://harmonia-eip.com
- Contribute: [CONTRIBUTING.md](CONTRIBUTING.md)

Main project documentation lives in `HARMONIA/`.

Start here:
- `HARMONIA/README.md` for setup and quickstart
- `HARMONIA/DOC.md` for technical documentation
- `HARMONIA/V3.md` for v3 (`harmonia_v3`: 46-parameter analog engine plus a DX7 mode, model in prerelease `ai-v3.3.0`; research continues on `research/ai-v3-presets`)
- `HARMONIA/V4.md` for v4 (`harmonia_v4`: same run time and plugin as v3, weights trained on better-chosen data)

## Quick run

With Python 3.12, from the root of the repository:

```bash
cd HARMONIA
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirement.txt

python scripts/generate.py "Soft Piano" --output preset.json
python scripts/server.py           # http://127.0.0.1:5000
```

No training is needed: the repository contains a small v1 model. The v4 model is a separate download, see [HARMONIA/README.md](HARMONIA/README.md#use-the-v4-model).

## License

Harmonia is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, modify and share it for noncommercial purposes (personal use, study, research, teaching). Commercial use is reserved to the Harmonia team; contact the Harmonia-EIP team for a commercial license.
