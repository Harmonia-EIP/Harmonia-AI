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

Quick run from repository root:

```bash
python3 HARMONIA/scripts/prepare_dataset.py
python3 HARMONIA/scripts/train.py
python3 HARMONIA/scripts/generate.py "Soft Piano" --output HARMONIA/data/processed/test_preset.json
python3 HARMONIA/scripts/server.py
```

## License

Harmonia is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, modify and share it for noncommercial purposes (personal use, study, research, teaching). Commercial use is reserved to the Harmonia team; contact the Harmonia-EIP team for a commercial license.
