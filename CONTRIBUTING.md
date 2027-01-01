# Contributing to Harmonia-AI

Thank you for taking a look at Harmonia. This repository holds the models that turn a text into a synthesizer preset, the scripts that train them and the Flask server that runs them.

Harmonia is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE). By sending a contribution, you agree that it is published under that license.

## Where to start

1. Open the [issues](https://github.com/Harmonia-EIP/Harmonia-AI/issues) and look for the `good first issue` label.
2. Leave a comment to say that you are working on it.
3. Nothing fits? Open an issue that describes the problem or the idea before you write a large change.

You do not need to write code to help: a detailed bug report, a documentation fix or a missing test is welcome.

### Reporting a bug

Please include what you did, what you expected, what happened, your system and version, and the error message or logs.

Found a security problem? Do not open a public issue: write to harmoniaeip@gmail.com.

## What we accept

- Bug fixes in the server, the models or the scripts
- Missing tests
- Documentation fixes and translations
- Converters for presets of other synthesizers, if their license allows it

What stays with the team:

- The parameter charter: the plugin and the backend depend on it
- The released models, their training data and the deployment
- The license

## Set up the project

You need Python 3.12, the version that the CI uses.

```bash
git clone https://github.com/<your-account>/Harmonia-AI.git
cd Harmonia-AI/HARMONIA
make setup
```

`make setup` creates `.venv` and installs `requirements-ci.txt` and `requirements-dev.txt`. Without `make`, see [HARMONIA/README.md](HARMONIA/README.md).

## Before you open a pull request

From `HARMONIA/`:

```bash
make check
```

It runs what the CI runs: pytest, Bandit (security) and a compile check.

- A bug fix comes with a test that fails without it.
- A `# nosec` comment must explain why the code is safe.
- Never commit a dataset, a sound or a preset bank from someone else: write a script that downloads it from its source, and state its license.

## Send your change

1. Fork the repository and create a branch from `dev`, with a name that describes the change (`fix/...`, `feature/...`, `docs/...`).
2. Keep one subject per pull request.
3. Start commit messages with a tag: `[ADD]`, `[FIX]`, `[UPDATE]`, `[REFACTOR]`, `[TEST]` or `[DOCS]`. Example: `[FIX] clearer message when the server is down`.
4. Open the pull request **against `dev`**, not `main`: the CI refuses any other branch into `main`.
5. Explain what changes and why, how you tested it, and link the issue (`Closes #12`).

## Code style

- Follow the style of the files around your change.
- Anything that the server imports must be in `requirement.txt`.

## Review

- The tests and Bandit must pass.
- A maintainer who did not write the change reviews it, and may ask for modifications.
- We aim to give a first answer within 2 weeks.
- If we refuse a change, we explain why in the pull request.
- If we disagree, we discuss it in the pull request. Without an agreement, the maintainer in charge of the repository decides and writes down the reason.
