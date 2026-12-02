FROM python:3.11

WORKDIR /app

COPY requirement.txt .
# Install the CPU-only wheel of the torch version pinned in requirement.txt, so the
# install below finds it already satisfied instead of pulling the CUDA build from PyPI.
RUN TORCH_VERSION="$(sed -n 's/^torch==//p' requirement.txt)" && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" && \
    pip install --no-cache-dir -r requirement.txt

COPY . .

# Bake the encoder and tokenizer into the image so the service starts without
# reaching the Hugging Face Hub.
RUN python -c "from src.model import TextToParams, load_tokenizer; load_tokenizer(); TextToParams()"
ENV HF_HUB_OFFLINE=1

# v2 model: downloaded from the GitHub release pinned in models/release.json (every model is served; leave it
# out with --build-arg HARMONIA_FETCH_V2=0). Without it harmonia_v2 is not listed and the other models keep
# working.
ARG HARMONIA_FETCH_V2=1
RUN if [ "$HARMONIA_FETCH_V2" = "1" ]; then python scripts/v2/fetch_model.py || echo "harmonia_v2 not installed"; fi

# v3 model: weights from the GitHub release pinned in models/release.json, and the DX7 renderer compiled
# from Dexed's msfa FM core (Apache-2.0, fetched at a pinned commit). Both are optional at build time:
# without the weights harmonia_v3 is not listed, without the renderer it answers with the analog engine
# only. The last step compiles the analog engine once, so the first request does not wait.
RUN python scripts/v2/fetch_model.py --model harmonia_v3 || echo "harmonia_v3 not installed"
# v4 model (recorded instruments, #43): its weights, and the listen sample pack (0.14 GB, CC0 / CC BY) it plays
# to hear its draws. Without the pack harmonia_v4 reports itself not ready and the other models keep working.
RUN python scripts/v2/fetch_model.py --model harmonia_v4 || echo "harmonia_v4 not installed"
RUN python scripts/samples/fetch_pack.py --pack listen || echo "listen sample pack not installed"
RUN (python scripts/v3/fetch_presets.py --only dexed_src --out /opt/harmonia-presets && \
     python scripts/v3/build_dx7.py --msfa /opt/harmonia-presets/dexed_src/Source/msfa) || echo "DX7 renderer not built"
RUN python -c "import numpy as np; from src.synth import v3_params as P; from src.synth.engine_v3 import render_batch; render_batch(P.DEFAULTS[None, :], np.array([60]), 0.8, 0.1, 0.2, 48000, 7)" || echo "v3 engine not compiled"

# harmonia_v3: prepared in the background when the server starts, and each request sized to take about
# this many seconds on the machine it runs on (the backend waits 30 s).
ENV HARMONIA_V3_WARMUP=1
ENV HARMONIA_V3_TIME_BUDGET=12

EXPOSE 5000

# One worker process with threads: a v3-family model holds about 1.3 GB in memory with its listener, a second
# process would hold it twice. Only one of them stays loaded at a time (HARMONIA_LOADED_MODELS, 1 by default):
# switching models costs a few seconds once. HARMONIA_WORKERS / HARMONIA_THREADS change the process layout.
CMD ["sh", "-c", "exec gunicorn --chdir scripts -w ${HARMONIA_WORKERS:-1} --threads ${HARMONIA_THREADS:-4} -b 0.0.0.0:5000 --timeout 120 server:app"]
