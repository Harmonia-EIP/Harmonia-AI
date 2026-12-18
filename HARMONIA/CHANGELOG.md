# CHANGELOG.md 📜 - 18/01/2026

All notable changes to the **Harmonia** project will be documented in this file.

## [Unreleased] - Public metrics (branch `feature/metrics-page`)
The figures of https://harmonia-eip.com/metrics, measured on every released model (`scripts/metrics/`).

- `benchmark_releases.py`: V1, V2 and a random baseline on the 383 prompts of V3 and V4, presets converted and
  played like today's plugin does, scored by the same judge. Closeness to real recordings: random 0.208, V1 0.194,
  V2 0.295, V3 0.353, V4 0.390.
- `time_releases.py`: load time, seconds per prompt and peak memory, one process per model on 2 cores.
- `export_metrics.py`: writes the page's `metrics.json` and its clips. Real recordings score 0.696, not 0.714 as
  reported before: 10 classes have a single eval recording, which the judge's script counted as a perfect 1.0.
- The CI no longer sends a report to the old dashboard, which answered 500 and failed the job on `dev` and `main`.

## [Unreleased] - Recorded instruments in the generated presets (branch `feature/sample-engine`, #43)
The analog engine's sample source (charter 3.1, #42) plays real recordings (Salamander, VSCO 2, VCSL); these
generators write presets that use it. Still a preset, never audio.

### Served
- **Harmonia V4** (`harmonia_v4`, release `ai-v4.1.0`, 613 MB): s2r, the model that won the blind rounds p6
  (+0.87 over v4.0 by ear) and p7 (s3 did not beat it). Presets of the analog engine with recorded instruments
  or of the DX7 mode; it needs the listen sample pack to hear its draws.
- **Samples** (release `samples-1.0.0`): the full pack for the plugin (3 archives, 2.9 GB: Salamander Grand
  Piano CC BY 3.0, VSCO 2 CE CC0, VCSL CC0, credits in `CREDITS.md`) and the listen pack for the server (0.14 GB).
- **Every model on the server**: the Docker image fetches harmonia_v2, v3 and v4 and the listen pack; only one
  v3-family model stays in memory at a time (`HARMONIA_LOADED_MODELS`, 1 by default, about 0.5 GB each besides
  the shared listener), switching costs one loading (about 3 s).
- **Fixed: Harmonia V4 answered 500 on the VPS** whenever a draw played a recorded instrument: `soundfile`, which
  decodes the sample pack, was missing from `requirement.txt`. It is there now; a model whose pack cannot be read
  says it is not ready instead of failing at the first piano; the deploy asks harmonia_v2, v3 and v4 for a real
  preset (`scripts/smoke_models.py`), since `/health` only looks at the default model; a test compares what the
  server imports with `requirement.txt`. Decoded recordings keep at most 128 MB in memory (768 MB before), and the
  deploy prints the memory and disk left on the VPS.

### Added
- **Instrument by its timbre** (#46): 16 coordinates per instrument from CLAP's hearing of it played alone
  (`samples/descriptors.json`); the analog codec writes a switch and these coordinates (66 values), the preset
  gets the nearest instrument. v3 / v4 generators (46 values) unchanged; locks and refine handle it.
- **Imitations with the sample source** (`match_recordings.py --samples --classes instruments`): 831 FSD50K
  recordings of instruments (CC0 / CC BY), 745 use a recorded instrument, 724 kept (87 %). On the 24
  recordings v4 had also imitated: CLAP 0.63 -> 0.75, perceptual distance 20.2 -> 18.5.
- **s1**: v4 + these imitations. **s2** (#47): the prior also learns the libraries' own instrument names
  ("Solo Violin, Arco Vib"), and the generator also learns the prior's aim for each imitated recording's texts
  (title, class, uploader's description; `--recording-cond all`). Right instrument family for 229 held-out
  FSD50K titles of instruments (`scripts/samples/instrument_accuracy.py`): s1 45 %, s2 52 % (with the
  recording's own sound as the aim: 75 %).
- **Result, independent judge, 383 prompts** (v4 / s1 / s2): no significant regression; descriptions real
  0.228 / 0.248 / 0.257 (s2 vs v4: CI above 0); 16 instrument classes real 0.408 / 0.469 / 0.494, text
  0.155 / 0.225 / 0.202; 2.3 s per prompt for all three.
- **Server**: `scripts/samples/fetch_pack.py --pack listen`; a model whose manifest says `samples` is not served
  without the listen pack. `benchmark_v3.py` and `listening_prompts.py` play recorded instruments from the full
  pack (`--play-samples`).

- **Blind round p6** (Malo, 111 sounds): on his 18 prompts and 12 FSD50K instrument classes, v4 2.40, s1 3.13,
  s2 3.27 out of 5 (s2 - v4 +0.87, 95 % CI +0.37 .. +1.40). Recorded instruments rated high (Soft Piano 1 -> 5);
  prompts where the DX7 mode won the engine choice rated low (Piano 1, trumpet, harp, flute, brass).
- **Recorded instrument first** (`Settings.recorded_margin`, `HARMONIA_V3_RECORDED_MARGIN`, default 0.10): the
  analog draw wins over a DX7 draw when it plays a recorded instrument (level >= 0.5) and CLAP finds the DX7 draw
  closer by at most the margin. Judge (s2r vs s2, 383 prompts): 16 prompts change engine, all text +0.003
  (CI above 0), FSD classes real +0.007; vs v4: all text +0.013 (CI above 0). Mini blind round p6b on the 8
  prompts of p6 that change.
- **Limits of training** (#49, `scripts/v3/learning_curves.py`, read with `LIMITS.md`): the analog generator and
  the prior retrained on parts of their data, smaller, larger, shorter, longer, 3 seeds, measured on recordings
  they never learnt; the imitation search next to real recordings of the same class; the judge next to a blind
  round. Findings (s2's recipe, M4 Pro): the generator trains in 1.4 min and the prior in 10 s, so compute is
  not the limit. More imitations of instruments still help the instrument choice (+4 to 5 points per doubling);
  more bank presets do not; a 4x larger generator gains 2 to 3 points. Training 6x longer (90k steps, 8 min)
  gains +0.056 CLAP on the drawn sound with the instrument choice unchanged; 12x longer gains nothing more and
  forgets instruments (-12 points), so 90k steps is the next recipe. The prior lacks text-sound pairs (+3.5 to 4.8 recall@10 points per doubling) and learns by heart
  after 3 to 7 epochs; a larger one gains nothing. The engine with recorded instruments imitates instruments at
  least as closely as a typical real recording of the class 77 % of the time, sound effects 58 % (toilet flush,
  birds, liquids, applause out of reach). The judge prefers the same sound as Malo in 74 % of the pairs he rated
  differently; a 37-prompt round detects 0.72 points, 0.3 needs 213 prompts.
- **s3** (`data/samples/models/s3`): s2 with the analog generator trained 90k steps instead of 15k. Judge vs
  s2r (383 prompts): all text +0.010 (CI above 0), FSD classes text and real +0.019; vs v4: all text +0.022.
  Instrument accuracy unchanged (51 % vs 52 %); CLAP similarity 0.461 -> 0.483; DX7 wins the engine choice on
  43 prompts instead of 59; 2.2 s per prompt. A prior stopped at 7 epochs (s3e) chooses instruments worse
  (48 %) and the judge rates it lower on Malo's prompts (-0.050), so the prior keeps 12 epochs.
  The judge's gain comes from sound effects (other FSD classes +0.024 text, +0.030 real, CI above 0); on pitched
  instruments s3 is further from real recordings (-0.041, CI below 0). Blind round p7 (Malo, 25 prompts): s3 vs
  s2r -0.08 (CI -0.64..+0.48); Malo's prompts +0.20, FSD instrument classes -0.50, none significant. s2r stays
  the candidate.
- **Listening pages keep their notes** (`scripts/v3/listening_v3_template.html`): every note is also kept in the
  browser and sent to the shared store once it is reachable; when it is not, a banner says so and "Copier mes
  notes" gives them as JSON to paste in the conversation (p6b's notes were lost on a view without the store).
  Round p7: s2r vs s3 on the 29 prompts of p6 where they differ.

### Known limits
- CLAP picks the analog draw and judges the engines; it hears the category, not realism.
- Some words still aim wrong: "violin" draws harmonicas, "harp" pianos, "flute" brass.

## [0.4.0] - Harmonia v4: better-chosen data, same run time (branch `research/ai-v4`)
`harmonia_v4` keeps the charter v3, the engines and the run time of `harmonia_v3`: the plugin plays it
unchanged and a request costs the same time. Only the weights change (#35, #37, #38). Details: [V4.md](V4.md).

### Added
- **Where v3.3 lost, measured first**: on held-out human descriptions its text target found the real sound
  in the top 10 of 2,000 only 44 % of the time (CLAP's own text encoder: 53 %); with a perfect target, the
  generation barely moved (judge, classes real 0.352 -> 0.370), so the generator was the main limit.
- **Uploaders' descriptions as training text** (`src/v4/descriptions.py`, `scripts/v4/build_corpus_v4.py`):
  13,465 CC0 / CC BY FSD50K development recordings keep the sentences of their description that are about
  the sound (gear, software, links, licences, thanks, other languages and pack boilerplate dropped), word for
  word, translated to French locally. Malo's benchmark prompts are never trained on.
- **Text encoder and prior v4** (`scripts/v4/train_prior_v4.py`): held-out descriptions, top 10 44.4 ->
  51.2 % (English), 65.0 -> 72.8 % (French), class names unchanged. The prior learns from CC0 / CC BY
  recordings only (v3 also used CC BY-NC and Sampling+).
- **Analog generator v4**: the 1,295 chosen FSD50K recordings all imitated, 879 kept (v3.3: 388), each
  learnt from the preset's own sound and from the recording's (`train_generator_v3.py --recording-cond both`).
- **Result, independent judge, 383 prompts**: all prompts text +0.013 (95 % CI +0.002 .. +0.024), FSD50K
  classes real 0.353 -> 0.380, French descriptions real 0.204 -> 0.232, no significant regression; same
  3.49 s per prompt on 2 threads. Blind listening round p5 (v3.3 vs v4) published for Malo.
- **Server**: `harmonia_v4` (aliases `v4`, `model-5`, `5`, `HARMONIA_V4_MODEL_DIR`) next to `harmonia_v3`, one
  shared CLAP listener in memory, warm-up of the newest installed model.
- **Tools**: `scripts/v4/text_gap.py` (text side without playing anything), `benchmark_v3.py --sets
  ...,desc,desc_fr` (everyday sentences, scored against the recording described), `scripts/v4/time_models.py`;
  `export_model.py --text-student --descriptions` (`ATTRIBUTION_DESCRIPTIONS.json`: authors of the 6,914 CC BY
  descriptions).

### Not used
- Clotho (captions mainly non-commercial, 15-30 s scenes), generated captions (human text only), unclear
  SFX bundles; NSynth left for a separate trial validated by ear; the Freesound API for later.

## [0.3.3] - harmonia_v3 on the VPS (release `ai-v3.3.0`)
`harmonia_v3` becomes one more model of the server, next to the v1 models (which stay the default): the
plugin with the v3 engine selects it in its model menu.

### Added
- **Release `ai-v3.3.0`** (613 MB, pinned in `models/release.json`, `python scripts/v2/fetch_model.py --model
  harmonia_v3`): what the server loads and nothing else: text encoder, prior, the two generators (the analog
  one of v3.3) and CLAP's audio tower. With `LICENSE`, `NOTICE.md` (third-party licences) and
  `ATTRIBUTION.json`: title, author and licence of the 388 FSD50K recordings the imitations come from (210
  CC BY, 178 CC0). No preset, no audio.
- **Time budget** (`HARMONIA_V3_TIME_BUDGET`, seconds; 12 in the Docker image, 0 = no limit): the run time
  measures what playing and hearing one sound costs on the machine and draws fewer candidates / searches
  fewer rounds when it is slow, so a request stays under the backend's 30 s on a small VPS. `generation`
  reports `seconds` and `heard`.
- **Warm-up** (`HARMONIA_V3_WARMUP=1`, set in the image): the model is loaded and a few sounds are played in
  the background when the server starts; the first request no longer pays for it.
- One v3 request at a time per process (lock): one copy of the model, an engine that is never re-entered.

### Changed
- **Docker image**: one gunicorn worker with 4 threads instead of 2 workers (`HARMONIA_WORKERS`,
  `HARMONIA_THREADS`): harmonia_v3 holds about 1.3 GB, two workers would hold it twice. The v2 model is
  fetched only with `--build-arg HARMONIA_FETCH_V2=1`. `numba` joins `requirement.txt`.
- `export_model.py`: `--runtime-only`, `--recordings` (credits), `--display-name`; `package_release.py --name`.

## [0.3.2] - Harmonia v3.3: sound effects learnt from real recordings (branch `research/ai-v3-presets`)
"Porte qui claque" answered a telephone tone: the banks the generators learnt from are musical, they had
never seen a sound-effect preset (#33). Details: [V3.md](V3.md).

### Added
- **Presets that imitate real recordings (`scripts/v3/match_recordings.py`)**: for FSD50K recordings (CC0
  and CC BY only, human voice classes left out, up to 8 per class in turn), a search on the analog engine
  that plays, listens and keeps what gets closer by two measures at once: CLAP similarity to the recording
  and the perceptual distance of `src/presets/perceptual.py`. On 24 recordings, similarity to the real sound
  for an independent judge: 0.30 with the perceptual distance alone, 0.42 with CLAP alone, 0.46 with both.
  The recordings are never copied: one line of synthesizer settings each, with title, labels, licence and
  author. 576 recordings imitated so far (of 1,295 chosen; the run resumes), 388 kept (CLAP similarity >=
  0.45 and perceptual distance <= 30). Noisy textures come out best (thunder, waves, fan, tambourine), short
  structured impacts worst (slam, knock, camera).
- **Analog generator retrained with them** (`train_generator_v3.py --only analog --recordings ...`): 2,117
  bank presets + 388 imitations; prior and DX7 generator unchanged.
- **Benchmark with an independent judge** (`scripts/v3/benchmark_v3.py`, `benchmark_judge_v3.py`): Malo's 18
  prompts and the 165 non-voice class names of FSD50K's eval split; Microsoft CLAP 2023 (never used to train
  or to search) scores each sound against the prompt (text) and against real eval recordings of the class
  (real). `--refine-from` measures refine clicks, `listening_prompts.py --bench` builds the blind page.

### Changed
- **Generation**: only the analog draw is polished by the search, and the engine is chosen after. On DX7
  voices the search raised CLAP's similarity (+0.042) but not the judge's (+0.002 text, +0.004 real), and
  holding their structure as a refine does changed nothing; on analog presets the gain is real (+0.018,
  +0.021).
- `export_model.py --generator data/v3/generator_sfx --version harmonia_v3.3` ships this generator.

### Results (independent judge, 183 prompts)
| System | Malo's prompts, text | FSD50K classes, text | FSD50K classes, real |
|---|---|---|---|
| v3.0 (release `ai-v3.0.0`: best of 8 draws per engine) | 0.125 | 0.063 | 0.303 |
| v3.0 + search after the draw | 0.104 | 0.078 | 0.317 |
| + 212 imitations | 0.119 | 0.097 | 0.347 |
| + 388 imitations | 0.139 | 0.102 | 0.350 |
| **v3.3**: 388 imitations, search on analog only | **0.168** | **0.103** | **0.352** |
| real recordings of the class | | | 0.714 |

v3.3 against v3.0, paired over the prompts: text +0.041 (95 % CI +0.028 .. +0.053), real +0.049 (+0.034 ..
+0.065). Largest gains on glass (0.44 -> 0.69), shatter (0.33 -> 0.62), knock (0.24 -> 0.49), rain (0.08 ->
0.35); "slam" does not move (0.24 -> 0.21): a door slam is still out of reach of this engine. Three refine
clicks with the same prompt add +0.014 text and +0.015 real (CI above 0), on DX7 voices as well.
Malo's 18 prompts are too few to conclude alone: the blind listening round p4 (v3.0, v3.3, v3.3 after three
refine clicks) is the judge that counts.

### Fixed
- `train_generator_v3.py` looked for the FSD50K embeddings at a path of the removed v3 worktree.

## [0.3.1] - Refine follows comparatives ("plus sombre", "more reverb") (branch `research/ai-v3-presets`)
### Fixed
- **Relative refine prompts went the wrong way.** CLAP hears what a sound is, not how it compares with
  another: on 8 analog presets, two refines towards "darker" made 6 of them brighter, "plus brillant" made 6
  darker, "attaque plus lente" shortened the attack of 5. A comparative is now read as a direction
  (`src/v3/directives.py`, French and English): brightness, attack, length, space (reverb). The settings
  that carry it move step by step (filter cutoff, amp attack, release, reverb mix; on the DX7 the operator
  levels and envelope rates, each operator also tried alone since their role depends on the algorithm) and
  a step is kept only when the measure taken on the sound went the asked way. Nothing else of the preset
  changes; locked parameters stay put. When those settings cannot move (locked, at their limit), variations
  of the sound are searched with the same measure.

  | Refine prompt (2 clicks, 8 presets) | right way before | right way now | wrong way now |
  |---|---|---|---|
  | plus sombre / darker | 8 / 2 | 8 / 8 | 0 |
  | plus brillant / brighter | 2 / 7 | 8 / 8 | 0 |
  | plus de reverb / more reverb | 7 / 6 | 8 / 8 | 0 |
  | attaque plus lente / slower attack | 3 / 4 | 6 / 6 | 0 |

- "un peu", "slightly" halve the move, "beaucoup", "much" make it 1.6 times larger. `generation` reports
  `directives` and the measures before and after; a comparative the engine has no setting for (reverb on
  the DX7 mode, which plays dry) is listed in `unsupported`.
- A prompt without comparative ("grosse basse ronflante") is a description: the refine of 0.3.0 is unchanged.

## [0.3.0] - Harmonia v3 in the server: generation and refine (branch `research/ai-v3-presets`)
The v3 models were only used by offline scripts. The server now answers with them, in the charter-v3
format the plugin of the same branch plays (#32). Details: [V3.md](V3.md).

### Added
- **v3 run time (`src/v3/inference.py`)**: prompt -> charter-v3 preset with trained weights only (no preset
  bank, no recording). Each generator (analog engine, DX7 mode) draws candidates for the sound the prompt
  asks for, Harmonia plays them, CLAP listens, and the closest one is polished by a short search around it
  (variations drawn by the generator and small moves of the settings, each played and heard; a variation is
  kept only when it is closer to the prompt). About 2 s per prompt on a laptop CPU, no GPU.
- **`harmonia_v3` in `scripts/server.py`**: `model_name` `harmonia_v3` (aliases `v3`, `model-4`, `4`), listed
  by `GET /models` when its files are installed. `/generate` takes `variation`; `GET /charter/v3` serves the
  charter. `HARMONIA_DEFAULT_MODEL=harmonia_v3` makes it the model behind `latest`.
- **Refine for v3 (`/refine-preset`)**: instead of generating again and putting the locks back (v1, #26), it
  starts from the plugin's current preset and searches around it: a variation is kept when it is closer to
  the prompt and still sounds like the preset it started from. The engine is kept, locked parameters come
  back exactly as sent, tunings / algorithm / ratios are held unless `strength` (0..1, default 0.5) is above
  0.75. A v1/v2 preset is accepted and converted with the charter's rules. About 1.5 s per click.
- **Locked values in the generator (`src/v3/diffusion.py`)**: `sample(..., keep=mask)` draws the free
  values so that they fit the kept ones.
- **CLAP audio tower alone (`src/v3/listener.py`)**: the server only listens; same embeddings as the
  training embedder (cosine 1.0000), read from the model directory when present.

### Tests
- `tests/test_v3_inference.py`, `tests/test_server_v3.py` with a tiny offline model (`tests/v3_fixtures.py`):
  valid charter-v3 presets, repeatable generations, variations, locks returned exactly (analog and DX7),
  pitch structure held, v2 presets accepted, invalid options (400), missing files (503), default-model
  override.

## [0.2.0] - Harmonia v3 research (prerelease `ai-v3.0.0`, branch `research/ai-v3-presets`, not to be merged)
Goal: generate presets from text with an AI trained only on real, human-made presets and human-written
text (no generated training data), on a richer engine. Progress is checked by ear on a listening page
where Malo rates each sound. Details: [V3.md](V3.md).

### Added
- **Real preset banks** (`scripts/v3/fetch_presets.py`, `presets_to_json.py`): DX7 (27,471 unique voices
  from Dexed's cartridge collection and built-in programs), Surge XT factory + third-party (3,555, GPL-3),
  OB-Xf (492, CC0). Fetched from their sources (pinned commit / sha256), never redistributed.
- **Feature-usage analysis** (`scripts/v3/analyze_presets.py`): which synthesis features real presets use;
  it chose the new engine parameters (e.g. 72 % of OB-Xf presets set an oscillator interval, 63 % use
  unison, 94 % of DX7 voices use 5-6 operators).
- **v3 analog engine** (`src/synth/engine_v3.py`, `v3_params.py`), 46 parameters: the 20 of v2 plus
  coarse tuning per oscillator, pulse width, sync, OB-X style cross-modulation, ring mod, unison (1-16
  voices), stereo width, 12/24 dB filter, keyboard tracking, full filter envelope, pitch envelope,
  velocity to amp, LFO shape/delay/amp/PWM, chorus, delay, reverb size. Band-limited saw/pulse,
  exponential decays, 2x oversampling, analog drift, feedback-delay-network reverb.
- **DX7 mode** (`native/dx7`, `scripts/v3/build_dx7.py`, `src/presets/dx7_render.py`): Dexed's msfa FM
  core (Apache-2.0, embeddable in the app) plays DX7 voices as they are, ~2 ms per note.
- **Original-synth rendering** (`src/presets/originals.py`): OB-Xf and Surge XT presets played by the
  official plugins through pedalboard, to compare every conversion with its original.
- **Converters** (`src/presets/convert_obxf.py`, `convert_surge.py`) using each synth's real scalings, and
  **sound matching** (`src/presets/matching.py`, `perceptual.py`, `scripts/v3/match_presets.py`): CMA-ES
  refines the conversion so it sounds like the original.
- **Listening page with ratings** (`scripts/v3/listening_v3.py`): original / conversion / Harmonia side by
  side, 1-5 ratings and remarks stored in the page's database and read back.
- **v3 bank builder** (`scripts/v3/build_bank_v3.py`) and readable preset text from names/categories
  (`src/presets/labels.py`); `src/presets/filters.py` leaves out arpeggios, step sequences and templates.

### Listening rounds (Malo's ratings, 1-5)
| Round | What changed | OB-Xf | Surge XT | DX7 |
|---|---|---|---|---|
| 1 | first conversions, log-mel matching | 2.5 | 1.9 | 2.8 |
| 2 | perceptual metric, no added modules, stereo, 16-voice unison | 3.3 (17 better, 1 worse) | 3.1 (23 better, 0 worse) | — |
| 3 | fixes below (octave, cross-mod, oversampling, reverb, DX7 velocity) | 3.4 (9 better, 4 worse) | 3.3 (8 better, 6 worse) | 3.2 (8 better, 1 worse vs round 1) |

Round 3 is the frozen v3 sound: 82 ratings, 38 of them 4 or 5, 5 at 1. Remaining remarks are about some
saw-based Surge sounds still "metallic" or lacking depth/clarity ("Church", "Newton was evil", "Fuji"),
and "Tek stab" not resembling its original at all. More engine and matching work goes to a later version.

Round 1 showed the first optimizer "cheated": it lowered its log-mel distance by adding distortion (69 %
of presets), noise (50 %), LFO and effects the originals do not have. The perceptual metric (1/3-octave
timbre, envelope, movement, stereo width) follows the ratings better (Spearman -0.52 vs -0.32) and the
optimizer may no longer add absent modules.

### Fixed after round 2
- Surge scene octave (`a_octave`, 31 % of presets) and OB-Xf global transpose (33 %) were ignored:
  "one octave too high".
- Cross-modulation now works like OB-Xf's (osc1 bends osc2's pitch, harmonic with sync) instead of the
  reverse phase modulation, which turned synced presets inharmonic ("metallic").
- Grit/"metallic" character: 2x oversampling against aliasing of sync, cross-mod and distortion; the
  Freeverb reverb replaced by a modulated feedback delay network (tail spectral ripple 11.8 dB vs 19.0);
  slight analog pitch drift per oscillator.
- DX7 velocity follows the DX7 keyboard range (Dexed's option): E.PIANO 1 was played too hard.
- DX7 voices no longer depend on uninitialized memory (bit-exact repeat renders).
- Pitch envelope is exponential; OB-Xf pitch envelopes on sustained filter envelopes no longer detune.
- Matching weighs attack/impact more and tries the whole preset an octave up/down.

### Step 4: generating presets from text
- **v3 bank** (`scripts/v3/build_bank_v3.py`): 29,531 real presets heard by CLAP (27,414 DX7 voices,
  425 OB-Xf and 1,692 Surge presets whose Harmonia version scored <= 13, the threshold that separated
  round-2 ratings: 3.6/5 kept vs 2.4/5 dropped).
- **Human-only text corpus** (`scripts/v3/build_text_corpus_v3.py`): FSD50K titles/tags/labels and the
  presets' own names and categories (54,192 sentences, French by `opus-mt` except preset proper names);
  v2's template sentences are gone. The multilingual encoder retrained on it reaches a cosine to the CLAP
  teacher of 0.82 (EN) / 0.79 (FR) on held-out sentences (v2, with templates: 0.84 / 0.80).
- **Generators** (`src/v3/`, `scripts/v3/train_generator_v3.py`): diffusion models that draw DX7 voices or
  analog presets for a CLAP sound embedding, and a text -> sound prior trained on 97,883 human pairs
  (validation: cosine to the true sound 0.62 vs 0.23 for the raw text embedding, right sound in the top 10
  of 2,000 for 63 %). `scripts/v3/generate_v3.py` draws 8 candidates per engine, plays them, keeps the one
  CLAP hears closest; 1-2 s per prompt including rendering. `scripts/v3/listening_prompts.py` builds a blind
  A/B page (generated vs selected from the bank) for Malo's prompts.
- **First run on Malo's prompts** (`benchmarks/v3_prompts_p1.json`, 13 prompts, never used for training;
  "Piano", "Electric Piano", "Soft Piano" and "Soft Pad" are also names of real presets the prior learned
  from). CLAP similarity to the prompt's target sound, before listening:

  | Prompt | Generated | Selected from the bank |
  |---|---|---|
  | Piano | DX7 0.80 | SOFT-PIANO 0.91 |
  | Electric Piano | DX7 0.84 | E.PIANO 58 0.88 |
  | Soft Piano | DX7 0.67 | Steel 11 0.74 |
  | Piano in a big room | analog 0.30 | MIRop4ff 0.39 |
  | Techno Lead | DX7 0.75 | Need'sWork 0.81 |
  | Melencholic House Pad | analog 0.59 | Hardstyle Lead 1 0.59 |
  | Emotional old pluck | analog 0.72 | JP80x0 Pluck 0.71 |
  | Lead from melancholic hill of Gorillaz | analog 0.73 | Like Old Analog 0.74 |
  | Glass breaking | analog 0.33 | Glasscrush 0.49 |
  | Bongo Percussion | analog 0.40 | K SNARE 7 0.48 |
  | Soft Pad | analog 0.50 | SawPW1 0.54 |
  | Minimoog bass | analog 0.73 | Ignitor 0.79 |
  | Hypnotic Futuristic Pluck | analog 0.56 | Utopia 0.58 |

  Generation is within 0.05 of selection on 6 of 13 prompts and weakest on non-instrument sounds (glass,
  percussion) and on a place ("big room"), which the bank barely covers.
- **Blind A/B listening on those prompts** (Malo, 1-5 "matches the description"): **generation 2.0,
  selection 2.8**; generation better on 2 prompts, equal on 2, worse on 9. Remarks: generated glass and
  bongos "wtf", "Soft Piano" "bizarre"; selection's glass (DX7 "Glasscrush") and percussion rated 4, but
  "Soft Pad" got a saw lead and "Melencholic House Pad" a hardstyle lead; nothing sounds like Gorillaz.
- **Why** (1,433 OB-Xf/Surge presets whose category names a type: bass, pad, lead, pluck, keys, drums,
  brass, strings, fx):
  - CLAP's text side barely knows synth words: "a synthesizer pad sound" etc. finds the right type for
    25 % of presets (chance 18 %). Its audio side groups them better (5-NN type vote 56 %).
  - Through the v3 encoder and prior, type precision of the 20 nearest presets is 44 % for a bare type
    word ("lead" 5 %, "strings" 5 %, "fx" 0 %) and drops to 24 % with an adjective ("soft pad": 15 %).
  - The generator is then asked for the wrong sound, and keeping the candidate CLAP scores highest picks
    sounds that fool CLAP (as the first matching optimizer did) rather than good ones.
  - 93 % of the bank is unlabelled DX7 cartridge voices; only 2,117 analog presets.

### v3.1: understanding synth words, fairer choices, variations (after the blind test)
- **Synth vocabulary** (`src/v3/vocabulary.py`): 14 types (bass, pad, lead, pluck, keys, organ, bell, brass,
  strings, winds, voice, guitar, drums, fx) read from the presets' own categories and names and from FSD50K
  class labels; the table only groups their synonyms. 14,050 bank presets get a type (12,303 DX7 voices by
  name, 1,747 analog presets).
- **Synth space** (`src/v3/synth_space.py`, `scripts/v3/train_synth_space.py`): two small adapters on CLAP's
  sound embedding and on the multilingual text encoder, trained so a preset's sound sits next to its own
  name, category and comment (and their opus-mt French versions), with FSD50K for everyday sounds and a
  type head on both sides. A sound matches a prompt when it is close to it and of the type the prompt
  names. Held-out presets (10 %, never trained on):

  | Measure | v3.0 | v3.1 |
  |---|---|---|
  | type of the 20 closest presets, one word ("pad") | 56 % | 78 % |
  | same with an adjective ("soft pad", "dark lead"...) | 47 % | 64 % |
  | French, one word / with an adjective | 53 % / 47 % | 79 % / 69 % |
  | a preset's name finds its own sound in the top 10 of 2,972 | 20 % | 37 % |

  "lead" (30 %), "pluck" (40 %) and "fx" (5 %) stay weak: telling them apart from the sound alone is hard
  even in the training labels (Surge "Keys" are often plucks).
- **Tried and dropped**: measured attack/decay/sustain/brightness next to CLAP (type recognition 64.6 % ->
  65.3 %, CLAP already hears them); an engine chooser (trained on sounds, applied to text it was
  overconfident and contradicted the type).
- **Generators v3.1** (`scripts/v3/train_generator_v3.py --cond synth`): conditioned on the synth space plus
  the type, half the time from the preset's sound and half from its own texts, so a prompt is used directly
  (no text -> sound prior). DX7 voices whose names say what they are come up twice as often.
- **Variations** (`src/v3/diffusion.py`, `start`/`strength`): the generator starts from the real presets
  closest to the prompt, noised to 40 % of the schedule, and walks back towards the prompt.
- **Fairer choice of the candidate** (`scripts/v3/generate_v31.py`): close to the prompt with the right
  type, plus how typical it is of the generator's draws for that prompt (the best match alone favours
  sounds that fool the judge); both engines compete with no engine preference.
- **Blind listening round 2** on the same 13 prompts (Malo: "vraiment nul"): generation 2.0, variation 1.5,
  selection 1.7 (v3.0's selection: 2.8). The synth space learned to put a preset's sound next to its own
  name, so it picks presets whose *names* match the prompt (GlassBreak, MOOG BASS, Tabla 2), mostly amateur
  DX7 cartridge voices that sound poor (v3.0's choices by sound - Glasscrush, Ignitor, K SNARE 7 - had 4/5).
  Renders are identical to the round-3 page (checked on "Fuji"): the gap with that page is which presets
  are played, not the engine.

### v3.2 test: a curated library inside Harmonia, chosen by sound
- 13,002 of the 27,471 DX7 voices appear in a single cartridge of the community collection; the round-3
  page played Yamaha's factory voices and factory OB-Xf / Surge presets.
- `scripts/v3/curated_v32.py`: library of professional presets only (2,941 voices from Yamaha's own DX7
  cartridges - ROM1-4, VRC, TX816, DX5, DX7II - and the 2,110 OB-Xf / Surge presets Harmonia reproduces
  faithfully, minus 17 rated 2 or less in round 3), a few MB with their embeddings, shipped inside the model
  data; chosen by sound (v3.0 target) within the type the prompt names; a light variation (15 % of the
  noise schedule) of the chosen preset.
- Blind round 3 on the same prompts: curated choice 2.5, v3.0's choice in the whole bank 2.6, light
  variation 2.1. Curating the library does not beat choosing by sound in the whole bank, and the best
  choices stay around 3-4/5. Malo: even good presets "feel off" next to professional instruments: the
  next limit is the sound Harmonia makes, not the choice.

### Release `ai-v3.0.0` (GitHub prerelease, models only)
- `scripts/v3/export_model.py` gathers the trained models into `models/harmonia_v3/` with a manifest
  (sha256 per file); packaged by `scripts/v2/package_release.py` and pinned in `models/release.json`;
  `python scripts/v2/fetch_model.py --model harmonia_v3` downloads and verifies it.
- Contents (538 MB): multilingual text encoder (FR/EN), v3.0 prior and generators, v3.1 synth space and
  generators. No preset and no audio: the repository is public and the banks are not ours to
  redistribute; the bank and the curated library are rebuilt locally from their sources.
- Summary of the listening results the release stands on:

  | Listening | Question | Result |
  |---|---|---|
  | Round 3 (presets) | Harmonia vs original | OB-Xf 3.4, Surge 3.3, DX7 mode 3.2 |
  | Prompts 1 | matches the description | v3.0 generation 2.0, selection 2.8 |
  | Prompts 2 | idem | v3.1 generation 2.0, variation 1.5, selection 1.7 |
  | Prompts 3 | idem | curated choice 2.5, v3.0 choice 2.6, light variation 2.1 |

### The v3 engine in the plugin (Harmonia-EIP/Harmonia-App#48, #49)
- Charter additions for the port: the 20 v2 ranges (a v2 preset, what the v1/v2 models return, is read
  correctly once the plugin uses the v3 layout), `HarmoniaCharter::analog::Index` and
  `HarmoniaParamsV3::ParameterRefs` in the generated C++.
- **`scripts/v3/engine_parity.py`**: builds the plugin's C++ engine (Harmonia-App, `src/engine`) and compares
  it with `src/synth/engine_v3.py` on real bank presets (C2, C3, C4, perceptual distance). On 80 analog presets:
  median distance 2.55 plugin vs Python, 2.57 between two Python renders (random unison phases, drift, noise);
  all 80 within that spread; level 0.0 dB median, 2.3 dB at worst.
- Readable values in the plugin: the generated JUCE layout formats every parameter (2, 1 or 0 decimals by
  magnitude, short units: kHz, ms, s, ct, oct, st; a sign on bipolar ones) and reads typed values ("1.2 kHz").
- DX7 mode (Harmonia-App#50): `engine_parity.py --dx7 N` rebuilds bank voices from the charter's DX7 values
  through the plugin and renders them with its msfa voice: 300/300 voices byte-identical, samples within 3e-5
  of `src/presets/dx7_render.py` (-90 dB; the plugin frees a voice once it is silent after the release).

### Charter v3: one source for the plugin, the backend and the AI
- **`charter/harmonia_v3.json`**: every v3 parameter: `engine`, the 46 analog ones in the AI's vector order, and
  the 145 DX7 ones described once per operator. For each: module, range, curve (`centre`), default, choices,
  unit, English and French labels, description. Also the preset format, the v2 upgrade rules and a draft sound
  brief (family, attack, brightness, length, movement, width, space, references) whose bins are quantiles of
  measures on the real presets (charter/README.md).
- **`src/charter_v3.py`** reads it (standard library only): presets made, read and validated, DX7 voice <->
  parameters, v2 -> v3 upgrade. `src/synth/v3_params.py` now builds its 46 specs from it: same ranges, same
  vectors, renders bit-exact with before.
- **`scripts/v3/charter_cpp.py`** generates the plugin's headers into `charter/generated/`:
  `HarmoniaCharterV3.h` (plain C++17 table and normalization) and `HarmoniaParametersV3.h` (JUCE layout, one
  group per module and per DX7 operator, `applyV2State`). Checked against JUCE 8.0.8 (Harmonia-APP's
  submodule): the generated layout creates the 192 parameters, and JUCE's conversions match the charter's
  on all of them.
- That check found that JUCE rounds int and choice parameters half to even (`juce::roundToInt`: 8.5 -> 8),
  where v3_params rounded halves up. The charter now rounds as JUCE does, in Python and C++, so a
  normalized value plays the same in the plugin as in the AI. Only exact halves change; no training vector
  is affected.
- Tests (`tests/test_charter_v3.py`): unique ids in the vector order, DX7 layout equal to the codec's,
  normalization and rounding, preset round trips and validation, v2 rules, generated headers up to date,
  and the C++ table compiled and compared with Python.

## [0.1.0] - Harmonia v2: Listened Presets and French Prompts
### Added
- **Offline synth renderer (`src/synth/`)**: numba port of the app's `Synth.cpp`, reverb settings and JUCE parameter conversions, validated sample by sample against the real C++ compiled with JUCE (relative RMS error: median 4e-4). `ENGINE_APP_1_0` reproduces the current app, `ENGINE_APP_1_1` the fixed engine (Harmonia-App#40). ~1000 notes/s on 14 cores.
- **v2 training pipeline (`scripts/v2/`, `make v2-train`)**:
  - preset bank: 200,000 presets (concepts, envelope/timbre archetypes, uniform) rendered at A2 and A4 and embedded with CLAP (`laion/larger_clap_general`);
  - FSD50K (51,197 real recordings) embedded with CLAP, used to train and to tune;
  - 66,000-sentence English corpus (FSD50K titles/tags/labels, concepts, compositional templates) translated to French with `opus-mt-en-fr` plus a sound-design glossary;
  - multilingual text encoder (`paraphrase-multilingual-MiniLM-L12-v2`) distilled into the CLAP text space: cosine to teacher 0.84 (EN) / 0.80 (FR);
  - parameter predictor trained on text -> closest-sounding bank preset pairs;
  - retrieval priors: near-inaudible presets excluded, CSLS hub penalty tuned on FSD50K eval;
  - ONNX export with per-channel int8 quantization (160 MB total, encoder cosine to fp32 ≥ 0.999).
- **`harmonia_v2` model served by `scripts/server.py`** (`model_name` `harmonia_v2`, aliases `model-3`, `v2`, `3`) with ONNX Runtime only: 0.4 s load, ~8 ms per request on CPU. Modes `retrieval` (default), `hybrid`, `neural`; `variation` for alternative presets. Same response format as v1 plus `generation`.
- **`/refine-preset` with `harmonia_v2`**: the route added on `dev` (0.0.21) also answers for the v2 model, with the same `mode` / `variation` options as `/generate`.
- **Release distribution**: `scripts/v2/package_release.py` and `scripts/v2/fetch_model.py` (GitHub release asset pinned by tag + sha256 in `models/release.json`); the Dockerfile fetches it at build time.
- **Benchmark with an independent judge** (`scripts/v2/benchmark_*.py`): 70 prompts in English and hand-written French, held out of all training data, scored by Microsoft CLAP 2023 against the text and against real FSD50K eval recordings. Listening page generator (`scripts/v2/listening_page.py`).

### Results
| System | Text EN | Text FR | Real EN | Real FR |
|---|---|---|---|---|
| v2 retrieval (default) | 0.234 | 0.225 | 0.387 | 0.370 |
| v2 hybrid | 0.214 | 0.216 | 0.376 | 0.374 |
| v1 synthetic, current app | 0.058 | -0.006 | 0.236 | 0.191 |
| random preset | 0.014 | 0.025 | 0.193 | 0.200 |

v2 beats today's v1 by +0.18 (EN) and +0.23 (FR) on the text score (95% CI excludes 0) and wins on 91-93% of the prompts. See [V2.md](V2.md).

### Changed
- Requirements: `onnxruntime==1.30.0` and `tokenizers==0.23.2` for serving; `onnx` and `numba` for CI; new `requirements-train.txt`.

## [0.0.21] - Refine Preset Endpoint
### Added
- **`POST /refine-preset` (alias `/ai/refine-preset`)**: the plugin's "refine" mode called this route through the backend, but the AI service did not implement it, so every refine request failed. The route generates a preset for the prompt with the requested model, then puts each locked parameter back to its current value, in `parameters` and in `values`. The response uses the same charter format as `/generate`.
  - Body: `prompt`, `parameters` (current preset, `{id: 0..1}`), `locked_params` (list of ids, optional), `model_name` / `model_id` (optional, same resolution as `/generate`: an unknown id falls back to the default model).
  - Returns `400` for an empty prompt, a `parameters` that is not an object of numbers, or a `locked_params` that is not a list of strings. A locked id that the model does not know, or that is missing from `parameters`, is ignored.
  - Dashboard events from this route use `source: "http-refine"`.

### Changed
- `scripts/server.py`: the prediction and the response format of `/generate` moved to helpers shared with `/refine-preset`. `/generate` responses are unchanged.

### Tests
- `tests/test_server.py`: locked parameters are kept and the others match `/generate`, the alias answers in the charter format, unknown locked ids are ignored, empty prompt and malformed payloads return `400`, an unknown model falls back to the default, and an unavailable model returns `503`.

## [0.0.20] - Preset Generation Outage Fix (transformers v5)
### Fixed
- **AI service returned HTTP 500 on every request since 2026-09-25**: the dependency bump to `transformers==5.10.0` broke encoder loading, because transformers v5 no longer infers the model type from the repo name and `prajjwal1/bert-tiny` ships a `config.json` without `model_type`. Preset generation in the app failed as a result.
  - `src/model.py` now resolves the encoder config through `load_encoder_config()` (falls back to `BertConfig` for legacy checkpoints) and exposes `load_tokenizer()`, used by `server.py`, `generate.py`, and `train.py`.
  - Generated presets are unchanged: outputs match the pre-incident stack (`torch 2.2.2` / `transformers 4.38.2`) within 1e-6 on both served models.
- **Dockerfile installed two torch versions**: it installed the CPU wheel of `torch 2.11.0`, then `requirement.txt` (`torch==2.6.0`) replaced it with the CUDA build from PyPI (several GB of `nvidia-*` packages). The CPU wheel now uses the version pinned in `requirement.txt`.

### Changed
- `transformers` pinned to `5.17.0` (`5.10.0` was yanked from PyPI) and `torch` to `2.13.0` (fixes GHSA-rrmf-rvhw-rf47).
- The Docker image now bakes the encoder and tokenizer at build time and runs with `HF_HUB_OFFLINE=1`, so the service no longer depends on the Hugging Face Hub at runtime.
- `deploy-ai-model.yml` fails the deploy when `/health` does not report `model_ready` within 150 seconds, and prints the container logs.
- Removed `deploy-ai.yml`: pushes to `dev` no longer deploy to production. Only merges to `main` deploy, as the release PR workflow states.

### Tests
- Added `tests/test_model_loading.py`: builds the model and tokenizer from a local BERT checkpoint whose `config.json` has no `model_type`, so CI catches this regression without network access.

## [0.0.19] - Dataset Profiles, Auto-Scaffolder, and Live Dashboard Pipeline
### Added
- **Pluggable Dataset Profiles (`src/dataset_profiles.py` + `src/profiles/`)**:
  - JSON-driven mapping from any source synth/dataset to the 20 charter parameters (one profile per source).
  - Strategy primitives: `direct`, `gated`, `max`, `bipolar_amount`, `routed_amount`, `constant`.
  - Canonical `src/profiles/sylenth1.json` (formerly hardcoded in `prepare_dataset.py`).
  - Auto-detection (`autodetect_profile`) based on declarative `detect.required_keys`.
- **Profile Scaffolder (`scripts/inspect_dataset.py`)**:
  - Scans an unknown NPY/JSON dataset, lists every native key, and ranks candidates per charter parameter via token-overlap + substring + SequenceMatcher scoring.
  - Generates an 80-90% pre-filled profile JSON (`--suggest-profile <name>`) ready for manual review.
  - Embedded `_suggestions` block surfaces the top-N alternatives for each charter parameter so the user can refine quickly.
- **Charterized Dataset Builder (`scripts/charterize_dataset.py`)**:
  - Converts a Sylenth1 (or any profile-described) dataset into a charter-shaped NPY/JSON (52,810 records on the current `cleaned_dataset.npy`).
  - `--profile sylenth1 | <name> | auto | legacy` switches the mapping logic at runtime.
  - Anchor presets injected automatically; can be disabled with `--no-anchors`.
- **Live Metrics Dashboard (`metrics_dashboard/`)**:
  - SPA front-end (`index.html`) with 6 views: Overview, Modèles, Entraînement, Presets générés, Activité, Charte 20 paramètres.
  - Muted dark palette (indigo / steel blue / plum) replacing the previous synthwave-rainbow palette.
  - Backend rewrite (`receiver.php`, `api.php`) with multi-kind event store (`events/`), per-model index (`models.json`), and read-only public API.
  - Diagnostic endpoint `GET api.php?action=probe` reports token source visibility without leaking the value.
  - `.env` fallback in `receiver.php` for hosts that strip Apache `SetEnv` (`.htaccess` blocks direct download).
- **Dashboard Event Pipeline (`src/dashboard_events.py`)**:
  - Unified publisher for `training`, `generation`, `command`, `system`, `dataset` events.
  - Local mirror under `metrics_dashboard/events/` always written even when the remote is unreachable.
  - `scripts/flush_events.py` replays the buffered queue once the server is reachable (idempotent: pushed files move to `_uploaded/`).
- **Local Snapshot Command (`scripts/dashboard_stats.py`)**:
  - Aggregates every model, eval report, generated preset, and benchmark history into a single JSON, then pushes it as a `system` event.
- **Terminal Wrapper (`scripts/harmonia.sh`)**:
  - `scripts/harmonia.sh <any command>` captures exit code + duration and publishes a `command` event.
- **Makefile targets**: `charterize-dataset`, `train-charter`, `dashboard-stats`, `dashboard-snapshot`, `dashboard-serve`.

### Changed
- **`prepare_dataset.py`**: emits a `command` dashboard event on completion (best-effort, never breaks the data pipeline).
- **`generate.py` / `server.py`**: every generation now publishes a `generation` event (CLI source vs HTTP source) carrying the prompt + 20 charter values + parameters dict.
- **`train.py`**: replaces the legacy push-only helper with `publish_training` (local mirror + remote POST), and emits a final `command` event with `epochs`, `batch_size`, `dataset_size`, `charter_mode`.
- **`.gitignore`**: tightened scope. Runtime artefacts (`metrics_dashboard/events/`, `*.charter.npy`, snapshots, secrets) stay ignored; dashboard sources, charter anchors (`data/raw/anchor_presets.json`), and registry metadata become tracked.

### Fixed
- **Reverb / Distortion gating**: the legacy `SYLENTH_KEY_MAP` short-circuited the gated synthesisers via `dict.setdefault`, so `Sw ReverbOnOff = 0` records still carried a non-zero `reverb_mix` into the dataset. The new profile path applies the gate correctly: 15,644 records (vs the ~15,495 source records with the switch off) now correctly land at `reverb_mix = 0`.

### Tests
- Added `tests/test_dataset_profiles.py`, `tests/test_inspect_dataset.py`, `tests/test_charterize_dataset.py`, `tests/test_dashboard_events.py`, `tests/test_dashboard_stats.py`.
- Suite grew from 27 → **61 tests** (all passing, bandit + compileall clean).

### Docs
- `metrics_dashboard/README.md` rewritten: architecture table, 6-view tour, push pipeline, deployment.
- `README.md` gains a "Dashboard live (harmonia.mcoet.com)" section with new make targets.

## [0.0.18] - Universal Charter, Perceptual Loss, and Anchor Presets
### Added
- **Centralized Charter (`src/charter.py`)**:
  - Implementation of a single source of truth for the 20 universal parameters.
  - Definition of `name`, `section`, `kind` (continuous/bipolar/discrete), `curve` (linear/log/exponential), physical range, and units.
  - Included discrete step definitions for P1/P2 (Waveforms) and P8 (Filter Types).
  - Utility helpers: `clamp_unit`, `snap_discrete`, `normalise_vector`, and `charter_metadata`.
- **Cold-start Dataset (`data/raw/anchor_presets.json`)**:
  - 12 hand-curated canonical presets with 3-4 prompt variations each (47 training points).
  - Covers: Hard Electro Lead, Soft Piano, Warm Pad, Deep Reese Bass, Acid Bass, Pluck, Snare, Kick, Bright Lead, Strings, Flute, Hard Bass.
- **API Endpoint**: Added `GET /charter` to allow the VST front-end to sync parameter metadata dynamically.

### Changed
- **Enhanced Model Architecture (`src/model.py`)**:
  - Replaced CLS token with **Masked Mean Pooling** for stable signal on short prompts (e.g., "Hard Electro Lead").
  - Upgraded head with `LayerNorm` + `GELU` + `Dropout`.
  - Specialized output heads: Sigmoid for continuous, centered-sigmoid for bipolar (P13), and **Softmax-to-steps** for discrete parameters (P1, P2, P8).
  - Maintained legacy CLS mode for backward compatibility with 214-param Sylenth1 models.
- **Dataset & Preprocessing (`src/dataset.py`, `scripts/prepare_dataset.py`)**:
  - Automatic detection of Charter mode with guaranteed P1..P20 ordering.
  - Improved mapping logic from Sylenth1 to Charter (e.g., Noise estimation from Osc B, Filter Env from xModEnv1).
  - Added prompt augmentation during training (random prefixes/suffixes) for better generalization.
- **Perceptual Training Logic (`scripts/train.py`)**:
  - Implemented **Weighted MSE Loss**: x2 on waveforms/filter types/cutoff, x1.5 on attack/release/distortion, and x0.6 on LFO-to-pitch to prioritize audible features.
- **Refined Inference API (`scripts/server.py`, `scripts/generate.py`)**:
  - `/generate` now returns a rich JSON: `parameters` (dict), `values` (flat list of 20 floats for C++), and `charter_metadata`.
  - All outputs are strictly clamped to [0,1] and snapped to discrete steps, ready for JUCE `NormalisableRange`.

### Fixed
- **Tests**: Rewrote `tests/test_prepare_dataset.py` to validate the new Charter schema.
- **Compatibility**: Verified that the 5 other core test files pass without modification despite the architecture shift.

## [0.0.17] - CI Reliability, Dashboard History, and Secret Hygiene
### Changed
- **CI hardening**:
  - Updated `HARMONIA/.github/workflows/ci.yml` to run real quality gates (no `|| true`, no `--no-deps`).
  - Standardized CI runtime to Python `3.12` and added compile check (`python -m compileall scripts src tests`).
- **Dependency compatibility**:
  - Simplified `numpy` pin in `requirements-ci.txt` and `requirement.txt` to `numpy==2.2.6` for stable installs across environments.
  - Aligned `torch` runtime pin in `requirement.txt` with CI (`torch==2.11.0`).
- **Training/runtime robustness**:
  - `scripts/train.py` now evaluates on the active device (CPU/MPS) and saves best checkpoint by validation MSE when available.
  - Fixed training loop mode switch so the model returns to `train()` after validation, preventing accidental eval-mode epochs.
  - Improved Apple Silicon detection with `torch.backends.mps.is_available()`.
  - Re-enforced strict safe model loading in `scripts/server.py` (`weights_only=True` required).
- **Metrics dashboard pipeline**:
  - `metrics_dashboard/receiver.php` now writes both `latest_metrics.json` and rolling `history_metrics.json`.
  - `metrics_dashboard/index.html` now plots model evolution from `history_metrics.json` and per-parameter errors with a radar chart.

### Security
- Removed hardcoded token fallback from `metrics_dashboard/receiver.php` and require server-side `METRICS_PUSH_TOKEN` configuration.
- `metrics_dashboard/push_metrics.sh` now requires `METRICS_TOKEN` from environment (no plaintext secret in code).

### Docs
- Added/clarified "Commandes de test" in `README.md` and aligned CI notes in `DOC.md`.
- Updated `metrics_dashboard/README.md` examples to match current metrics schema (no accuracy key).

## [0.0.16] - Bandit B310 Fix on Metrics Publisher
### Changed
- **Security hardening** (`src/metrics_publisher.py`):
  - Replaced `urllib.request.urlopen` with `http.client` to remove Bandit `B310` finding.
  - Added strict URL validation before push (scheme + host allowlist).
  - Restricted metrics push hosts to trusted targets (`harmonia.mcoet.com`, `localhost`, `127.0.0.1`).

### Verified
- `python -m bandit -q -r scripts src` -> no `B310` issue
- `python -m pytest -q` -> `25 passed`

## [0.0.15] - Secure Token Handling and Push-Time Dashboard Refresh
### Changed
- **Secret hygiene**:
  - Removed any hardcoded token fallback from `metrics_dashboard/push_metrics.sh`.
  - Hardened `metrics_dashboard/receiver.php` to reject requests when `METRICS_PUSH_TOKEN` is not configured.
- **Dashboard richness**:
  - Upgraded `metrics_dashboard/index.html` to display many more metrics:
    - dynamic KPI cards,
    - complete numeric metrics table,
    - history/per-parameter chart selection,
    - resilient fallback behavior.
- **Push-time refresh**:
  - Updated `.github/workflows/harmonia-ci.yml` to publish a CI metrics payload to `https://harmonia.mcoet.com/receiver.php` on every push (when `METRICS_PUSH_TOKEN` secret is present).

### Security
- Removed local plaintext token file and kept only `.gitignore`-protected secret paths (`metrics_dashboard/.env.local`, generated metrics files).

## [0.0.14] - Automatic Metrics Push and Safer Git Add
### Added
- **Automatic metrics publisher**:
  - Added `src/metrics_publisher.py` to send evaluation reports directly to `https://harmonia.mcoet.com/receiver.php`.
  - Added `scripts/push_latest_metrics.py` to push the latest report from benchmark history.
- **Training hook**:
  - `scripts/train.py` now pushes `eval_*.json` automatically after each successful training run.

### Changed
- **Makefile behavior**:
  - `make test` now runs tests and then pushes latest metrics (non-blocking when no report/token is available).
- **Git safety**:
  - Updated `HARMONIA/.gitignore` to ignore local dashboard secrets and generated metrics files:
    - `metrics_dashboard/.env.local`
    - `metrics_dashboard/latest_metrics.json`
    - `benchmarks/reports/`

### Verified
- `make test` -> `25 passed` + metrics pushed (`HTTP 200`)
- `HARMONIA_EPOCHS=1 make train DATASET=data/processed/presets.json` -> success + auto-push (`HTTP 200`)

## [0.0.13] - Static Web Metrics Dashboard (Apache/PHP)
### Added
- **Static dashboard package** (`HARMONIA/metrics_dashboard/`):
  - `index.html` with TailwindCSS + Chart.js for modern metric visualization.
  - Dynamic cards for key KPIs (`Loss`, `Accuracy`, `MSE`, `MAE`).
  - Automatic chart rendering from `per_param_mse` (bar) or `loss_history` (line).
  - Built-in fallback to simulated JSON when `latest_metrics.json` is missing.
- **Secure receiver endpoint**:
  - Added `receiver.php` to accept `POST` metric payloads and save `latest_metrics.json`.
  - Supports token auth via `Authorization: Bearer ...` or `POST token`.
  - Supports upload modes: multipart file (`metrics_file`), `metrics_json`, or raw JSON body.
- **Push automation scripts**:
  - Added `push_metrics.sh` (curl-based) and `push_metrics.py` (requests-based).
  - Designed for direct integration at the end of PyTorch training pipelines.
- **Usage documentation**:
  - Added `HARMONIA/metrics_dashboard/README.md` with deployment, local test, and production push examples.

### Verified
- `bash -n HARMONIA/metrics_dashboard/push_metrics.sh` -> success
- `python3 -m py_compile HARMONIA/metrics_dashboard/push_metrics.py` -> success
- PHP syntax check not run locally in this environment (`php` executable unavailable).

## [0.0.12] - CI Python Compatibility Fix
### Changed
- **GitHub Actions runtime**:
  - Updated `.github/workflows/harmonia-ci.yml` from Python `3.10` to `3.12`.
  - This fixes CI installation failure with `numpy==2.3.4` (which requires Python `>=3.11`).
- **Dependency compatibility guard**:
  - Added environment markers in `HARMONIA/requirements-ci.txt` and `HARMONIA/requirement.txt`:
    - `numpy==2.3.4` for Python `>=3.11`
    - `numpy==2.2.6` for Python `<3.11`
  - This keeps installs resilient if a runner/local environment uses Python `3.10`.

### Verified
- CI dependency set remains unchanged (`HARMONIA/requirements-ci.txt`, `HARMONIA/requirements-dev.txt`).
- Local quality checks still pass (`pytest`, `bandit`, `compileall`).

## [0.0.11] - Training Profiles and Practical AI Test Commands
### Added
- **Makefile execution profiles**:
  - Added `train-fast` (1 epoch smoke), `train-good` (20 epochs baseline), `generate-cli`, and `pipeline-local`.
  - Added `PROMPT` and `OUTPUT` variables for quick CLI inference tests.
- **Metrics utility script**:
  - Added `scripts/metrics_summary.py` to print latest local metrics and training-time estimates from benchmark history.
- **Operational testing flow**:
  - `pipeline-local` now provides a single local sequence: checks -> fast train -> local metrics -> generation test.

### Changed
- **Documentation UX**:
  - Updated `HARMONIA/README.md` with explicit commands to:
    - train using `cleaned_dataset.npy`,
    - test AI inference in CLI and API mode,
    - read metrics at each step.
  - Added practical training duration estimates based on latest observed benchmark run.
- **Makefile reliability**:
  - `metrics-local` and `estimate-train-time` now call `scripts/metrics_summary.py` (stable shell behavior).

### Verified
- `make check` -> success (`25 passed`, bandit warnings only on existing `# nosec B615`, compileall ok)
- `HARMONIA_EPOCHS=1 HARMONIA_BATCH_SIZE=32 make train-cleaned` -> success on `data/cleaned_dataset.npy`
- `make metrics-local` and `make estimate-train-time` -> success

## [0.0.10] - Makefile Workflow and End-to-End Metrics
### Added
- **Operational Makefile**:
  - Added `HARMONIA/Makefile` with practical targets:
    - `setup`, `check`, `test`, `security`, `compile`
    - `train`, `train-cleaned`, `train-and-report`
    - `serve`, `metrics-local`, `metrics-api`, `estimate-train-time`
- **Metrics Everywhere Workflow**:
  - Added local metrics helpers that print latest benchmark and evaluation report after training.
  - Added training time estimation from benchmark history (`estimate-train-time`).

### Changed
- **Training Configurability** (`scripts/train.py`):
  - `HARMONIA_EPOCHS`, `HARMONIA_BATCH_SIZE`, and `HARMONIA_LR` now override defaults safely.
  - This allows fast debug runs and longer production-quality runs without code edits.
- **Documentation**:
  - Updated `HARMONIA/README.md` and `HARMONIA/DOC.md` with Makefile usage, cleaned dataset training commands, and metrics commands.

### Verified
- `python -m pytest -q` -> `25 passed`
- `python -m bandit -q -r scripts src` -> success (warnings only on existing `# nosec B615` markers)
- `python -m compileall scripts src tests` -> success

## [0.0.9] - Dynamic NPY Training Dataset and Parameter Scaling
### Added
- **Dynamic Dataset Loader**:
  - `src/dataset.py` now supports `.npy` datasets via `numpy.load(..., allow_pickle=True)`.
  - Added flattening for `parameters.continuous`, `parameters.binary`, and `parameters.categorical` into one 1D tensor.
  - Added deterministic key extraction (`param_keys`) to keep output order stable across training and inference.
- **Categorical Normalization**:
  - Added optional per-key categorical normalization (divide by dataset max) to keep targets in `[0, 1]`.
- **Test Coverage**:
  - Added `tests/test_dataset.py` to validate `.npy` loading, key ordering, flattening, and categorical normalization.
  - Extended `tests/test_train.py` for dynamic dataset path resolution and dynamic metric key mapping.

### Changed
- **Dynamic Output Dimension**:
  - `scripts/train.py` now derives `plugin_param_count` from `len(dataset.param_keys)` instead of fixed constants.
  - `src/model.py` now validates output dimension and derives encoder hidden size from the loaded transformer config.
- **Training Dataset Selection**:
  - Added `HARMONIA_DATASET_PATH` environment override.
  - Training now auto-prefers `data/processed/presets.npy` when available, then falls back to `presets.json`.
- **Dependency Compatibility Fixes**:
  - Upgraded `torch` pin from `2.8.0` to `2.11.0` in `requirement.txt` and `requirements-ci.txt`.
  - Upgraded `bandit` pin from `1.8.6` to `1.9.4` in `requirements-dev.txt` to avoid Python 3.14 AST failures.
  - Upgraded `numpy` pin from `2.0.2` to `2.3.4` in `requirements-ci.txt` and added `numpy==2.3.4` to `requirement.txt`.
- **Documentation**:
  - Updated `HARMONIA/README.md` and `HARMONIA/DOC.md` with `.npy` dataset workflow and dynamic parameter behavior.

### Verified
- `python -m pytest -q` -> `25 passed`
- `python -m compileall scripts src tests` -> success
- `python -m bandit -q -r scripts src` -> success (warnings only on existing `# nosec B615` markers)

## [0.0.8] - CI Workflow Restoration and Test Commands Clarity
### Added
- **Missing CI Workflow**:
  - Added `.github/workflows/harmonia-ci.yml` at repository root.
  - Workflow runs on push/pull_request and executes the 3 project checks from `HARMONIA/`:
    - `python -m pytest -q`
    - `python -m bandit -q -r scripts src`
    - `python -m compileall scripts src tests`

### Changed
- **Documentation Clarity**:
  - Added an explicit `Commandes de test (local + CI)` section in `HARMONIA/README.md`.
  - Added the same `Commandes de test (local + CI)` section in `HARMONIA/DOC.md`.
  - Documented a quick targeted run command (`tests/test_server.py`) for fast local validation.

## [0.0.7] - Security Hardening and Dependency Cleanup
### Added
- **Dynamic Inference Configuration**:
  - Training metadata now includes `plugin_param_count`, `param_keys`, and `tokenizer_max_length`.
  - Inference (`scripts/server.py`, `scripts/generate.py`) now reads these metadata fields to avoid hardcoded parameter mapping.
- **Token Context Guard**:
  - `POST /generate` now rejects prompts that exceed model token context instead of silently truncating.

### Changed
- **Dependency Hygiene**:
  - Replaced the non-portable environment dump in `requirement.txt` with a minimal, portable runtime manifest.
- **Safer Model Loading**:
  - Removed unsafe fallback model loading path and enforce `weights_only=True` for PyTorch deserialization.
- **CLI Consistency**:
  - `scripts/generate.py` now mirrors server-side behavior for model/token context validation and metadata-driven output keys.

### Verified
- `python3 -m pytest -q` -> `21 passed`
- `python3 -m bandit -q -r scripts src` -> clean run
- `python3 -m compileall scripts src tests` -> success

## [0.0.6] - Metrics Endpoint, Model Versioning, and CI
### Added
- **API Metrics Endpoint**:
  - Added `GET /metrics/latest` in `scripts/server.py` to expose the latest benchmark entry and latest evaluation report payload.
- **Automatic Model Versioning**:
  - `scripts/train.py` now stores artifacts in `saved_models/<model_version>/`.
  - Added `saved_models/latest_model.json` pointer to resolve the most recent model automatically.
  - Added `src/artifact_registry.py` to centralize model artifact path resolution.
- **CI Automation**:
  - Added GitHub Actions workflow `.github/workflows/harmonia-ci.yml` running:
    - `python -m pytest -q`
    - `python -m bandit -q -r scripts src`
    - `python -m compileall scripts src tests`
  - Added `requirements-ci.txt` for portable CI dependency installation.

### Changed
- **Runtime Model Resolution**:
  - `scripts/server.py` and `scripts/generate.py` now auto-resolve the latest versioned model from `saved_models/`.
- **Training Metadata**:
  - `scripts/train.py` now writes versioned metadata and updates the latest-pointer file each run.
- **Tests and Docs**:
  - Extended `tests/test_server.py` and `tests/test_train.py` for new API and versioning behavior.
  - Updated `README.md` and `DOC.md` with new endpoint, model layout, and CI commands.

### Verified
- `python3 -m pytest -q` -> `19 passed`
- `python3 -m bandit -q -r scripts src` -> clean run
- `python3 -m compileall scripts src tests` -> success

## [0.0.5] - P1 Evaluation Metrics and Model Traceability
### Added
- **Validation Metrics Pipeline**:
  - `scripts/train.py` now creates a deterministic train/validation split (`HARMONIA_VAL_SPLIT`, default `0.2`).
  - Validation metrics now include global MAE/MSE and per-parameter MAE/MSE.
  - Added evaluation report artifacts in `benchmarks/reports/eval_*.json`.
- **Model Metadata Artifact**:
  - Training now writes `saved_models/my_plugin_ai.meta.json` with model version/hash and training context.
- **API Traceability**:
  - `GET /health` now exposes `model_version` and `model_hash`.
  - `POST /generate` now includes `model_version` and `model_hash` in response `metadata`.
- **Test Coverage**:
  - Extended `tests/test_train.py` to cover split sizing and evaluation report creation.
  - Extended API tests for traceability fields.

### Changed
- **Benchmark Enrichment**:
  - `benchmarks/history.json` entries now include train/validation sizes, evaluation summary, report path, and model identifiers.
- **Documentation**:
  - Updated `README.md` and `DOC.md` with P1 outputs and run/test commands (commands unchanged).

### Verified
- `python3 -m pytest -q` -> `15 passed`
- `python3 -m bandit -q -r scripts src` -> clean run
- `python3 -m compileall scripts src tests` -> success

## [0.0.4] - Reliability, Security Baseline, and Tests
### Added
- **API Reliability**:
  - Added `GET /health` endpoint in `scripts/server.py` for runtime status checks.
  - Added strict payload validation for `POST /generate` (`prompt` type, emptiness, max length 512).
- **Reproducible Training**:
  - Added deterministic seed support in `scripts/train.py` via `HARMONIA_SEED` (default: `42`).
  - Benchmark entries now include `seed` and `dataset_size` metadata.
- **Test Suite**:
  - Added `tests/test_server.py` for API behavior and error-path validation.
  - Added `tests/test_prepare_dataset.py` for parser and conversion checks.
  - Added `tests/test_train.py` for deterministic seed and benchmark metadata tests.
  - Added `tests/test_e2e_smoke.py` for a lightweight prepare+generate smoke path.
- **Dev Tooling**:
  - Added `requirements-dev.txt` with `pytest` and `bandit`.

### Changed
- **Model Supply Chain Controls**:
  - Added model source pinning support with `HARMONIA_MODEL_ID` and `HARMONIA_MODEL_REVISION`.
  - Applied pinned revision loading for tokenizer/model in `scripts/train.py`, `scripts/server.py`, `scripts/generate.py`, and `src/model.py`.
- **Safer Weight Loading**:
  - Updated model loading paths to prefer `torch.load(..., weights_only=True)` with compatibility fallback.
- **Auto-Training Execution Safety**:
  - Added a strict script allowlist and resolved-path checks before subprocess execution in `scripts/auto_trainer.py`.
- **Documentation**:
  - Updated `README.md` and `DOC.md` with health endpoint, payload validation, reproducible training, and dev validation commands.

### Verified
- `python3 -m pytest -q` -> `13 passed`
- `python3 -m compileall scripts src tests` -> success
- `python3 -m bandit -q -r scripts src` -> clean run (no reported findings)

## [0.0.3] - Runtime Stability and Technical Audit
### Added
- **Technical Audit**: Added `PROJECT_TECH_AUDIT.md` with current limitations, engineering risks, and a concrete 30-60-90 roadmap.
- **Runtime Guards**:
  - `server.py` now returns `503` when model weights are missing/invalid.
  - `train.py` now stops early on empty datasets.
  - `auto_trainer.py` now ignores non-`.txt` files.

### Changed
- **Path Handling**: Switched critical scripts to absolute paths derived from script location:
  - `prepare_dataset.py`
  - `train.py`
  - `generate.py`
  - `server.py`
  - `benchmark_viewer.py`
  - `auto_trainer.py`
- **Documentation Alignment**:
  - Updated `README.md` and `DOC.md` to match executable commands from repository root.

### Fixed
- **Server Import**: Fixed `ModuleNotFoundError` in `server.py` by ensuring `src/` is available in `sys.path`.
- **Dataset Output Path**: `prepare_dataset.py` default output now correctly targets `data/processed/presets.json`.
- **Benchmark Directory Logic**: `train.py` now creates the real benchmark directory before writing history.
- **Benchmark Viewer Path**: `benchmark_viewer.py` now reads benchmark history correctly regardless of current working directory.
- **Auto-Trainer Subprocesses**: `auto_trainer.py` now executes scripts with deterministic absolute paths and `sys.executable`.

## [0.0.2] - Refactored Architecture
### Changed
- **Project Structure**: Reorganized repository into professional standard structure.
    - `src/`: Core logic (Model definition, Dataset class).
    - `scripts/`: Executable scripts (Train, Generate, Auto-Trainer).
    - `data/`: Storage for raw and processed datasets.
- **Model Definition**: Consolidated `model.py` into `src/` to prevent duplication.
- **Imports**: Updated all scripts to dynamically find the `src` package.

### Fixed
- **Auto Trainer**: Fixed subprocess paths to work within the new `scripts/` directory.
- **Training**: Fixed data paths in `train.py` to point to `../data/`.


## [0.0.1] : Server and Benchmark
### Added
- **Flask API Server (`server.py`)**: A lightweight web server allowing JUCE plugins to request parameters via HTTP POST requests instead of file I/O.
- **Auto-Trainer (`auto_trainer.py`)**: A `watchdog` system that monitors a `drop_zone` folder. Dropping a text file now automatically triggers dataset ingestion, training, and benchmarking.
- **Benchmark System**:
- `train.py` now logs training duration, hyperparameters, and final loss to `benchmarks/history.json`.
- `benchmark_viewer.py` provides a CLI table view to track model improvement (or regression) over time.
- **9-Parameter Mapping**: Updated the model output layer to support specific target knobs: *Frequency, Attack, Cutoff, Decay, Volume, Sustain, Resonance, Release, Waveform*.
- **Robust Data Parser**: `prepare_dataset.py` now handles malformed text dumps (missing parentheses) gracefully.

### Changed
- **Model Architecture**: Switched output layer size from 50 to 9 to match the target VST requirements.
- **Inference Output**: `generate.py` now produces a named JSON dictionary (e.g., `"cutoff": 0.5`) instead of a raw list of floats, making integration with C++ easier.

### Removed
- **Spectrogram Support**: Deprecated the audio-spectrogram approach in favor of direct parameter regression (Text-to-Param).
