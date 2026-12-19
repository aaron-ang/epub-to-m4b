# AGENTS.md

Module layout, interfaces, and conventions for contributors. Usage: [README.md](README.md).

## Pipeline

```
epub/reader ─> chapters      ─> text/normalize + split ─> synth/orchestrator ─> audio/assemble ─> audio/ffmpeg ─> <out_dir>/<slug>.m4b
  (Book)        (Chapter[])       (Sentence[])              │        ↕            (chapter FLAC)  └> audio/vtt ─> <out_dir>/<slug>.vtt
                                                            ▼        │
                                                          tts/*  synth/cache ◄─► <cache_dir>/clips/<fingerprint>/<key>.flac        (clips, shared across books)
                                                       (AudioClip)           ◄─► <out_dir>/.work/<book>/chapters/<idx>.{flac,json}  (assembled chapters, per book)
```

`read.py` picks `epub/reader` or `pdf/reader` by file extension. Both turn the book into `SpineDoc`s plus `TocEntry`s and hand them to `chapters`.

## Layout

| Path                 | Responsibility                                                 |
|----------------------|----------------------------------------------------------------|
| `cli.py`             | argparse: `chapters` / `dump-text` / `convert` (many books, one engine, failures skipped, chapter preview + confirm); atomic encode |
| `config.py`          | `Settings` (pydantic-settings: `E2A_*`, legacy `E2M_*` aliases); config path resolution; whole TOML file validated -> `AppConfig`; unknown `E2A_*` env vars rejected; pre-rename dir warnings |
| `schema.py`          | Pydantic bases for outside data: `ConfigModel` (strict, unknown keys rejected), `SidecarConfig` (`cache_dir` from validation context), `ResponseModel` (server and cache JSON, unknown fields ignored) |
| `book.py`            | `Book`, `Chapter`, `Paragraph`, `Sentence`, `AudioClip`        |
| `errors.py`          | `E2AudiobookError`: base for user-facing errors; CLI exit 1      |
| `progress.py`        | `PercentSteps`: gates progress lines to every N percent        |
| `read.py`            | Extension -> reader (`BookReader` protocol); unknown extension is an `E2AudiobookError` |
| `chapters.py`        | `SpineDoc`s + `TocEntry`s -> `Chapter`s, shared by both readers: TOC/heading chaptering, watermark text repeated across docs stripped, warning when neither TOC nor headings give chapters; a TOC `#fragment` mid-document splits it there (`SpineDoc.anchors`) |
| `epub/`              | ebooklib + BeautifulSoup -> `SpineDoc`s + `TocEntry`s -> `Book` |
| `pdf/`               | PyMuPDF layout model -> `Book`: regions kept or dropped by layout class; the whole PDF is one `SpineDoc`, cut at outline entries (each claims the next heading on its page that its title matches, else the next one) |
| `text/`              | `normalize.py`: NeMo (per language, output used as is); `split.py`: sentence split |
| `tts/`               | `TTSEngine` ABC, registry, engines, HTTP retry, sidecar, guard |
| `synth/`             | Clip cache, batching, orchestrator                             |
| `audio/`             | Chapter assembly, ffmpeg, metadata, VTT                        |
| `tests/`             | Mirrors `e2audiobook/`; `tests/helpers.py` shared builders      |
| `.github/workflows/` | CI + release                                                   |
| `pyproject.toml`     | Deps, pixi workspace + tasks, ruff, ty, pytest markers + `addopts` |
| `pixi.lock`          | Locked conda-forge + PyPI environment for every pixi platform  |
| `renovate.json`      | Renovate: weekly dependency PRs + `pixi.lock` maintenance; pynini/openfst pinned |

## Conventions

- Engines receive plain text only: no files, SSML, or silence. The orchestrator owns gaps.
- `audio/` owns files; everything upstream works with in-memory dataclasses.
- Data from outside (config TOML, env vars, server JSON, cache manifests) is validated by pydantic models from `schema.py`; in-memory domain types stay dataclasses.
- No inline `[break]`/`[pause]` markers. Gaps are `Sentence.gap_after`, computed deterministically from punctuation and position (paragraph end, chapter end, heading). `audio/assemble.py` trims each clip's own edge silence to `_EDGE_PAD_SECONDS` first, so pauses are the gap plus at most that pad per edge.
- API keys come from the env var named by `api_key_env`, read in `tts/registry.py` only. Never in TOML, never in engines.
- Engine-specific behaviour lives in that engine's module, not the ABC. Sidecar lifecycle (spawn/adopt, health poll, busy-wait, child env) lives in `tts/sidecar.py` behind `SidecarPolicy` and is shared by every sidecar engine.
- Adopted sidecar servers are never killed on `close()`.
- Clips, chapter FLACs, manifests, and the `.m4b` land via `synth/cache.py:atomic_replace` (temp file + `os.replace`).
- No plugin/entry-point mechanism; engines are registered in `_ENGINES`.

## Data model

```python
class ParagraphKind(StrEnum): HEADING = "heading"; BODY = "body"; TABLE_ROW = "row"
@dataclass(frozen=True, slots=True)
class Paragraph: text: str; kind: ParagraphKind
@dataclass(frozen=True, slots=True)
class Chapter: title: str; paragraphs: tuple[Paragraph, ...]; source_ids: tuple[str, ...]
@dataclass(frozen=True, slots=True)
class Book: title: str; author: str | None; cover: bytes | None; cover_mime: str | None
            chapters: tuple[Chapter, ...]; source_sha256: str
@dataclass(frozen=True, slots=True)
class Sentence: text: str; gap_after: float; chapter_index: int
@dataclass(frozen=True, slots=True)
class AudioClip: samples: npt.NDArray[np.float32]; sample_rate: int  # mono, shape (n,); .seconds property
```

## TTS engine interface

`TTSEngine(ABC)` in `tts/base.py`:

| Member                                              | Kind             | Meaning                                                        |
|-----------------------------------------------------|------------------|----------------------------------------------------------------|
| `name: ClassVar[str]`                               | attribute        | Registry key and `--engine` value                              |
| `sample_rate: int`                                  | attribute        | Output sample rate of every clip                               |
| `max_batch: int = 1`                                | attribute        | Texts per `synthesize()` call                                  |
| `max_concurrency: int = 1`                          | attribute        | Parallel `synthesize()` calls; `> 1` fans out over a thread pool |
| `max_chars: int = DEFAULT_MAX_CHARS`                | attribute        | Longest clip text; only a longer sentence is cut (at a comma, else a space) |
| `retries: int = 0`                                  | attribute        | Reseeds per clip `clip_miss` rejects; `0` disables retries     |
| `synthesize(texts: Sequence[str]) -> list[AudioClip]` | abstract method | One clip per input text, same order                            |
| `fingerprint() -> str`                              | abstract method  | Digest of engine + model + voice + params; clip cache partition |
| `clip_miss(text, clip, *, capped) -> float`         | method           | Distance from plausible speech; `0.0` keeps the clip, `inf` if a capped request may have stopped it mid-word |
| `resynthesize(texts, retry_round, *, capped) -> list[AudioClip]` | method | Fresh takes for retry round 1, 2, ...; `synth/retry.py` queues rejected clips and sends them in full `max_batch` batches (the rest after the first pass), capped, plus one uncapped round for a text whose every take hit the cap |
| `close() -> None`                                   | method           | Release resources; `__exit__` calls it                         |

| Engine       | Config table          | `max_batch`   | `max_concurrency` | `max_chars` |
|--------------|-----------------------|---------------|-------------------|-------------|
| `silence`    | none                  | 1             | 1                 | 125 |
| `tone`       | none                  | 1             | 1                 | 125 |
| `breeze`     | required              | `min(batch_size, max_batch_texts)` | 1            | `min(300, longest text whose retry limit fits the server's max_new_tokens)` |
| `openai`     | required              | 1             | 4                 | 1000 |
| `elevenlabs` | required              | 1             | 2                 | 1000 |
| `deepgram`   | optional (all defaults) | 1           | 4                 | 1000 |
| `drama`      | required              | `batch_size`  | 2 (each batch posts its texts concurrently) | longest text, at 4 UTF-8 bytes per char, whose retry limit fits the context left after its prompt and the server's `max_new_tokens` cap (~1200 at 8192) |

Sidecar engines call `start_or_adopt(command, port, log_path=..., policy=SidecarPolicy(...), env=...)`; a 200 from `GET /health` means ready, and the body belongs to the engine. Single-slot servers (Breeze) answer 409 while busy, so their POSTs go through `post_until_free(send, policy=..., on_busy=...)`; queueing servers (vLLM-Omni) skip it.

API engines (`openai_compat`, `elevenlabs`, `deepgram`) share `tts/http.py`: `request_with_retry` retries with backoff on transport errors and 408/429/5xx, honours `Retry-After`, and raises `TTSError` after exhausting retries. Sidecar engines send requests through `request_local` there: no backoff, `resends=` resends after a reset connection (never a timeout), a transport failure raises `TTSError`. Their clients come from `sidecar_client`, which drops idle connections after `SidecarPolicy.keepalive_expiry`, before the server's own 5 s keep-alive closes them.

Sidecar engines write `<name>-server-<port>.log` under `cache_dir`.

Engine notes:

| Engine                             | Notes                                                                                                                                          |
|------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| `breeze`                           | Model is the last `command` arg (local dir or HF repo id, resolved by breeze-tts); server started with `breeze-tts-server`; `GET /v1/model` reports `frame_rate`, `model_digest`, `max_new_tokens`, `max_batch_texts` (`ServerInfo`; 404 or bad field = wrong server); fingerprint uses `model_digest` + reference wav hash; first-pass token cap from `frame_rate`, clamped to `max_new_tokens`, `resynthesize` uses seed + round, capped like the first pass unless `capped=False`; `clip_miss` is the duration window (never cuts) from `tts/guard.py` via `RunawayPolicy`; 409 busy-wait via `SidecarPolicy` |
| `drama`                            | Fish Audio Drama 3 on `vllm serve <model> --omni` (vLLM-Omni); `GET /v1/models` must list `model` with its `max_model_len` (else wrong server); each request's budget is `max_model_len` minus its prompt rows (reference frames + transcript and text UTF-8 bytes + `_TEMPLATE_ROWS`), at most `_MAX_NEW_TOKENS`; reference voice uploaded once via `POST /v1/audio/voices` as `e2a-<digest of audio + transcript>` (skipped when `GET /v1/audio/voices` lists it), so the server encodes it once; one text per `POST /v1/audio/speech` with `voice`, `seed`, `max_new_tokens` (codec frames, 44100/2048 Hz), `response_format=pcm`; `synthesize` posts a batch's texts concurrently and the server batches them on the GPU; per-text token cap from `tts/guard.py` clamped to that budget, uncapped reseeds get the whole budget, `resynthesize` uses seed + round; fingerprint uses `model`, reference wav hash + text, seed; no busy-wait |
| `openai`, `elevenlabs`, `deepgram` | `tts/http.py` retry                                                                                                                            |
| `silence`, `tone`                  | none                                                                                                                                           |

## Adding an engine

1. Create `tts/<name>.py` with a `<Name>Config` model and a `TTSEngine` subclass.
2. Sidecar engine? Use `start_or_adopt` + `post_until_free` from `tts/sidecar.py`; pass engine-specific env via `env=`.
3. Make `<Name>Config` a `schema.ConfigModel` (`SidecarConfig` for a sidecar engine, which gets `cache_dir`) and add it as an optional `AppConfig` field in `config.py`. Fields without defaults are required keys; add a hint to `_MISSING_HINTS` if the error needs one.
4. Add a factory to `_ENGINES` in `tts/registry.py`. Read the API key there via `_api_key`.
5. Add tests using `httpx.MockTransport`.

## Cache layout

```
<cache_dir>/clips/<engine_fingerprint[:16]>/<sha256(text)[:32]>.flac
<cache_dir>/nemo/<nemo-text-processing version>/<lang>/*.far
<out_dir>/.work/<book_sha256[:16]>/chapters/<idx:04d>.flac
<out_dir>/.work/<book_sha256[:16]>/chapters/<idx:04d>.json
<out_dir>/.work/<book_sha256[:16]>/encode.json
```

- `cache_dir` defaults to `~/.cache/e2audiobook`; `E2A_CACHE_DIR` overrides it. Tests must set it to a tmp dir.
- `nemo/` holds NeMo's compiled grammars, one dir per language, built by the first normalization in that language that finds none. `E2A_NEMO_CACHE_DIR` replaces `<cache_dir>/nemo`; the test session points it at pytest's cache dir and builds the English normalizer once.
- Clips are shared across books. The chapter work dir is per book and per `out_dir`.
- `text` is the exact string passed to `engine.synthesize`. Gaps are added at assembly, never baked into a clip; clips are cached untrimmed.
- The chapter manifest records engine fingerprint, sample rate, clip keys, gaps, offsets, duration. Any mismatch re-assembles the chapter.
- Zero-length or unreadable cache files are deleted and treated as misses.
- The `.m4b` is re-encoded when any chapter FLAC is newer than it, ffprobe cannot read it with the expected chapter count, or `encode.json` is missing or its digest differs from the current encode arguments.

## Tooling

Python 3.14 (`requires-python`, pixi `python`, ruff `py314`, ty `python-version`). [pixi](https://pixi.sh) manages the environment: Python, `pynini`/OpenFst and `editdistance` from conda-forge, everything else from PyPI, the project itself editable; dev tools come from the `dev` feature, part of the default environment.

```bash
pixi install        # create .pixi/envs/default from pixi.lock
pixi run check      # ruff check + ruff format --check + ty check + pytest
pixi run format     # ruff format + ruff check --fix
pixi run coverage   # pytest --cov --cov-report=term-missing
```

| pytest marker | Meaning                                  | Run with                   |
|---------------|------------------------------------------|----------------------------|
| `sidecar`     | Needs a running local TTS sidecar server | `pixi run pytest -m sidecar` |
| `network`     | Hits a paid API                          | `pixi run pytest -m network` |

Both markers are excluded via `addopts`; no test carries either. The suite runs on `silence`/`tone` and `httpx.MockTransport`.

| Workflow                                | Trigger                     | Does                                                                                   |
|-----------------------------------------|-----------------------------|----------------------------------------------------------------------------------------|
| `.github/workflows/ci.yml`              | push to `main`, PR          | `pixi run check`, `pixi exec hatch build`, installs the built wheel with pip over conda-forge `pynini` and runs `--version` |
| `.github/workflows/release.yml`         | push to `main`; `workflow_dispatch` with `tag` | `release-please` job opens/updates the release PR from Conventional Commits and, on merge, tags `vX.Y.Z` + creates a GitHub Release; `publish` job then builds with `pixi exec hatch build` at that tag and uploads to PyPI via Trusted Publishing (OIDC, environment `pypi`). Versions in `.release-please-manifest.json`, config in `release-please-config.json` |

## Tunables

Every threshold or default lives as a named module constant next to a comment explaining the mechanism. Change the constant, not a literal at the call site.

| Constant | Module | Meaning |
|----------|--------|---------|
| `PROGRESS_STEP_PERCENT` | `progress.py` | Percent of batches / encoded audio between progress lines |
| `DEFAULT_MAX_CHARS` | `text/split.py` | Longest clip text for an engine that sets no `max_chars` |
| `DEFAULT_FILL_CHARS` | `text/split.py` | Budget for packing short consecutive sentences into one clip |
| `DEFAULT_TOC_DEPTH` | `chapters.py` | TOC nesting level that starts a chapter |
| `DEFAULT_MIN_CHARS` | `chapters.py` | Body chars below which a chapter is a stub and merges |
| `MIN_TOC_COVERAGE` | `chapters.py` | Fraction of text docs the TOC must cover before it is trusted over headings |
| `MAX_TITLE_BYTES` | `chapters.py` | Longest heading text accepted as a chapter title |
| `RUNNING_HEADER_MIN_DOCS` | `chapters.py` | Docs a repeated first line must appear in to count as a running header |
| `REPEATED_EDGE_MIN_SHARE`, `REPEATED_EDGE_MIN_DOCS`, `REPEATED_EDGE_MIN_CHARS`, `REPEATED_EDGE_MAX_WORDS` | `chapters.py` | Share of text docs (and floor on how many have it pasted onto prose) whose edge paragraph must open or close with the same text for it to be stripped as a watermark; shortest such text; longest run counted per doc, in words |
| `MIN_HEADING_KEY_CHARS` | `chapters.py` | Shortest normalised heading key that can match a TOC label |
| `_HEADING_CLASSES`, `_BODY_CLASSES`, `_TABLE_CLASS` | `pdf/reader.py` | Layout classes read aloud; every other class is dropped |
| `_FOOTNOTE_MAX_SIZE_RATIO` | `pdf/reader.py` | Largest size, relative to the main text, of a text region dropped as a mislabelled footnote |
| `COVER_DPI` | `pdf/reader.py` | Resolution page 1 is rendered at for the cover |
| `AAC_BITRATE` | `audio/ffmpeg.py` | AAC bitrate for the `.m4b` |
| `LOUDNESS_TARGET_LUFS` | `audio/ffmpeg.py` | Integrated loudness `loudnorm` normalizes the `.m4b` to |
| `_MIN_CHAPTER_SECONDS` | `audio/assemble.py` | Floor on assembled chapter length |
| `_EDGE_FRAME_SECONDS`, `_EDGE_SILENCE_DB`, `_EDGE_PAD_SECONDS` | `audio/assemble.py` | Clip edge trim: frame size, silence level below the clip's loudest frame, silence kept around speech |
| `GapPolicy` defaults | `synth/orchestrator.py` | Silence after sentence / clause / paragraph / heading and chapter end |
| `RetryPolicy` defaults | `tts/http.py` | Retry count, backoff base (doubles per retry), Retry-After cap |
| `BreezeConfig` defaults | `tts/breeze.py` | Sidecar port, cfg scale, seed, batch size (clamped to server `max_batch_texts`) |
| `DRAMA_SIDECAR_POLICY` | `tts/drama.py` | Startup timeout for the ~10 min vLLM-Omni cold start, also appended to `command` as `--init-timeout`/`--stage-init-timeout`; per-request timeout behind the server queue; terminate timeout for its slow shutdown |
| `_BATCH_RESENDS` | `tts/breeze.py` | Batch requests resent after a reset connection (seeded, so same clips) |
| `_SPEECH_RESENDS` | `tts/drama.py` | Speech requests resent after a reset connection (same text + seed = same clip) |
| `_TEMPLATE_ROWS` | `tts/drama.py` | Prompt rows allowed for the chat template on top of reference, transcript and text |
| `_MAX_NEW_TOKENS` | `tts/drama.py` | vLLM-Omni's ceiling on a speech request's `max_new_tokens` |
| `_MAX_UTF8_BYTES` | `tts/drama.py` | Prompt rows per character `max_chars` is sized for (UTF-8 worst case) |
| `_MAX_CHARS` | `tts/breeze.py` | Ceiling on Breeze's `max_chars` (lockstep batches stall behind one long text) |
| `_MAX_CHARS` | `tts/openai_compat.py`, `tts/elevenlabs.py`, `tts/deepgram.py` | Longest sentence sent uncut to the API |
| `_SIDECAR_ENV` | `tts/breeze.py` | Env vars the Breeze server child gets when spawned (`TRITON_PTXAS_PATH`) |
| `RunawayPolicy` defaults | `tts/guard.py` | Retry limit (base + per-char seconds), short limit (per-char floor above `min_chars`), first-pass token cap slack, reseed attempts |
| `SidecarPolicy` defaults | `tts/sidecar.py` | Health/poll/startup/terminate timeouts, single-request and batch timeouts, busy status + total busy wait + retry spacing, idle keep-alive expiry |
