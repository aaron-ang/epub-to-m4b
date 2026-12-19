# e2audiobook

Turn an EPUB or PDF into an M4B audiobook with chapter markers, cover art, and a WebVTT transcript.

Formerly `epub-to-m4b`. To upgrade, move `~/.config/epub-to-m4b` to `~/.config/e2audiobook` and `~/.cache/epub-to-m4b` to `~/.cache/e2audiobook`. Every run warns while an old dir is still in place. `E2M_*` environment variables still work, so they need no rename; an `E2A_*` one set alongside wins.

[![CI](https://github.com/aaron-ang/e2audiobook/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-ang/e2audiobook/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/e2audiobook.svg)](https://pypi.org/project/e2audiobook/)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](https://github.com/aaron-ang/e2audiobook/blob/main/LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://github.com/aaron-ang/e2audiobook/blob/main/pyproject.toml)

## Sample

*Crime and Punishment*, Part 1, Chapter 1:

https://github.com/user-attachments/assets/5154b4cd-e66a-4316-8ab6-6c798d55593c

## Quick start

Requires [pixi](https://pixi.sh) and `ffmpeg` + `ffprobe` on `PATH`. pixi installs Python 3.14 and the rest. To install from PyPI instead, see the [FAQ](https://github.com/aaron-ang/e2audiobook/blob/main/README.md#faq).

```bash
git clone https://github.com/aaron-ang/e2audiobook && cd e2audiobook && pixi install
pixi run e2audiobook chapters book.epub
pixi run e2audiobook convert book.epub --engine silence -o out/
```

`silence` renders a silent `.m4b`. Speech needs an `[engine.<name>]` table in the config file:

```toml
# ~/.config/e2audiobook/config.toml
[engine.openai]
base_url = "https://api.openai.com/v1"
model = "gpt-4o-mini-tts"
voice = "alloy"
```

```bash
export OPENAI_API_KEY=...
pixi run e2audiobook convert book.epub --engine openai -o out/
```

## Engines

| Engine            | Runs where                                                   | Needs                                         |
|-------------------|--------------------------------------------------------------|-----------------------------------------------|
| `openai`          | Any OpenAI-compatible `/v1/audio/speech` endpoint            | API key; billed per character                 |
| `deepgram`        | Cloud                                                        | API key; billed per character                 |
| `elevenlabs`      | Cloud                                                        | API key; billed per character                 |
| `breeze`          | Self-hosted GPU: `breeze-tts-server`                         | Model weights                                 |
| `drama`           | Self-hosted GPU: Fish Audio Drama 3 on vLLM-Omni             | ~48 GB GPU memory, a reference voice to clone |
| `silence`, `tone` | Local                                                        | Nothing; pipeline dry runs                    |

## Usage

| Subcommand  | Purpose                                                     |
|-------------|-------------------------------------------------------------|
| `chapters`  | List detected chapters (title, paragraph/char counts, docs) |
| `dump-text` | Print chapter titles and paragraphs as they will be read    |
| `convert`   | Render `<slug>.m4b` and `<slug>.vtt` for one or more books  |

| `convert` flag      | Required | Meaning                                                                             |
|---------------------|----------|-------------------------------------------------------------------------------------|
| `--engine NAME`     | yes      | `breeze`, `deepgram`, `drama`, `elevenlabs`, `openai`, `silence`, `tone`            |
| `-o, --out-dir DIR` | yes      | Output directory                                                                    |
| `--config PATH`     | no       | TOML config file (default: `$E2A_CONFIG`, then `~/.config/e2audiobook/config.toml`) |
| `-y, --yes`         | no       | Convert without asking after the chapter preview                                    |

`convert` first prints each book's chapters, as `chapters` does, and asks `Proceed with N book(s)? [Y/n]` when it runs in the foreground of a terminal. `-y` skips the question. Background jobs and redirected or piped runs are not asked and go ahead.

`<subcommand> --help` lists every flag. Rerun the same `convert` to resume an interrupted render.

`convert` takes several books, EPUB or PDF (`convert books/*.epub books/*.pdf --engine drama -o out/`) and runs them through one engine, so a self-hosted server starts once. A book that fails is reported and skipped; the rest still convert, and the exit code is 1.

## Configuration

Config file resolution, first match wins: `--config PATH`, then `E2A_CONFIG` (both must exist), then `~/.config/e2audiobook/config.toml` (optional). Only `[engine.<name>]` tables are allowed; unknown tables or keys, missing required keys, and wrong TOML types are errors.

| Env var              | Purpose                                              |
|----------------------|------------------------------------------------------|
| `E2A_CONFIG`         | Config file path                                     |
| `E2A_CACHE_DIR`      | Cache root (default `~/.cache/e2audiobook`)          |
| `E2A_NEMO_CACHE_DIR` | NeMo grammar cache (default `<cache_dir>/nemo`)      |
| `OPENAI_API_KEY`     | API key for `openai` (name set by `api_key_env`)     |
| `ELEVENLABS_API_KEY` | API key for `elevenlabs` (name set by `api_key_env`) |
| `DEEPGRAM_API_KEY`   | API key for `deepgram` (name set by `api_key_env`)   |

Any other `E2A_*` variable is an error, so a misspelt name fails instead of being ignored. Don't give an `api_key_env` that prefix.

`[engine.openai]`

| Key           | Type   | Default            | Required |
|---------------|--------|--------------------|----------|
| `base_url`    | string |                    | ✓        |
| `model`       | string |                    | ✓        |
| `voice`       | string |                    | ✓        |
| `speed`       | float  | `1.0`              |          |
| `api_key_env` | string | `"OPENAI_API_KEY"` |          |

`[engine.deepgram]` (table optional)

| Key           | Type   | Default                      | Required |
|---------------|--------|------------------------------|----------|
| `model`       | string | `"aura-2-thalia-en"`         |          |
| `base_url`    | string | `"https://api.deepgram.com"` |          |
| `api_key_env` | string | `"DEEPGRAM_API_KEY"`         |          |

`[engine.elevenlabs]`

| Key           | Type   | Default                       | Required |
|---------------|--------|-------------------------------|----------|
| `voice_id`    | string |                               | ✓        |
| `model_id`    | string | `"eleven_multilingual_v2"`    |          |
| `base_url`    | string | `"https://api.elevenlabs.io"` |          |
| `api_key_env` | string | `"ELEVENLABS_API_KEY"`        |          |

`[engine.breeze]`

| Key           | Type     | Default                                                                     | Required |
|---------------|----------|-----------------------------------------------------------------------------|----------|
| `command`     | string[] |                                                                             | ✓        |
| `port`        | int      | `7861`                                                                      |          |
| `batch_size`  | int      | `64`                                                                        |          |
| `instruction` | string   | `"A clear, neutral adult narrator voice with a calm, steady reading pace."` |          |
| `cfg_scale`   | float    | `4.0`                                                                       |          |
| `seed`        | int      | `42`                                                                        |          |

`command` starts `breeze-tts-server` (from breeze-tts) and ends with the model: a local dir or a Hugging Face repo id (plus `--revision`).

`[engine.drama]`

| Key               | Type     | Default               | Required |
|-------------------|----------|-----------------------|----------|
| `command`         | string[] |                       | ✓        |
| `reference_audio` | string   |                       | ✓        |
| `reference_text`  | string   |                       | ✓        |
| `model`           | string   | `"fishaudio/drama-3"` |          |
| `port`            | int      | `8091`                |          |
| `batch_size`      | int      | `64`                  |          |
| `seed`            | int      | `42`                  |          |

`command` starts `vllm serve <model> --omni` from [vLLM-Omni](https://github.com/vllm-project/vllm-omni); `--init-timeout` and `--stage-init-timeout` are appended, long enough for a cold start, unless `command` already sets them. The narrator voice is cloned from `reference_audio` (WAV, FLAC or MP3, up to 30 s) and `reference_text`, its exact transcript. Drama 3 weights are under the Fish Audio Community License.

For both self-hosted engines, `--host`/`--port` are appended to `command`, and a server already listening on `port` is adopted instead of spawned.

```toml
[engine.breeze]
command = [
  "uv", "run", "--directory", "/path/to/breeze-tts", "breeze-tts-server",
  "BreezeBlue/Breeze-TTS-2",
]

[engine.drama]
command = [
  "/path/to/vllm-omni/.venv/bin/vllm", "serve", "fishaudio/drama-3", "--omni",
]
reference_audio = "~/voices/narrator.wav"
reference_text = "The exact words spoken in narrator.wav."
```

## Output

- `<out_dir>/<slug>.m4b`: AAC at 96 kbps, loudness-normalized to -16 LUFS; chapter markers, cover, title/author tags
- `<out_dir>/<slug>.vtt`: sentence-level transcript

`<slug>` is derived from the book title.

## FAQ

<details>
<summary>How do I install from PyPI?</summary>

Text normalization uses [NeMo text processing](https://github.com/NVIDIA/NeMo-text-processing), which needs `pynini` 2.1.6.post1. PyPI has no Python 3.14 wheel of it, and no Linux aarch64 or macOS wheel of any pynini version, so take `pynini` from conda-forge and the package from PyPI:

```bash
pixi init e2a && cd e2a
pixi add python=3.14 pynini=2.1.6.post1 editdistance
pixi add --pypi e2audiobook
pixi run e2audiobook chapters book.epub
```

</details>

<details>
<summary>What does <code>chapters</code> show?</summary>

```
$ pixi run e2audiobook chapters outliers.epub
Outliers the story of success — Gladwell Malcolm (14 chapters)
  #  title                                               paras    chars  docs
  1  INTRODUCTION — The Roseto Mystery                      27    12584     3
  2  CHAPTER ONE                                            65    26263     8
  3  CHAPTER TWO                                            76    33493     7
  4  THE 10,000-HOUR RULE                                   26     9883     1
  …
```

Each detected chapter becomes a chapter marker in the `.m4b`.

</details>

<details>
<summary>How are PDFs read?</summary>

[PyMuPDF](https://pymupdf.readthedocs.io)'s layout model labels each region of a page: body text, heading, table, page header, page footer, footnote, caption, picture. Body text, headings, and table rows are read; the rest is dropped by label, so running heads, page numbers, footnotes, and captions stay out of the narration. A paragraph a page break cuts in two is joined again.

Chapters come from the PDF's outline (bookmarks). An outline entry points at a page. The chapter starts at the next heading on that page whose text the entry's title ends with (`Chapter 4. Fundamentals` matches `4 Fundamentals`, also when `4` and `Fundamentals` are separate headings), or else at the next heading. So a chapter that begins mid-page starts at its heading. A PDF without an outline is split at its headings.

Scanned PDFs without a text layer are not read: there is no OCR.

</details>

<details>
<summary>Chapters are split wrong. What can I change?</summary>

- `--toc-depth N` (default `1`): deepest TOC (or PDF outline) level whose entries start chapters. A PDF's outline often puts parts at level 1 and chapters at level 2.
- `--min-chars N` (default `200`): chapters with fewer body chars merge into the next one (a trailing stub into the previous).
- `dump-text --chapter N --split` shows chapter `N` as the narrator will read it, normalized and split into sentences. `--max-chars` sets where long sentences are cut (default 125); set it to the engine's limit to see its clips.

</details>

<details>
<summary>What does resume reuse?</summary>

- Sentence clips are cached as FLAC under `<cache_dir>/clips/<engine-fingerprint>/`, shared across books. Assembled chapters are cached under `<out_dir>/.work/<book-id>/chapters/`.
- Changing engine, voice, model, or other audio settings stops old clips being reused. Old clips stay on disk.
- Clips are keyed by the exact sentence text. A text pipeline change (`text/normalize.py`, `text/split.py`, a new `nemo-text-processing`) re-synthesizes only sentences whose text it changed.
- NeMo compiles a language's grammars on first use into `<cache_dir>/nemo/<version>/<lang>/` (`E2A_NEMO_CACHE_DIR` replaces `<cache_dir>/nemo`).
- A missing or damaged `.m4b`, or one encoded with different settings, is rebuilt; an up-to-date one is kept and only the `.vtt` is rewritten.

</details>

<details>
<summary>Why is a sentence cut in two?</summary>

A clip is one sentence, or several short ones packed together, so it always ends where a sentence ends. Only a sentence longer than the engine accepts is cut, at a comma where possible: about 125 characters for `silence`/`tone`, up to 300 for `breeze`, 1000 for the API engines, and about 1200 for `drama` at its default 8192-token context (what fits after the reference voice, in any script).

</details>

<details>
<summary>How do the self-hosted servers behave?</summary>

- Breeze: `batch_size` is clamped to the server's reported limit. The server runs one inference at a time; a second client waits for it.
- Drama: a cold start takes about ten minutes. The reference voice is uploaded once, named after its audio and transcript, so a changed file or transcript uploads a new voice. `batch_size` sentences are sent at once and two batches run together; the server decodes them in one GPU batch.

</details>

<details>
<summary>Common errors</summary>

| Symptom                                                                                      | Fix                                                                                                                          |
|----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| `error: required on PATH but not found: ffmpeg, ffprobe`                                     | Install ffmpeg; both `ffmpeg` and `ffprobe` must be on `PATH`                                                                |
| `error: environment variable OPENAI_API_KEY is not set (needed for engine 'openai')`         | `export` the variable named by that engine's `api_key_env`                                                                   |
| `error: engine 'breeze' selected but no [engine.breeze] table was found - ...`               | Add the `[engine.breeze]` table to the config file, or pass `--config PATH` to a file that has it                            |
| Resume re-synthesizes every sentence                                                         | Engine settings changed (new fingerprint). A text pipeline change re-synthesizes only sentences whose text changed |
| `error: server on port 7861 did not become healthy within 180s; see log at ...`               | Read `<cache_dir>/breeze-server-<port>.log`; check `command` (including its model argument) and whether another process holds `port`         |
| `Breeze server at ...: GET /v1/model answered 404 ...` / `missing or invalid /v1/model field(s)` | Server is not `breeze-tts-server`; stop it and start it with `breeze-tts-server` from the current breeze-tts |
| `Breeze server busy, waiting for the running inference to finish` (stderr, once per batch)    | Another client holds the server's single inference slot; the run waits (up to 300 s, retrying every 5 s) and continues on its own |
| `Drama server at ... serves [...], not 'fishaudio/drama-3'`                                   | Another model holds `port`; stop it, or set `[engine.drama].model` to the model it serves |
| Drama server log shows `did not become ready within 300s (stage_init_timeout)` or `Orchestrator startup timed out after 600s` | Weight loading is slow on a cold page cache. A spawned server gets longer timeouts; start your own with `--init-timeout 1800 --stage-init-timeout 1800` |

</details>

## Contributing

`pixi run check` runs ruff, ty and pytest. Workflow: [CONTRIBUTING.md](https://github.com/aaron-ang/e2audiobook/blob/main/CONTRIBUTING.md). Module layout and conventions: [AGENTS.md](https://github.com/aaron-ang/e2audiobook/blob/main/AGENTS.md).

## License

[AGPL-3.0-or-later](https://github.com/aaron-ang/e2audiobook/blob/main/LICENSE), as required by [PyMuPDF](https://pymupdf.readthedocs.io), which reads PDFs.
