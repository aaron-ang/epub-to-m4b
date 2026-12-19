# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0](https://github.com/aaron-ang/e2audiobook/compare/v0.6.0...v0.7.0) (2026-12-19)


### Features

* **epub:** strip repeated watermark text; warn when no chapters are found ([#26](https://github.com/aaron-ang/e2audiobook/issues/26)) ([deac276](https://github.com/aaron-ang/e2audiobook/commit/deac276e112630148fc3b949250a8817f38d1e73))

## [0.6.0](https://github.com/aaron-ang/e2audiobook/compare/v0.5.0...v0.6.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* the import package is e2audiobook.

### Features

* **cli:** preview chapters and confirm before convert ([0c01830](https://github.com/aaron-ang/e2audiobook/commit/0c01830cb9579c1b2311c1c5cdf7f32c49a2a9ab))
* **epub:** start chapters at TOC fragment anchors ([8791fa2](https://github.com/aaron-ang/e2audiobook/commit/8791fa26ef426df4ac2dfd45b2a3d01d23255fed))
* **pdf:** read PDFs natively via PyMuPDF's layout model ([e51d808](https://github.com/aaron-ang/e2audiobook/commit/e51d808ca88f96bf15a5df74da449ea14684f1ca))
* rename to e2audiobook; flat layout ([#22](https://github.com/aaron-ang/e2audiobook/issues/22)) ([8a62079](https://github.com/aaron-ang/e2audiobook/commit/8a620791a376b95a254a395761706d941c58d930))
* **tts:** append vLLM-Omni init timeouts to the Drama command ([#17](https://github.com/aaron-ang/e2audiobook/issues/17)) ([28fde22](https://github.com/aaron-ang/e2audiobook/commit/28fde2292bf423dc66f9d14c58a54e393fbffbbe))


### Bug Fixes

* **cli:** ask only from a foreground terminal ([964fdf2](https://github.com/aaron-ang/e2audiobook/commit/964fdf23b9a5bae841aa31ad2530d27b16ed4d54))
* **epub:** keep excluded docs' hrefs out of namesake matches ([8015ee9](https://github.com/aaron-ang/e2audiobook/commit/8015ee90bc10b8ea1f5bc088b44b9ad4748ec296))
* **epub:** let a kept doc win a tie with an excluded namesake ([3d7487e](https://github.com/aaron-ang/e2audiobook/commit/3d7487ee70e33e119c47f2bb7035d011337074e8))
* **epub:** read spine items declared as text/html ([f30d57f](https://github.com/aaron-ang/e2audiobook/commit/f30d57f1257585fe1e8b321e14a9d37758ab02d9))
* **epub:** resolve a file name only when one path has it ([7a35d72](https://github.com/aaron-ang/e2audiobook/commit/7a35d721ff6b3b6594cb2218f182c2a988fdad96))
* **epub:** resolve TOC paths by unique path suffix ([79c2fa9](https://github.com/aaron-ang/e2audiobook/commit/79c2fa95e87f409bd0c02a6a489c0166639487bc))
* **epub:** resolve TOC paths to the spine path sharing most segments ([4e18661](https://github.com/aaron-ang/e2audiobook/commit/4e1866175d20ff8617dd2e92792c61ebfbcea758))
* **epub:** split at TOC fragments whose href names the file only ([aae5b8d](https://github.com/aaron-ang/e2audiobook/commit/aae5b8d8b9a944704c653e4701640c3046967bca))
* fail clearly when a book has no readable text ([f7bc2f3](https://github.com/aaron-ang/e2audiobook/commit/f7bc2f32acc64883ed6772f86adb77a982db0e8b))
* **pdf:** keep heading runs adjacent; footnotes clearly smaller ([2c89c8d](https://github.com/aaron-ang/e2audiobook/commit/2c89c8d9fa2a36f4c7a361aece7b421122907f7a))
* **pdf:** match outline titles to headings; reject empty PDFs ([c047682](https://github.com/aaron-ang/e2audiobook/commit/c0476826e5f7badc8d021ebc7dc29133b30af32e))
* **pdf:** start at split number headings; keep body-size superscripts ([b59c5e9](https://github.com/aaron-ang/e2audiobook/commit/b59c5e934a9e0934f58db83da034d84ad7753f95))
* **pdf:** treat any deliberately smaller text region as a footnote ([cf97ded](https://github.com/aaron-ang/e2audiobook/commit/cf97ded576a16a7762d2cdeec463b3f9abdf2205))

## [0.5.0](https://github.com/aaron-ang/epub-to-m4b/compare/v0.4.0...v0.5.0) (2026-10-31)


### Features

* **audio:** trim clip edge silence at assembly ([d3b40f2](https://github.com/aaron-ang/epub-to-m4b/commit/d3b40f2937095c0181dd99c3930109170896b626))
* **cli:** convert several books with one engine ([29ac509](https://github.com/aaron-ang/epub-to-m4b/commit/29ac50938e0c2a829565912e13c4a6b4dbe8384d))


### Bug Fixes

* **cli:** keep a batch going through OS errors and duplicate paths ([c4f9ace](https://github.com/aaron-ang/epub-to-m4b/commit/c4f9aceff896dc9f7c05f12a7a330be0fc34bd34))
* **tts:** cap Drama max_new_tokens at the server's 4096 ([415f860](https://github.com/aaron-ang/epub-to-m4b/commit/415f860856d9457b9c618014785368648ba8ec87))
* **tts:** give a spawned Drama server time to exit before SIGKILL ([6736d40](https://github.com/aaron-ang/epub-to-m4b/commit/6736d40ab292b2be930d6466e5816d1de6b85eed))


### Documentation

* move non-critical README content into a FAQ ([f7ad71d](https://github.com/aaron-ang/epub-to-m4b/commit/f7ad71da4466cd69620d0bf8451978ede92d0eca))

## [0.4.0](https://github.com/aaron-ang/epub-to-m4b/compare/v0.3.0...v0.4.0) (2026-10-28)


### ⚠ BREAKING CHANGES

* **tts:** RunawayPolicy loses its cut/fade behaviour, and TTSEngine gains retries, clip_miss and resynthesize hooks.

### Features

* **cli:** log progress every 10% and stream ffmpeg progress ([1a51594](https://github.com/aaron-ang/epub-to-m4b/commit/1a5159495eeb99e9ce9ef0f54ada02097a410fba))
* **text:** cut sentences at the engine's max_chars, not a global 125 ([8e5eea2](https://github.com/aaron-ang/epub-to-m4b/commit/8e5eea2ce2e4a830e078a70298810f54e9e28114))
* **tts:** add Fish Audio Drama 3 engine on vLLM-Omni ([a59caad](https://github.com/aaron-ang/epub-to-m4b/commit/a59caad92046d4f5e1f8137f8ffbaa8c426bdc28))


### Bug Fixes

* **cli:** report exact progress percent at float boundaries ([d85717a](https://github.com/aaron-ang/epub-to-m4b/commit/d85717a71ee46b7e3f06bce55387077d209030ce))
* **epub:** drop bare bracketed note markers ([2e80c95](https://github.com/aaron-ang/epub-to-m4b/commit/2e80c9578209c18d3ff9619228b864ae435bcb42))
* **epub:** drop TOC entries labelled Index ([2ed4fa0](https://github.com/aaron-ang/epub-to-m4b/commit/2ed4fa06198c1e7c6c7a1fc6bdc8420ec59f13c7))
* **epub:** keep bare-number chapters after an excluded TOC label ([d38ffc0](https://github.com/aaron-ang/epub-to-m4b/commit/d38ffc08ea0066078b43e88d473cb263be13856c))
* **tts:** avoid the keep-alive race with sidecar servers ([9452e65](https://github.com/aaron-ang/epub-to-m4b/commit/9452e650d6d884abe56a7be223c86aaf704d57cd))
* **tts:** never cut clips; retry them in full capped batches ([9cc986a](https://github.com/aaron-ang/epub-to-m4b/commit/9cc986a2dc6b5bd3df0cfba25e96c89df4136f19))


### Performance Improvements

* **synth:** render the longest batch first ([87e9b46](https://github.com/aaron-ang/epub-to-m4b/commit/87e9b46d67f4fb5c77bad1553833a411e3b14249))


### Documentation

* update audio sample ([80e64d2](https://github.com/aaron-ang/epub-to-m4b/commit/80e64d2db9ea88485ab31146f64742913839f8f0))

## [0.3.0](https://github.com/aaron-ang/epub-to-m4b/compare/v0.2.0...v0.3.0) (2026-09-24)


### ⚠ BREAKING CHANGES

* **text:** the environment is managed by pixi (uv.lock, Makefile and .python-version are removed), and normalized text changes for most sentences, so most clips are re-synthesized.
* **cache:** clip cache keys change, so existing clip caches are not reused.
* **breeze:** the `weights_dir` key in [engine.breeze] is removed. Put the model dir or repo id at the end of `command` and start the server with `breeze-tts-server`. The fingerprint changes, so existing Breeze clips are not reused.

### Features

* **audio:** normalize loudness to -16 LUFS and rebuild on encode changes ([9b2b4d4](https://github.com/aaron-ang/epub-to-m4b/commit/9b2b4d4a299627a6e23db84d3e8a68ef2c6c3f27))
* **breeze:** take the model from command and read model facts from the server ([dc2abb0](https://github.com/aaron-ang/epub-to-m4b/commit/dc2abb0168efefecdcae63b95f478f5a866a130f))
* **cache:** key clips by their exact text ([7a15553](https://github.com/aaron-ang/epub-to-m4b/commit/7a15553776d805e50d328a464e2c7bc71c92e4a9))
* **epub:** skip notes and source lists by their semantics ([89ffa8e](https://github.com/aaron-ang/epub-to-m4b/commit/89ffa8e66212b7e068757f85251a235a861db556))
* **text:** normalize with NeMo text processing and manage the env with pixi ([ca269b6](https://github.com/aaron-ang/epub-to-m4b/commit/ca269b68075a7a8850ee2e5ab53507b0504d3752))


### Bug Fixes

* **split:** keep name initials in one sentence ([a1f6c79](https://github.com/aaron-ang/epub-to-m4b/commit/a1f6c791c061e3feca65d9879ecc995e0dbfe10b))
* **synth:** pause for the heading gap after a chapter's last sentence ([b8a38ac](https://github.com/aaron-ang/epub-to-m4b/commit/b8a38aceefba17791dfe4ba19c7e3c88e97a9914))


### Documentation

* **agents:** top-level layout, generic sidecar notes, sidecar marker ([ac3c31d](https://github.com/aaron-ang/epub-to-m4b/commit/ac3c31d444d6f4a8bc221bd1539d5b89631129dd))
* **readme:** add narrated sample from Crime and Punishment ([f9addb7](https://github.com/aaron-ang/epub-to-m4b/commit/f9addb7f0133a839269c291fd1f74caa526dcedd))

## [0.2.0](https://github.com/aaron-ang/epub-to-m4b/compare/v0.1.1...v0.2.0) (2026-09-22)


### Features

* **cli:** surface engine guard notes on stderr ([9a79ff9](https://github.com/aaron-ang/epub-to-m4b/commit/9a79ff94f904ea85125ea590c78a1d9ec02cb2fd))


### Bug Fixes

* **cli:** report any EpubToM4bError from convert as a clean exit 1 ([2cab482](https://github.com/aaron-ang/epub-to-m4b/commit/2cab48271d5586ab322927f2ccce77b5e4161e03))
* **config:** convert TOML integers to float for float fields ([c7e5788](https://github.com/aaron-ang/epub-to-m4b/commit/c7e578895880a598b1800c2a51374b65d06abdfa))
* **config:** reject TOML values whose type does not match the engine config field ([a53087e](https://github.com/aaron-ang/epub-to-m4b/commit/a53087e483eacda5e48de30672a7ed7764c21ebd))
* **errors:** route sidecar timeout and malformed batch responses through EpubToM4bError ([78a4e33](https://github.com/aaron-ang/epub-to-m4b/commit/78a4e335e2675d973370716a94c160f8e1aee4c3))


### Performance Improvements

* **tts:** reseed runaway clips as one batch per attempt ([9aea1e9](https://github.com/aaron-ang/epub-to-m4b/commit/9aea1e93048fa5f5070fb6cc3f5217e6bd68e77d))


### Documentation

* add CONTRIBUTING.md and CHANGELOG.md ([9402975](https://github.com/aaron-ang/epub-to-m4b/commit/9402975cf55b72da245b10e77391d310d629827c))
* add quick start, example output, engine and troubleshooting tables, pipeline diagram ([c08c609](https://github.com/aaron-ang/epub-to-m4b/commit/c08c6091cd6bef76c0c52fb29e8b6f290253ef09))
* **cli:** add help text for every argument and subcommand ([fde7970](https://github.com/aaron-ang/epub-to-m4b/commit/fde797073cdbc69574b62628bf615e8060d586a8))
* **cli:** note that the log handler binds stderr at call time ([0cd1798](https://github.com/aaron-ang/epub-to-m4b/commit/0cd1798d3a5641454af18f968aeb759de7394e26))
* **readme:** lead with API engines, present Breeze as the self-hosted sidecar ([77dc527](https://github.com/aaron-ang/epub-to-m4b/commit/77dc527af72eafdfc215994082ca1b6fe27e75bb))
* tighten README and AGENTS.md into tables and lists ([a357bfd](https://github.com/aaron-ang/epub-to-m4b/commit/a357bfdbac032a057f8b0528c46d6aad4b31e84c))

## [0.1.1] - 2026-09-21

### Fixed

- Cached clips and the output `.m4b` use umask-derived permissions instead of `0600`.
- `TEXT_PIPELINE_VERSION` is derived from the docstring-stripped AST, so comment-only edits no longer invalidate the clip cache.

## [0.1.0] - 2026-09-21

### Added

- EPUB reader with chapter detection and XHTML paragraph parser.
- English text normalizer and sentence splitter.
- `chapters`, `dump-text`, and `convert` subcommands.
- M4B assembly with chapter markers and WebVTT transcript output.
- Sentence orchestrator with gap policy, length-sorted batching, and resume cache.
- Concurrent batch fan-out over a thread pool.
- TTS engines: Breeze (local HTTP sidecar), OpenAI-compatible, ElevenLabs, Deepgram Aura, and fake silence/tone engines.
- Retrying POST helper and PCM decoder shared by HTTP API engines.
- TOML engine config wired through `--engine`.

### Fixed

- Missing ffmpeg reports a clean error instead of a traceback.
- Progress log lines flush when output is redirected.
- Chapter and M4B reuse is engine-aware and crash-safe; memory is bounded to one chapter.
- Breeze sidecar startup no longer spawns a competing server on a mid-startup port.
- FLAC clips are re-encoded across the concat boundary instead of stream-copied.

[0.1.1]: https://github.com/aaron-ang/epub-to-m4b/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/aaron-ang/epub-to-m4b/releases/tag/v0.1.0
