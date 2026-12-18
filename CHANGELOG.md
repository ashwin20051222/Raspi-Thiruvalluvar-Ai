# Changelog

All notable changes to **Raspi Thiruvalluvar** (`raspi-thiruvalluvar`) are documented in this file.

---

## [2.0.0] — 2026-12-18

**Major release** fixing five end-to-end usability bugs, upgrading the offline English speech recognizer to Whisper `tiny.en` INT8, swapping in the fine-tuned `v2` `Qwen3.5-2B-Q4_K_M.gguf` model, enforcing strict Tamil/English UI script purity, and packaging `raspi-thiruvalluvar-2.0.0-1-x86_64.pkg.tar.zst` for Arch Linux (`x86_64`).

### What Changed Since `v1.2.0`

#### 1. Bug 1 — Home Screen Spoken Language Detection & Acoustic Age Routing
- Added `strsim` (`>= 0.76`) fuzzy wake-phrase matching and split-acronym (`"A I"`) normalization in [lang_detect.rs](crates/kural-voice-cmd/src/lang_detect.rs) for English/Tamil triggers (e.g., `"Thiruvalluvar AI Tamil"`, `"திருவள்ளுவர் ஏஐ தமிழ்"`, `"Thiruvalluvar AI English"` and ASR variants such as `"tamel"`, `"tamare"`, `"ழில்"`, `"engulas"`, `"inglish"`).
- Exported `match_age_keyword_fuzzy` from [lib.rs](crates/kural-voice-cmd/src/lib.rs) and wired `handle_start_voice_auto_route_done` in [controller.rs](crates/kural-backend/src/controller.rs) to always apply confident language switches (`ExplicitKeyword`, `ScriptDominance`, `LexicalPhonetic`, or `BilingualSttCompare >= 0.80`) even when age classification returns `Retry` or `low_confidence`.
- Added an inline, non-blocking low-confidence / retry 1-tap tier confirmation card (`Kids` / `Youth` / `Adult` + Retry Mic) in [start_screen.rs](crates/kural-app/src/components/start_screen.rs), keeping `480×320` layout clean with zero overflow.

#### 2. Bug 2 — Screen & AI Modal Synchronization With Spoken / Cited Kural
- Added `sync_screen_and_modal_to_cited` in [controller.rs](crates/kural-backend/src/controller.rs) across both `VoiceAiDone` and `TextAiDone`, ensuring every AI/Mic turn (1st, 2nd, 3rd+) updates both on-screen `current_kural` (via `open_kural_with_pool_fixup` with `<= 1080` Kids pool safety) and `ModalKind::AiChat { seed_kural }` whenever `cited_kurals` is non-empty.
- Updated `run_text_ai_question` to record the active text query immediately so `latest_turn` never shows a stale prior voice query while awaiting an answer.

#### 3. Bug 3 — Offline English Whisper STT & Accurate Bilingual Text/Voice Search
- Replaced the legacy `streaming-zipformer-en-20M` English recognizer with INT8-only **`sherpa-onnx-whisper-tiny.en`** (`tiny.en-encoder.int8.onnx` 13 MB, `tiny.en-decoder.int8.onnx` 86 MB, `tiny.en-tokens.txt` 816 KB = ~99 MB total) using `OfflineRecognizer` + `OfflineWhisperModelConfig`, `clean_whisper_transcript`, and `dedupe_repeated_whisper_loop` in [stt.rs](crates/kural-ai/src/stt.rs) and [download_fast_models.sh](scripts/download_fast_models.sh).
- Updated [search.rs](crates/kural-db/src/search.rs) to restrict FTS5 matches to clean columns (`adhikaram_ta`, `adhikaram_en`, `division_ta`, `line1_ta`, `line2_ta`, `transliteration`, `meaning_ta`, `translation_en`, `tags_text`) with custom BM25 weights (excluding noisy `youth_analysis_en` / `kutty_story_en` boilerplate), apply `k.division_id` filters before `LIMIT`, add a fast SQLite `instr` prefilter in `run_clean_like_supplement`, and enforce strict language isolation in `did_you_mean`.
- Enforced Kids safety in [controller.rs](crates/kural-backend/src/controller.rs): `run_text_search` on `AppScreen::Kids` filters out Division 3 (`number >= 1081`) and deterministically falls back to Adhikaram 8 (*Anbudaimai* / Loving-Kindness, `#71..=#80`) for `"love"` / `"affection"` / `"அன்பு"` queries.
- Populated `BookmarkEntry.{translation_en, couplet_en}` in [contract.rs](crates/kural-core/src/contract.rs) and [user_state.rs](crates/kural-db/src/user_state.rs), and reset stale `SearchModal` division filters in [modals.rs](crates/kural-app/src/components/modals.rs).

#### 4. Bug 4 — Instant AI Modal Open (`< 100 ms`), Live Stage Progress & Deterministic `#135` Routing
- Added `AiTurnStage` (`Idle`, `Listening`, `Transcribing`, `Searching`, `Thinking`), `UiSnapshot.{ai_stage, pending_ai_query}`, and `BackendCommand::StartModalVoiceCommand` in [contract.rs](crates/kural-core/src/contract.rs).
- `push_voice_turn_and_run_ai` and `run_text_ai_question` now open `ModalKind::AiChat` and publish `AiTurnStage::Searching` (`< 100 ms`) before retrieval/SSE streaming starts, transitioning live through `Thinking` -> `Idle` in [modals.rs](crates/kural-app/src/components/modals.rs) and [state.rs](crates/kural-app/src/state.rs) with unconditional `active_ai_task` cancellation.
- Added `route_transcript_in_ai_modal` ([router.rs](crates/kural-voice-cmd/src/router.rs)), `is_anaphoric_followup`, Whisper Kural homophones (`"cura"`, `"curah"`, `"cure"`, `"qura"`, `"tierra"`), and Tamil inflected/ordinal anchors (`"குறளின்"`, `"135ம் குறள்"`, `"135வது குறள்"`) in [parser.rs](crates/kural-voice-cmd/src/parser.rs) so voice queries inside the AI modal keep the modal open and deterministically ground exact DB Kurals (such as `#135`).

#### 5. Bug 5 — 100% Script Purity (`EN` vs. `TA`) Across Screens, Modals & AI Guardrails
- **English Mode (`Language::English`)**: Zero Tamil Unicode (`\u{0B80}..=\u{0BFF}`) in rendered content, tooltips, bookmarks, `SearchModal`, `AiChatModal`, `KidsWordGameModal`, `#kural-initial-seal` (now uppercase ASCII opening transliteration letter via `english_opening_letter`), [guardrail.rs](crates/kural-ai/src/guardrail.rs) `compose_verified_fallback`, and [llm.rs](crates/kural-ai/src/llm.rs) English grounding blocks.
- **Tamil Mode (`Language::Tamil`)**: Zero ASCII Latin words in rendered content (except the top-right `#lang-toggle` `"தமிழ் | EN"` plus numerals/symbols) — replacing `"AI"` with `"அறிவுத்துணை"`, `"XP"` with `"புள்ளிகள்"`, `"ms"` with `"மி.வி."`, `"Raspberry Pi 4B"` with `"ராஸ்பெரி பை 4பி"`, scholar tabs with pure Tamil labels (`"மு.வ."`, `"சாலமன்"`, `"கலைஞர்"`, `"பரிமேல்."`, `"ஆங்கிலம்"`), localizing toasts/status messages ([copy.rs](crates/kural-core/src/copy.rs), [copy.rs](crates/kural-app/src/copy.rs), [controller.rs](crates/kural-backend/src/controller.rs)), and omitting Romanized transliteration lines in Tamil mode.
- Added `rendered_dom_enforces_strict_script_purity_across_all_views_modals_and_hud` in [lib.rs](crates/kural-app/src/lib.rs) covering `Kids`, `Youth`, and `Adult` views, modals, and voice HUDs.

#### 6. Swapped `v2` LLM Model, Version Bump & Packaging
- Activated `v2` fine-tuned `models/llm/Qwen3.5-2B-Q4_K_M.gguf` (`1,322,976,192` bytes, SHA-256 `042ccf7a1c16b1be36e35583c8837af40bdd4d6bf5e3fd3b1a1fb61b89d67b87`) and updated `models/manifest.json` (`9/9` verified via `ai_cli verify-manifest`).
- Bumped workspace, config schema (`config_schema_version`), `PKGBUILD`, and `build_deb.sh` versions to `2.0.0`.
- Built and installed Arch Linux package `raspi-thiruvalluvar-2.0.0-1-x86_64.pkg.tar.zst` (`1,753,099,748` bytes / `1.7 GB`, zero dev/training/Python leaks confirmed via `bsdtar -tf`).

#### 7. Isolated `training/` Updates (Dev-Only `v3` Pipeline Prep — Excluded From Packages)
- Updated [build_dataset.py](training/build_dataset.py), [colab_finetune_qwen35_2b.ipynb](training/colab_finetune_qwen35_2b.ipynb), and [test_training_pipeline.py](training/tests/test_training_pipeline.py) with `v3` streaming `tamil_f_1.json` ingestion (`build_v3_datasets`), blank-underscore preservation, corrupt tail recovery, `<think>` stripping, `TRAIN_MODE` (`fresh_from_base` / `continue_from_v2_lora`), and delta replay splits. (`training/` and `training_datasets/` remain strictly excluded from shipping `.pkg.tar.zst` and `.deb` packages.)

### Verification (`v2.0.0`)
- `cargo fmt --all --check`: **PASSED**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASSED** (0 warnings)
- `cargo test --workspace -- --test-threads=1`: **291 passed, 0 failed** (`kural-ai` 86, `kural-app` 11, `kural-audio` 59, `kural-backend` 45, `kural-core` 28, `kural-db` 16, `kural-enricher` 3, `kural-lab` 10, `kural-voice-cmd` 33)
- `raspi-thiruvalluvar --verify-layout`: **19/19 checks PASSED** (`677×1280` zero scroll overflow)
- `ai_cli verify-manifest --models-dir models --db data/thirukkural.db`: **PASSED** (`verified=true checked=9`)
- `eval_lab/.venv/bin/pytest -v eval_lab/tests/test_eval_lab.py`: **4/4 PASSED**

---

## [1.2.0] — 2026-12-18

Low-latency RAG, 3-stage deterministic guardrail, `SentenceGovernor`, and host-only LangSmith/LangChain evaluation lab:
- Added offline `eval_lab/` LangChain retriever, `golden_eval_v2.jsonl` (440 cases, 50/50 dev/holdout split), and env-only `sync_langsmith.py`.
- Tuned Stage-2 INT8 reranker (`reranker_int8.onnx`), DB-direct couplet first-audio playback, and `3 LLM / 1 TTS` thread caps.
- Implemented `< 2 ms` 3-stage guardrail (`guardrail.rs`), `SentenceGovernor::govern_spoken_response` (`governance.rs`), and PII-scrubbed `RagTraceSpan` JSONL tracing (`telemetry.rs`).

## [1.0.1] — 2026-12-18

Accuracy & voice stability patch release:
- Fixed Voice Age `F3`/`F4` LPC tracking, YIN fallback, and SNR calibration (`age.rs`, `age_calibration.rs`).
- Restored deterministic `data/thirukkural.db` grounding, `llama-server` `/health` polling, Aytham (`ஃ`) + acronym transliteration in Tamil TTS, and isolated `v2` fine-tuning dataset support.

## [1.0.0] — 2026-12-17

Initial `Raspi Thiruvalluvar` release:
- Pure-Rust Dioxus UI locked across `1280×720`, `1024×600`, `800×480`, and `480×320` viewports (verified with Microsoft Playwright CLI).
- Pure-Rust acoustic voice age routing (`Kids`, `Youth`, `Adult`), home-screen Tamil/English detection, bundled `llama-server` (`Qwen3.5-2B-Q4_K_M.gguf`), `48 kHz` `ringbuf` TTS audio, and physical R13-507 BCM GPIO 17 push-to-talk.
