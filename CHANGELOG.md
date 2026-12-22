# Changelog

All notable changes to **Raspi Thiruvalluvar** (`raspi-thiruvalluvar`) are documented in this file.

---

## [5.2.0] — 2026-12-22

**Android APK launch-crash fix, reliable VAD/audio detection, STT accuracy recovery & natural TTS tail/pacing release** keeping `gpio_button_pin = 26`, the `v4` `Qwen3.5-2B-Q4_K_M.gguf` model, and all 4 desktop/Pi LCD layouts (`1280×720`, `1024×600`, `800×480`, `480×320`) intact.

- **Android APK Launch Crash Fix & Reproducible Builder (`android/AndroidManifest.xml`, `crates/kural-app/src/lib.rs`, `crates/kural-audio/src/practice_sfx.rs`, `packaging/android/build_apk.sh`)**:
  - Restored `android.permission.INTERNET` strictly for `dioxus-desktop 0.7.10`'s loopback-only `127.0.0.1:0` WebSocket IPC listener (stripping it removed `AID_INET` and caused guaranteed `SIGABRT` on launch) and locked `res/xml/network_security_config.xml` to deny external cleartext traffic (`127.0.0.1`/`localhost` only).
  - Enforced `minSdk = 26` (required by `libaaudio.so`), `targetSdk = 35`, `versionCode = 2`, `versionName = "5.2.0"`, and `"Raspi Thiruvalluvar"` app label in the generated Gradle project via `packaging/android/build_apk.sh`, and stripped unused `libc++_shared.so` (~9.2 MB).
  - Hardened Android storage/asset extraction with secondary-user fallbacks, write-probing, atomic `.kural_assets_version` sentinel updates, zero-panic diagnostic error card (no `exit(1)`), mobile dark `#0B1412` launch config, single `<meta viewport>`, optional `devtools` gating, and wrapped portrait dock clearance for `#voice-hud` / `#toast-banner`.
- **VAD, Noise Handling & Practice Capture Recovery (`dsp.rs`, `vad.rs`, `actor.rs`, `kural-ai/src/vad.rs`, `controller.rs`)**:
  - Widened `VadBandpassFilter` (`300–3400 Hz -> 100–4800 Hz`), lowered `ZCR_MIN_SPEECH` (`0.02 -> 0.008`), stopped mid-speech `noise_floor` creep (`!in_speech`, `SUSTAINED_ELEVATED_MIN_FRAMES = 160`, `q10` + stationarity guard), softened onset confirmation (`3-of-4 -> 2-of-3`), and increased `PRE_ROLL_SAMPLES_16K` (`4000 -> 5600` / `350 ms`).
  - Restored `TRAILING_SILENCE_MS` (`850 -> 1400 ms`) with dedicated **`2000 ms`** Practice recitation trailing silence, `STREAM_PREBUFFER_MS` (`140 -> 220 ms`), `OUTPUT_TAIL_SILENCE_MS` (`80 -> 160 ms`), `OUTPUT_FADE_MS` (`18 -> 8 ms`), Silero `min_silence_duration` (`0.14 -> 0.30 s`) / `min_speech_duration` (`0.064 -> 0.036 s`), and script-pure retry feedback when Practice hears no speech.
- **STT Conditioning, Calm Natural TTS & Config Schema Migration (`stt.rs`, `tts.rs`, `governance.rs`, `config.rs`, `config*.toml`, `scripts/build_pi_release.sh`)**:
  - Softened STFT subtraction (`alpha=0.30`, `floor=0.50`, skip above `12 dB` SNR — lowering `en_conv` `+15 dB` WER from `28.6% -> 7.1%`), added gentle `80 Hz` HPF, capped AGC gain at `+10 dB` (`3.16×`), added 2-frame spike rejection in trimming, and restored `300/400 ms` offline STT padding.
  - Fixed `trim_and_taper_vits_chunk` (`silence_thresh = max(0.0025, peak_rms * 0.012)`, `80 ms` release guard, `20 ms` fade-out strictly after `last_active`, `150 ms` final zero pad) so trailing consonants are preserved cleanly without cliffs or drone.
  - Restored calm natural delivery (`VITS_LENGTH_SCALE_TAMIL = 1.08`, `VITS_LENGTH_SCALE_ENGLISH = 1.03`, `COUPLET_PAUSE_MS = 250`, `SENTENCE_PAUSE_MS = 450`), balanced 4-core Pi thread caps `(3, 1)` with `onnx_intra_threads = 2`, and added `config_schema_version = "5.2.0"` migration preserving `gpio_button_pin = 26`.

---

## [5.1.0] — 2026-12-21

**Low-latency voice, noisy-room frontend, human-grade 4+3 TTS cadence & Android phone-UI readiness release** keeping `gpio_button_pin = 26`, the `v4` `Qwen3.5-2B-Q4_K_M.gguf` model, and all 4 desktop/Pi LCD layouts (`1280×720`, `1024×600`, `800×480`, `480×320`) intact.

- **Low-Latency Tamil Voice & Practice Pipeline (`controller.rs`, `practice_engine.rs`, `practice_sfx.rs`, `llm.rs`, `config.rs`)**:
  - Skipped redundant cold-load secondary STT (`should_try_secondary_stt()`) on `VoiceOrigin::Practice` turns (eliminating the ~8–12 s opposite-model reload on every EN/TA recitation and yes/no reply).
  - Relaxed the Q3 barrier so uncached DB-direct couplets start synthesizing immediately in parallel with `llama-server` prefill, lowered `CLAUSE_SPLIT_MIN_CHARS` (`60 -> 40`), and allowed genuine sentence-ending `.` to emit immediately.
  - Overlapped Practice SFX playback with first uncached Practice TTS segment synthesis, split static Practice TTS cache keys from dynamic `mistake_replay` (with real `persona_code` and `model_fingerprint`), fixed `direct_couplet_cache_key` persona/speed collapse, cached `resolve_practice_assets_dir()` via `OnceLock`, and raised auto-tuned thread defaults on >= 4-core hardware (`onnx_intra_threads = 3`, `tts_num_threads = 2`).
  - Fixed Practice English opening-word matching (`translation_en` instead of Romanized Tamil), passed active `lang` into `parse_yes_no_intent_in_lang` for Tamil sandhi handling, and expanded `ANCHOR_WORDS`.
- **Noisy-Environment Frontend, Adaptive VAD & English STT Accuracy (`dsp.rs`, `vad.rs`, `actor.rs`, `stt.rs`, `router.rs`, `parser.rs`)**:
  - Added Pure-Rust `VadBandpassFilter` (`300–3400 Hz` parallel sidechain), `condition_stt_pcm_16k` (20 ms frame noise gate + bounded `+18 dB` active-RMS AGC + `tanh` soft limiter), and `rustfft`-based `suppress_stationary_noise` spectral subtraction + dead-silence trimming before STT (`100/200 ms` pad).
  - Fixed `EnergyZcrVad` noise-floor freeze with a rolling `q20` minimum-statistics tracker, fixed sub-threshold probability ramp (`<= 0.38` below `threshold_ratio`), raised default `vad_threshold = 0.52`, and added 3-of-4 onset confirmation + 2-frame silence-reset hysteresis in `UtteranceFramer`.
  - Tightened `TRAILING_SILENCE_MS` (`1450 -> 850 ms`), `STREAM_PREBUFFER_MS` (`250 -> 140 ms`), `OUTPUT_TAIL_SILENCE_MS` (`160 -> 80 ms`), `OUTPUT_FADE_MS` (`8 -> 18 ms`), and Silero `min_silence_duration` (`0.25 -> 0.14 s`) / `min_speech_duration` (`0.032 -> 0.064 s`).
  - Expanded English Practice synonyms (`router.rs`), contextual-only English Whisper number homophones (`won/too/tree/free/for/sex/ate`), and strict anchored `"kural"` mishearings (`parser.rs`).
- **Human-Grade TTS Prosody, 4+3 Kural Cadence & Zero Last-Word Drone (`tts.rs`, `speech_text.rs`)**:
  - Added `trim_and_taper_vits_chunk` (trailing silence & flat low-energy drone trim, smooth `5 ms` fade-in + `32 ms` raised-cosine fade-out, `100 ms` clean digital zero silence pad at sentence end) and `ensure_terminal_punctuation`, bringing trailing `95 ms` RMS to `0.000000` on both EN and TA.
  - Restored crisp Thirukkural rhythm (`COUPLET_PAUSE_MS = 290`, `SENTENCE_PAUSE_MS = 450`): `push_tamil_couplet` emits `\n` and adds trailing `.` on non-question lines; `build_synthesis_plan` synthesizes Adi 1 and Adi 2 separately instead of merging them (broadened `(3..=5, 2..=4)` pair matching).
  - Restored per-language VITS prosody (`EN: 0.667 / 0.80 / 1.00`, `TA: 0.62 / 0.78 / 1.02`), preserved internal English `, ; : —` punctuation across `espeak-ng --ipa` clause calls, and cached `ensure_piper_sherpa_compatible_in` via `PIPER_COMPAT_CACHE`.
- **Android Phone-Responsive UI & Mobile Scaffolding (`Cargo.toml`, `kural-app`, `Dioxus.toml`, `android/AndroidManifest.xml`)**:
  - Feature-split Dioxus (`desktop` / `mobile`), added `viewport-fit=cover`, Android `KURAL_DATA_DIR` / `llama-server` / `espeak-ng` guards, offline `AndroidManifest.xml`, and strictly scoped portrait phone CSS under `@media (max-width: 600px) and (min-height: 500px)` (vertical scroll, safe-area insets, single-column grids, sticky dock, `>= 44–48 px` touch targets) leaving all 4 desktop/Pi LCD tiers untouched.

---

## [5.0.0] — 2026-12-21

**Hardware button migration & GPIO hardening release** moving the physical R13-507 push-to-talk switch off LCD-conflicting GPIO 17 to **BCM GPIO 26 (Physical Pin 37) / GND (Physical Pin 39)**, hardening kernel edge detection with automatic polling fallback, and verifying full-screen PTT routing across all views.

- **GPIO 26 Hardware Default (`config.toml`, `config.package.toml`, `kural-core`)**: Changed `gpio_button_pin` default from `17` to `26` (Physical Pin 37, adjacent to GND Pin 39) across runtime configs, `AudioConfig::default()`, `GpioButtonConfig::default()`, setup guides (`RASPBERRY_PI_SETUP_GUIDE.md`, `RASPBERRY_PI_INSTALL_GUIDE.md`), and `config_validation_tests`.
- **Hardened Edge + Polling Resilience (`gpio_button.rs`)**: Added `physical_header_pin()` mapping, bounded edge-event draining (`MAX_EDGE_DRAIN_EVENTS = 64`), 3-stage line opening (`BothEdges + kernel debounce` → `BothEdges` → `Bias::PullUp` polling fallback at `15 ms`), automatic runtime fallback to direct level polling when `wait_edge_event` / `read_edge_event` fails so presses/releases never stick, and full `info`-level hardware telemetry (`chip`, `chip_label`, `bcm_pin`, `physical_pin`, `pull_up`, `mode`, press/release `hold_ms`).
- **Controller PTT Telemetry & Cross-Screen Coverage (`controller.rs`)**: Forwarded exact hold duration (`hold_ms`) into `ControllerMsg::PttFinish`, added structured `info` telemetry across Start, Kids, Youth, Adult, AI Chat modal, and Practice (`பயிற்சி`) turns while preserving Input Way #1 mutual exclusion, and expanded unit tests (`default_pin_is_bcm_26_physical_pin_37`, `polling_fallback_handles_edge_wait_failures_without_dropping_press_or_release`, `repeated_read_errors_stop_listener_and_discard_active_hold`, `ptt_routes_press_and_release_across_all_screens_and_modals`).

---

## [4.1.0] — 2026-12-20

**Feature & polish release** adding the isolated **Practice (`பயிற்சி`)** Kural recitation mode across all 3 tiers (`Kids`, `Youth`, `Adult`) in both Tamil and English, full-detail Light Kalvettu and Dark Gopuram hero stage media, smooth zero-bounce ping-pong video loops, `160 ms` trailing audio drain padding to eliminate clipped Tamil word endings, and zero-delay RAM caching/batching for Practice audio replays.

- **Isolated Practice (`பயிற்சி`) Mode**: Added `AppScreen::Practice`, Pure-Rust DP/Levenshtein recitation aligner (`practice_diff.rs`) with light offline Tamil STT slip tolerance (`ல/ள/ழ`, `ன/ண/ந`, `ர/ற`, edit distance `<= 1` on words `>= 5` chars), optional `EN Couplet / TA Verse` recitation toggle, Kids-only `Tell Story` / `கதை சொல்` button backed by `kural_child` stories, `#practice-nav-btn` / `#pi-practice-btn` entry points on Kids/Youth/Adult preserving exact `previous_state`, R13-507 push-to-talk routing in `controller.rs` (`gpio_button.rs` untouched), and `/kural/practice/*` safe asset server with traversal/symlink/MIME/size guards.
- **Full-Detail Left Hero Stage (`assets/practice/{images,video}/`)**: Rebuilt clean duplicate-free `640×480` Light Kalvettu stone lotus-arch (`practice_bg_light.webp`, `practice_hero_light.webp`) and Dark golden-lit Dravidian temple gopuram (`practice_bg_dark.webp`, `practice_hero_dark.webp`) plates with chroma-keyed Thiruvalluvar (sparkle watermark cropped out, solid white robes, zero green halo). Replaced the stacked bounce loop with seamless forward-reverse ping-pong muted VP8 loops (`valluvar_light.webm`, `valluvar_dark.webm`, `audio_streams=[]`) and a single GPU-composited `.practice-hero-float` layer (`translate3d`, `backface-visibility: hidden`, `prefers-reduced-motion: reduce`), ornate gold corner accents, pure-script subtitle (`அறிவுத்துணை • குரல் பயிற்சி` | `AI Voice Practice Guide`), and framed prompt card across all 4 breakpoints (`1280×720`, `1024×600`, `800×480`, `480×320`).
- **Audio Tail Drain & Zero-Delay Replay**: Added `OUTPUT_TAIL_SILENCE_MS = 160` trailing zero-PCM pad in `actor.rs` after completed `play_pcm_i16`, `play_cached_tts_by_key`, and `play_pcm_stream` utterances so ALSA/PipeWire buffers drain final Tamil syllables completely without delaying instant cancellation. Added bounded in-memory directory & PCM caching in `practice_sfx.rs`, grouped consecutive same-language Practice TTS segments into single continuous streams with `TtsPcmCache` replay commits, and preserved `v4` `Qwen3.5-2B-Q4_K_M.gguf` (`f9d86245...`).
- **Packaging (`4.1.0`)**: Bundled `assets/practice/` (`0755`/`0644`, regular files only, `1.8M`) into `/usr/share/raspi-thiruvalluvar/assets/practice/` in both `packaging/arch/PKGBUILD` (`4.1.0-1`) and `packaging/linux/build_deb.sh` (`4.1.0`), keeping `backups/`, `training/`, `training_datasets/`, `eval_lab/`, and `.py` files strictly excluded (`LEAKS=NONE`).

---

## [4.0.0] — 2026-12-20

**Major release** swapping in the `v4` fine-tuned `Qwen3.5-2B-Q4_K_M.gguf` model, isolating model backups outside `models/llm/`, fixing Tamil TTS latency and choppy couplet flow, repairing bilingual topic search, tuning `llama-server` for Raspberry Pi 4B, fixing `#46Who` cited-badge spacing, disabling WebKit DMABUF in the desktop launcher, and hardening packaging backup/GGUF guards.

- **Model Swap & Backup Isolation (`Q5=A`)**: Installed `v4` `models/llm/Qwen3.5-2B-Q4_K_M.gguf` (SHA-256 `f9d86245f02efe682cc6124570c772ab272123708d8b730f1c7a28be902b0119`), updated `models/manifest.json`, and moved prior weights to gitignored `backups/models/` (`Qwen3.5-2B-Q4_K_M.pre-v4.backup.gguf` and `Qwen3.5-2B-Q4_K_M.v2.backup.gguf`).
- **Tamil TTS Speed, Reloads & Smooth Flow (Bugs 1, 2, 5)**: Replaced dynamic speed-change reloads with `GenerationConfig.speed`, unified Kural couplet synthesis into a single pass with inter-sentence lookahead, lightened `OutputPcmConditioner` (fast exact 3:1 `16k -> 48k` 61-tap Blackman-Harris polyphase FIR and actor conditioner pool reuse), wired `tts_cache_max_entries` + dialogue/couplet `TtsPcmCache` lookup, and A/B-benchmarked offline `vits-mms-tam` `QUInt8` quantization against FP32 — retaining FP32 (`RTF = 0.526`, `clipped = 0`) because `QUInt8` (`DynamicQuantizeLinear`/`ConvInteger`) was `1.78x` slower (`RTF = 0.932`).
- **Bilingual Topic Search & Kids Safety (Bug 3)**: Expanded Tamil/English/STT filler stripping and stopword unification (`search.rs`, `explainer.rs`), added lightweight Tamil case-suffix/vallinam sandhi stemming, upgraded multi-word `adhikarams`/tag matching, and applied Kids Division 3 filtering and Adhikaram 8 rescue inside `retrieve_and_rerank_kurals`.
- **Pi 4B Local LLM Stability & Error Transparency (Bugs 4, 5)**: Passed `--parallel 1 --no-warmup --poll 0 -b 256 -ub 128` to `llama-server`, raised startup health wait to `25 s`, tuned defaults (`llm_ctx_size = 1024`, `llm_max_tokens = 200`, `llm_first_token_timeout_ms = 30000`, `llm_timeout_ms = 75000`), compacted grounding to 1 primary Kural, serialized TTS behind LLM prefill to avoid 4-core starvation, and surfaced categorized failure reasons instead of generic unavailability messages.
- **UI & Desktop Fixes (`Q4=A`)**: Added `gap: 4px;` to `.cited-badge-btn` in `app.css` to fix `#46Who` chip abutment, and set `Exec=env WEBKIT_DISABLE_DMABUF_RENDERER=1 raspi-thiruvalluvar` in `packaging/linux/raspi-thiruvalluvar.desktop`.
- **Packaging Guards & Version Bump (`4.0.0`)**: Updated `Cargo.toml`, `CONFIG_SCHEMA_VERSION`, `packaging/arch/PKGBUILD` (`4.0.0-1`), and `packaging/linux/build_deb.sh` (`4.0.0`); added `.gitignore` rule for `backups/`; excluded `backups/`, `backup_prev_*`, and `*.backup.*` from model copying; and extended both packaging isolation guards to fail hard on backup artifacts or `> 1` `.gguf` file (while enforcing `0644` permissions on packaged model files).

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
