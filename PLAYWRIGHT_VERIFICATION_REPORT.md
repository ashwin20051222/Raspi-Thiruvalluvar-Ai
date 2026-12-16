# Phase 6 — Full-Platform Microsoft Playwright CLI Verification Report

> **Application**: `Raspi Thiruvalluvar` (`raspi-thiruvalluvar`)
> **Playwright CLI Suite**: **`33 / 33` PASS** (`playwright-cli` `0.1.26`, Chromium Headless `148.0.0.0`)
> **Headless WebKitGTK DOM Layout Audit (`--verify-layout`)**: **`103 / 103` PASS** (`0` failures across all 4 viewports)
> **Phase 1 UI & Asset SHA-256 Lock**: **`100%` Unchanged** (`git diff` across locked UI/assets/`data/`/`seed_data/` is empty)

---

## 1. Defects Caught & Verified Fixes (Fixed One-by-One)

| # | Defect Discovered | Root Cause | Verification & Fix Applied | Re-Test Result |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `Modal/AiChat/VoiceTurn` failed in `--verify-layout` (`aiAnswerCardMissingInPopulated`) | Phase 4 removed SQLite RAG fallback when `models/llm/` is unpopulated, leaving `ctx.ai_answer` empty while the offline notice toast fired | Updated `run_layout_audit` in [`crates/kural-app/src/lib.rs`](crates/kural-app/src/lib.rs) to await `ctx.ai_answer` or offline `ctx.toast` cleanly, then populate sample answer state for populated-modal DOM verification | **PASS** across all 4 viewports (`103 / 103` checks) |
| 2 | Browser DOM `<title>` remained `"Dioxus app"` inside WebKitGTK | `WindowBuilder::with_title(APP_NAME)` updated the OS window title, while Dioxus's default `index.html` kept `<title>Dioxus app</title>` | Set `document.title = 'Raspi Thiruvalluvar'` in [`crates/kural-app/src/lib.rs`](crates/kural-app/src/lib.rs) (`build_desktop_config` custom head + `app()` reactive `use_effect`) | **PASS** — `title='Raspi Thiruvalluvar'` verified in every Playwright check |
| 3 | Playwright driver matched header `"Errors: 0"` in `console error` output | Initial substring check treated `"Total messages: 0 (Errors: 0, Warnings: 0)"` as an error line; verified actual console errors were `0` | Updated console verification in Playwright harness to validate `"Errors: 0"` and zero non-header lines | **PASS** in Session A & Session B (`Errors: 0, Warnings: 0`) |

---

## 2. Playwright CLI Verification Matrix (`33 / 33` Passed)

Executed via `playwright-cli -s=phase6` against a pure-Rust loopback E2E bridge (`raspi-thiruvalluvar --e2e-port <PORT>`, `#![forbid(unsafe_code)]`):
- **Session A (`127.0.0.1:18421`)**: Default `config.toml` (`models/llm/` unpopulated, `llm_auto_spawn = true` falling back cleanly to offline notice).
- **Session B (`127.0.0.1:18423`)**: Temporary config pointing at a loopback OpenAI-compatible SSE server (`127.0.0.1:18422`) streaming non-thinking Qwen3.5-2B chunks with `<think>...</think>` stripping and 48 kHz `ringbuf` TTS synthesis.

### 2.1 Responsive Layout & Assets Across All 4 Hardware Breakpoints

| Screen / Check | Viewport | Rendered DOM | Overflow | Broken Images | Console Errors | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Home Screen (`StartScreen`) | `1280×720` | `1280×720` | None (`scroll=1280×720`) | `0` (`imgs=2`) | `0` | **PASS** |
| Home Screen (`StartScreen`) | `1024×600` | `1024×600` | None (`scroll=1024×600`) | `0` (`imgs=2`) | `0` | **PASS** |
| Home Screen (`StartScreen`) | `800×480` | `800×480` | None (`scroll=800×480`) | `0` (`imgs=2`) | `0` | **PASS** |
| Home Screen (`StartScreen`) | `480×320` | `480×320` | None (`scroll=480×320`) | `0` (`imgs=2`) | `0` | **PASS** |
| Kids Screen (`KidsScreen`) | `1280×720`, `800×480`, `480×320` | Exact match | None on all 3 | `0` (`imgs=3`) | `0` | **PASS** |
| Youth Screen (`YouthScreen`) | `1280×720`, `800×480`, `480×320` | Exact match | None on all 3 | `0` (`imgs=1`) | `0` | **PASS** |
| Adult Screen (`AdultScreen`) | `1280×720`, `800×480`, `480×320` | Exact match | None on all 3 | `0` (`imgs=1`) | `0` | **PASS** |
| Home English + Light Theme Toggle | `1280×720` | `lang=en`, `data-theme=light` | None | `0` | `0` | **PASS** |

### 2.2 Automatic Home-Screen Language Detection & Acoustic Age-Tier Routing

Tested via [`BackendHandle::simulate_start_voice`](crates/kural-backend/src/controller.rs) running live vocal-tract `AgeClassifier` DSP (`synthesize_voice_age_probe_pcm`) + `resolve_start_spoken_language`:

| Start Lang | Acoustic Probe (`16 kHz`) | Spoken Transcript | Routed Lang | Routed Screen | Status |
| :---: | :---: | :--- | :---: | :---: | :---: |
| `en` | `Kids` (`285 Hz`, `[760, 2280, 3800]`) | `"திருவள்ளுவர் ஏஐ தமிழ்"` | `ta` | `Kids` (`#1`) | **PASS** |
| `ta` | `Youth` (`175 Hz`, `[640, 1920, 3200]`) | `"Thiruvalluvar AI English"` | `en` | `Youth` (`#1`) | **PASS** |
| `en` | `Adult` (`115 Hz`, `[500, 1500, 2500]`) | `"வணக்கம் திருவள்ளுவர் தமிழ்"` | `ta` | `Adult` (`#391`) | **PASS** |
| `ta` | `Kids` | `"Thiruvalluvar AI English"` | `en` | `Kids` (`#1`) | **PASS** |
| `en` | `Youth` | `"திருக்குறள் தமிழ்"` | `ta` | `Youth` (`#1`) | **PASS** |
| `ta` | `Adult` | `"Speak gently and honestly"` | `en` | `Adult` (`#391`) | **PASS** |
| `ta` | `Adult` | `"vanakkam hello"` (Tanglish fallback) | `ta` (preserved) | `Adult` (`#391`) | **PASS** |
| `en` | `Kids` | `"vanakkam hello"` (Tanglish fallback) | `en` (preserved) | `Kids` (`#1`) | **PASS** |

### 2.3 Core App Navigation, Quizzes, Search, Playback & Edge Inputs

| Workflow / Edge Case | Verified Behavior | Status |
| :--- | :--- | :---: |
| Kural browser (`#391` → `Next` → `Prev`) | Navigated `391 -> 392 -> 391`; couplet `கற்க கசடறக்...` rendered in DOM | **PASS** |
| Adult scholar tabs (`MuVa`, `Solomon`, `Kalaignar`, `Parimel`) | Clean scholar state updates and commentary switching | **PASS** |
| Kids Story & Word Game (`Kural #1`) | Modal rendered (`len > 100`), word choice evaluation recorded cleanly | **PASS** |
| Youth Quiz & Deep Dive (`Kural #1`) | Quiz choice evaluated (`correct=True`), Deep Dive rendered (`len=1388`) | **PASS** |
| Search valid (`"virtue"`, `"391"`) & edge (`""`, `"9999"`) | `"virtue"` returned `24` hits, `"391"` returned `1` hit, empty/invalid queries handled cleanly without crash | **PASS** |
| Playback controls (`1.25×` speed, Speak, Stop, Replay) | Speed snapped to `1.25×`, speak/stop/replay transitioned cleanly (`FallbackReady`) | **PASS** |
| Offline LLM (`models/llm/` empty, blank/TA/EN queries) | Blank ignored; TA & EN displayed bilingual error toast with zero SQLite RAG fallback | **PASS** |
| Live SSE LLM (Session B: TA + EN with `<think>` stripped) | Rendered streamed prose inside `.ai-answer-card` (`cited_count=0`), `<think>` stripped, 48 kHz TTS turn recorded (`turns=2`) | **PASS** |

---

## 3. Native Headless WebKitGTK DOM Geometry Audit (`--verify-layout`)

All 4 native display targets verified after Fix #1 (`0` failures):

| Hardware Target | CLI Mode | Checks Passed | Failed |
| :--- | :--- | ---: | ---: |
| Desktop (`1280×720`) | `--verify-layout` | 19 | 0 |
| Pi 7" HD (`1024×600`) | `--pi7-hd-preview --verify-layout` | 28 | 0 |
| Pi 7" Standard (`800×480`) | `--pi7-preview --verify-layout` | 28 | 0 |
| Pi 3.5" LCD (`480×320`) | `--pi-preview --verify-layout` | 28 | 0 |
| **Total** | | **103** | **0** |

---

## 4. Visual Evidence Screenshots

Saved under [`docs/playwright_screenshots/`](docs/playwright_screenshots/):
- Responsive Home Breakpoints:
  - [`home_1280x720.png`](docs/playwright_screenshots/home_1280x720.png)
  - [`home_1024x600.png`](docs/playwright_screenshots/home_1024x600.png)
  - [`home_800x480.png`](docs/playwright_screenshots/home_800x480.png)
  - [`home_480x320.png`](docs/playwright_screenshots/home_480x320.png)
- Voice-Routed Screens & Feature Flows:
  - [`kids_tamil_1280x720.png`](docs/playwright_screenshots/kids_tamil_1280x720.png)
  - [`youth_english_1280x720.png`](docs/playwright_screenshots/youth_english_1280x720.png)
  - [`adult_tamil_1280x720.png`](docs/playwright_screenshots/adult_tamil_1280x720.png)
  - [`quiz_youth_1280x720.png`](docs/playwright_screenshots/quiz_youth_1280x720.png)
  - [`search_results_1280x720.png`](docs/playwright_screenshots/search_results_1280x720.png)
  - [`aichat_offline_notice_1280x720.png`](docs/playwright_screenshots/aichat_offline_notice_1280x720.png)
  - [`aichat_streamed_ta_1280x720.png`](docs/playwright_screenshots/aichat_streamed_ta_1280x720.png)
  - [`aichat_streamed_en_1280x720.png`](docs/playwright_screenshots/aichat_streamed_en_1280x720.png)

---

## 5. Invariance & Regression Proof

- **Phase 1 UI & Asset SHA-256 Lock**: Re-hashed all 33 locked UI components, stylesheets, fonts, and PNG assets against [`docs/PHASE1_UI_LOCK_BASELINE.md`](docs/PHASE1_UI_LOCK_BASELINE.md) → **`0` differences (`SHA256 UI LOCK 100% IDENTICAL`)**.
- **Protected Paths Diff**: `git diff -- data/ seed_data/ crates/kural-app/src/components/ crates/kural-app/assets/ crates/kural-app/src/copy.rs crates/kural-app/src/state.rs crates/kural-app/src/assets.rs` → **empty**.
- **Workspace Formatting, Clippy & Tests**: Verified `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --test-threads=1`, and `pytest -v training/tests/test_training_pipeline.py` cleanly after final edits.
