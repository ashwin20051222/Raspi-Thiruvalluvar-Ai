# Mobile Build Feasibility & Guide (Android `.apk` & iOS `.ipa`) — v5.0.0

> **Status**: Not yet buildable out-of-the-box on Linux/Desktop. This guide documents the exact technical blockers audited across `crates/` and the steps required to enable Android (`arm64-v8a`) and iOS (`arm64`) builds.

---

## 1. Feasibility Summary

| Component | Desktop (`Linux/Win/macOS`) | Android (`arm64-v8a` `.apk`) | iOS (`arm64` `.ipa`) |
|---|---|---|---|
| **UI (`crates/kural-app`)** | `dioxus = "=0.7.10"` (`desktop`: WebKitGTK / WebView2 / WKWebView) | Needs `dioxus` `mobile` feature + WebView asset scheme mapping + touch-safe safe-area insets | Same + requires **macOS + Xcode + Apple Developer account** |
| **Audio (`crates/kural-audio`)** | `cpal 0.18` + `rodio 0.23` + `rubato 4` | Needs `cpal` Android AAudio/Oboe backend (`oboe-rs` / `ndk-context`) + `RECORD_AUDIO` runtime permission | Needs AVAudioSession configuration (`PlayAndRecord`) + `NSMicrophoneUsageDescription` |
| **Speech (`crates/kural-ai` — `sherpa-onnx =2.0.3`)** | Linked desktop `libsherpa-onnx` + `espeak-ng` fallback | Requires Android `arm64-v8a` `libsherpa-onnx-*.so` + `onnxruntime` `.so` (`CARGO_NDK`/CMake) and bundling `espeak-ng-data` instead of spawning `/usr/bin/espeak-ng` | Requires `sherpa-onnx.xcframework` + static/dynamic linking; cannot spawn external `espeak-ng` binary |
| **Local LLM (`crates/kural-ai/src/llm.rs`)** | Spawns bundled `llama-server` subprocess on `127.0.0.1:8081` | **Subprocess restriction**: Android 10+ W^X SELinux blocks executing binaries from writable app data; embed `llama.cpp` in-process via FFI/JNI (or a dedicated Android service) — note `#![forbid(unsafe_code)]` must remain isolated in a wrapper crate if FFI is added | **Hard OS prohibition**: iOS forbids spawning child processes (`execve`/`posix_spawn` rejected by App Store sandbox); must link `llama.cpp` in-process (`Metal` / `Accelerate`) |
| **GPIO PTT (`crates/kural-backend/src/gpio_button.rs`)** | Linux `gpiocdev` (no-op on non-Linux) | Already gated (`#[cfg(target_os = "linux")]` — wait: Android reports `target_os = "android"`, so `gpiocdev` is cleanly excluded!) | Already excluded |
| **Allocator (`tikv-jemallocator`)** | Linux only | Already gated (`#[cfg(target_os = "linux")]`) | Already excluded |
| **Corpus & Embeddings (`crates/kural-db`)** | `rusqlite` `bundled` + `model2vec-rs` (`onig` + `local-only`) | Cross-compile `onig` (`liboniguruma`) and `bundled` SQLite with Android NDK (`aarch64-linux-android`); copy `thirukkural.db` from APK assets to internal app storage on first run | Same with Xcode SDK; copy `thirukkural.db` into app `Application Support` |
| **Model Weights (`Qwen3.5-2B-Q4_K_M.gguf` = `1.23 GiB`)** | Bundled inside `.deb` / `.pkg.tar.zst` | **Must stay OUTSIDE the APK** (exceeds practical APK / Play Store base limits and slows installs). Download on first run or sideload to `Android/data/<pkg>/files/models/` | **Must stay OUTSIDE the `.ipa`** (App Store & RAM budget limits; check `jetsam` limits on 4–6 GB devices). Fetch on first run into `Library/Application Support/models/` |

---

## 2. Exact Code Changes Needed Before Mobile Builds Succeed

1. **Feature-gate desktop vs. mobile in `crates/kural-app/Cargo.toml`**:
   - Split `dioxus = { version = "=0.7.10", default-features = false }` with features:
     - `desktop = ["dioxus/desktop"]` (default)
     - `mobile = ["dioxus/mobile"]`
   - Update `crates/kural-app/src/assets.rs` to serve `/kural/*` assets cleanly via the mobile WebView protocol handler.
   - Replace hardcoded `1280×720` / desktop-only window launch options in `crates/kural-app/src/lib.rs` with `#[cfg(feature = "desktop")]` guards and add safe-area padding (`env(safe-area-inset-*)`).
2. **Replace `llama-server` subprocess on mobile (`crates/kural-ai/src/llm.rs`)**:
   - Keep `LlamaServerGuard` for Desktop (`#[cfg(not(any(target_os = "android", target_os = "ios")))]`).
   - Add an in-process `llama.cpp` backend behind a mobile feature flag (isolating FFI in a separate adapter crate so the core 9 workspace crates keep `#![forbid(unsafe_code)]`), **or** fall back to deterministic SQLite-grounded synthesis when no in-process LLM backend is enabled (already works cleanly with zero LLM server!).
3. **Disable `espeak-ng` CLI spawning on mobile (`crates/kural-ai/src/tts.rs`)**:
   - Gate `find_espeak_ng_binary()` / `Command::new(espeak_path)` so mobile builds rely purely on bundled Piper/MMS VITS ONNX models + `espeak-ng-data`.
4. **First-run external model storage (`crates/kural-core/src/config.rs`)**:
   - Point `paths.models_dir` and `paths.user_state_db` at the platform app-files directory provided by the Android/iOS host wrapper (e.g., `context.getExternalFilesDir(null)` on Android, `FileManager.urls(for: .applicationSupportDirectory)` on iOS).
   - Keep `models/llm/Qwen3.5-2B-Q4_K_M.gguf` (`1,322,976,192 bytes`) out of the APK/IPA; download or sideload all model subdirectories (`embeddings`, `reranker`, `stt_en`, `stt_ta`, `tts`, `vad`, `llm`, `manifest.json`) into that directory.
5. **Android/iOS Audio Runtime Permissions (`crates/kural-audio`)**:
   - Request `RECORD_AUDIO` before starting `cpal` capture on Android; initialize `ndk-context` before audio device enumeration.
   - Add `NSMicrophoneUsageDescription` in `Info.plist` on iOS and configure `AVAudioSession` category `.playAndRecord` with `.defaultToSpeaker`.

---

## 3. Build Commands (Once Native Libs & Features Above Are Wired)

### Android (`arm64-v8a` `.apk`)

```bash
# 1. Prerequisites
cargo install dioxus-cli --locked
rustup target add aarch64-linux-android

# Ensure Android SDK + NDK are installed and exported:
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/<installed-version>"

# 2. Build Android release APK (after wiring libsherpa-onnx.so, libonnxruntime.so, and optional libllama.so)
dx build --platform android --release --target aarch64-linux-android
```

**Sideloading models onto an Android device (keeping APK small):**
```bash
adb shell mkdir -p /sdcard/Android/data/<your.package.id>/files/models
adb push models/manifest.json /sdcard/Android/data/<your.package.id>/files/models/
adb push models/embeddings models/reranker models/stt_en models/stt_ta models/tts models/vad models/llm \
  /sdcard/Android/data/<your.package.id>/files/models/
```

### iOS (`arm64` `.ipa` — Requires macOS + Xcode)

```bash
# 1. Prerequisites (on macOS with Xcode & Apple Developer signing)
xcode-select --install 2>/dev/null || true
cargo install dioxus-cli --locked
rustup target add aarch64-apple-ios

# 2. Build iOS app bundle (after wiring sherpa-onnx.xcframework and optional llama.xcframework)
dx build --platform ios --release --target aarch64-apple-ios
```

---

## 4. Recommended Phased Mobile Strategy

1. **MVP Mobile (`< 120 MiB` APK, zero subprocesses)**: Ship Dioxus mobile UI + `thirukkural.db` + `model2vec` search + `reranker_int8.onnx` using deterministic SQLite-grounded synthesis (no `1.23 GiB` GGUF required on launch).
2. **Phase 2 Voice Add-On**: Bundle `sherpa-onnx` native libs and download `stt_ta`, `stt_en`, `vad`, and `tts` packs (`~350 MiB`) on first run.
3. **Phase 3 On-Device LLM Pack**: Add in-process `llama.cpp` (GGUF loaded from external app storage) as an optional downloadable pack for devices with `>= 6 GB` RAM (`>= 8 GB` recommended for `Qwen3.5-2B-Q4_K_M.gguf`).
