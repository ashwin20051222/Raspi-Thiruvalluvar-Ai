# Raspi Thiruvalluvar (`v5.0.0`) — Raspberry Pi & Arch Linux Setup Guide

**Raspi Thiruvalluvar** (`raspi-thiruvalluvar`) is a **100% Pure Rust, 100% offline** bilingual Tamil & English Thirukkural companion. Every voice and language component—`sherpa-onnx` STT/TTS/VAD, bundled `llama-server`, quantized `Qwen3.5-2B-Q4_K_M.gguf`, and the complete `1,330`-couplet database—is pre-packaged inside the `.deb` and `.pkg.tar.zst` installers with **zero Python**, **zero Ollama**, and **zero cloud calls**.

---

## 1. Raspberry Pi Hardware & OS Requirements

- **Board**: Raspberry Pi 4B (8 GB RAM recommended) or Raspberry Pi 5 (ARM64 / `aarch64`)
- **Operating System**: Raspberry Pi OS **64-bit** (`arm64`) — **Debian 12 Bookworm** (`GLIBC >= 2.36`) or **Debian 13 Trixie**
- **Audio I/O**: USB microphone (or USB audio codec / HAT) + speaker via 3.5 mm jack, HDMI, or USB audio
- **Display (optional touchscreens supported natively)**:
  - Standard HDMI / Desktop monitor (`1280×720` or larger)
  - 7" HD Touchscreen (`1024×600`)
  - 7" Official / Standard Touchscreen (`800×480`)
  - 3.5" SPI/HDMI LCD (`480×320`)
- **Optional Hardware Button (Input Way #2)**: 2-pin momentary normally-open SPST switch such as the **Green R13-507** (`16 mm`, unpolarized)

---

## 2. Download & Verify Integrity (`v5.0.0`)

Download these two files from the [GitHub Release `v5.0.0`](https://github.com/ashwin20051222/Raspi-Thiruvalluvar-Ai/releases/tag/v5.0.0) into the same folder on your Raspberry Pi:

- `raspi-thiruvalluvar_5.0.0_arm64.deb`
- `SHA256SUMS`

Verify the package checksum before installing:

```bash
sha256sum -c SHA256SUMS --ignore-missing
```

Expect `raspi-thiruvalluvar_5.0.0_arm64.deb: OK`.

---

## 3. Install `raspi-thiruvalluvar` on Raspberry Pi OS (64-bit)

### Standard Single-Command Install (resolves OS libraries via `apt`)

```bash
sudo apt update
sudo apt install ./raspi-thiruvalluvar_5.0.0_arm64.deb
```

### Completely Air-Gapped Install (if target Pi has zero internet)

Ensure these standard Debian/Raspberry Pi OS runtime packages are already present (pre-installed on Raspberry Pi OS Desktop except occasionally `espeak-ng` / `libwebkit2gtk-4.1-0`):

- `libc6` (`>= 2.36`)
- `libgomp1`
- `libwebkit2gtk-4.1-0`
- `libgtk-3-0`
- `libasound2` (Bookworm) or `libasound2t64` (Trixie)
- `libxdo3`
- `libssl3`
- `espeak-ng` (includes `espeak-ng-data`)
- `fonts-noto-core`, `fonts-noto-extra`
- Recommended helpers: `alsa-utils`, `cage`, `libinput-tools`

Then install offline:

```bash
sudo dpkg -i ./raspi-thiruvalluvar_5.0.0_arm64.deb
```

### Pre-Bundled Offline Assets (`/usr/share/raspi-thiruvalluvar/`)

Nothing needs to be downloaded at runtime:

- `bin/llama-server` — self-contained ARM64 `llama.cpp` `b13407` binary auto-managed by the app on `127.0.0.1:8081`
- `models/llm/Qwen3.5-2B-Q4_K_M.gguf` — quantized offline bilingual LLM (`Q4_K_M`)
- `models/tts/ta/vits-mms-tam/model.onnx` — native Tamil character VITS voice (`16 kHz`, zero `espeak-ng`)
- `models/tts/en/vits-piper-en_US-lessac-medium/` — neural English VITS voice (`22,050 Hz` synthesized → `48,000 Hz` playback)
- `models/stt_ta/`, `models/stt_en/`, `models/vad/` — offline `sherpa-onnx` speech recognition and Silero VAD
- `data/thirukkural.db` — full 1,330-couplet database + commentaries
- `config.toml` — tuned Pi defaults (`3` LLM threads, `1024` context, `gpio_button_pin = 26`)

Installed CLI executables under `/usr/bin/`:

- `raspi-thiruvalluvar` (and compatibility symlink `kural-app`)
- `raspi-thiruvalluvar-audio-test` (ALSA/CPAL mic, speaker, and WAV resampling diagnostics)
- Plus `raspi-thiruvalluvar-cli`, `kural-cli`, and `raspi-thiruvalluvar-index-embeddings` in the `x86_64` Arch Linux package

---

## 4. Permissions, `48 kHz` Audio & Microphone Check

Add your user to the `audio` and `gpio` groups, then **log out and log back in** (or reboot):

```bash
sudo usermod -aG audio,gpio "$USER"
```

Verify microphone capture, speaker output (`48,000 Hz` ALSA/PipeWire), and `espeak-ng` data before launching the GUI:

```bash
arecord -l
aplay -l
groups | grep -E '\baudio\b.*\bgpio\b|\bgpio\b.*\baudio\b'
raspi-thiruvalluvar-audio-test --seconds 2 --no-playback
```

- Set your USB mic and output speaker as the default ALSA/PipeWire device in `alsamixer` or the Raspberry Pi Desktop volume applet if multiple cards exist.
- The audio engine automatically resamples synthesis output to `48,000 Hz` with a `250 ms` ring pre-buffer and `8 ms` raised-cosine fades to prevent crackling on Raspberry Pi USB audio.

---

## 5. Hardware Push-to-Talk Button Setup (Green R13-507, Input Way #2)

**Input Way #1** (touching/clicking the on-screen microphone button) always remains active. **Input Way #2** adds a physical momentary push-to-talk (PTT) button wired across `/dev/gpiochip*`.

### Wiring (`BCM GPIO 26` — Active-LOW Internal Pull-Up)

Wire the two unpolarized solder lugs of the **Green R13-507 momentary normally-open (SPST-NO)** push button directly between:

| R13-507 Pin | Raspberry Pi 40-Pin Header | Signal |
|---|---|---|
| Switch lug 1 | **Physical Pin 37** (`BCM GPIO 26`) | Input with internal pull-up |
| Switch lug 2 | **Physical Pin 39** (`GND`) | Ground (adjacent to Pin 37) |

> **WARNING:** Never connect the R13-507 button to **5V** (Pins 2/4) or **3.3V**! Applying 5V to a GPIO pin can permanently damage the Raspberry Pi SoC. Either lug of the R13-507 can go to Pin 37 or Pin 39 because the switch is unpolarized.

### Quick Switch Verification with `pinctrl`

Verify the physical switch polarity and `gpio` group permissions before starting the app:

```bash
# Enable internal pull-up and read released state (open circuit -> must read "hi")
pinctrl set 26 ip pu && pinctrl get 26
# Expected: 26: ip    pu | hi // GPIO26 = input

# Hold the Green R13-507 button down and re-run -> must read "lo"
pinctrl get 26
# Expected: 26: ip    pu | lo // GPIO26 = input
```

### Push-to-Talk Behavior & Configuration (`config.toml`)

Default settings under `[audio]` in `/usr/share/raspi-thiruvalluvar/config.toml` (override via a user copy passed with `--config` or `KURAL_CONFIG`):

```toml
gpio_button_enabled = true
gpio_button_pin = 26
gpio_debounce_ms = 40
gpio_min_hold_ms = 250
gpio_max_hold_secs = 30
```

- **Boot safety guard**: If the switch is already held `LOW` at startup, the listener waits until it returns cleanly `HIGH` before arming.
- **Press (`HIGH -> LOW` stable after `40 ms`)**: Immediately stops any active TTS playback, acquires the shared mic lock (ignored if Input Way #1 already owns the mic), and records continuous `16 kHz` audio while held.
- **Hold safety cap (`30 s`)**: Automatically finalizes capture if held for 30 seconds so a stuck switch cannot exhaust RAM.
- **Release (`LOW -> HIGH` stable after `40 ms`)**: Stops recording immediately. Brief bumps `< 250 ms` discard silently; holds `>= 250 ms` route through the exact same pipeline as Input Way #1 (Start-screen Voice Age + automatic Tamil/English detection, or active-screen voice command/LLM Q&A).
- **Non-Pi laptops**: Automatically logs once and disables only the hardware button so Input Way #1 works normally.

---

## 6. Display Launch Modes (3.5" LCD, 7" LCD, Kiosk & Desktop)

Launch from the Raspberry Pi Desktop menu (**Raspi Thiruvalluvar**) or terminal using the flag matching your screen:

| Display | Resolution | Launch Command |
|---|---|---|
| Desktop / HDMI Monitor | `1280×720+` | `raspi-thiruvalluvar` |
| 7" HD Touchscreen | `1024×600` | `raspi-thiruvalluvar --pi7-hd-preview` |
| 7" Standard Touchscreen | `800×480` | `raspi-thiruvalluvar --pi7-preview` |
| 3.5" LCD Touchscreen | `480×320` | `raspi-thiruvalluvar --pi-preview` |
| Dedicated Wayland Kiosk | Fullscreen | `raspi-thiruvalluvar --kiosk` |

To auto-boot into dedicated single-app kiosk mode using Wayland `cage`:

```bash
sudo systemctl enable --now raspi-thiruvalluvar-kiosk.service
```

---

## 7. Offline Verification Checklist (Wi-Fi Off & Zero Ollama)

1. Turn off all network radios (`nmcli radio wifi off` or `sudo rfkill block wifi`) and confirm Ollama is not installed or running (`! pgrep -x ollama`).
2. Launch `raspi-thiruvalluvar` (with the display flag matching your screen).
3. On the Start screen, tap the **mic button** OR press and hold your **R13-507 button** for ~1–2 seconds and speak a short phrase in Tamil or English:
   - Confirm automatic routing to **Kids / Youth / Adult** and automatic **Tamil ↔ English** switching.
4. Ask a question (voice button, R13-507 PTT, or **AI Ask** modal):
   - Confirm the bundled local `llama-server` on `127.0.0.1:8081` answers cleanly with zero internet access and crisp neural TTS playback.
5. Close the app and confirm no orphaned `llama-server` process remains (`pgrep -x llama-server` returns nothing).

---

## 8. Arch Linux (`x86_64`) Laptop Installation

1. Verify the checksum:

   ```bash
   sha256sum -c SHA256SUMS --ignore-missing
   ```

2. If upgrading from the legacy `thiruvalluvar-ai` (`0.1.0`) package (which also owns `/usr/bin/kural-app`), remove it first, then install `raspi-thiruvalluvar`:

   ```bash
   sudo pacman -Rns thiruvalluvar-ai
   sudo pacman -U raspi-thiruvalluvar-5.0.0-1-x86_64.pkg.tar.zst
   ```

   *(If installing cleanly without the legacy package, run only `sudo pacman -U raspi-thiruvalluvar-5.0.0-1-x86_64.pkg.tar.zst`.)*

3. Launch `raspi-thiruvalluvar` from your application menu or terminal (even offline with Wi-Fi disabled and no Ollama). The GPIO push-to-talk listener safely no-ops on `x86_64` laptops while all voice, Kural, LLM, and TTS features remain fully active.
