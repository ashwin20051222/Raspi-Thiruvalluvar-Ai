# Raspi Thiruvalluvar (`v5.0.0`) — Step-by-Step Raspberry Pi Installation & Dependency Guide

Complete step-by-step instructions (Step 1 to Step 12) to install all required dependency packages and run **Raspi Thiruvalluvar** (`raspi-thiruvalluvar`) **100% offline** on a **Raspberry Pi 4B or Raspberry Pi 5** running **Raspberry Pi OS 64-bit (`arm64` / `aarch64`)**.

---

## Hardware & OS Prerequisites

| Requirement | Specification |
|---|---|
| **Raspberry Pi** | Raspberry Pi 4B (4 GB or 8 GB RAM recommended) or Raspberry Pi 5 |
| **Operating System** | Raspberry Pi OS **64-bit** (`arm64` / `aarch64`) — Debian 12 **Bookworm** (`GLIBC >= 2.36`) or Debian 13 **Trixie** |
| **Free Storage** | At least **4 GB** free on microSD / NVMe SSD (`.deb` package is ~1.6 GB; installed footprint ~1.85 GB) |
| **Audio I/O** | USB microphone (or USB audio codec / HAT) + speaker via 3.5 mm jack, HDMI, or USB audio |
| **Display** | HDMI monitor (`1280×720+`), 7" HD (`1024×600`), 7" Standard (`800×480`), or 3.5" LCD (`480×320`) |
| **Optional PTT Button** | 2-pin momentary normally-open SPST switch (e.g., **Green R13-507** `16 mm`, unpolarized) |

---

## Step 1 — Verify OS Architecture & Free Disk Space

Open a terminal on your Raspberry Pi and confirm you are running **64-bit `aarch64`** with sufficient disk space:

```bash
uname -m
cat /etc/os-release | grep -E '^(PRETTY_NAME|VERSION_CODENAME)='
df -h /
```

- `uname -m` **must** print `aarch64` (32-bit `armv7l` is not supported).
- Note `VERSION_CODENAME` (`bookworm` or `trixie`) for Step 3.
- Confirm `/` has at least `4G` available.

---

## Step 2 — Update Raspberry Pi OS Package Index

Refresh package lists and install baseline OS updates:

```bash
sudo apt update && sudo apt full-upgrade -y
```

---

## Step 3 — Install All Required & Recommended Dependency Packages

`raspi-thiruvalluvar_1.0.0_arm64.deb` declares these runtime dependencies and recommended system utilities:

### Required Runtime Dependencies (`Depends`)

| Package | Purpose |
|---|---|
| `libc6` | GNU C library (`>= 2.36`) |
| `libgomp1` | OpenMP runtime used by quantized `llama-server` CPU threads |
| `libwebkit2gtk-4.1-0` | WebKitGTK 4.1 rendering engine for the Dioxus desktop UI |
| `libgtk-3-0` | GTK 3 windowing toolkit |
| `libasound2` *(Bookworm)* / `libasound2t64` *(Trixie)* | ALSA audio driver interface for `48 kHz` capture and playback |
| `libxdo3` | X11 input/window helper used by the desktop shell |
| `libssl3` | OpenSSL 3 runtime shared library |
| `espeak-ng` | Phonemizer & offline TTS fallback data |
| `fonts-noto-core`, `fonts-noto-extra` | Tamil & English Unicode font rendering (`Noto Sans Tamil`, etc.) |

### Recommended Hardware & Kiosk Utilities (`Recommends`)

| Package | Purpose |
|---|---|
| `alsa-utils` | Provides `arecord`, `aplay`, and `alsamixer` for mic/speaker setup |
| `cage` | Minimal single-app Wayland kiosk compositor (optional, for boot-to-kiosk) |
| `libinput-tools` | Touch calibration inspection (`libinput list-devices`) |
| `wlr-randr` | Optional Wayland output selector when connecting dual 3.5" + 7" displays |

### Install Command (Pick Your Raspberry Pi OS Version)

- **On Debian 12 Bookworm (`VERSION_CODENAME=bookworm`)**:

  ```bash
  sudo apt install -y \
    libc6 libgomp1 libwebkit2gtk-4.1-0 libgtk-3-0 libasound2 \
    libxdo3 libssl3 espeak-ng fonts-noto-core fonts-noto-extra \
    alsa-utils cage libinput-tools wlr-randr
  ```

- **On Debian 13 Trixie (`VERSION_CODENAME=trixie`)**:

  ```bash
  sudo apt install -y \
    libc6 libgomp1 libwebkit2gtk-4.1-0 libgtk-3-0 libasound2t64 \
    libxdo3 libssl3 espeak-ng fonts-noto-core fonts-noto-extra \
    alsa-utils cage libinput-tools wlr-randr
  ```

*(If your target Pi is completely air-gapped with zero internet, install with `sudo apt install` on a networked Pi or download the `.deb` dependencies ahead of time; on standard Raspberry Pi OS Desktop, most libraries except `libwebkit2gtk-4.1-0`, `espeak-ng`, `cage`, and `libxdo3` are pre-installed.)*

---

## Step 4 — Obtain `raspi-thiruvalluvar_1.0.0_arm64.deb` & `SHA256SUMS`

Place both files into the same working directory on your Raspberry Pi (for example `~/Downloads`):

- **Option A — Download from GitHub Release `v1.0.0`**:
  Download `raspi-thiruvalluvar_1.0.0_arm64.deb` and `SHA256SUMS` from:
  `https://github.com/ashwin20051222/Raspi-Thiruvalluvar-Ai/releases/tag/v1.0.0`
- **Option B — Copy from your build laptop (`dist/packages/`) via `scp` or USB drive**:

  ```bash
  scp dist/packages/raspi-thiruvalluvar_1.0.0_arm64.deb dist/packages/SHA256SUMS pi@<PI_IP>:~/Downloads/
  ```

---

## Step 5 — Verify SHA-256 Package Integrity

In the directory containing both downloaded files:

```bash
cd ~/Downloads
sha256sum -c SHA256SUMS --ignore-missing
```

Expected output:

```text
raspi-thiruvalluvar_1.0.0_arm64.deb: OK
```

*(Expected `v1.0.0` digest: `b67c398f6fe4ae4a8f8e29501395b3a8bb67e953a8701afefbbb3b8008efa956`.)*

---

## Step 6 — Install `raspi-thiruvalluvar`

Choose the command matching your network state:

- **Online (automatically verifies/resolves any remaining `apt` dependencies)**:

  ```bash
  sudo apt install ./raspi-thiruvalluvar_1.0.0_arm64.deb
  ```

- **Completely Air-Gapped / Offline (after installing dependencies in Step 3)**:

  ```bash
  sudo dpkg -i ./raspi-thiruvalluvar_1.0.0_arm64.deb
  ```

### What Gets Installed

- **Executables (`/usr/bin/`)**:
  - `/usr/bin/raspi-thiruvalluvar` (with compatibility symlink `/usr/bin/kural-app`)
  - `/usr/bin/raspi-thiruvalluvar-audio-test`
- **Bundled Offline Data & AI Assets (`/usr/share/raspi-thiruvalluvar/`)**:
  - `bin/llama-server` (ARM64 local inference binary, auto-managed on `127.0.0.1:8081`)
  - `models/llm/Qwen3.5-2B-Q4_K_M.gguf`
  - `models/tts/`, `models/stt_ta/`, `models/stt_en/`, `models/vad/`, `models/embeddings/`, `models/reranker/`, `models/manifest.json`
  - `data/thirukkural.db` (1,330 Kurals + Tamil/English commentaries)
  - `config.toml` (`3` LLM threads, `1024` context, `gpio_button_pin = 26`)
- **Desktop & Systemd Integration**:
  - `/usr/share/applications/raspi-thiruvalluvar.desktop` (+ Desktop shortcut)
  - `/lib/systemd/system/raspi-thiruvalluvar-kiosk.service`

---

## Step 7 — Grant Hardware Group Permissions & Reboot

Add your Raspberry Pi user to the audio, display, input, and GPIO hardware groups, then reboot so group memberships take effect:

```bash
sudo usermod -aG audio,video,render,input,gpio "$USER"
sudo reboot
```

After logging back in, confirm all five groups are active:

```bash
groups
```

---

## Step 8 — Verify Microphone & `48 kHz` Speaker Audio

Check detected capture/playback cards and run the built-in audio diagnostic:

```bash
arecord -l
aplay -l
raspi-thiruvalluvar-audio-test --seconds 2 --no-playback
```

- If multiple audio cards are present and the wrong one is selected, adjust the default device in `alsamixer` or the Raspberry Pi Desktop audio menu.
- To customize `[audio].input_device` or `[audio].output_device`, copy the packaged config to your user config directory and launch with `--config` (or `KURAL_CONFIG`):

  ```bash
  mkdir -p ~/.config/raspi-thiruvalluvar
  cp /usr/share/raspi-thiruvalluvar/config.toml ~/.config/raspi-thiruvalluvar/config.toml
  ```

---

## Step 9 — *(Optional)* Connect & Test Hardware Push-to-Talk Button

The on-screen microphone button always works. To also enable physical push-to-talk (**Green R13-507** momentary SPST-NO switch):

1. **Power off** the Pi and wire the two unpolarized switch lugs across:

   | R13-507 Switch | Raspberry Pi 40-Pin Header | Signal |
   |---|---|---|
   | Lug 1 | **Physical Pin 37** (`BCM GPIO 26`) | Input (internal pull-up) |
   | Lug 2 | **Physical Pin 39** (`GND`) | Ground (adjacent to Pin 37) |

   > **WARNING:** Never wire the switch to **5V** (Pins 2/4) or **3.3V** — doing so can permanently damage the Raspberry Pi SoC.

2. **Power on** and verify switch polarity with `pinctrl`:

   ```bash
   # Enable internal pull-up and read released state (must show "hi")
   pinctrl set 26 ip pu && pinctrl get 26

   # Press and hold the button while running (must show "lo")
   pinctrl get 26
   ```

---

## Step 10 — Launch the Application for Your Display

Launch **Raspi Thiruvalluvar** from the Desktop menu or run the command matching your display:

| Display Setup | Resolution | Command |
|---|---|---|
| Desktop / HDMI Monitor | `1280×720+` | `raspi-thiruvalluvar` |
| 7" HD Touchscreen | `1024×600` | `raspi-thiruvalluvar --pi7-hd-preview` |
| 7" Standard Touchscreen | `800×480` | `raspi-thiruvalluvar --pi7-preview` |
| 3.5" LCD Touchscreen | `480×320` | `raspi-thiruvalluvar --pi-preview` |
| Fullscreen Kiosk | Native panel | `raspi-thiruvalluvar --kiosk` |

*(If using a custom `~/.config/raspi-thiruvalluvar/config.toml`, pass `--config ~/.config/raspi-thiruvalluvar/config.toml`.)*

---

## Step 11 — *(Optional)* Enable Auto-Start Kiosk Mode on Boot (`systemd` + `cage`)

To boot straight into fullscreen kiosk mode using Wayland `cage`:

1. `/lib/systemd/system/raspi-thiruvalluvar-kiosk.service` defaults to `User=pi`, `Group=pi`, `XDG_RUNTIME_DIR=/run/user/1000`, `MemoryHigh=2800M`, `MemoryMax=3400M`. If your username is not `pi`, create a systemd override first:

   ```bash
   sudo systemctl edit raspi-thiruvalluvar-kiosk.service
   ```

   Add (replacing `<USER>` and `<UID>` from `id -u`):

   ```ini
   [Service]
   User=<USER>
   Group=<USER>
   Environment=HOME=/home/<USER>
   Environment=XDG_DATA_HOME=/home/<USER>/.local/share
   Environment=XDG_RUNTIME_DIR=/run/user/<UID>
   ```

2. Enable and start the kiosk service:

   ```bash
   sudo systemctl enable --now raspi-thiruvalluvar-kiosk.service
   ```

3. Monitor status or logs if needed:

   ```bash
   sudo systemctl status raspi-thiruvalluvar-kiosk.service
   journalctl -u raspi-thiruvalluvar-kiosk.service -f
   ```

4. *(Optional, for rotated 3.5" SPI/DRM touchscreens)*: If touch X/Y axes are rotated relative to the display, inspect the device via `sudo libinput list-devices`, create `/etc/udev/rules.d/99-kural-touchscreen.rules` (for example `ENV{ID_INPUT_TOUCHSCREEN}=="1", ENV{LIBINPUT_CALIBRATION_MATRIX}="0 1 0 -1 0 1"` for 90° CW), and run:

   ```bash
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```

---

## Step 12 — Verify 100% Offline Operation

1. Turn off Wi-Fi (`nmcli radio wifi off` or `sudo rfkill block wifi`) and confirm Ollama is not running (`! pgrep -x ollama`).
2. Launch `raspi-thiruvalluvar` with the flag from Step 10.
3. On the Start screen, tap the **mic button** or hold your **R13-507 button** (~1–2 seconds) and speak in Tamil or English:
   - Confirm automatic **Kids / Youth / Adult** routing and **Tamil ↔ English** auto-switching.
4. Ask a question via voice or the **AI Ask** modal:
   - Confirm local `llama-server` (`127.0.0.1:8081`) streams an answer offline with `48 kHz` neural TTS playback.
5. Exit the app and confirm no orphaned `llama-server` process remains (`pgrep -x llama-server` outputs nothing).

---

## Quick Reference: Uninstall & Source-Build Extras

- **Uninstall cleanly**:

  ```bash
  sudo apt remove raspi-thiruvalluvar
  # Or remove package + desktop/config files:
  sudo apt purge raspi-thiruvalluvar
  ```

- **Extra `-dev` packages (ONLY required if compiling from Rust source on the Pi instead of installing the `.deb`)**:

  ```bash
  sudo apt install -y build-essential cmake pkg-config libasound2-dev libwebkit2gtk-4.1-dev libgtk-3-dev libonig-dev
  # Requires Rust >= 1.89 and space-free build dir: export CARGO_TARGET_DIR=/tmp/kural-build
  ```
