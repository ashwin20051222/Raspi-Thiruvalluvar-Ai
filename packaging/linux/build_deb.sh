#!/usr/bin/env bash
# Builds a native Debian / Ubuntu / Raspberry Pi OS .deb package for Raspi Thiruvalluvar.
# Uses dpkg-deb when available, or standard GNU ar + tar (Debian binary format 2.0) on non-Debian hosts.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/kural-build}"
export CARGO_INCREMENTAL=0

HOST_UNAME_ARCH="$(uname -m)"
case "${HOST_UNAME_ARCH}" in
    x86_64|amd64) DEFAULT_DEB_ARCH="amd64" ;;
    aarch64|arm64) DEFAULT_DEB_ARCH="arm64" ;;
    *)
        printf 'ERROR: unsupported host architecture "%s"; pass --arch amd64|arm64 with --bin-dir.\n' "${HOST_UNAME_ARCH}" >&2
        exit 1
        ;;
esac

DEB_ARCH="${DEFAULT_DEB_ARCH}"
OUT_DIR="${ROOT_DIR}/dist/packages"
BIN_DIR=""
WITH_MODELS=0
DO_BUILD=0

usage() {
    cat <<'EOF'
Usage: build_deb.sh [OPTIONS]

Options:
  --arch <amd64|arm64>   Target Debian architecture (default: host arch)
  --bin-dir <DIR>        Directory containing prebuilt release binaries
  --out-dir <DIR>        Output directory for the .deb file (default: dist/packages)
  --with-models          Include models/ under /usr/share/raspi-thiruvalluvar/models if populated
  --build                Run cargo build --release for target binaries before packaging
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            DEB_ARCH="${2:-}"
            shift 2
            ;;
        --bin-dir)
            BIN_DIR="${2:-}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="${2:-}"
            shift 2
            ;;
        --with-models)
            WITH_MODELS=1
            shift
            ;;
        --build)
            DO_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'ERROR: unknown option: %s\n' "$1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

case "${DEB_ARCH}" in
    amd64|arm64) ;;
    aarch64) DEB_ARCH="arm64" ;;
    x86_64) DEB_ARCH="amd64" ;;
    *)
        printf 'ERROR: --arch must be amd64 or arm64 (got "%s").\n' "${DEB_ARCH}" >&2
        exit 1
        ;;
esac

if [[ "${CARGO_TARGET_DIR}" == *" "* ]]; then
    printf 'ERROR: CARGO_TARGET_DIR (%s) must not contain spaces.\n' "${CARGO_TARGET_DIR}" >&2
    exit 1
fi

log() {
    printf '[build_deb:%s] %s\n' "${DEB_ARCH}" "$*"
}

PKG_VERSION="${PKG_VERSION:-$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${ROOT_DIR}/Cargo.toml")}"
PKG_VERSION="${PKG_VERSION:-5.2.0}"

if [[ -z "${BIN_DIR}" ]]; then
    if [[ "${DEB_ARCH}" == "${DEFAULT_DEB_ARCH}" ]]; then
        BIN_DIR="${CARGO_TARGET_DIR}/release"
    elif [[ -d "${CARGO_TARGET_DIR}/aarch64-unknown-linux-gnu/release" ]]; then
        BIN_DIR="${CARGO_TARGET_DIR}/aarch64-unknown-linux-gnu/release"
    elif [[ -d "${ROOT_DIR}/dist/raspi-thiruvalluvar-pi" ]]; then
        BIN_DIR="${ROOT_DIR}/dist/raspi-thiruvalluvar-pi"
    else
        BIN_DIR="${CARGO_TARGET_DIR}/aarch64-unknown-linux-gnu/release"
    fi
fi

if [[ "${DO_BUILD}" -eq 1 ]]; then
    if [[ "${DEB_ARCH}" != "${DEFAULT_DEB_ARCH}" ]]; then
        if [[ "${DEB_ARCH}" == "arm64" ]]; then
            if ! rustup target list --installed 2>/dev/null | grep -qx 'aarch64-unknown-linux-gnu'; then
                printf 'ERROR: cannot cross-compile arm64 on %s: Rust target aarch64-unknown-linux-gnu is not installed.\n' "${HOST_UNAME_ARCH}" >&2
                printf 'Run natively on Raspberry Pi 4B/5, or pass --bin-dir <dir-with-arm64-binaries>.\n' >&2
                exit 1
            fi
            if [[ -z "${PKG_CONFIG_SYSROOT_DIR:-}" ]] && [[ -z "${PKG_CONFIG_ALLOW_CROSS:-}" ]]; then
                printf 'ERROR: cross-compiling WebKitGTK/GTK3/ALSA for arm64 requires an arm64 sysroot (PKG_CONFIG_SYSROOT_DIR).\n' >&2
                printf 'Build on Raspberry Pi OS 64-bit, inside an arm64 container, or pass --bin-dir <arm64-bin-dir>.\n' >&2
                exit 1
            fi
            (
                cd "${ROOT_DIR}"
                export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc}"
                # BCM2711 Cortex-A72 (Raspberry Pi 4B) lacks ARMv8 Crypto extensions; explicitly disable aes/sha2
                # so std::arch::is_aarch64_feature_detected! uses runtime AT_HWCAP instead of constant-folding to true.
                export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=cortex-a72 -C target-feature=-aes,-sha2"
                export CFLAGS="${CFLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CXXFLAGS="${CXXFLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CMAKE_C_FLAGS="${CMAKE_C_FLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CARGO_PROFILE_RELEASE_STRIP="${CARGO_PROFILE_RELEASE_STRIP:-none}"
                cargo build --release --target aarch64-unknown-linux-gnu \
                    --bin raspi-thiruvalluvar \
                    --bin audio_test
            )
            BIN_DIR="${CARGO_TARGET_DIR}/aarch64-unknown-linux-gnu/release"
        else
            printf 'ERROR: cross-compiling amd64 on %s is unsupported without an amd64 sysroot; pass --bin-dir.\n' "${HOST_UNAME_ARCH}" >&2
            exit 1
        fi
    else
        (
            cd "${ROOT_DIR}"
            if [[ "${HOST_UNAME_ARCH}" == "aarch64" ]]; then
                export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=cortex-a72 -C target-feature=-aes,-sha2"
                export CFLAGS="${CFLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CXXFLAGS="${CXXFLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CMAKE_C_FLAGS="${CMAKE_C_FLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS:-} -mcpu=cortex-a72+nocrypto"
                export CARGO_PROFILE_RELEASE_STRIP="${CARGO_PROFILE_RELEASE_STRIP:-none}"
            fi
            cargo build --release \
                --bin raspi-thiruvalluvar \
                --bin audio_test \
                --bin ai_cli \
                --bin kural_cli \
                --bin index_embeddings
        )
        BIN_DIR="${CARGO_TARGET_DIR}/release"
    fi
fi

# Locate required binaries (supports raspi-thiruvalluvar or kural-app naming)
MAIN_BIN=""
if [[ -x "${BIN_DIR}/raspi-thiruvalluvar" ]]; then
    MAIN_BIN="${BIN_DIR}/raspi-thiruvalluvar"
elif [[ -x "${BIN_DIR}/kural-app" ]]; then
    MAIN_BIN="${BIN_DIR}/kural-app"
else
    printf 'ERROR: missing executable "%s/raspi-thiruvalluvar" (or kural-app).\n' "${BIN_DIR}" >&2
    printf 'Build release binaries first or pass --build / --bin-dir <DIR>.\n' >&2
    exit 1
fi

AUDIO_BIN="${BIN_DIR}/audio_test"
AI_CLI_BIN="${BIN_DIR}/ai_cli"
KURAL_CLI_BIN="${BIN_DIR}/kural_cli"
INDEX_EMB_BIN="${BIN_DIR}/index_embeddings"

for req_bin in "${MAIN_BIN}" "${AUDIO_BIN}"; do
    if [[ ! -x "${req_bin}" ]]; then
        printf 'ERROR: missing required executable: %s\n' "${req_bin}" >&2
        exit 1
    fi
done

if command -v file >/dev/null 2>&1; then
    ELF_DESC="$(file -bL "${MAIN_BIN}")"
    if [[ "${DEB_ARCH}" == "arm64" ]] && ! grep -qi 'aarch64\|arm64' <<<"${ELF_DESC}"; then
        printf 'ERROR: binary %s is not arm64 ELF ("%s").\n' "${MAIN_BIN}" "${ELF_DESC}" >&2
        exit 1
    fi
    if [[ "${DEB_ARCH}" == "amd64" ]] && ! grep -qi 'x86-64\|x86_64' <<<"${ELF_DESC}"; then
        printf 'ERROR: binary %s is not amd64 ELF ("%s").\n' "${MAIN_BIN}" "${ELF_DESC}" >&2
        exit 1
    fi
fi

# Build-time anti-SIGILL gate for Raspberry Pi 4B (BCM2711 Cortex-A72, no ARMv8 Crypto extensions).
# Fails if any illegal ARMv8 Crypto instruction (64-bit pmull/pmull2 .1d/.2d, aese/aesd/aesmc/aesimc,
# sha1*, sha256*) appears unguarded or in binaries that must have strictly zero crypto instructions.
verify_arm64_anti_sigill() {
    local main_bin="$1"
    local audio_bin="$2"
    local llama_bin="$3"
    local objdump_bin=""

    if [[ "${HOST_UNAME_ARCH}" == "aarch64" ]] && command -v objdump >/dev/null 2>&1; then
        objdump_bin="objdump"
    elif command -v aarch64-linux-gnu-objdump >/dev/null 2>&1; then
        objdump_bin="aarch64-linux-gnu-objdump"
    elif command -v llvm-objdump >/dev/null 2>&1; then
        objdump_bin="llvm-objdump"
    else
        printf 'ERROR: anti-SIGILL gate requires objdump, aarch64-linux-gnu-objdump, or llvm-objdump for arm64 builds.\n' >&2
        exit 1
    fi

    if ! command -v python3 >/dev/null 2>&1; then
        printf 'ERROR: anti-SIGILL gate requires python3 at build time.\n' >&2
        exit 1
    fi

    log "Running ARM64 anti-SIGILL gate using ${objdump_bin}..."
    python3 - "${objdump_bin}" "${main_bin}" "${audio_bin}" "${llama_bin}" <<'PY'
import os, re, shutil, subprocess, sys
from collections import defaultdict

objdump_bin, main_bin, audio_bin, llama_bin = sys.argv[1:5]
CRYPTO_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+[0-9a-fA-F]+\s+"
    r"(pmull2?\s+[^\n]*\.[12]d\b|(?:aese|aesd|aesmc|aesimc|sha1[chmpu]|sha256h2?|sha256su[01])\b[^\n]*)"
)
FUNC_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:")
# Runtime AT_HWCAP-guarded symbols explicitly audited safe on BCM2711 Cortex-A72:
# - ring v0.17.14: FORCE_DYNAMIC_DETECTION + getauxval(AT_HWCAP) in src/cpu/arm/linux.rs
# - crc32fast v1.5.6: std::arch::is_aarch64_feature_detected!("aes") (only safe when built with -aes!)
ALLOWLIST_RE = re.compile(
    r"(ring_core_0_17_14|aesv8|vpaes|ghash|sha256_block_data_order_hw|armv8_mont|"
    r"crc32fast.*(?:calculate_pmull|fold_streams|fold))"
)

def find_nm():
    for cand in (objdump_bin.replace("objdump", "nm"), "aarch64-linux-gnu-nm", "llvm-nm", "nm"):
        if shutil.which(cand):
            return cand
    return None

def scan_binary(path, strict_zero=False):
    proc = subprocess.Popen(
        [objdump_bin, "-d", "-C", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    cur_sym = "<unknown>"
    counts = defaultdict(int)
    sym_counts = defaultdict(int)
    has_rust_symbols = False
    crc_update_syms = {}
    in_crc_update = False
    crc_update_has_guard = False
    crc_update_has_pmull = False
    for line in proc.stdout:
        fm = FUNC_RE.match(line)
        if fm:
            if in_crc_update:
                crc_update_syms[cur_sym] = (crc_update_has_pmull, crc_update_has_guard)
            cur_sym = fm.group(1)
            if "@" not in cur_sym and cur_sym.startswith(("kural_", "raspi_", "core::", "crc32fast::", "ring::")):
                has_rust_symbols = True
            in_crc_update = (
                "crc32fast" in cur_sym
                and ("State" in cur_sym or "Hasher" in cur_sym)
                and "update" in cur_sym
                and "calculate_pmull" not in cur_sym
            )
            crc_update_has_guard = False
            crc_update_has_pmull = False
            continue
        if in_crc_update:
            if "std_detect" in line or "CACHE" in line or "getauxval" in line or "aarch64_cpu_features" in line:
                crc_update_has_guard = True
            if "pmull" in line and (".1d" in line or ".2d" in line):
                crc_update_has_pmull = True
        m = CRYPTO_RE.match(line)
        if m:
            ins = m.group(2).split()[0]
            counts[ins] += 1
            sym_counts[cur_sym] += 1
    if in_crc_update:
        crc_update_syms[cur_sym] = (crc_update_has_pmull, crc_update_has_guard)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ERROR: {objdump_bin} failed on {path} (exit {rc})")

    total = sum(counts.values())
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
    print(f"[anti-sigill] {os.path.basename(path)}: total={total} ({summary})")

    if strict_zero:
        if total > 0:
            raise SystemExit(
                f"ERROR: anti-SIGILL gate FAILED: {path} contains {total} illegal ARMv8 Crypto instructions ({summary})"
            )
        return

    if total == 0:
        return

    nm_bin = find_nm()
    if not nm_bin:
        raise SystemExit("ERROR: anti-SIGILL gate requires nm/aarch64-linux-gnu-nm/llvm-nm to verify dynamic getauxval.")
    dynsyms = subprocess.check_output([nm_bin, "-D", path], stderr=subprocess.DEVNULL, text=True, errors="replace")
    if "getauxval" not in dynsyms:
        raise SystemExit(
            f"ERROR: anti-SIGILL gate FAILED: {path} contains crypto instructions ({summary}) without dynamic getauxval!"
        )

    if not has_rust_symbols:
        print(f"[anti-sigill] WARNING: {path} is stripped (no Rust symbols found).")
        if os.environ.get("ALLOW_STRIPPED_SIGILL_AUDIT") != "1":
            raise SystemExit(
                f"ERROR: anti-SIGILL gate cannot prove {path} is runtime-guarded while stripped. "
                "Build with CARGO_PROFILE_RELEASE_STRIP=none (packaging strips the staged copy automatically)."
            )
        print(f"[anti-sigill] ALLOW_STRIPPED_SIGILL_AUDIT=1 set; skipping symbol-level check.")
        return

    bad = []
    for sym, cnt in sorted(sym_counts.items()):
        # State::update is checked separately below to ensure it gates pmull on std_detect/CACHE.
        if sym in crc_update_syms:
            has_pmull, has_guard = crc_update_syms[sym]
            if has_pmull and not has_guard:
                bad.append((f"{sym} [UNFOLDED/UNGUARDED pmull!]", cnt))
            continue
        if not ALLOWLIST_RE.search(sym):
            bad.append((sym, cnt))

    # Even if calculate_pmull is not inlined into State::update, verify State::update does not lack a guard.
    for sym, (has_pmull, has_guard) in sorted(crc_update_syms.items()):
        if has_pmull and not has_guard:
            bad.append((f"{sym} [UNFOLDED/UNGUARDED pmull!]", 1))
        elif has_guard:
            print(f"[anti-sigill] runtime HWCAP check VERIFIED in {sym}")

    if bad:
        detail = ", ".join(f"{s}({c})" for s, c in bad[:10])
        raise SystemExit(
            f"ERROR: anti-SIGILL gate FAILED: unallowlisted/unguarded crypto instructions in {path}: {detail}"
        )

    print(f"[anti-sigill] {os.path.basename(path)}: 0 unguarded crypto instructions ({total} total, all inside AT_HWCAP-guarded symbols):")
    for sym, cnt in sorted(sym_counts.items()):
        print(f"[anti-sigill]   guarded: {sym} ({cnt})")

scan_binary(main_bin, strict_zero=False)
scan_binary(audio_bin, strict_zero=True)
if llama_bin and os.path.isfile(llama_bin):
    scan_binary(llama_bin, strict_zero=True)
PY
}

if [[ "${DEB_ARCH}" == "arm64" ]]; then
    CANDIDATE_LLAMA_BIN=""
    if [[ -n "${KURAL_LLAMA_BIN_DIR:-}" ]] && [[ -x "${KURAL_LLAMA_BIN_DIR}/llama-server" ]]; then
        CANDIDATE_LLAMA_BIN="${KURAL_LLAMA_BIN_DIR}/llama-server"
    elif [[ -x "${ROOT_DIR}/models/bin/arm64/llama-server" ]]; then
        CANDIDATE_LLAMA_BIN="${ROOT_DIR}/models/bin/arm64/llama-server"
    fi
    verify_arm64_anti_sigill "${MAIN_BIN}" "${AUDIO_BIN}" "${CANDIDATE_LLAMA_BIN}"
fi

# Validate static packaging resources
for req_file in \
    "${ROOT_DIR}/data/thirukkural.db" \
    "${ROOT_DIR}/packaging/linux/config.package.toml" \
    "${ROOT_DIR}/packaging/linux/raspi-thiruvalluvar.desktop" \
    "${ROOT_DIR}/packaging/linux/raspi-thiruvalluvar-kiosk.service" \
    "${ROOT_DIR}/scripts/download_fast_models.sh"; do
    if [[ ! -f "${req_file}" ]]; then
        printf 'ERROR: missing required package asset: %s\n' "${req_file}" >&2
        exit 1
    fi
done

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/kural-deb-${DEB_ARCH}.XXXXXX")"
trap 'rm -rf "${TMP_ROOT}"' EXIT

STAGE_DIR="${TMP_ROOT}/pkg"
AR_WORK_DIR="${TMP_ROOT}/ar"
mkdir -p \
    "${STAGE_DIR}/DEBIAN" \
    "${STAGE_DIR}/usr/bin" \
    "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/data" \
    "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/scripts" \
    "${STAGE_DIR}/usr/share/applications" \
    "${STAGE_DIR}/usr/share/pixmaps" \
    "${STAGE_DIR}/usr/share/doc/raspi-thiruvalluvar" \
    "${STAGE_DIR}/lib/systemd/system" \
    "${AR_WORK_DIR}"

install -m 0755 "${MAIN_BIN}" "${STAGE_DIR}/usr/bin/raspi-thiruvalluvar"
ln -s raspi-thiruvalluvar "${STAGE_DIR}/usr/bin/kural-app"
install -m 0755 "${AUDIO_BIN}" "${STAGE_DIR}/usr/bin/raspi-thiruvalluvar-audio-test"

if [[ -x "${AI_CLI_BIN}" ]]; then
    install -m 0755 "${AI_CLI_BIN}" "${STAGE_DIR}/usr/bin/raspi-thiruvalluvar-cli"
fi
if [[ -x "${KURAL_CLI_BIN}" ]]; then
    install -m 0755 "${KURAL_CLI_BIN}" "${STAGE_DIR}/usr/bin/kural-cli"
fi
if [[ -x "${INDEX_EMB_BIN}" ]]; then
    install -m 0755 "${INDEX_EMB_BIN}" "${STAGE_DIR}/usr/bin/raspi-thiruvalluvar-index-embeddings"
fi

# Strip ELF symbols cleanly for compact package footprint
STRIP_TOOL=""
if [[ "${DEB_ARCH}" == "${DEFAULT_DEB_ARCH}" ]] && command -v strip >/dev/null 2>&1; then
    STRIP_TOOL="strip"
elif [[ "${DEB_ARCH}" == "arm64" ]] && command -v aarch64-linux-gnu-strip >/dev/null 2>&1; then
    STRIP_TOOL="aarch64-linux-gnu-strip"
fi
if [[ -n "${STRIP_TOOL}" ]]; then
    find "${STAGE_DIR}/usr/bin" -maxdepth 1 -type f -exec "${STRIP_TOOL}" --strip-unneeded {} + 2>/dev/null || true
fi

install -m 0644 "${ROOT_DIR}/data/thirukkural.db" "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/data/thirukkural.db"
install -m 0644 "${ROOT_DIR}/packaging/linux/config.package.toml" "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/config.toml"
install -m 0755 "${ROOT_DIR}/scripts/download_fast_models.sh" "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/scripts/download_fast_models.sh"
install -m 0644 "${ROOT_DIR}/packaging/linux/raspi-thiruvalluvar.desktop" "${STAGE_DIR}/usr/share/applications/raspi-thiruvalluvar.desktop"
install -m 0644 "${ROOT_DIR}/packaging/linux/raspi-thiruvalluvar-kiosk.service" "${STAGE_DIR}/lib/systemd/system/raspi-thiruvalluvar-kiosk.service"

if [[ -f "${ROOT_DIR}/README.md" ]]; then
    install -m 0644 "${ROOT_DIR}/README.md" "${STAGE_DIR}/usr/share/doc/raspi-thiruvalluvar/README.md"
fi

# Practice-mode media (small WAV/WebP/WebM clips): regular files only, no hidden files or symlinks.
if [[ -d "${ROOT_DIR}/assets/practice" ]]; then
    PRACTICE_DST="${STAGE_DIR}/usr/share/raspi-thiruvalluvar/assets/practice"
    install -d -m 0755 "${PRACTICE_DST}"
    while IFS= read -r -d '' practice_rel; do
        install -d -m 0755 "${PRACTICE_DST}/${practice_rel}"
    done < <(cd "${ROOT_DIR}/assets/practice" && find . -mindepth 1 -type d ! -name '.*' ! -path '*/.*' -printf '%P\0')
    while IFS= read -r -d '' practice_rel; do
        install -D -m 0644 "${ROOT_DIR}/assets/practice/${practice_rel}" "${PRACTICE_DST}/${practice_rel}"
    done < <(cd "${ROOT_DIR}/assets/practice" && find . -type f ! -name '.*' ! -path '*/.*' \( -name '*.wav' -o -name '*.webp' -o -name '*.png' -o -name '*.webm' -o -name '*.txt' \) -printf '%P\0')
    find "${PRACTICE_DST}" -type d -exec chmod 0755 {} +
    find "${PRACTICE_DST}" -type f -exec chmod 0644 {} +
fi

for sz in 32 48 64 128 256 512; do
    ICON_SRC="${ROOT_DIR}/packaging/linux/icons/${sz}x${sz}.png"
    if [[ ! -f "${ICON_SRC}" ]]; then
        printf 'ERROR: missing icon %s\n' "${ICON_SRC}" >&2
        exit 1
    fi
    ICON_DEST_DIR="${STAGE_DIR}/usr/share/icons/hicolor/${sz}x${sz}/apps"
    mkdir -p "${ICON_DEST_DIR}"
    install -m 0644 "${ICON_SRC}" "${ICON_DEST_DIR}/raspi-thiruvalluvar.png"
done
install -m 0644 "${ROOT_DIR}/packaging/linux/icons/256x256.png" "${STAGE_DIR}/usr/share/pixmaps/raspi-thiruvalluvar.png"

if [[ "${WITH_MODELS}" -eq 1 ]] && [[ -d "${ROOT_DIR}/models" ]] \
    && [[ -n "$(find "${ROOT_DIR}/models" -type f -print -quit 2>/dev/null)" ]]; then
    mkdir -p "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/models"
    for mitem in manifest.json llm stt_en stt_ta tts vad embeddings reranker; do
        if [[ -f "${ROOT_DIR}/models/${mitem}" ]]; then
            install -Dm644 "${ROOT_DIR}/models/${mitem}" "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/models/${mitem}"
        elif [[ -d "${ROOT_DIR}/models/${mitem}" ]]; then
            while IFS= read -r -d '' src_file; do
                rel_path="${src_file#"${ROOT_DIR}/models/"}"
                install -Dm644 "${src_file}" "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/models/${rel_path}"
            done < <(find -L "${ROOT_DIR}/models/${mitem}" \
                \( -type d \( -name 'backups' -o -name 'backup_prev_*' -o -name '*.backup.*' \) -prune \) \
                -o \( -type f ! -name 'backup_prev_*' ! -name '*.backup.*' -print0 \))
        fi
    done
    find "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/models" -type d -exec chmod 0755 {} +
    find "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/models" -type f -exec chmod 0644 {} +

    if [[ -n "${KURAL_LLAMA_BIN_DIR:-}" ]]; then
        LLAMA_BIN_DIR="${KURAL_LLAMA_BIN_DIR}"
    elif [[ "${DEB_ARCH}" == "amd64" ]] && [[ -x "${ROOT_DIR}/models/bin/x86_64/llama-server" ]]; then
        LLAMA_BIN_DIR="${ROOT_DIR}/models/bin/x86_64"
    else
        LLAMA_BIN_DIR="${ROOT_DIR}/models/bin/${DEB_ARCH}"
    fi
    if [[ -x "${LLAMA_BIN_DIR}/llama-server" ]]; then
        mkdir -p "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/bin"
        cp -a "${LLAMA_BIN_DIR}/." "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/bin/"
        find "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/bin" -type f -exec chmod 0755 {} +
        log "Bundled offline llama-server from ${LLAMA_BIN_DIR}."
    fi
    log "Bundled offline models into package."
fi

# Defensive v4.0.0 isolation guard: shipping packages must remain 100% Pure Rust and backup/extra-GGUF free
GGUF_COUNT="$(find "${STAGE_DIR}" \( -type f -o -type l \) -name '*.gguf' 2>/dev/null | wc -l | tr -d ' ')"
if [[ -e "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/training" ]] \
    || [[ -e "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/training_datasets" ]] \
    || [[ -e "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/eval_lab" ]] \
    || [[ -e "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/.venv" ]] \
    || [[ -e "${STAGE_DIR}/usr/share/raspi-thiruvalluvar/backups" ]] \
    || [[ -n "$(find "${STAGE_DIR}" \( -name '.venv' -o -name 'eval_lab' -o -name 'training' -o -name 'training_datasets' -o -name 'backups' -o -name 'backup_prev_*' -o -name '*.backup.*' -o -name 'rag_traces.jsonl' -o -iname '*valluvarneural*' -o -name '*.py' -o -name '*.pyc' -o -name '*.ipynb' \) -print -quit 2>/dev/null)" ]] \
    || (( GGUF_COUNT > 1 )); then
    printf 'ERROR: dev/training/Python/trace/legacy-voice/backup/extra-GGUF artifacts detected in .deb staging directory (gguf_count=%s)!\n' "${GGUF_COUNT}" >&2
    exit 1
fi

INSTALLED_KB="$(du -sk --exclude="${STAGE_DIR}/DEBIAN" "${STAGE_DIR}" | awk '{print $1}')"

cat > "${STAGE_DIR}/DEBIAN/control" <<EOF
Package: raspi-thiruvalluvar
Version: ${PKG_VERSION}
Section: education
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: Raspi Thiruvalluvar Contributors <https://github.com/ashwin20051222/Raspi-Thiruvalluvar-Ai>
Homepage: https://github.com/ashwin20051222/Raspi-Thiruvalluvar-Ai
Installed-Size: ${INSTALLED_KB}
Depends: libc6, libgomp1, libwebkit2gtk-4.1-0, libgtk-3-0, libasound2t64 | libasound2, libxdo3, libssl3, espeak-ng, fonts-noto-core, fonts-noto-extra
Recommends: alsa-utils, cage, libinput-tools
Description: Offline bilingual Tamil and English Thirukkural companion
 Raspi Thiruvalluvar is a pure-Rust offline desktop and Raspberry Pi kiosk
 application offering all 1,330 Thirukkural couplets with semantic search,
 bilingual commentary, age-adaptive modes, and local speech interaction.
EOF

cat > "${STAGE_DIR}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi

install_desktop_shortcut() {
    desktop_dir="$1"
    [ -d "$desktop_dir" ] || return 0
    [ -f /usr/share/applications/raspi-thiruvalluvar.desktop ] || return 0

    desktop_file="${desktop_dir}/raspi-thiruvalluvar.desktop"
    cp -f /usr/share/applications/raspi-thiruvalluvar.desktop "$desktop_file"
    chmod +x "$desktop_file"

    target_uid="$(stat -c '%u' "$desktop_dir" 2>/dev/null || true)"
    target_gid="$(stat -c '%g' "$desktop_dir" 2>/dev/null || true)"
    if [ -n "$target_uid" ] && [ -n "$target_gid" ]; then
        chown "${target_uid}:${target_gid}" "$desktop_file" 2>/dev/null || true
    fi

    target_user=""
    if [ -n "$target_uid" ]; then
        target_user="$(id -nu "$target_uid" 2>/dev/null || true)"
    fi

    if command -v gio >/dev/null 2>&1; then
        if [ -n "$target_user" ] && [ "$target_user" != "root" ] && [ -n "$target_uid" ]; then
            bus_sock="/run/user/${target_uid}/bus"
            if [ -S "$bus_sock" ] && command -v runuser >/dev/null 2>&1; then
                runuser -u "$target_user" -- env \
                    DBUS_SESSION_BUS_ADDRESS="unix:path=${bus_sock}" \
                    XDG_RUNTIME_DIR="/run/user/${target_uid}" \
                    gio set "$desktop_file" metadata::trusted true >/dev/null 2>&1 || true
            elif [ -S "$bus_sock" ]; then
                KURAL_DESKTOP_FILE="$desktop_file" KURAL_BUS_SOCK="$bus_sock" KURAL_UID="$target_uid" \
                    su -s /bin/sh "$target_user" -c \
                    'DBUS_SESSION_BUS_ADDRESS="unix:path=${KURAL_BUS_SOCK}" XDG_RUNTIME_DIR="/run/user/${KURAL_UID}" gio set "$KURAL_DESKTOP_FILE" metadata::trusted true' >/dev/null 2>&1 || true
            elif command -v runuser >/dev/null 2>&1 && command -v dbus-run-session >/dev/null 2>&1; then
                runuser -u "$target_user" -- dbus-run-session -- \
                    gio set "$desktop_file" metadata::trusted true >/dev/null 2>&1 || true
            else
                gio set "$desktop_file" metadata::trusted true >/dev/null 2>&1 || true
            fi
        else
            gio set "$desktop_file" metadata::trusted true >/dev/null 2>&1 || true
        fi
    fi
}

if [ "$1" = "configure" ]; then
    handled_desktop=""
    if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
        sudo_home="$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6 || true)"
        [ -n "$sudo_home" ] || sudo_home="/home/${SUDO_USER}"
        if [ -d "${sudo_home}/Desktop" ]; then
            install_desktop_shortcut "${sudo_home}/Desktop"
            handled_desktop="${sudo_home}/Desktop"
        fi
    fi

    for user_home in /home/*; do
        [ -d "${user_home}/Desktop" ] || continue
        if [ "${user_home}/Desktop" != "$handled_desktop" ]; then
            install_desktop_shortcut "${user_home}/Desktop"
        fi
    done

    if [ ! -d /usr/share/raspi-thiruvalluvar/models/embeddings ]; then
        echo "Raspi Thiruvalluvar installed."
        echo "To download optional offline voice & semantic models (<350 MB), run:"
        echo "  sudo MODELS_DIR=/usr/share/raspi-thiruvalluvar/models /usr/share/raspi-thiruvalluvar/scripts/download_fast_models.sh"
    fi
fi
EOF

cat > "${STAGE_DIR}/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] && command -v systemctl >/dev/null 2>&1; then
    if systemctl is-active --quiet raspi-thiruvalluvar-kiosk.service 2>/dev/null; then
        systemctl stop raspi-thiruvalluvar-kiosk.service || true
    fi
fi
EOF

cat > "${STAGE_DIR}/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e

case "${1:-}" in
    remove|purge)
        if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
            sudo_home="$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6 || true)"
            [ -n "$sudo_home" ] || sudo_home="/home/${SUDO_USER}"
            rm -f "${sudo_home}/Desktop/raspi-thiruvalluvar.desktop"
        fi
        for user_home in /home/*; do
            rm -f "${user_home}/Desktop/raspi-thiruvalluvar.desktop"
        done
        ;;
esac

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi
EOF

chmod 0644 "${STAGE_DIR}/DEBIAN/control"
chmod 0755 "${STAGE_DIR}/DEBIAN/postinst" "${STAGE_DIR}/DEBIAN/prerm" "${STAGE_DIR}/DEBIAN/postrm"

if command -v md5sum >/dev/null 2>&1; then
    (
        cd "${STAGE_DIR}"
        find usr lib -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum > DEBIAN/md5sums
        chmod 0644 DEBIAN/md5sums
    )
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
OUT_DEB="${OUT_DIR}/raspi-thiruvalluvar_${PKG_VERSION}_${DEB_ARCH}.deb"
rm -f "${OUT_DEB}"

if command -v dpkg-deb >/dev/null 2>&1; then
    log "Building .deb with dpkg-deb -> ${OUT_DEB}"
    if dpkg-deb --help 2>/dev/null | grep -q -- '--root-owner-group'; then
        dpkg-deb --root-owner-group --build "${STAGE_DIR}" "${OUT_DEB}"
    else
        dpkg-deb --build "${STAGE_DIR}" "${OUT_DEB}"
    fi
else
    log "dpkg-deb unavailable on host; building Debian 2.0 archive via GNU ar + tar -> ${OUT_DEB}"
    printf '2.0\n' > "${AR_WORK_DIR}/debian-binary"
    (
        cd "${STAGE_DIR}/DEBIAN"
        tar --numeric-owner --owner=0 --group=0 -czf "${AR_WORK_DIR}/control.tar.gz" .
    )
    if command -v xz >/dev/null 2>&1; then
        DATA_TAR="data.tar.xz"
        (
            cd "${STAGE_DIR}"
            XZ_OPT="${XZ_OPT:--T0 -2}" tar --numeric-owner --owner=0 --group=0 --exclude='./DEBIAN' -cJf "${AR_WORK_DIR}/${DATA_TAR}" .
        )
    else
        DATA_TAR="data.tar.gz"
        (
            cd "${STAGE_DIR}"
            tar --numeric-owner --owner=0 --group=0 --exclude='./DEBIAN' -czf "${AR_WORK_DIR}/${DATA_TAR}" .
        )
    fi
    (
        cd "${AR_WORK_DIR}"
        ar rcSD "${OUT_DEB}" debian-binary control.tar.gz "${DATA_TAR}" 2>/dev/null \
            || ar rc "${OUT_DEB}" debian-binary control.tar.gz "${DATA_TAR}"
    )
fi

SIZE_HR="$(du -sh "${OUT_DEB}" | awk '{print $1}')"
log "Created ${OUT_DEB} (${SIZE_HR})"

