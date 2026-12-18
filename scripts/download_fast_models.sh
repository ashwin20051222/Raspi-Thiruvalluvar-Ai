#!/usr/bin/env bash
# Idempotent Phase 4/6 offline model downloader for Raspi Thiruvalluvar.
# Verifies non-empty assets, prunes redundant FP32/test payloads, locks/checks SHA256SUMS.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"
DOWNLOAD_LLM="${DOWNLOAD_LLM:-1}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

MAX_MODELS_MB="${MAX_MODELS_MB:-2200}"

log() {
    printf '[models] %s\n' "$*"
}

fetch_file() {
    local url="$1"
    local dest="$2"
    if [[ -s "${dest}" ]]; then
        log "cached: ${dest#"${ROOT_DIR}/"}"
        return 0
    fi
    mkdir -p "$(dirname "${dest}")"
    local part="${dest}.part"
    log "downloading: ${url}"
    curl -fL --retry 3 --retry-delay 2 --connect-timeout 15 -o "${part}" "${url}"
    if [[ ! -s "${part}" ]]; then
        printf 'ERROR: downloaded file is empty: %s\n' "${url}" >&2
        exit 1
    fi
    mv "${part}" "${dest}"
}

extract_tar_bz2_once() {
    local url="$1"
    local dest_dir="$2"
    local prune_fp32="${3:-0}"
    local tokens_glob="${4:-tokens.txt}"
    if [[ ! -L "${dest_dir}" ]] \
        && [[ -n "$(find "${dest_dir}" -maxdepth 3 -name "${tokens_glob}" -print -quit 2>/dev/null)" ]] \
        && [[ -n "$(find "${dest_dir}" -maxdepth 3 -name "*.onnx" -print -quit 2>/dev/null)" ]]; then
        log "cached dir: ${dest_dir#"${ROOT_DIR}/"}"
        return 0
    fi

    local stage_dir="${TMP_DIR}/extract_$(basename "${dest_dir}")"
    rm -rf "${stage_dir}"
    mkdir -p "${stage_dir}"

    local archive="${TMP_DIR}/$(basename "${url}")"
    log "downloading archive: ${url}"
    curl -fL --retry 3 --retry-delay 2 --connect-timeout 15 -o "${archive}" "${url}"
    tar -xjf "${archive}" -C "${stage_dir}"
    rm -f "${archive}"

    # Prune sample test WAVs not needed at runtime
    find "${stage_dir}" -type d -name "test_wavs" -exec rm -rf {} +

    # Strip redundant FP32 .onnx models whenever an INT8 sibling exists
    if [[ "${prune_fp32}" -eq 1 ]]; then
        while IFS= read -r -d '' int8_file; do
            local fp32_sibling="${int8_file%.int8.onnx}.onnx"
            if [[ -f "${fp32_sibling}" ]]; then
                rm -f "${fp32_sibling}"
            fi
        done < <(find "${stage_dir}" -type f -name "*.int8.onnx" -print0)
    fi

    if [[ -z "$(find "${stage_dir}" -maxdepth 4 -name "${tokens_glob}" -print -quit)" ]] \
        || [[ -z "$(find "${stage_dir}" -maxdepth 4 -name "*.onnx" -print -quit)" ]]; then
        printf 'ERROR: extracted archive missing %s or .onnx: %s\n' "${tokens_glob}" "${url}" >&2
        exit 1
    fi

    # Atomic replace into destination directory (remove symlink if present before replacing)
    rm -rf "${dest_dir}"
    mkdir -p "$(dirname "${dest_dir}")"
    mv "${stage_dir}" "${dest_dir}"
}

log "target directory: ${MODELS_DIR}"
mkdir -p \
    "${MODELS_DIR}/embeddings" \
    "${MODELS_DIR}/vad" \
    "${MODELS_DIR}/stt_en" \
    "${MODELS_DIR}/stt_ta" \
    "${MODELS_DIR}/tts/en" \
    "${MODELS_DIR}/tts/ta" \
    "${MODELS_DIR}/llm"

# 1. Semantic INT8 Embeddings (~64 MB)
EMB_BASE="https://huggingface.co/777Radik/potion-multilingual-128M-int8/resolve/main"
fetch_file "${EMB_BASE}/model.safetensors" "${MODELS_DIR}/embeddings/model.safetensors"
fetch_file "${EMB_BASE}/tokenizer.json" "${MODELS_DIR}/embeddings/tokenizer.json"
fetch_file "${EMB_BASE}/config.json" "${MODELS_DIR}/embeddings/config.json"

# 2. Silero VAD (~644 KB)
fetch_file \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" \
    "${MODELS_DIR}/vad/silero_vad.onnx"

# 3. Offline English Whisper tiny.en INT8 STT (~99 MB after pruning test_wavs & FP32 weights)
extract_tar_bz2_once \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2" \
    "${MODELS_DIR}/stt_en" \
    1 \
    "tiny.en-tokens.txt"

# 4. Offline Tamil NeMo CTC INT8 STT (~138 MB)
TA_STT_BASE="https://huggingface.co/csndhanasekar/sherpa-onnx-indicconformer-ta-int8/resolve/main"
fetch_file "${TA_STT_BASE}/model.int8.onnx" "${MODELS_DIR}/stt_ta/model.int8.onnx"
fetch_file "${TA_STT_BASE}/tokens.txt" "${MODELS_DIR}/stt_ta/tokens.txt"

# 5. English Piper VITS Medium Neural TTS (~63 MB)
extract_tar_bz2_once \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium.tar.bz2" \
    "${MODELS_DIR}/tts/en" \
    0

# 6. Tamil Native Character VITS TTS (vits-mms-tam, ~109 MB, zero espeak-ng)
TA_MMS_BASE="https://huggingface.co/willwade/mms-tts-multilingual-models-onnx/resolve/main/tam"
mkdir -p "${MODELS_DIR}/tts/ta/vits-mms-tam"
fetch_file \
    "${TA_MMS_BASE}/model.onnx" \
    "${MODELS_DIR}/tts/ta/vits-mms-tam/model.onnx"
fetch_file \
    "${TA_MMS_BASE}/tokens.txt" \
    "${MODELS_DIR}/tts/ta/vits-mms-tam/tokens.txt"

# 7. Local Bilingual 2B Q4_K_M GGUF LLM (`unsloth/Qwen3.5-2B-GGUF`, ~1.28 GB)
if [[ "${DOWNLOAD_LLM}" -eq 1 ]]; then
    LLM_BASE="https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main"
    fetch_file \
        "${LLM_BASE}/Qwen3.5-2B-Q4_K_M.gguf" \
        "${MODELS_DIR}/llm/Qwen3.5-2B-Q4_K_M.gguf"
fi

snapshot_ta_tts_checksums() {
    if [[ ! -d "${MODELS_DIR}/tts/ta" ]]; then
        return 0
    fi
    (
        cd "${MODELS_DIR}/tts/ta"
        find . -type f \( -name "*.onnx" -o -name "*.json" -o -name "tokens.txt" \) \
            | sort | xargs -r sha256sum
    )
}

patch_tamil_piper_onnx() {
    local ta_dir="${MODELS_DIR}/tts/ta"
    local ai_cli_bin=""
    local target_dir="${CARGO_TARGET_DIR:-/tmp/kural-build}"

    if [[ -x "${target_dir}/release/ai_cli" ]]; then
        ai_cli_bin="${target_dir}/release/ai_cli"
    elif [[ -x "/tmp/kural-build/release/ai_cli" ]]; then
        ai_cli_bin="/tmp/kural-build/release/ai_cli"
    elif command -v thiruvalluvar-ai-ai-cli >/dev/null 2>&1; then
        ai_cli_bin="$(command -v thiruvalluvar-ai-ai-cli)"
    elif command -v thiruvalluvar-ai-cli >/dev/null 2>&1; then
        ai_cli_bin="$(command -v thiruvalluvar-ai-cli)"
    elif command -v ai_cli >/dev/null 2>&1; then
        ai_cli_bin="$(command -v ai_cli)"
    fi

    if [[ -n "${ai_cli_bin}" ]]; then
        if "${ai_cli_bin}" --help 2>/dev/null | grep -q 'patch-piper-onnx'; then
            log "patching Tamil Piper ONNX metadata via ${ai_cli_bin}..."
            "${ai_cli_bin}" patch-piper-onnx "${ta_dir}"
        else
            log "WARN: ${ai_cli_bin} does not support patch-piper-onnx; skipping Piper ONNX patch."
        fi
        return 0
    fi

    if command -v cargo >/dev/null 2>&1 && [[ -f "${ROOT_DIR}/Cargo.toml" ]]; then
        log "patching Tamil Piper ONNX metadata via cargo run (ai_cli patch-piper-onnx)..."
        if ! (
            cd "${ROOT_DIR}"
            CARGO_TARGET_DIR="${target_dir}" CARGO_INCREMENTAL=0 \
                cargo run --release -p kural-ai --features cli --bin ai_cli -- \
                patch-piper-onnx "${ta_dir}"
        ); then
            log "WARN: cargo run ai_cli patch-piper-onnx failed (offline or missing toolchain); continuing without patching tts/ta."
        fi
        return 0
    fi

    log "WARN: ai_cli and Cargo toolchain unavailable; skipping patch-piper-onnx on ${ta_dir}."
}

TA_SUMS_BEFORE="$(snapshot_ta_tts_checksums)"
patch_tamil_piper_onnx
TA_SUMS_AFTER="$(snapshot_ta_tts_checksums)"

# Verify or record SHA256 checksums for tamper/corruption detection on subsequent runs
CHECKSUM_FILE="${MODELS_DIR}/SHA256SUMS"
if [[ -f "${CHECKSUM_FILE}" ]] && [[ "${TA_SUMS_BEFORE}" == "${TA_SUMS_AFTER}" ]]; then
    log "verifying cached model checksums against ${CHECKSUM_FILE#"${ROOT_DIR}/"}..."
    (cd "${MODELS_DIR}" && sha256sum -c "${CHECKSUM_FILE}" >/dev/null)
else
    log "recording model SHA256 manifest at ${CHECKSUM_FILE#"${ROOT_DIR}/"}..."
    (
        cd "${MODELS_DIR}"
        find . -type f \( -name "*.onnx" -o -name "*.safetensors" -o -name "*tokens.txt" -o -name "*.json" \) \
            | sort | xargs sha256sum > "${CHECKSUM_FILE}"
    )
fi

TOTAL_MB="$(du -sm "${MODELS_DIR}" | awk '{print $1}')"
log "total models/ size: ${TOTAL_MB} MB (budget <= ${MAX_MODELS_MB} MB)"
if (( TOTAL_MB > MAX_MODELS_MB )); then
    printf 'ERROR: models/ size (%s MB) exceeds %s MB budget\n' "${TOTAL_MB}" "${MAX_MODELS_MB}" >&2
    exit 1
fi
log "all Phase 4/6 offline models verified."
