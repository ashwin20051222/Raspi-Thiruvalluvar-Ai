#!/usr/bin/env bash
# Builds and verifies an Ubuntu 22.04/24.04 x86_64 (amd64) .deb for Raspi Thiruvalluvar.
# Does NOT upload, publish, or push anything.
#
# When run on a non-Ubuntu host (e.g. Arch Linux), automatically builds inside an Ubuntu 24.04
# container via podman or docker (using cached `ubuntu:latest` when available).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist/packages"
WITH_MODELS=1
CONTAINER_IMAGE="${UBUNTU_BUILD_IMAGE:-}"
IN_CONTAINER=0

usage() {
    cat <<'EOF'
Usage: build_deb_ubuntu_amd64.sh [OPTIONS]

Options:
  --no-models            Build slim .deb without bundling models/
  --image <IMAGE>        Override Ubuntu container image (default: cached ubuntu:latest or ubuntu:24.04)
  --out-dir <DIR>        Output directory (default: dist/packages)
  --in-container         Internal flag: run build directly inside current Ubuntu environment
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-models)
            WITH_MODELS=0
            shift
            ;;
        --image)
            CONTAINER_IMAGE="${2:-}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="${2:-}"
            shift 2
            ;;
        --in-container)
            IN_CONTAINER=1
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

PKG_VERSION="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${ROOT_DIR}/Cargo.toml")"
PKG_VERSION="${PKG_VERSION:-5.0.0}"

is_ubuntu_native() {
    [[ -f /etc/os-release ]] && grep -qi '^ID=ubuntu' /etc/os-release
}

verify_deb() {
    local deb_path="$1"
    if [[ ! -f "${deb_path}" ]]; then
        printf 'ERROR: expected .deb missing: %s\n' "${deb_path}" >&2
        exit 1
    fi

    local control contents leaks gguf_count
    control="$(dpkg-deb -I "${deb_path}")"
    contents="$(dpkg-deb -c "${deb_path}")"

    grep -q '^ Architecture: amd64$' <<<"${control}" || {
        printf 'ERROR: .deb Architecture is not amd64\n' >&2
        exit 1
    }
    grep -q 'libwebkit2gtk-4.1-0' <<<"${control}" || {
        printf 'ERROR: missing libwebkit2gtk-4.1-0 in Depends\n' >&2
        exit 1
    }
    grep -q 'libasound2t64 | libasound2' <<<"${control}" || {
        printf 'ERROR: missing libasound2t64 | libasound2 in Depends\n' >&2
        exit 1
    }
    grep -q 'usr/share/raspi-thiruvalluvar/assets/practice/' <<<"${contents}" || {
        printf 'ERROR: assets/practice/ missing from .deb\n' >&2
        exit 1
    }
    grep -q 'usr/bin/raspi-thiruvalluvar' <<<"${contents}" || {
        printf 'ERROR: usr/bin/raspi-thiruvalluvar missing from .deb\n' >&2
        exit 1
    }

    if [[ "${WITH_MODELS}" -eq 1 ]]; then
        for req_dir in embeddings llm reranker stt_en stt_ta tts vad; do
            grep -q "usr/share/raspi-thiruvalluvar/models/${req_dir}/" <<<"${contents}" || {
                printf 'ERROR: models/%s/ missing from .deb\n' "${req_dir}" >&2
                exit 1
            }
        done
        local bad_modes
        bad_modes="$(awk '$6 ~ /usr\/share\/raspi-thiruvalluvar\/models\// && $1 ~ /^-/ && $1 != "-rw-r--r--" { print $1 " " $6 }' <<<"${contents}")"
        if [[ -n "${bad_modes}" ]]; then
            printf 'ERROR: non-0644 model files detected:\n%s\n' "${bad_modes}" >&2
            exit 1
        fi
        gguf_count="$(grep -cE '\.gguf$' <<<"${contents}" || true)"
        if (( gguf_count != 1 )); then
            printf 'ERROR: expected exactly 1 .gguf model in .deb, found %s\n' "${gguf_count}" >&2
            exit 1
        fi
    fi

    leaks="$(grep -E '(^|/)(training|training_datasets|eval_lab|\.venv|backups|backup_prev_[^/]*|rag_traces\.jsonl)(/|$)|valluvarneural|\.py$|\.pyc$|\.ipynb$|\.backup\.' <<<"${contents}" || true)"
    if [[ -n "${leaks}" ]]; then
        printf 'ERROR: LEAKS DETECTED in .deb:\n%s\n' "${leaks}" >&2
        exit 1
    fi

    printf '[verify_deb] ARCH=amd64 VERSION=%s WITH_MODELS=%s LEAKS=NONE\n' "${PKG_VERSION}" "${WITH_MODELS}"
    printf '[verify_deb] File: %s (%s bytes)\n' "${deb_path}" "$(stat -c '%s' "${deb_path}")"
}

run_native_build() {
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/kural-build}"
    export CARGO_INCREMENTAL=0
    export DEBIAN_FRONTEND=noninteractive

    if ! command -v dpkg-deb >/dev/null 2>&1 || ! pkg-config --exists webkit2gtk-4.1 2>/dev/null; then
        if ! apt-get update; then
            # Some networks return 403 on archive.ubuntu.com; fall back to official kernel.org mirror.
            for src in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
                if [[ -f "${src}" ]]; then
                    sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.edge.kernel.org/ubuntu|g' "${src}"
                    sed -i 's|http://in.archive.ubuntu.com/ubuntu|http://mirrors.edge.kernel.org/ubuntu|g' "${src}"
                fi
            done
            apt-get update
        fi
        apt-get install -y --no-install-recommends \
            build-essential pkg-config curl git ca-certificates cmake file \
            libwebkit2gtk-4.1-dev libgtk-3-dev libasound2-dev libudev-dev libxdo-dev \
            libonig-dev libssl-dev libsqlite3-dev libgomp1 espeak-ng dpkg-dev
    fi

    if ! command -v cargo >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
        # shellcheck disable=SC1091
        source "${HOME}/.cargo/env"
    fi

    local deb_args=(--arch amd64 --build --out-dir "${OUT_DIR}")
    if [[ "${WITH_MODELS}" -eq 1 ]]; then
        deb_args+=(--with-models)
    fi

    "${ROOT_DIR}/packaging/linux/build_deb.sh" "${deb_args[@]}"

    local out_deb="${OUT_DIR}/raspi-thiruvalluvar_${PKG_VERSION}_amd64.deb"
    verify_deb "${out_deb}"

    if [[ -x "${ROOT_DIR}/models/bin/x86_64/llama-server" ]]; then
        if LD_LIBRARY_PATH="${ROOT_DIR}/models/bin/x86_64" ldd "${ROOT_DIR}/models/bin/x86_64/llama-server" | grep -qi 'not found'; then
            printf 'ERROR: unresolved shared libraries for bundled llama-server in Ubuntu!\n' >&2
            LD_LIBRARY_PATH="${ROOT_DIR}/models/bin/x86_64" ldd "${ROOT_DIR}/models/bin/x86_64/llama-server" >&2
            exit 1
        fi
        printf '[verify_deb] Bundled llama-server shared libraries verified clean in Ubuntu.\n'
    fi
}

if [[ "${IN_CONTAINER}" -eq 1 ]] || is_ubuntu_native; then
    run_native_build
    exit 0
fi

CONTAINER_BIN="$(command -v podman || command -v docker || true)"
if [[ -z "${CONTAINER_BIN}" ]]; then
    printf 'ERROR: Neither podman nor docker found on non-Ubuntu host.\n' >&2
    exit 1
fi

if [[ -z "${CONTAINER_IMAGE}" ]]; then
    if "${CONTAINER_BIN}" image exists docker.io/library/ubuntu:latest 2>/dev/null; then
        CONTAINER_IMAGE="docker.io/library/ubuntu:latest"
    else
        CONTAINER_IMAGE="ubuntu:24.04"
    fi
fi

mkdir -p "${OUT_DIR}"
ABS_OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

VOLUME_ARGS=(
    -v "${ROOT_DIR}:/work:Z"
    -v "${ABS_OUT_DIR}:/out:Z"
)

# Mount host symlink targets for stt_ta and vad read-only if models/ uses system symlinks.
for link_name in stt_ta vad; do
    link_path="${ROOT_DIR}/models/${link_name}"
    if [[ -L "${link_path}" ]]; then
        target="$(readlink -f "${link_path}" 2>/dev/null || true)"
        if [[ -n "${target}" && -d "${target}" ]]; then
            raw_target="$(readlink "${link_path}")"
            if [[ "${raw_target}" = /* ]]; then
                VOLUME_ARGS+=(-v "${target}:${raw_target}:ro,Z")
            fi
        fi
    fi
done

# Persistent host-side caches avoid re-downloading rustup/crates on repeated builds.
HOST_CARGO_CACHE="${HOME}/.cache/kural-ubuntu-amd64-cargo"
HOST_RUSTUP_CACHE="${HOME}/.cache/kural-ubuntu-amd64-rustup"
HOST_BUILD_CACHE="${HOME}/.cache/kural-ubuntu-amd64-target"
mkdir -p "${HOST_CARGO_CACHE}" "${HOST_RUSTUP_CACHE}" "${HOST_BUILD_CACHE}"
VOLUME_ARGS+=(
    -v "${HOST_CARGO_CACHE}:/root/.cargo:Z"
    -v "${HOST_RUSTUP_CACHE}:/root/.rustup:Z"
    -v "${HOST_BUILD_CACHE}:/tmp/kural-build:Z"
)

ENV_ARGS=(
    -e CARGO_HOME=/root/.cargo
    -e RUSTUP_HOME=/root/.rustup
    -e CARGO_TARGET_DIR=/tmp/kural-build
    -e PATH="/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)

# Reuse cached sherpa-onnx static lib archive if present on host (avoids flaky TLS downloads).
HOST_SHERPA_LIB_DIR="${HOME}/.cache/kural-build/sherpa-onnx-prebuilt/sherpa-onnx-v2.0.3-linux-x64-static-lib/lib"
HOST_SHERPA_ARCHIVE_DIR="${HOME}/.cache/kural-build/sherpa-onnx-prebuilt"
if [[ -d "${HOST_SHERPA_LIB_DIR}" ]]; then
    VOLUME_ARGS+=(-v "${HOST_SHERPA_LIB_DIR}:/sherpa-lib:ro,Z")
    ENV_ARGS+=(-e SHERPA_ONNX_LIB_DIR=/sherpa-lib)
elif [[ -d "${HOST_SHERPA_ARCHIVE_DIR}" ]]; then
    VOLUME_ARGS+=(-v "${HOST_SHERPA_ARCHIVE_DIR}:/sherpa-archive:ro,Z")
    ENV_ARGS+=(-e SHERPA_ONNX_ARCHIVE_DIR=/sherpa-archive)
fi

INNER_FLAGS=(--in-container --out-dir /out)
if [[ "${WITH_MODELS}" -eq 0 ]]; then
    INNER_FLAGS+=(--no-models)
fi

printf '[build_deb_ubuntu_amd64] Building inside %s via %s...\n' "${CONTAINER_IMAGE}" "${CONTAINER_BIN}"
"${CONTAINER_BIN}" run --rm \
    "${ENV_ARGS[@]}" \
    "${VOLUME_ARGS[@]}" \
    -w /work \
    "${CONTAINER_IMAGE}" \
    bash /work/packaging/linux/build_deb_ubuntu_amd64.sh "${INNER_FLAGS[@]}"

OUT_DEB="${ABS_OUT_DIR}/raspi-thiruvalluvar_${PKG_VERSION}_amd64.deb"
(
    cd "${ABS_OUT_DIR}"
    sha256sum "$(basename "${OUT_DEB}")" > "SHA256SUMS_ubuntu_amd64_v${PKG_VERSION}"
)
printf '[build_deb_ubuntu_amd64] Done! Checksum written to %s/SHA256SUMS_ubuntu_amd64_v%s\n' "${ABS_OUT_DIR}" "${PKG_VERSION}"
