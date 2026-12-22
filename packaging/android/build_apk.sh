#!/usr/bin/env bash
set -euo pipefail

# Reproducible Android APK builder & patcher for Raspi Thiruvalluvar.
#
# Fixes applied automatically on top of Dioxus CLI (dx 0.7.10) output:
#   1. Keeps android.permission.INTERNET strictly for dioxus-desktop's loopback
#      127.0.0.1:0 WebSocket IPC listener (without it, Android strips AID_INET
#      and the app SIGABRTs immediately on launch).
#   2. Installs res/xml/network_security_config.xml denying all external
#      cleartext traffic and permitting cleartext ONLY for 127.0.0.1/localhost.
#   3. Patches generated app/build.gradle.kts (because dx 0.7.10 ignores
#      Dioxus.toml SDK versions) to enforce minSdk=26 (libaaudio.so requirement),
#      targetSdk=35 (or 34 if 35 isn't installed), versionCode, and versionName.
#   4. Fixes app_name in res/values/strings.xml to "Raspi Thiruvalluvar".
#   5. Strips unused lib/arm64-v8a/libc++_shared.so if llvm-readelf -d confirms
#      libmain.so does not NEED it (saves ~9.2 MB).
#   6. Aligns with `zipalign -p 4` and signs/verifies with `apksigner`.
#
# Usage:
#   packaging/android/build_apk.sh [--debug-sign] [--skip-dx] [--apk PATH]
#
# Environment variables:
#   ANDROID_HOME            Android SDK root (default: $HOME/Android/Sdk)
#   ANDROID_NDK_HOME        Android NDK root (default: latest under $ANDROID_HOME/ndk)
#   VERSION_NAME            Override versionName (default: workspace Cargo.toml version)
#   VERSION_CODE            Override versionCode (default: 2)
#   ANDROID_KEYSTORE        Signing keystore path (default: $HOME/.android/raspi-thiruvalluvar.jks)
#   ANDROID_KEY_ALIAS       Signing key alias (default: raspi-thiruvalluvar)
#   ANDROID_KEYSTORE_PASS   Keystore password (never hardcoded; prompt if unset)
#   ANDROID_KEY_PASS        Key password (defaults to ANDROID_KEYSTORE_PASS)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DEBUG_SIGN=0
SKIP_DX=0
PREBUILT_APK=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug-sign)
            DEBUG_SIGN=1
            shift
            ;;
        --skip-dx)
            SKIP_DX=1
            shift
            ;;
        --apk)
            PREBUILT_APK="$2"
            SKIP_DX=1
            shift 2
            ;;
        -h|--help)
            sed -n '3,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
export ANDROID_HOME
export ANDROID_SDK_ROOT="${ANDROID_HOME}"

if [[ ! -d "${ANDROID_HOME}/platforms" ]]; then
    echo "ERROR: ANDROID_HOME (${ANDROID_HOME}) missing platforms/ directory." >&2
    exit 1
fi

if [[ -d "${ANDROID_HOME}/platforms/android-35" ]]; then
    TARGET_SDK=35
elif [[ -d "${ANDROID_HOME}/platforms/android-34" ]]; then
    TARGET_SDK=34
    echo "WARN: android-35 not installed; falling back to targetSdk=34" >&2
else
    echo "ERROR: Neither android-35 nor android-34 is installed in ${ANDROID_HOME}/platforms" >&2
    exit 1
fi

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
    ANDROID_NDK_HOME="$(ls -1d "${ANDROID_HOME}/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${ANDROID_NDK_HOME}" || ! -d "${ANDROID_NDK_HOME}" ]]; then
    echo "ERROR: Android NDK not found. Set ANDROID_NDK_HOME." >&2
    exit 1
fi
export ANDROID_NDK_HOME

BUILD_TOOLS_DIR=""
for cand in $(ls -1d "${ANDROID_HOME}/build-tools/"* 2>/dev/null | sort -Vr); do
    if [[ -x "${cand}/zipalign" && -x "${cand}/apksigner" ]]; then
        BUILD_TOOLS_DIR="${cand}"
        break
    fi
done
if [[ -z "${BUILD_TOOLS_DIR}" ]]; then
    echo "ERROR: No Android build-tools with zipalign + apksigner found in ${ANDROID_HOME}/build-tools" >&2
    exit 1
fi
ZIPALIGN="${BUILD_TOOLS_DIR}/zipalign"
APKSIGNER="${BUILD_TOOLS_DIR}/apksigner"
AAPT2="${BUILD_TOOLS_DIR}/aapt2"
LLVM_READELF="${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"

if [[ -z "${VERSION_NAME:-}" ]]; then
    VERSION_NAME="$(awk -F'"' '/^version *= *"/ {print $2; exit}' "${REPO_ROOT}/Cargo.toml")"
fi
if [[ -z "${VERSION_NAME}" ]]; then
    echo "ERROR: Could not determine VERSION_NAME from Cargo.toml." >&2
    exit 1
fi
VERSION_CODE="${VERSION_CODE:-2}"

MANIFEST_SRC="${REPO_ROOT}/android/AndroidManifest.xml"
if ! grep -q 'android.permission.INTERNET' "${MANIFEST_SRC}"; then
    echo "ERROR: ${MANIFEST_SRC} is missing android.permission.INTERNET (required for Dioxus loopback IPC!)." >&2
    exit 1
fi

OUT_DIR="${REPO_ROOT}/dist/packages"
mkdir -p "${OUT_DIR}"
FINAL_APK="${OUT_DIR}/raspi-thiruvalluvar-${VERSION_NAME}-arm64.apk"

write_network_security_config() {
    local dest="$1"
    mkdir -p "$(dirname "${dest}")"
    cat > "${dest}" <<'EOF'
<?xml version="1.0" encoding="utf-8"?>
<!-- Loopback-only cleartext exception required for Dioxus 0.7.10 local IPC WebSocket.
     All external hosts remain strictly denied (cleartextTrafficPermitted="false"). -->
<network-security-config>
    <base-config cleartextTrafficPermitted="false">
        <trust-anchors>
            <certificates src="system" />
        </trust-anchors>
    </base-config>
    <domain-config cleartextTrafficPermitted="true">
        <domain includeSubdomains="false">127.0.0.1</domain>
        <domain includeSubdomains="false">localhost</domain>
    </domain-config>
</network-security-config>
EOF
}

patch_gradle_project() {
    local proj_dir="$1"
    local gradle_file="${proj_dir}/app/build.gradle.kts"
    local manifest_dst="${proj_dir}/app/src/main/AndroidManifest.xml"
    local nsc_dst="${proj_dir}/app/src/main/res/xml/network_security_config.xml"
    local strings_dst="${proj_dir}/app/src/main/res/values/strings.xml"

    if [[ ! -f "${gradle_file}" ]]; then
        echo "ERROR: Missing generated Gradle file: ${gradle_file}" >&2
        exit 1
    fi

    cp -f "${MANIFEST_SRC}" "${manifest_dst}"
    write_network_security_config "${nsc_dst}"

    if [[ -f "${strings_dst}" ]]; then
        sed -i -E 's|(<string name="app_name">)[^<]*(</string>)|\1Raspi Thiruvalluvar\2|g' "${strings_dst}"
    fi

    # Patch SDK levels & app version explicitly (dx 0.7.10 ignores Dioxus.toml values).
    sed -i -E \
        -e "s/(compileSdk[[:space:]]*=[[:space:]]*)[0-9]+/\1${TARGET_SDK}/g" \
        -e "s/(minSdk[[:space:]]*=[[:space:]]*)[0-9]+/\126/g" \
        -e "s/(targetSdk[[:space:]]*=[[:space:]]*)[0-9]+/\1${TARGET_SDK}/g" \
        -e "s/(versionCode[[:space:]]*=[[:space:]]*)[0-9]+/\1${VERSION_CODE}/g" \
        -e "s/(versionName[[:space:]]*=[[:space:]]*)\"[^\"]*\"/\1\"${VERSION_NAME}\"/g" \
        "${gradle_file}"

    echo "==> Patched ${gradle_file} (minSdk=26, targetSdk=${TARGET_SDK}, versionCode=${VERSION_CODE}, versionName=${VERSION_NAME})"
    grep -E 'compileSdk|minSdk|targetSdk|versionCode|versionName' "${gradle_file}" | sed 's/^/    /'
}

# Step 1: Build via dx CLI unless skipped or given a prebuilt APK.
WORK_APK=""
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kural-apk-build.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ -n "${PREBUILT_APK}" ]]; then
    if [[ ! -f "${PREBUILT_APK}" ]]; then
        echo "ERROR: Prebuilt APK not found: ${PREBUILT_APK}" >&2
        exit 1
    fi
    WORK_APK="${TMP_DIR}/input.apk"
    cp -f "${PREBUILT_APK}" "${WORK_APK}"
else
    if [[ "${SKIP_DX}" -eq 0 ]]; then
        if ! command -v dx >/dev/null 2>&1; then
            echo "ERROR: dx CLI not found in PATH." >&2
            exit 1
        fi
        echo "==> Running dx build for Android arm64 release (${VERSION_NAME}, code ${VERSION_CODE})..."
        dx build --android --release \
            --package kural-app \
            --no-default-features \
            --features mobile \
            --target aarch64-linux-android
    fi

    # Locate generated Gradle project under target/dx/.
    GRADLE_FILE="$(find "${REPO_ROOT}/target/dx" -maxdepth 6 -path "*/app/build.gradle.kts" 2>/dev/null | head -n 1 || true)"
    if [[ -z "${GRADLE_FILE}" ]]; then
        echo "ERROR: Could not find generated app/build.gradle.kts under target/dx/" >&2
        exit 1
    fi
    ANDROID_PROJ_DIR="$(cd "$(dirname "${GRADLE_FILE}")/.." && pwd)"
    patch_gradle_project "${ANDROID_PROJ_DIR}"

    echo "==> Rebuilding release APK with Gradle..."
    (
        cd "${ANDROID_PROJ_DIR}"
        ./gradlew --no-daemon assembleRelease
    )

    BUILT_APK="$(find "${ANDROID_PROJ_DIR}/app/build/outputs/apk/release" -name "*.apk" | head -n 1 || true)"
    if [[ -z "${BUILT_APK}" || ! -f "${BUILT_APK}" ]]; then
        echo "ERROR: Gradle build did not produce a release APK." >&2
        exit 1
    fi
    WORK_APK="${TMP_DIR}/gradle-release.apk"
    cp -f "${BUILT_APK}" "${WORK_APK}"
fi

# Step 2: Strip unused libc++_shared.so if libmain.so does not NEED it.
if unzip -l "${WORK_APK}" | grep -q "lib/arm64-v8a/libc++_shared.so"; then
    if [[ -x "${LLVM_READELF}" ]]; then
        unzip -p "${WORK_APK}" "lib/arm64-v8a/libmain.so" > "${TMP_DIR}/libmain.so"
        if ! "${LLVM_READELF}" -d "${TMP_DIR}/libmain.so" | grep -q 'libc++_shared.so'; then
            echo "==> Stripping unused lib/arm64-v8a/libc++_shared.so (not NEEDED by libmain.so)..."
            zip -d "${WORK_APK}" "lib/arm64-v8a/libc++_shared.so" >/dev/null
        else
            echo "==> Keeping lib/arm64-v8a/libc++_shared.so (referenced by libmain.so)."
        fi
    else
        echo "WARN: llvm-readelf not found at ${LLVM_READELF}; keeping libc++_shared.so" >&2
    fi
fi

# Step 3: Remove stale signature entries before re-aligning and signing.
zip -d "${WORK_APK}" 'META-INF/*.SF' 'META-INF/*.RSA' 'META-INF/*.DSA' 'META-INF/MANIFEST.MF' >/dev/null 2>&1 || true

# Step 4: Align with zipalign -p 4.
ALIGNED_APK="${TMP_DIR}/aligned.apk"
echo "==> Aligning APK (zipalign -p 4)..."
"${ZIPALIGN}" -p -f 4 "${WORK_APK}" "${ALIGNED_APK}"

# Step 5: Sign with apksigner (v1 + v2 + v3).
if [[ "${DEBUG_SIGN}" -eq 1 ]]; then
    KEYSTORE="${ANDROID_KEYSTORE:-$HOME/.android/debug.keystore}"
    KEY_ALIAS="${ANDROID_KEY_ALIAS:-androiddebugkey}"
    KS_PASS="${ANDROID_KEYSTORE_PASS:-android}"
    KEY_PASS="${ANDROID_KEY_PASS:-android}"
else
    KEYSTORE="${ANDROID_KEYSTORE:-$HOME/.android/raspi-thiruvalluvar.jks}"
    KEY_ALIAS="${ANDROID_KEY_ALIAS:-raspi-thiruvalluvar}"
    KS_PASS="${ANDROID_KEYSTORE_PASS:-}"
    KEY_PASS="${ANDROID_KEY_PASS:-}"
fi

if [[ ! -f "${KEYSTORE}" ]]; then
    echo "ERROR: Keystore not found at ${KEYSTORE}." >&2
    echo "       Pass --debug-sign to use debug.keystore, or set ANDROID_KEYSTORE." >&2
    exit 1
fi

echo "==> Signing APK with ${KEYSTORE} (alias: ${KEY_ALIAS})..."
SIGN_ARGS=(
    sign
    --ks "${KEYSTORE}"
    --ks-key-alias "${KEY_ALIAS}"
    --v1-signing-enabled true
    --v2-signing-enabled true
    --v3-signing-enabled true
    --out "${FINAL_APK}"
)
if [[ -n "${KS_PASS}" ]]; then
    SIGN_ARGS+=(--ks-pass "env:ANDROID_KEYSTORE_PASS")
    export ANDROID_KEYSTORE_PASS="${KS_PASS}"
fi
if [[ -n "${KEY_PASS}" ]]; then
    SIGN_ARGS+=(--key-pass "env:ANDROID_KEY_PASS")
    export ANDROID_KEY_PASS="${KEY_PASS}"
fi
"${APKSIGNER}" "${SIGN_ARGS[@]}" "${ALIGNED_APK}"

echo "==> Verifying signature..."
"${APKSIGNER}" verify --verbose "${FINAL_APK}" | head -n 12

if [[ -x "${AAPT2}" ]]; then
    echo "==> APK badging summary:"
    "${AAPT2}" dump badging "${FINAL_APK}" | grep -E "^(package:|minSdkVersion:|targetSdkVersion:|uses-permission:|application-label:)" | head -n 15
fi

ls -lh "${FINAL_APK}"
echo "==> DONE: ${FINAL_APK}"
