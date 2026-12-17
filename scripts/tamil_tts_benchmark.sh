#!/usr/bin/env bash
set -euo pipefail

# Fixed 10-sentence Tamil human-listening & RTF benchmark across classical couplets,
# Aytham (ஃ), retroflex consonants (ழ/ள/ற/ண), Kids/Youth/Adult registers, numbers, and mixed terms.
# Usage: scripts/tamil_tts_benchmark.sh [label] [models_dir]

LABEL="${1:-baseline_mms_tam}"
MODELS_DIR="${2:-models}"
OUT_DIR="/tmp/tamil_tts_bench_${LABEL}"
BIN_DIR="${CARGO_TARGET_DIR:-/var/tmp/kural-build}/release"
AI_CLI="${BIN_DIR}/ai_cli"
AUDIO_TEST="${BIN_DIR}/audio_test"

if [[ ! -x "$AI_CLI" || ! -x "$AUDIO_TEST" ]]; then
  echo "ERROR: release binaries missing under ${BIN_DIR}. Build with:"
  echo "  CARGO_TARGET_DIR=/var/tmp/kural-build cargo build --release --bin ai_cli --bin audio_test"
  exit 1
fi

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

SENTENCES=(
  $'01_kural1_classical|அகர முதல எழுத்தெல்லாம்\nஆதி பகவன் முதற்றே உலகு'
  $'02_aytham_classical|அஃது உடையார் எஃகு போல் இஃது அறிவார்.'
  $'03_kural131_retroflex|ஒழுக்கம் விழுப்பம் தரலான்\nஒழுக்கம் உயிரினும் ஓம்பப் படும்'
  $'04_kids_story|ஒரு அழகிய தோட்டத்தில் குட்டிப் பறவை உண்மை பேசிக் கொண்டிருந்தது; அதனால் எல்லோரும் அதனை நேசித்தனர்.'
  $'05_youth_advice|தேர்வு நேரத்தில் தினமும் சிறிது நேரம் மனதை அமைதியாக வைத்துப் படித்தால், வெற்றி நிச்சயம் கிடைக்கும்.'
  $'06_adult_scholar|மு.வ. உரையில், ஒழுக்கமே வாழ்க்கையின் உயர்ந்த செல்வம் எனத் தெளிவாகக் கூறப்படுகிறது.'
  $'07_tamil_numbers|குறள் 423 மற்றும் 1330 குறள்கள், 100% அறிவுக் கருவூலமாக உள்ளன.'
  $'08_mixed_acronyms|திருவள்ளுவர் AI இணையம் இன்றி Wi-Fi இல்லாமலும் இயங்கும் எளிய UI கொண்டுள்ளது.'
  $'09_clause_question|அன்பு என்றால் என்ன, அது நம் குடும்பத்தையும் நட்பையும் எப்படி வளர்க்கிறது?'
  $'10_conversational_closing|வணக்கம்! இன்று நீங்கள் கற்ற குறளைப் போலவே அன்போடும் ஒழுக்கத்தோடும் நலமாக இருங்கள்.'
)

COMBINED_TXT=""
for item in "${SENTENCES[@]}"; do
  NAME="${item%%|*}"
  TEXT="${item#*|}"
  RAW_WAV="${OUT_DIR}/${NAME}_raw.wav"
  OUT_WAV="${OUT_DIR}/${NAME}_48k.wav"

  SYNTH_OUT=$("$AI_CLI" synthesize "$TEXT" --lang ta --model-dir "$MODELS_DIR" -o "$RAW_WAV")
  COND_OUT=$("$AUDIO_TEST" --condition-wav "$RAW_WAV" "$OUT_WAV")

  STATS=$(python3 - "$RAW_WAV" "$SYNTH_OUT" <<'PY'
import re, sys, wave
wav_path, synth_line = sys.argv[1], sys.argv[2]
with wave.open(wav_path, "rb") as w:
    frames = w.getnframes()
    sr = w.getframerate()
dur_s = frames / max(sr, 1)
m = re.search(r"in ([0-9.]+) ms", synth_line)
synth_ms = float(m.group(1)) if m else 0.0
rtf = (synth_ms / 1000.0) / dur_s if dur_s > 0 else 0.0
print(f"sr={sr} dur={dur_s:.2f}s synth={synth_ms:.1f}ms rtf={rtf:.3f}")
PY
)
  echo "[$NAME] $STATS | $COND_OUT"
  COMBINED_TXT+="${TEXT}"$'\n'
done

COMBINED_RAW="${OUT_DIR}/00_all_10_sentences_raw.wav"
COMBINED_48K="${OUT_DIR}/00_all_10_sentences_48k.wav"
"$AI_CLI" synthesize "$COMBINED_TXT" --lang ta --model-dir "$MODELS_DIR" -o "$COMBINED_RAW"
"$AUDIO_TEST" --condition-wav "$COMBINED_RAW" "$COMBINED_48K"
echo "Benchmark WAVs saved to: ${OUT_DIR}"
