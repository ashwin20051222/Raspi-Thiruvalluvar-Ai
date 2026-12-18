use crate::{RetryReason, normalize_nfc, normalize_nfc_trimmed};

/// Immutable bilingual UI/TTS copy pair (`ta` / `en`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BilingualCopy {
    pub ta: &'static str,
    pub en: &'static str,
}

/// Out-of-scope refusal displayed in `AiChat` (`Synopsis.pdf` literary boundary).
pub const OOS_CHAT_REFUSAL: BilingualCopy = BilingualCopy {
    ta: "மன்னிக்கவும், திருவள்ளுவர் அறிவுத்துணை திருக்குறள், அதன் உரைகள் மற்றும் திருவள்ளுவர் வரலாறு தொடர்பான கேள்விகளுக்கு மட்டுமே பதிலளிக்கும்.",
    en: "Thiruvalluvar AI only answers questions about Thirukkural couplets, commentaries, and Thiruvalluvar's biography.",
};

/// Concise (`<= 12` word) spoken out-of-scope TTS prompt for hands-free voice queries.
pub const OOS_VOICE_TTS_REFUSAL: BilingualCopy = BilingualCopy {
    ta: "திருக்குறள் தொடர்பான கேள்விகளுக்கு மட்டுமே என்னால் உதவ முடியும்.",
    en: "I can only help with questions about the Thirukkural.",
};

/// Fallback notice shown when `Parimel` is unavailable (`#395` and `#648`).
pub const PARIMEL_FALLBACK_NOTICE: BilingualCopy = BilingualCopy {
    ta: "இந்தக் குறளுக்குப் பரிமேலழகர் உரை இல்லை; மு.வ. உரை காட்டப்படுகிறது.",
    en: "Parimelazhagar commentary is unavailable for this Kural; showing Mu. Va. instead.",
};

/// Validation error when a voice/input Kural number falls outside `1..=1330`.
pub const VOICE_KURAL_RANGE_ERROR: BilingualCopy = BilingualCopy {
    ta: "குறள் எண் 1 முதல் 1330 வரை மட்டுமே இருக்க வேண்டும்.",
    en: "Kural number must be between 1 and 1330.",
};

/// Validation error when an Adhikaram number falls outside `1..=133`.
pub const VOICE_ADHIKARAM_RANGE_ERROR: BilingualCopy = BilingualCopy {
    ta: "அதிகாரம் எண் 1 முதல் 133 வரை மட்டுமே இருக்க வேண்டும்.",
    en: "Adhikaram number must be between 1 and 133.",
};

/// Status toast shown when replaying the last cached TTS clip.
pub const REPLAY_AUDIO_NOTICE: BilingualCopy = BilingualCopy {
    ta: "மீண்டும் ஒலிக்கிறது...",
    en: "Replaying audio...",
};

/// Status toast shown when replaying the user's captured voice turn.
pub const REPLAY_USER_VOICE_NOTICE: BilingualCopy = BilingualCopy {
    ta: "உங்கள் குரல் மீண்டும் ஒலிக்கிறது...",
    en: "Replaying your voice...",
};

/// Status toast shown when replaying a full Voice-to-Voice exchange.
pub const REPLAY_FULL_EXCHANGE_NOTICE: BilingualCopy = BilingualCopy {
    ta: "முழு உரையாடலும் ஒலிக்கிறது...",
    en: "Replaying conversation...",
};

/// Friendly info notice when no TTS/voice audio has been cached yet.
pub const NOTHING_TO_REPLAY_NOTICE: BilingualCopy = BilingualCopy {
    ta: "மீண்டும் ஒலிக்க எதுவும் இல்லை.",
    en: "Nothing to replay yet.",
};

/// Notice when Auto-Speak Text is turned on.
pub const AUTO_SPEAK_ON_NOTICE: BilingualCopy = BilingualCopy {
    ta: "தானியங்கி பதில் குரல்: இயக்கப்பட்டது.",
    en: "Auto-Speak Text: ON.",
};

/// Notice when Auto-Speak Text is turned off.
pub const AUTO_SPEAK_OFF_NOTICE: BilingualCopy = BilingualCopy {
    ta: "தானியங்கி பதில் குரல்: நிறுத்தப்பட்டது.",
    en: "Auto-Speak Text: OFF.",
};

/// Notice when Voice-to-Voice hands-free loop is enabled.
pub const VOICE_LOOP_ON_NOTICE: BilingualCopy = BilingualCopy {
    ta: "தொடர் குரல் உரையாடல்: இயக்கப்பட்டது.",
    en: "Voice-to-Voice Loop: ON.",
};

/// Notice when Voice-to-Voice hands-free loop is turned off.
pub const VOICE_LOOP_OFF_NOTICE: BilingualCopy = BilingualCopy {
    ta: "தொடர் குரல் உரையாடல்: நிறுத்தப்பட்டது.",
    en: "Voice-to-Voice Loop: OFF.",
};

/// Notice when Voice-to-Voice loop automatically disarms after consecutive silence timeouts.
pub const VOICE_LOOP_SILENCE_STOP_NOTICE: BilingualCopy = BilingualCopy {
    ta: "அமைதி காரணமாக தொடர் குரல் நிறுத்தப்பட்டது.",
    en: "Voice-to-Voice Loop paused after silence.",
};

/// Status toast shown when a captured voice utterance is empty, punctuation-only, or too noisy.
pub const VOICE_UNCLEAR_RETRY_NOTICE: BilingualCopy = BilingualCopy {
    ta: "தெளிவாகக் கேட்கவில்லை — மீண்டும் பேசவும்.",
    en: "Didn't catch that clearly — please speak again.",
};

/// Bilingual confirmation toast when automatic or manual Start-screen voice routing opens Kids mode.
pub const AGE_MODE_OPENED_KIDS: BilingualCopy = BilingualCopy {
    ta: "குழந்தைகள் பகுதி திறக்கப்பட்டது",
    en: "Kids mode opened",
};

/// Bilingual confirmation toast when automatic or manual Start-screen voice routing opens Youth mode.
pub const AGE_MODE_OPENED_YOUTH: BilingualCopy = BilingualCopy {
    ta: "இளைஞர் பகுதி திறக்கப்பட்டது",
    en: "Youth mode opened",
};

/// Bilingual confirmation toast when automatic or manual Start-screen voice routing opens Adult mode.
pub const AGE_MODE_OPENED_ADULT: BilingualCopy = BilingualCopy {
    ta: "பெரியவர் பகுதி திறக்கப்பட்டது",
    en: "Adult mode opened",
};

/// Return locked bilingual retry copy for Voice Age Detection quality rejections.
pub const fn retry_copy(reason: RetryReason) -> BilingualCopy {
    match reason {
        RetryReason::TooShort => BilingualCopy {
            ta: "குரல் பதிவு மிகக் குறுகியது; குறைந்தது 1.2 வினாடிகள் பேசவும்.",
            en: "Speech sample too short; please speak for at least 1.2 seconds.",
        },
        RetryReason::TooQuiet => BilingualCopy {
            ta: "குரல் மிக மெதுவாக உள்ளது; மைக்கிற்கு அருகில் பேசவும்.",
            en: "Audio level too low; please speak closer to the microphone.",
        },
        RetryReason::TooNoisy => BilingualCopy {
            ta: "பின்னணி இரைச்சல் அதிகம்; சற்று அமைதியான சூழலில் மீண்டும் முயலவும்.",
            en: "Background noise is too high; please retry or choose an age card.",
        },
        RetryReason::Clipped => BilingualCopy {
            ta: "ஒலி அளவு அதிகமாகிவிட்டது; மைக்கிலிருந்து சற்று தள்ளிப் பேசவும்.",
            en: "Audio clipped; please step slightly back from the microphone.",
        },
        RetryReason::HardwareUnavailable => BilingualCopy {
            ta: "ஒலிவாங்கி கிடைக்கவில்லை; கீழே உள்ள வயது அட்டையைத் தேர்ந்தெடுக்கவும்.",
            en: "Microphone unavailable; please select an age card below.",
        },
    }
}

const FALLBACK_VOICE_TOAST_TA: &str = "கேட்டது: குரல் கட்டளை";
const FALLBACK_VOICE_TOAST_EN: &str = "Heard: voice command";

const fn is_tamil_char(c: char) -> bool {
    matches!(c, '\u{0B80}'..='\u{0BFF}')
}

const fn is_tamil_combining_mark(c: char) -> bool {
    matches!(c, '\u{0B82}' | '\u{0BBE}'..='\u{0BCD}' | '\u{0BD7}')
}

const fn is_meaningful_tamil_or_digit(c: char) -> bool {
    c.is_ascii_digit() || (is_tamil_char(c) && !is_tamil_combining_mark(c))
}

const fn is_meaningful_ascii(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

fn is_edge_connector(c: char) -> bool {
    matches!(c, '-' | '–' | '—' | '\'' | '’' | ':' | ',' | ';' | '/')
}

fn strip_token_script_runs(token: &str, is_forbidden: fn(char) -> bool) -> String {
    if !token.chars().any(is_forbidden) {
        return token.to_string();
    }

    let chars: Vec<char> = token.chars().collect();
    let mut kept = String::with_capacity(token.len());
    for (i, &ch) in chars.iter().enumerate() {
        if is_forbidden(ch) {
            continue;
        }
        // Drop apostrophes/hyphens bridging or attached to a stripped run.
        if matches!(ch, '\'' | '’' | '-') {
            let prev_forbidden = i > 0 && is_forbidden(chars[i - 1]);
            let next_forbidden = i + 1 < chars.len() && is_forbidden(chars[i + 1]);
            if (prev_forbidden && next_forbidden)
                || (matches!(ch, '\'' | '’') && (prev_forbidden || next_forbidden))
                || (prev_forbidden && i + 1 == chars.len())
            {
                continue;
            }
        }
        kept.push(ch);
    }

    let mut trimmed = kept.trim_matches(is_edge_connector);
    if !token.starts_with('.') {
        trimmed = trimmed.trim_start_matches('.');
    }
    if !token.ends_with('.') {
        trimmed = trimmed.trim_end_matches('.');
    }
    trimmed.to_string()
}

fn balance_unmatched_wrappers(mut s: String) -> String {
    for (open, close) in [('(', ')'), ('[', ']')] {
        if s.starts_with(open) && !s.contains(close) {
            s = s.trim_start_matches(open).trim().to_string();
        }
        if s.ends_with(close) && !s.contains(open) {
            s = s.trim_end_matches(close).trim().to_string();
        }
    }
    if s.chars().filter(|&c| c == '"').count() % 2 == 1 {
        s = s.trim_matches('"').trim().to_string();
    }
    s
}

fn clean_toast_fragment(
    nfc_trimmed: &str,
    is_forbidden: fn(char) -> bool,
    is_meaningful: fn(char) -> bool,
) -> Option<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut stripped_any = false;
    let mut last_token_dropped = false;

    for raw_token in nfc_trimmed.split_whitespace() {
        let had_forbidden = raw_token.chars().any(is_forbidden);
        if had_forbidden {
            stripped_any = true;
        }
        let cleaned = strip_token_script_runs(raw_token, is_forbidden);
        if cleaned.chars().any(is_meaningful) {
            tokens.push(cleaned);
            last_token_dropped = false;
        } else if had_forbidden {
            last_token_dropped = true;
            if tokens
                .last()
                .is_some_and(|prev| !prev.chars().any(is_meaningful))
            {
                tokens.pop();
            }
        } else if !tokens.is_empty() && !last_token_dropped && !cleaned.is_empty() {
            tokens.push(cleaned);
        }
    }

    let mut joined = tokens.join(" ");
    if !joined.chars().any(is_meaningful) {
        return None;
    }

    if stripped_any {
        joined = joined.trim_matches(is_edge_connector).trim().to_string();
        joined = balance_unmatched_wrappers(joined);
        joined = joined.trim_matches(is_edge_connector).trim().to_string();
        if !joined.chars().any(is_meaningful) {
            return None;
        }
    }

    Some(joined)
}

/// Format bilingual confirmation toast strings for recognized voice commands.
///
/// Guarantees strict script isolation: `toast_ta` never contains ASCII Latin letters
/// (`a-z`/`A-Z`) and `toast_en` never contains Tamil Unicode (`U+0B80..=U+0BFF`).
pub fn format_voice_toast(transcript: &str) -> (String, String) {
    let norm = normalize_nfc_trimmed(transcript);
    let toast_ta = match clean_toast_fragment(
        &norm,
        |c| c.is_ascii_alphabetic(),
        is_meaningful_tamil_or_digit,
    ) {
        Some(fragment) => normalize_nfc(&format!("கேட்டது: {fragment}")),
        None => FALLBACK_VOICE_TOAST_TA.to_string(),
    };
    let toast_en = match clean_toast_fragment(&norm, is_tamil_char, is_meaningful_ascii) {
        Some(fragment) => normalize_nfc(&format!("Heard: {fragment}")),
        None => FALLBACK_VOICE_TOAST_EN.to_string(),
    };
    (toast_ta, toast_en)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::is_nfc;

    fn has_ascii_latin(s: &str) -> bool {
        s.chars().any(|c| c.is_ascii_alphabetic())
    }

    fn has_tamil_unicode(s: &str) -> bool {
        s.chars().any(is_tamil_char)
    }

    #[test]
    fn all_locked_copy_constants_are_non_empty_nfc_and_script_pure() {
        for copy in [
            OOS_CHAT_REFUSAL,
            OOS_VOICE_TTS_REFUSAL,
            PARIMEL_FALLBACK_NOTICE,
            VOICE_KURAL_RANGE_ERROR,
            VOICE_ADHIKARAM_RANGE_ERROR,
            REPLAY_AUDIO_NOTICE,
            REPLAY_USER_VOICE_NOTICE,
            REPLAY_FULL_EXCHANGE_NOTICE,
            NOTHING_TO_REPLAY_NOTICE,
            AUTO_SPEAK_ON_NOTICE,
            AUTO_SPEAK_OFF_NOTICE,
            VOICE_LOOP_ON_NOTICE,
            VOICE_LOOP_OFF_NOTICE,
            VOICE_LOOP_SILENCE_STOP_NOTICE,
            VOICE_UNCLEAR_RETRY_NOTICE,
            AGE_MODE_OPENED_KIDS,
            AGE_MODE_OPENED_YOUTH,
            AGE_MODE_OPENED_ADULT,
            retry_copy(RetryReason::TooShort),
            retry_copy(RetryReason::TooQuiet),
            retry_copy(RetryReason::TooNoisy),
            retry_copy(RetryReason::Clipped),
            retry_copy(RetryReason::HardwareUnavailable),
        ] {
            assert!(!copy.ta.is_empty());
            assert!(!copy.en.is_empty());
            assert!(is_nfc(copy.ta), "ta not NFC: {}", copy.ta);
            assert!(is_nfc(copy.en), "en not NFC: {}", copy.en);
            assert!(
                !has_ascii_latin(copy.ta),
                "ta leaked ASCII Latin letters: {}",
                copy.ta
            );
            assert!(
                !has_tamil_unicode(copy.en),
                "en leaked Tamil Unicode: {}",
                copy.en
            );
        }
        assert!(OOS_CHAT_REFUSAL.ta.contains("திருவள்ளுவர் அறிவுத்துணை"));
    }

    #[test]
    fn format_voice_toast_enforces_strict_script_isolation_and_nfc() {
        for (input, expected_ta, expected_en) in [
            ("next kural", "கேட்டது: குரல் கட்டளை", "Heard: next kural"),
            ("அடுத்த குறள்", "கேட்டது: அடுத்த குறள்", "Heard: voice command"),
            ("Kural 135", "கேட்டது: 135", "Heard: Kural 135"),
            ("குறள் 135", "கேட்டது: குறள் 135", "Heard: 135"),
            ("135வது குறள்", "கேட்டது: 135வது குறள்", "Heard: 135"),
            ("135", "கேட்டது: 135", "Heard: 135"),
            (
                "Explain குறள் 135 please",
                "கேட்டது: குறள் 135",
                "Heard: Explain 135 please",
            ),
            ("Don't stop, தமிழ்", "கேட்டது: தமிழ்", "Heard: Don't stop"),
            ("Kural's 42?", "கேட்டது: 42?", "Heard: Kural's 42?"),
            ("திருக்குறள் AI", "கேட்டது: திருக்குறள்", "Heard: AI"),
            ("135 - 136", "கேட்டது: 135 - 136", "Heard: 135 - 136"),
            (
                "135 - next - 136",
                "கேட்டது: 135 136",
                "Heard: 135 - next - 136",
            ),
            ("(Kural 135)", "கேட்டது: 135", "Heard: (Kural 135)"),
            ("\"குறள் 135\"", "கேட்டது: \"குறள் 135\"", "Heard: 135"),
            ("   ", "கேட்டது: குரல் கட்டளை", "Heard: voice command"),
            ("...?!", "கேட்டது: குரல் கட்டளை", "Heard: voice command"),
            ("க\u{0BC6}\u{0BBE}டு 5", "கேட்டது: கொடு 5", "Heard: 5"),
        ] {
            let (toast_ta, toast_en) = format_voice_toast(input);
            assert_eq!(toast_ta, expected_ta, "input={input:?}");
            assert_eq!(toast_en, expected_en, "input={input:?}");
            assert!(is_nfc(&toast_ta), "toast_ta not NFC: {toast_ta:?}");
            assert!(is_nfc(&toast_en), "toast_en not NFC: {toast_en:?}");
            assert!(
                !has_ascii_latin(&toast_ta),
                "toast_ta leaked ASCII Latin for {input:?}: {toast_ta:?}"
            );
            assert!(
                !has_tamil_unicode(&toast_en),
                "toast_en leaked Tamil Unicode for {input:?}: {toast_en:?}"
            );
        }
    }
}
