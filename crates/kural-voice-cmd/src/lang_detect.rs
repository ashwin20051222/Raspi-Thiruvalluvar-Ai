//! Pure-Rust home-screen spoken language detection (`Tamil` vs. `English`).
//!
//! Combines explicit language keyword routing, Unicode script dominance,
//! Tamil-script phonetic loanword vs. genuine Tamil lexical scoring, Tanglish
//! heuristics, and dual-STT comparison while keeping neutral/mixed fallback safe.

use kural_core::{AgeGroup, Language, normalize_nfc_trimmed};
use strsim::normalized_levenshtein;

const WAKE_LANGUAGE_FUZZY_THRESHOLD: f64 = 0.76;

/// Diagnostic classification source for a home-screen language detection decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguageDetectSource {
    /// Explicit language keyword (`"Tamil"`, `"தமிழ்"`, `"English"`, `"ஆங்கிலம்"`, etc.).
    ExplicitKeyword,
    /// Clear Tamil Unicode block (`U+0B80..=U+0BFF`) dominance.
    ScriptDominance,
    /// Pure-Rust lexical/phonetic or Tanglish cue scoring.
    LexicalPhonetic,
    /// Dual-STT comparison between Tamil and English transcripts.
    BilingualSttCompare,
    /// Neutral, empty, or balanced mixed/Tanglish utterance preserving fallback language.
    Fallback,
}

/// Detected spoken language decision for a single utterance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedSpokenLanguage {
    pub language: Language,
    pub source: LanguageDetectSource,
    pub confidence: f32,
}

/// Combined Start-screen language and transcript resolution from primary + optional secondary STT.
#[derive(Debug, Clone, PartialEq)]
pub struct StartLanguageResolution {
    pub detected: DetectedSpokenLanguage,
    pub chosen_transcript: Option<String>,
}

const NEUTRAL_LATIN_TOKENS: &[&str] = &[
    "ai",
    "thiruvalluvar",
    "thiruvaluvar",
    "thirukkural",
    "tirukkural",
    "kural",
    "valluvar",
    "raspi",
];

const TANGLISH_LEXICON: &[&str] = &[
    "vanakkam",
    "vanakam",
    "nanri",
    "nandri",
    "enna",
    "eppadi",
    "epdi",
    "sollu",
    "sollunga",
    "sollungal",
    "padikka",
    "padi",
    "padinga",
    "theriyuma",
    "vilakkam",
    "porul",
    "adhikaram",
    "athikaram",
    "iyal",
    "paal",
    "aram",
    "inbam",
    "siruvar",
    "kuzhandhai",
    "kulandai",
    "ilainar",
    "ilaignar",
    "maanavar",
    "periyavar",
    "arignar",
    "nalla",
    "romba",
    "konjam",
    "vaazhkai",
    "vazhkai",
    "natpu",
    "anbu",
    "kalvi",
    "unmai",
    "inru",
    "indru",
    "naalai",
    "yaar",
    "enga",
    "enge",
    "solla",
    "kooru",
    "koorungal",
    "kela",
    "kelungal",
    "vivaadhi",
    "thedu",
    "pannunga",
    "enaku",
    "enakku",
    "ungal",
    "thanga",
    "vaanga",
    "ponga",
    "irukku",
    "illa",
    "illai",
    "aama",
    "aamam",
    "sari",
    "seri",
    "thalaiva",
    "anna",
    "akka",
    "amma",
    "appa",
];

const ENGLISH_LEXICON: &[&str] = &[
    "hello",
    "hi",
    "hey",
    "good",
    "morning",
    "afternoon",
    "evening",
    "please",
    "thank",
    "thanks",
    "welcome",
    "i",
    "me",
    "my",
    "you",
    "your",
    "we",
    "want",
    "need",
    "like",
    "am",
    "is",
    "are",
    "was",
    "what",
    "how",
    "why",
    "who",
    "when",
    "where",
    "tell",
    "show",
    "read",
    "open",
    "explain",
    "meaning",
    "about",
    "the",
    "this",
    "that",
    "for",
    "with",
    "from",
    "and",
    "can",
    "will",
    "would",
    "could",
    "help",
    "learn",
    "listen",
    "speak",
    "chapter",
    "verse",
    "couplet",
    "wisdom",
    "virtue",
    "wealth",
    "love",
    "friendship",
    "education",
    "truth",
    "life",
    "kids",
    "kid",
    "child",
    "children",
    "youth",
    "teen",
    "student",
    "adult",
    "elder",
    "scholar",
    "discuss",
    "search",
    "next",
    "previous",
    "play",
    "stop",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hundred",
    "thousand",
    "switch",
    "mode",
    "language",
    "start",
    "to",
    "in",
    "of",
    "a",
];

const TAMIL_PHONETIC_ENGLISH_TOKENS: &[&str] = &[
    "ஹலோ",
    "ஹாய்",
    "ஓபன்",
    "எக்ஸ்ப்ளெயின்",
    "டெல்",
    "மீ",
    "வாட்",
    "ஹவ்",
    "வை",
    "கேன்",
    "யூ",
    "ப்ளீஸ்",
    "வெல்கம்",
    "லெர்ன்",
    "சாப்டர்",
    "வெர்ஸ்",
    "மீனிங்",
    "விஸ்டம்",
    "கிட்ஸ்",
    "யூத்",
    "அடல்ட்",
    "டிஸ்கஸ்",
    "சர்ச்",
    "ஒன்",
    "டூ",
    "த்ரீ",
    "ஃபோர்",
    "ஃபைவ்",
    "ஹண்ட்ரட்",
];

const GENUINE_TAMIL_TOKENS: &[&str] = &[
    "வணக்கம்",
    "நன்றி",
    "என்ன",
    "எப்படி",
    "சொல்லு",
    "சொல்லுங்கள்",
    "சொல்லுங்க",
    "கூறு",
    "கூறுங்கள்",
    "படி",
    "படிக்க",
    "படியுங்கள்",
    "விளக்கம்",
    "பொருள்",
    "அதிகாரம்",
    "இயல்",
    "பால்",
    "அறம்",
    "இன்பம்",
    "சிறுவர்",
    "குழந்தை",
    "இளைஞர்",
    "மாணவர்",
    "பெரியவர்",
    "பெரியோர்",
    "அறிஞர்",
    "நல்ல",
    "ரொம்ப",
    "கொஞ்சம்",
    "வாழ்க்கை",
    "நட்பு",
    "அன்பு",
    "கல்வி",
    "உண்மை",
    "இன்று",
    "நாளை",
    "யார்",
    "எங்கே",
    "கேள்",
    "கேளுங்கள்",
    "விவாதி",
    "தேடு",
    "திற",
    "திறக்கவும்",
    "எனக்கு",
    "உங்கள்",
    "நான்",
    "நாம்",
    "இந்த",
    "அந்த",
    "என்று",
    "வேண்டும்",
    "தெரியுமா",
    "இருக்கிறது",
    "இல்லை",
    "ஆமாம்",
    "சரி",
];

const TAMIL_SUFFIXES: &[&str] = &["ங்கள்", "கிறேன்", "கிறார்", "கிறோம்", "க்கு", "உடன்", "பற்றி", "இல்"];

#[inline]
fn is_tamil_char(ch: char) -> bool {
    ('\u{0B80}'..='\u{0BFF}').contains(&ch)
}

#[inline]
fn is_lang_token_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || is_tamil_char(ch)
}

fn tokenize(raw: &str) -> Vec<String> {
    let nfc = normalize_nfc_trimmed(raw);
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in nfc.chars().flat_map(char::to_lowercase) {
        if is_lang_token_char(ch) {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn fuzzy_keyword_matches(tok: &str, candidates: &[&str], threshold: f64) -> bool {
    if tok.chars().count() < 4 {
        return false;
    }
    candidates
        .iter()
        .any(|&cand| cand.chars().count() >= 4 && normalized_levenshtein(tok, cand) >= threshold)
}

fn match_explicit_language_keyword(tok: &str) -> Option<Language> {
    if matches!(
        tok,
        "tamil"
            | "tamizh"
            | "thamizh"
            | "thamil"
            | "tamilil"
            | "tamizhil"
            | "tamel"
            | "tamare"
            | "tameel"
            | "tamul"
            | "tamir"
            | "tamilu"
    ) || tok.starts_with("தமிழ்")
        || tok.starts_with("தமிழி")
    {
        return Some(Language::Tamil);
    }
    if matches!(
        tok,
        "english"
            | "inglish"
            | "eng"
            | "engulas"
            | "ingulas"
            | "angulas"
            | "englis"
            | "inglis"
            | "englesh"
            | "anglish"
            | "angilam"
    ) || tok.starts_with("ஆங்கில")
        || tok.starts_with("இங்கிலீ")
        || tok.starts_with("இங்க்லீ")
        || tok.starts_with("இங்க்லி")
        || tok.starts_with("எங்கிலீ")
    {
        return Some(Language::English);
    }

    const TAMIL_FUZZY_TARGETS: &[&str] = &["tamil", "tamizh", "thamizh", "thamil", "தமிழ்"];
    if fuzzy_keyword_matches(tok, TAMIL_FUZZY_TARGETS, WAKE_LANGUAGE_FUZZY_THRESHOLD) {
        return Some(Language::Tamil);
    }

    const ENGLISH_FUZZY_TARGETS: &[&str] = &["english", "inglish", "ஆங்கிலம்", "இங்கிலீஷ்"];
    if fuzzy_keyword_matches(tok, ENGLISH_FUZZY_TARGETS, WAKE_LANGUAGE_FUZZY_THRESHOLD) {
        return Some(Language::English);
    }

    None
}

fn is_neutral_domain_token(tok: &str) -> bool {
    NEUTRAL_LATIN_TOKENS.contains(&tok)
        || matches!(
            tok,
            "திருவள்ளுவர்"
                | "திருக்குறள்"
                | "குறள்"
                | "வள்ளுவர்"
                | "ஏஐ"
        )
}

fn has_wake_context(tokens: &[String]) -> bool {
    for (idx, tok) in tokens.iter().enumerate() {
        let t = tok.as_str();
        if is_neutral_domain_token(t)
            || matches!(t, "ay" | "valuvar" | "thiruvaluvar")
            || fuzzy_keyword_matches(
                t,
                &["thiruvalluvar", "valluvar", "திருவள்ளுவர்", "வள்ளுவர்"],
                WAKE_LANGUAGE_FUZZY_THRESHOLD,
            )
        {
            return true;
        }
        if t == "a" && tokens.get(idx + 1).map(String::as_str) == Some("i") {
            return true;
        }
        if t == "ஏ" && tokens.get(idx + 1).map(String::as_str) == Some("ஐ") {
            return true;
        }
    }
    false
}

/// Match an age-mode keyword or phrase (`Kids`, `Youth`, `Adult`), tolerating mild ASR noise
/// such as `"ts mood"` (`"kids mode"`), `"uth mood"` (`"youth mode"`), or Tamil/English typos.
#[must_use]
pub fn match_age_keyword_fuzzy(transcript: &str) -> Option<AgeGroup> {
    let tokens = tokenize(transcript);
    if tokens.is_empty() {
        return None;
    }

    for pair in tokens.windows(2) {
        match (pair[0].as_str(), pair[1].as_str()) {
            ("ts" | "kids" | "kid" | "child" | "children", "mood" | "mode") => {
                return Some(AgeGroup::Kids);
            }
            ("uth" | "youth" | "teen" | "teens", "mood" | "mode") => {
                return Some(AgeGroup::Youth);
            }
            ("adult" | "adults" | "scholar", "mood" | "mode") => {
                return Some(AgeGroup::Adult);
            }
            _ => {}
        }
    }

    for tok in &tokens {
        let t = tok.as_str();
        if matches!(
            t,
            "child" | "children" | "kids" | "kid" | "kidz" | "kiddo" | "கிட்ஸ்"
        ) || t.starts_with("சிறுவர்")
            || t.starts_with("குழந்தை")
        {
            return Some(AgeGroup::Kids);
        }
        if matches!(
            t,
            "teen"
                | "teens"
                | "teenager"
                | "teenagers"
                | "youth"
                | "youths"
                | "yooth"
                | "yuth"
                | "student"
                | "students"
                | "யூத்"
        ) || t.starts_with("இளைஞர்")
            || t.starts_with("மாணவர்")
        {
            return Some(AgeGroup::Youth);
        }
        if matches!(
            t,
            "adult" | "adults" | "adalt" | "scholar" | "scholars" | "elder" | "elders" | "அடல்ட்"
        ) || t.starts_with("பெரியவர்")
            || t.starts_with("பெரியோர்")
            || t.starts_with("அறிஞர்")
        {
            return Some(AgeGroup::Adult);
        }

        if fuzzy_keyword_matches(
            t,
            &["children", "குழந்தை", "சிறுவர்"],
            WAKE_LANGUAGE_FUZZY_THRESHOLD,
        ) {
            return Some(AgeGroup::Kids);
        }
        if fuzzy_keyword_matches(
            t,
            &["teenager", "student", "இளைஞர்", "மாணவர்"],
            WAKE_LANGUAGE_FUZZY_THRESHOLD,
        ) {
            return Some(AgeGroup::Youth);
        }
        if fuzzy_keyword_matches(
            t,
            &["scholar", "பெரியவர்", "பெரியோர்", "அறிஞர்"],
            WAKE_LANGUAGE_FUZZY_THRESHOLD,
        ) || fuzzy_keyword_matches(t, &["adult"], 0.80)
        {
            return Some(AgeGroup::Adult);
        }
    }

    None
}

fn is_genuine_tamil_token(tok: &str) -> bool {
    if !tok.chars().any(is_tamil_char) || TAMIL_PHONETIC_ENGLISH_TOKENS.contains(&tok) {
        return false;
    }
    if GENUINE_TAMIL_TOKENS.contains(&tok) {
        return true;
    }
    TAMIL_SUFFIXES
        .iter()
        .any(|suffix| tok.len() > suffix.len() && tok.ends_with(suffix))
}

struct LexicalScores {
    last_explicit: Option<Language>,
    tamil_letters: usize,
    non_neutral_ascii: usize,
    phonetic_en_hits: usize,
    genuine_ta_hits: usize,
    tanglish_hits: usize,
    english_hits: usize,
}

fn analyze_tokens(tokens: &[String]) -> LexicalScores {
    let mut scores = LexicalScores {
        last_explicit: None,
        tamil_letters: 0,
        non_neutral_ascii: 0,
        phonetic_en_hits: 0,
        genuine_ta_hits: 0,
        tanglish_hits: 0,
        english_hits: 0,
    };

    let mut is_ai_pair = vec![false; tokens.len()];
    for idx in 0..tokens.len().saturating_sub(1) {
        if tokens[idx] == "a" && tokens[idx + 1] == "i" {
            is_ai_pair[idx] = true;
            is_ai_pair[idx + 1] = true;
        }
    }
    let wake_ctx = has_wake_context(tokens);

    for (idx, tok) in tokens.iter().enumerate() {
        let t_str = tok.as_str();
        if let Some(lang) = match_explicit_language_keyword(t_str) {
            scores.last_explicit = Some(lang);
        } else if t_str == "ழில்" && (tokens.len() == 1 || wake_ctx) {
            scores.last_explicit = Some(Language::Tamil);
        }

        if TAMIL_PHONETIC_ENGLISH_TOKENS.contains(&t_str) {
            scores.phonetic_en_hits += 1;
        } else if is_genuine_tamil_token(t_str) {
            scores.genuine_ta_hits += 1;
        }
        if TANGLISH_LEXICON.contains(&t_str) {
            scores.tanglish_hits += 1;
        }
        if !is_ai_pair[idx] && ENGLISH_LEXICON.contains(&t_str) {
            scores.english_hits += 1;
        }

        let neutral = is_ai_pair[idx] || is_neutral_domain_token(t_str);
        for ch in tok.chars() {
            if is_tamil_char(ch) {
                scores.tamil_letters += 1;
            } else if !neutral && ch.is_ascii_alphabetic() {
                scores.non_neutral_ascii += 1;
            }
        }
    }

    scores
}

/// Detect whether a home-screen spoken transcript indicates `Tamil` or `English`.
///
/// Precedence:
/// 1. Explicit language keyword (`"Tamil"`, `"தமிழ்"`, `"English"`, `"ஆங்கிலம்"`, `"இங்கிலீஷ்"`).
/// 2. Tamil-script phonetic English loanword detection (e.g., `"ஹலோ ஓபன் குறள்"`).
/// 3. Tamil Unicode vs. ASCII script dominance (ignoring domain-neutral words like `"Thirukkural"` / `"AI"`).
/// 4. Latin Tanglish vs. English lexical scoring.
/// 5. Safe `Fallback` preserving `fallback` when empty, neutral-only, or balanced mixed/Tanglish.
#[must_use]
pub fn detect_spoken_language_from_text(raw: &str, fallback: Language) -> DetectedSpokenLanguage {
    let tokens = tokenize(raw);
    if tokens.is_empty() {
        return DetectedSpokenLanguage {
            language: fallback,
            source: LanguageDetectSource::Fallback,
            confidence: 0.5,
        };
    }

    let s = analyze_tokens(&tokens);

    // Tier 1: Explicit keyword (last spoken language wins for "switch from tamil to english").
    if let Some(lang) = s.last_explicit {
        return DetectedSpokenLanguage {
            language: lang,
            source: LanguageDetectSource::ExplicitKeyword,
            confidence: 1.0,
        };
    }

    // Tier 2: Tamil-script phonetic English loanwords emitted when Tamil STT hears English speech.
    if s.phonetic_en_hits >= 1
        && (s.genuine_ta_hits == 0 || s.phonetic_en_hits >= s.genuine_ta_hits + 2)
    {
        return DetectedSpokenLanguage {
            language: Language::English,
            source: LanguageDetectSource::LexicalPhonetic,
            confidence: 0.85,
        };
    }

    // Tier 3: Tamil script dominance.
    if s.tamil_letters > 0 && s.non_neutral_ascii == 0 {
        return DetectedSpokenLanguage {
            language: Language::Tamil,
            source: LanguageDetectSource::ScriptDominance,
            confidence: 0.95,
        };
    }

    if s.tamil_letters > 0 && s.non_neutral_ascii > 0 {
        let ta_cues = s.genuine_ta_hits + s.tanglish_hits;
        if s.english_hits == 0 && s.tamil_letters * 2 >= s.non_neutral_ascii {
            return DetectedSpokenLanguage {
                language: Language::Tamil,
                source: LanguageDetectSource::ScriptDominance,
                confidence: 0.85,
            };
        }
        if ta_cues >= s.english_hits + 2 && s.tamil_letters * 2 >= s.non_neutral_ascii {
            return DetectedSpokenLanguage {
                language: Language::Tamil,
                source: LanguageDetectSource::ScriptDominance,
                confidence: 0.85,
            };
        }
        if s.english_hits >= ta_cues + 2 {
            return DetectedSpokenLanguage {
                language: Language::English,
                source: LanguageDetectSource::LexicalPhonetic,
                confidence: 0.80,
            };
        }
        return DetectedSpokenLanguage {
            language: fallback,
            source: LanguageDetectSource::Fallback,
            confidence: 0.5,
        };
    }

    // Tier 4: Pure Latin (Tanglish vs. English vs. neutral fallback).
    if s.tanglish_hits >= 1 && (s.english_hits == 0 || s.tanglish_hits >= s.english_hits + 2) {
        return DetectedSpokenLanguage {
            language: Language::Tamil,
            source: LanguageDetectSource::LexicalPhonetic,
            confidence: 0.80,
        };
    }
    if s.english_hits >= 1 && (s.tanglish_hits == 0 || s.english_hits >= s.tanglish_hits + 2) {
        return DetectedSpokenLanguage {
            language: Language::English,
            source: LanguageDetectSource::LexicalPhonetic,
            confidence: 0.85,
        };
    }

    DetectedSpokenLanguage {
        language: fallback,
        source: LanguageDetectSource::Fallback,
        confidence: 0.5,
    }
}

/// Resolve the spoken language and preferred transcript on the Start screen given the primary
/// STT transcript (`primary_lang`) and an optional secondary STT transcript in the opposite
/// language.
#[must_use]
pub fn resolve_start_spoken_language(
    primary_raw: Option<&str>,
    secondary_raw: Option<&str>,
    primary_lang: Language,
) -> StartLanguageResolution {
    let primary = primary_raw.map(str::trim).filter(|s| !s.is_empty());
    let secondary = secondary_raw.map(str::trim).filter(|s| !s.is_empty());

    let Some(alt_txt) = secondary else {
        let detected = match primary {
            Some(p) => detect_spoken_language_from_text(p, primary_lang),
            None => DetectedSpokenLanguage {
                language: primary_lang,
                source: LanguageDetectSource::Fallback,
                confidence: 0.5,
            },
        };
        return StartLanguageResolution {
            detected,
            chosen_transcript: primary.map(str::to_string),
        };
    };

    let Some(pri_txt) = primary else {
        let detected = detect_spoken_language_from_text(alt_txt, primary_lang);
        return StartLanguageResolution {
            detected,
            chosen_transcript: Some(alt_txt.to_string()),
        };
    };

    let pri_det = detect_spoken_language_from_text(pri_txt, primary_lang);
    let alt_det = detect_spoken_language_from_text(alt_txt, primary_lang);

    // Explicit keyword in either transcript resolves immediately.
    if pri_det.source == LanguageDetectSource::ExplicitKeyword {
        let chosen = if pri_det.language == primary_lang {
            pri_txt
        } else {
            alt_txt
        };
        return StartLanguageResolution {
            detected: pri_det,
            chosen_transcript: Some(chosen.to_string()),
        };
    }
    if alt_det.source == LanguageDetectSource::ExplicitKeyword {
        let chosen = if alt_det.language == primary_lang {
            pri_txt
        } else {
            alt_txt
        };
        return StartLanguageResolution {
            detected: alt_det,
            chosen_transcript: Some(chosen.to_string()),
        };
    }

    let (ta_txt, en_txt) = match primary_lang {
        Language::Tamil => (pri_txt, alt_txt),
        Language::English => (alt_txt, pri_txt),
    };

    let ta_scores = analyze_tokens(&tokenize(ta_txt));
    let en_scores = analyze_tokens(&tokenize(en_txt));

    let ta_non_neutral_script = ta_scores.tamil_letters > 0 && ta_scores.non_neutral_ascii == 0;
    let ta_en_cues = ta_scores.phonetic_en_hits + ta_scores.english_hits;
    let ta_net: isize = (ta_scores.genuine_ta_hits + ta_scores.tanglish_hits) as isize
        + isize::from(ta_non_neutral_script && ta_en_cues == 0)
        - (ta_scores.phonetic_en_hits as isize * 2)
        - (ta_scores.english_hits as isize);
    let en_net: isize = en_scores.english_hits as isize
        - (en_scores.tanglish_hits + en_scores.genuine_ta_hits) as isize;

    if en_net >= ta_net + 2 || (en_net >= 1 && ta_net <= 0) {
        return StartLanguageResolution {
            detected: DetectedSpokenLanguage {
                language: Language::English,
                source: LanguageDetectSource::BilingualSttCompare,
                confidence: 0.90,
            },
            chosen_transcript: Some(en_txt.to_string()),
        };
    }

    if ta_net >= en_net + 2 || (ta_net >= 1 && en_net <= 0) {
        return StartLanguageResolution {
            detected: DetectedSpokenLanguage {
                language: Language::Tamil,
                source: LanguageDetectSource::BilingualSttCompare,
                confidence: 0.90,
            },
            chosen_transcript: Some(ta_txt.to_string()),
        };
    }

    StartLanguageResolution {
        detected: DetectedSpokenLanguage {
            language: primary_lang,
            source: LanguageDetectSource::Fallback,
            confidence: 0.5,
        },
        chosen_transcript: Some(pri_txt.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_language_wake_phrases_detect_tamil_and_english() {
        for phrase in [
            "Thiruvalluvar AI Tamil",
            "Thiruvalluvar Tamizh",
            "திருவள்ளுவர் AI தமிழ்",
            "தமிழில் பேசவும்",
            "english to tamil",
        ] {
            let det = detect_spoken_language_from_text(phrase, Language::English);
            assert_eq!(det.language, Language::Tamil, "phrase={phrase}");
            assert_eq!(det.source, LanguageDetectSource::ExplicitKeyword);
            assert!((det.confidence - 1.0).abs() < 1e-6);
        }

        for phrase in [
            "Thiruvalluvar AI English",
            "English please",
            "திருவள்ளுவர் ஏ ஐ இங்கிலீஷ்",
            "திருவள்ளுவர் ஆங்கிலம்",
            "switch from tamil to english",
        ] {
            let det = detect_spoken_language_from_text(phrase, Language::Tamil);
            assert_eq!(det.language, Language::English, "phrase={phrase}");
            assert_eq!(det.source, LanguageDetectSource::ExplicitKeyword);
            assert!((det.confidence - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn tamil_wake_and_query_speech_switches_to_tamil() {
        let tamil_cases = [
            "வணக்கம் திருக்குறள் சொல்லுங்கள்",
            "திருக்குறள் AI பற்றி சொல்லுங்கள்",
            "நான் திருக்குறள் படிக்க வேண்டும்",
            "திருக்குறள்",
        ];
        for phrase in tamil_cases {
            let det = detect_spoken_language_from_text(phrase, Language::English);
            assert_eq!(det.language, Language::Tamil, "phrase={phrase}");
            assert_eq!(det.source, LanguageDetectSource::ScriptDominance);
        }

        // Tanglish-only Tamil wake phrase (e.g., emitted by English STT on Tamil speech).
        let tanglish = detect_spoken_language_from_text(
            "vanakkam thirukkural vilakkam sollungal",
            Language::English,
        );
        assert_eq!(tanglish.language, Language::Tamil);
        assert_eq!(tanglish.source, LanguageDetectSource::LexicalPhonetic);
    }

    #[test]
    fn english_wake_and_query_speech_switches_to_english() {
        let english_cases = [
            "Hello I want to learn Thirukkural",
            "Tell me about virtue and wisdom",
            "Open Kural 42 please",
            "Good morning kids mode",
        ];
        for phrase in english_cases {
            let det = detect_spoken_language_from_text(phrase, Language::Tamil);
            assert_eq!(det.language, Language::English, "phrase={phrase}");
            assert_eq!(det.source, LanguageDetectSource::LexicalPhonetic);
        }

        // Tamil STT phonetic transliteration of English speech ("Hello open Kural").
        let phonetic = detect_spoken_language_from_text("ஹலோ ஓபன் குறள்", Language::Tamil);
        assert_eq!(phonetic.language, Language::English);
        assert_eq!(phonetic.source, LanguageDetectSource::LexicalPhonetic);
    }

    #[test]
    fn mixed_tanglish_and_neutral_utterances_preserve_fallback_language() {
        for phrase in [
            "",
            "   ",
            "Thiruvalluvar AI",
            "Kural 42",
            "vanakkam hello",
            "tell me vilakkam",
            "வணக்கம் hello",
        ] {
            for fallback in [Language::Tamil, Language::English] {
                let det = detect_spoken_language_from_text(phrase, fallback);
                assert_eq!(
                    det.language, fallback,
                    "phrase='{phrase}' fallback={fallback:?}"
                );
                assert_eq!(
                    det.source,
                    LanguageDetectSource::Fallback,
                    "phrase='{phrase}'"
                );
            }
        }

        // Tamil sentence with a single English loanword still resolves to Tamil.
        let mostly_tamil = detect_spoken_language_from_text(
            "இந்த குறளின் meaning என்ன என்று சொல்லுங்கள்",
            Language::English,
        );
        assert_eq!(mostly_tamil.language, Language::Tamil);
        assert_eq!(mostly_tamil.source, LanguageDetectSource::ScriptDominance);
    }

    #[test]
    fn dual_stt_resolution_picks_stronger_language_and_handles_missing_secondary() {
        // App in English, Tamil speaker yields weak English transcript + strong Tamil secondary.
        let res_ta = resolve_start_spoken_language(
            Some("one come"),
            Some("வணக்கம் திருக்குறள் சொல்லுங்கள்"),
            Language::English,
        );
        assert_eq!(res_ta.detected.language, Language::Tamil);
        assert_eq!(
            res_ta.detected.source,
            LanguageDetectSource::BilingualSttCompare
        );
        assert_eq!(
            res_ta.chosen_transcript.as_deref(),
            Some("வணக்கம் திருக்குறள் சொல்லுங்கள்")
        );

        // App in Tamil, English speaker yields phonetic Tamil loanwords + strong English secondary.
        let res_en = resolve_start_spoken_language(
            Some("ஹலோ ஐ வாண்ட் டு லெர்ன் திருக்குறள்"),
            Some("Hello I want to learn Thirukkural"),
            Language::Tamil,
        );
        assert_eq!(res_en.detected.language, Language::English);
        assert_eq!(
            res_en.detected.source,
            LanguageDetectSource::BilingualSttCompare
        );
        assert_eq!(
            res_en.chosen_transcript.as_deref(),
            Some("Hello I want to learn Thirukkural")
        );

        // Absent secondary STT falls back cleanly to single-transcript detection.
        let single =
            resolve_start_spoken_language(Some("Thiruvalluvar AI Tamil"), None, Language::English);
        assert_eq!(single.detected.language, Language::Tamil);
        assert_eq!(
            single.detected.source,
            LanguageDetectSource::ExplicitKeyword
        );

        // Balanced mixed transcripts keep active language.
        let balanced = resolve_start_spoken_language(
            Some("வணக்கம் hello"),
            Some("vanakkam hello"),
            Language::Tamil,
        );
        assert_eq!(balanced.detected.language, Language::Tamil);
        assert_eq!(balanced.detected.source, LanguageDetectSource::Fallback);
    }

    #[test]
    fn fuzzy_wake_variants_and_split_ai_acronym_behave_reliably() {
        for phrase in [
            "Thiruvalluvar AI Tamil",
            "திருவள்ளுவர் ஏஐ தமிழ்",
            "திருவள்ளுவர் தமிழ்",
            "valluvar tamil",
            "U VALUVAR AY TAMEL",
            "tamel",
            "tamal",
            "RIER I TAMARE",
            "tamare",
            "Thiruvalluvar AI ழில்",
            "திருவள்ளுவர் ஏஐ ழில்",
            "ழில்",
        ] {
            let det = detect_spoken_language_from_text(phrase, Language::English);
            assert_eq!(det.language, Language::Tamil, "phrase={phrase}");
            assert_eq!(
                det.source,
                LanguageDetectSource::ExplicitKeyword,
                "phrase={phrase}"
            );
        }

        for phrase in [
            "Thiruvalluvar AI English",
            "திருவள்ளுவர் ஏஐ இங்கிலீஷ்",
            "valluvar english",
            "UVAL LEVARD A I ENGLISH",
            "ER I ENGULAS",
            "engulas",
            "inglish",
            "englis",
        ] {
            let det = detect_spoken_language_from_text(phrase, Language::Tamil);
            assert_eq!(det.language, Language::English, "phrase={phrase}");
            assert_eq!(
                det.source,
                LanguageDetectSource::ExplicitKeyword,
                "phrase={phrase}"
            );
        }

        // Split "A I" must be treated as neutral acronym rather than 2 English words ("a", "i").
        for fallback in [Language::Tamil, Language::English] {
            let split_ai = detect_spoken_language_from_text("Thiruvalluvar A I", fallback);
            assert_eq!(split_ai.language, fallback);
            assert_eq!(split_ai.source, LanguageDetectSource::Fallback);
        }
        let tamil_with_split_ai =
            detect_spoken_language_from_text("திருக்குறள் A I பற்றி சொல்லுங்கள்", Language::English);
        assert_eq!(tamil_with_split_ai.language, Language::Tamil);
        assert_eq!(
            tamil_with_split_ai.source,
            LanguageDetectSource::ScriptDominance
        );
    }

    #[test]
    fn match_age_keyword_fuzzy_handles_exact_and_asr_noisy_forms() {
        for (input, expected) in [
            ("kids", AgeGroup::Kids),
            ("child", AgeGroup::Kids),
            ("ts mood", AgeGroup::Kids),
            ("kids mode", AgeGroup::Kids),
            ("children", AgeGroup::Kids),
            ("குழந்தை", AgeGroup::Kids),
            ("குழந்தைகள்", AgeGroup::Kids),
            ("youth", AgeGroup::Youth),
            ("teen", AgeGroup::Youth),
            ("uth mood", AgeGroup::Youth),
            ("youth mode", AgeGroup::Youth),
            ("இளைஞர்", AgeGroup::Youth),
            ("இளைஞர்கள்", AgeGroup::Youth),
            ("adult", AgeGroup::Adult),
            ("adalt", AgeGroup::Adult),
            ("பெரியவர்", AgeGroup::Adult),
            ("பெரியவர்கள்", AgeGroup::Adult),
        ] {
            assert_eq!(
                match_age_keyword_fuzzy(input),
                Some(expected),
                "input={input}"
            );
        }

        for non_age in ["hello world", "south", "chill", "ts", ""] {
            assert_eq!(match_age_keyword_fuzzy(non_age), None, "non_age={non_age}");
        }
    }
}
