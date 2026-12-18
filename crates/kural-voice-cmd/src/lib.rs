//! Deterministic bilingual Tamil and English voice command router (`< 1 ms`).

pub mod lang_detect;
pub mod parser;
pub mod router;

pub use lang_detect::{
    DetectedSpokenLanguage, LanguageDetectSource, StartLanguageResolution,
    detect_spoken_language_from_text, match_age_keyword_fuzzy, resolve_start_spoken_language,
};

pub use parser::{
    AnchoredNumber, FUZZY_MATCH_THRESHOLD, FUZZY_MIN_CHARS, extract_anchored_number,
    fuzzy_phrase_matches, fuzzy_token_matches, is_anaphoric_followup, is_likely_question,
    parse_number, parse_quiz_choice, parse_spoken_kural_number, references_active_kural,
    strip_orphaned_stt_filler,
};
pub use router::{
    RouterContext, VoiceRouteOutcome, check_voice_number_range_error, route_transcript,
    route_transcript_in_ai_modal, screen_default_target, validate_voice_transcript,
};
