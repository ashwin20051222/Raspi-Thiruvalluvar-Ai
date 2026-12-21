//! Practice mode state/intent engine: media cue selection, yes/no/story intent parsing, Kural
//! selection + single-breath recitation parsing, and bilingual prompt/feedback builders.
//!
//! Script purity contract: every `*_ta` string contains no ASCII letters and every `*_en` string
//! contains no Tamil characters (digits and punctuation are fine).
#![forbid(unsafe_code)]

use crate::practice_diff::{normalize_recitation_tokens, words_match_with_stt_tolerance};
use kural_core::{AgeGroup, FullKural, Language, RecitationDiff, normalize_nfc_trimmed};
use kural_voice_cmd::parser::{
    AnchoredNumber, extract_anchored_number, parse_number, strip_orphaned_stt_filler,
};

/// Alias for the Kural corpus handle used by Practice selection (`kural_db::KuralDb`).
pub type KuralCorpus = kural_db::KuralDb;

/// Directory (relative to the app root) holding Practice audio.
pub const PRACTICE_AUDIO_REL_DIR: &str = "assets/practice/audio";

/// Highest valid Kural number.
pub const MAX_KURAL_NUMBER: u32 = 1330;

// ---------------------------------------------------------------------------------------------
// Media cues
// ---------------------------------------------------------------------------------------------

/// Pre-recorded Practice sound / story cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PracticeMediaCue {
    Clap,
    KidsCorrect,
    KidsOops,
    YouthWrong,
    AdultWrong,
    ChimeNext,
    StoryAudio { lang: Language, kural_number: u16 },
}

impl PracticeMediaCue {
    /// Candidate file paths relative to [`PRACTICE_AUDIO_REL_DIR`]. Language-specific feedback
    /// cues list `en` first, then `ta`.
    pub fn rel_candidates(self) -> Vec<String> {
        match self {
            Self::Clap => vec!["sfx/clap.wav".to_string()],
            Self::ChimeNext => vec!["sfx/chime_next.wav".to_string()],
            Self::KidsCorrect => feedback_paths("kids_correct"),
            Self::KidsOops => feedback_paths("kids_oops"),
            Self::YouthWrong => feedback_paths("youth_wrong"),
            Self::AdultWrong => feedback_paths("adult_wrong"),
            Self::StoryAudio { lang, kural_number } => {
                vec![format!(
                    "stories/{}/kural_{:04}.wav",
                    lang_dir(lang),
                    kural_number
                )]
            }
        }
    }

    /// Like [`Self::rel_candidates`] but with the preferred language's file first.
    pub fn rel_candidates_for_lang(self, lang: Language) -> Vec<String> {
        let mut v = self.rel_candidates();
        let pref = format!("/{}/", lang_dir(lang));
        v.sort_by_key(|p| u8::from(!p.contains(&pref)));
        v
    }
}

fn lang_dir(lang: Language) -> &'static str {
    match lang {
        Language::Tamil => "ta",
        Language::English => "en",
    }
}

fn feedback_paths(stem: &str) -> Vec<String> {
    vec![
        format!("feedback/en/{stem}.wav"),
        format!("feedback/ta/{stem}.wav"),
    ]
}

/// Choose the SFX cue for a recitation result.
pub fn select_feedback_cue(tier: AgeGroup, _lang: Language, is_correct: bool) -> PracticeMediaCue {
    match (is_correct, tier) {
        (true, AgeGroup::Kids) => PracticeMediaCue::KidsCorrect,
        (true, _) => PracticeMediaCue::Clap,
        (false, AgeGroup::Kids) => PracticeMediaCue::KidsOops,
        (false, AgeGroup::Youth) => PracticeMediaCue::YouthWrong,
        (false, AgeGroup::Adult) => PracticeMediaCue::AdultWrong,
    }
}

// ---------------------------------------------------------------------------------------------
// Yes / No / Story intent
// ---------------------------------------------------------------------------------------------

/// Spoken answer to "recite another?" style prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YesNoIntent {
    Yes,
    No,
    Story,
    Unclear,
}

const YES_WORDS: [&str; 16] = [
    "yes",
    "yeah",
    "yep",
    "sure",
    "another",
    "again",
    "next",
    "continue",
    "ஆம்",
    "ஆமா",
    "ஆமாம்",
    "சரி",
    "இன்னொரு",
    "மீண்டும்",
    "சொல்லலாம்",
    "அடுத்தது",
];
const NO_WORDS: [&str; 15] = [
    "no",
    "nope",
    "stop",
    "exit",
    "back",
    "quit",
    "done",
    "enough",
    "இல்லை",
    "இல்ல",
    "வேண்டாம்",
    "போதும்",
    "பின்செல்",
    "வெளியே",
    "நிறுத்து",
];
const STORY_WORDS: [&str; 2] = ["story", "கதை"];

/// Classify a short spoken answer as yes / no / story / unclear using `lang`-aware normalization
/// (auto-promoting to Tamil sandhi normalization whenever Tamil script is present).
pub fn parse_yes_no_intent_in_lang(transcript: &str, lang: Language) -> YesNoIntent {
    let norm_lang = if has_tamil(transcript) {
        Language::Tamil
    } else {
        lang
    };
    let toks: Vec<String> = normalize_recitation_tokens(transcript, norm_lang)
        .into_iter()
        .map(|(_, n)| n)
        .collect();
    if toks.is_empty() {
        return YesNoIntent::Unclear;
    }
    let has = |set: &[&str]| toks.iter().any(|t| set.contains(&t.as_str()));
    let yes = has(&YES_WORDS) || toks.windows(2).any(|w| w[0] == "one" && w[1] == "more");
    let no = has(&NO_WORDS);
    let story = has(&STORY_WORDS);
    match (no, story, yes) {
        (true, false, false) => YesNoIntent::No,
        // "no story" / "வேண்டாம் கதை" declines the story.
        (true, true, _) => YesNoIntent::No,
        (false, true, _) => YesNoIntent::Story,
        (false, false, true) => YesNoIntent::Yes,
        _ => YesNoIntent::Unclear,
    }
}

/// Classify a short spoken answer as yes / no / story / unclear (auto-detects Tamil script).
pub fn parse_yes_no_intent(transcript: &str) -> YesNoIntent {
    parse_yes_no_intent_in_lang(transcript, Language::English)
}

// ---------------------------------------------------------------------------------------------
// Kural selection
// ---------------------------------------------------------------------------------------------

/// Result of parsing a "which Kural" utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KuralSelectionParse {
    /// Kural chosen and recited in the same utterance.
    SingleBreath {
        number: u16,
        recitation_tail: String,
    },
    /// Only a Kural number was spoken.
    SelectedOnly { number: u16 },
    /// Nothing reliable; ask again.
    NeedsClarification { out_of_range: bool },
}

const ANCHOR_WORDS: [&str; 15] = [
    "kural",
    "kurals",
    "couplet",
    "verse",
    "thirukkural",
    "thirukural",
    "coral",
    "koral",
    "curl",
    "cural",
    "cura",
    "குறள்",
    "குறளை",
    "number",
    "எண்",
];
const MIN_TAIL_CONTENT_WORDS: usize = 3;
const MAX_NUMBER_SPAN_TOKENS: usize = 8;

fn checked_number(n: u32) -> Result<u16, KuralSelectionParse> {
    if n == 0 || n > MAX_KURAL_NUMBER {
        Err(KuralSelectionParse::NeedsClarification { out_of_range: true })
    } else {
        Ok(n as u16)
    }
}

fn is_content_token(t: &str) -> bool {
    t.chars()
        .any(|c| c.is_alphanumeric() || ('\u{0B80}'..='\u{0BFF}').contains(&c))
}

/// Parse a leading `[kural] <number> [tail]` form. Returns `(number, tail_tokens)`.
fn parse_leading_number(tokens: &[&str]) -> Option<(u32, Vec<String>)> {
    let mut start = 0usize;
    while start < tokens.len() {
        let norm = tokens[start]
            .trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '#' && !('\u{0B80}'..='\u{0BFF}').contains(&c)
            })
            .to_lowercase();
        if ANCHOR_WORDS.contains(&norm.as_str()) {
            start += 1;
        } else {
            break;
        }
    }
    let rest = &tokens[start..];
    let max = rest.len().min(MAX_NUMBER_SPAN_TOKENS);
    for len in (1..=max).rev() {
        let joined = rest[..len].join(" ");
        let cleaned = joined.trim_start_matches('#');
        if let Some(n) = parse_number(cleaned) {
            let tail = rest[len..].iter().map(|s| (*s).to_string()).collect();
            return Some((n, tail));
        }
    }
    None
}

/// Pure selection parser; `load_lines` lazily supplies `(kural_number, couplet_text)` pairs in
/// the recitation language for number-less opening-word matching.
pub fn parse_kural_selection_with_lines<F>(
    transcript: &str,
    lang: Language,
    load_lines: F,
) -> KuralSelectionParse
where
    F: FnOnce() -> Vec<(u16, String)>,
{
    let cleaned = strip_orphaned_stt_filler(&normalize_nfc_trimmed(transcript));
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    if tokens.is_empty() {
        return KuralSelectionParse::NeedsClarification {
            out_of_range: false,
        };
    }

    if let Some((n, tail)) = parse_leading_number(&tokens) {
        let number = match checked_number(n) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let content = tail.iter().filter(|t| is_content_token(t)).count();
        if content >= MIN_TAIL_CONTENT_WORDS {
            return KuralSelectionParse::SingleBreath {
                number,
                recitation_tail: tail.join(" "),
            };
        }
        return KuralSelectionParse::SelectedOnly { number };
    }

    match extract_anchored_number(&cleaned) {
        Some(AnchoredNumber::Kural(n) | AnchoredNumber::Bare(n)) => {
            return match checked_number(n) {
                Ok(number) => KuralSelectionParse::SelectedOnly { number },
                Err(e) => e,
            };
        }
        Some(AnchoredNumber::Adhikaram(_)) => {
            return KuralSelectionParse::NeedsClarification {
                out_of_range: false,
            };
        }
        None => {}
    }

    match_opening_words(&cleaned, lang, &load_lines())
}

fn match_opening_words(
    transcript: &str,
    lang: Language,
    lines: &[(u16, String)],
) -> KuralSelectionParse {
    let unclear = KuralSelectionParse::NeedsClarification {
        out_of_range: false,
    };
    let spoken: Vec<String> = normalize_recitation_tokens(transcript, lang)
        .into_iter()
        .map(|(_, n)| n)
        .collect();
    if spoken.len() < 2 {
        return unclear;
    }
    let mut best: Option<(u16, usize)> = None;
    let mut second = 0usize;
    for (number, text) in lines {
        let expected: Vec<String> = normalize_recitation_tokens(text, lang)
            .into_iter()
            .map(|(_, n)| n)
            .collect();
        let prefix = spoken
            .iter()
            .zip(expected.iter())
            .take_while(|(s, e)| words_match_with_stt_tolerance(e, s, lang))
            .count();
        match best {
            Some((_, b)) if prefix <= b => second = second.max(prefix),
            _ => {
                if let Some((_, b)) = best {
                    second = second.max(b);
                }
                best = Some((*number, prefix));
            }
        }
    }
    let Some((number, prefix)) = best else {
        return unclear;
    };
    if prefix < 2 || prefix <= second {
        return unclear;
    }
    if spoken.len() >= 4 && prefix >= 4 {
        return KuralSelectionParse::SingleBreath {
            number,
            recitation_tail: transcript.trim().to_string(),
        };
    }
    if spoken.len() < 4 && prefix == spoken.len() {
        return KuralSelectionParse::SelectedOnly { number };
    }
    unclear
}

fn opening_match_text(k: &kural_core::KuralSummary, lang: Language) -> String {
    match lang {
        Language::Tamil => format!("{} {}", k.line1_ta, k.line2_ta),
        Language::English => k.translation_en.trim().to_string(),
    }
}

/// Parse the "which Kural" answer against the live corpus.
pub fn parse_kural_selection_and_recitation(
    transcript: &str,
    corpus: &KuralCorpus,
    lang: Language,
) -> KuralSelectionParse {
    parse_kural_selection_with_lines(transcript, lang, || {
        let mut out = Vec::with_capacity(1330);
        for division in 1..=3u8 {
            if let Ok(list) = corpus.get_kurals_by_division(division) {
                for k in list {
                    out.push((k.number, opening_match_text(&k, lang)));
                }
            }
        }
        out
    })
}

// ---------------------------------------------------------------------------------------------
// Prompts
// ---------------------------------------------------------------------------------------------

pub fn ask_which_kural_prompt(lang: Language) -> &'static str {
    match lang {
        Language::English => "Which Kural would you like to recite?",
        Language::Tamil => "நீங்கள் எந்தக் குறளைச் சொல்ல விரும்புகிறீர்கள்?",
    }
}

pub fn listen_recitation_prompt(num: u16, lang: Language) -> String {
    match lang {
        Language::English => format!("Please recite Kural #{num}."),
        Language::Tamil => format!("குறள் {num} சொல்லுங்கள்."),
    }
}

pub fn clarify_prompt(out_of_range: bool, lang: Language) -> &'static str {
    match (out_of_range, lang) {
        (true, Language::English) => "Please say a Kural number between 1 and 1330.",
        (true, Language::Tamil) => "குறள் எண் 1 முதல் 1330 வரை இருக்க வேண்டும். மீண்டும் சொல்லுங்கள்.",
        (false, Language::English) => {
            "Sorry, I did not catch that. Please say the Kural number, for example Kural 5."
        }
        (false, Language::Tamil) => {
            "மன்னிக்கவும், புரியவில்லை. குறள் எண்ணைச் சொல்லுங்கள், எடுத்துக்காட்டாக குறள் 5."
        }
    }
}

pub fn ask_another_prompt(lang: Language) -> &'static str {
    match lang {
        Language::English => "Would you like to recite another Kural?",
        Language::Tamil => "இன்னொரு குறளைச் சொல்ல விரும்புகிறீர்களா?",
    }
}

// ---------------------------------------------------------------------------------------------
// Feedback
// ---------------------------------------------------------------------------------------------

/// Everything the controller needs to speak and display after an evaluated recitation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PracticeFeedbackBundle {
    /// Short phrase spoken via TTS right after the SFX.
    pub cue_phrase: String,
    /// Spoken replay of missed / wrong words (in `ui_lang`), if any.
    pub mistake_replay: Option<String>,
    pub summary_ta: String,
    pub summary_en: String,
    pub full_kural_text: String,
    pub verified_meaning: String,
}

fn has_tamil(s: &str) -> bool {
    s.chars().any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c))
}

fn has_ascii_letter(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_alphabetic())
}

fn cue_phrase(tier: AgeGroup, lang: Language, is_correct: bool) -> &'static str {
    match (is_correct, tier, lang) {
        (false, AgeGroup::Kids, Language::English) => "Oops!",
        (false, AgeGroup::Kids, Language::Tamil) => "ஓப்ஸ்!",
        (false, _, Language::English) => "Wrong.",
        (false, _, Language::Tamil) => "தவறு.",
        (true, AgeGroup::Kids, Language::English) => "Hooray! Great job!",
        (true, AgeGroup::Kids, Language::Tamil) => "அருமை! மிகச் சிறப்பு!",
        (true, AgeGroup::Youth, Language::English) => "Well done!",
        (true, AgeGroup::Youth, Language::Tamil) => "நன்று! சிறப்பு!",
        (true, AgeGroup::Adult, Language::English) => "Excellent recitation.",
        (true, AgeGroup::Adult, Language::Tamil) => "சிறப்பான ஓதல்.",
    }
}

fn quoted_list(words: &[String], pure: impl Fn(&str) -> bool) -> String {
    words
        .iter()
        .filter(|w| pure(w))
        .map(|w| format!("'{w}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn mistake_replay(diff: &RecitationDiff, lang: Language) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for w in &diff.missing_words {
        parts.push(match lang {
            Language::English => format!("You missed '{w}'."),
            Language::Tamil => format!("நீங்கள் '{w}' என்ற வார்த்தையை விட்டுவிட்டீர்கள்."),
        });
    }
    for (expected, spoken) in &diff.wrong_words {
        parts.push(match lang {
            Language::English => {
                format!("You said '{spoken}' instead of '{expected}'.")
            }
            Language::Tamil => format!("'{expected}' என்பதற்குப் பதிலாக '{spoken}' என்று சொன்னீர்கள்."),
        });
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

fn summary_en(tier: AgeGroup, diff: &RecitationDiff) -> String {
    let total = diff.matched_words.len() + diff.missing_words.len() + diff.wrong_words.len();
    if diff.is_correct {
        return match tier {
            AgeGroup::Kids => {
                format!("Hooray! You recited the whole Kural perfectly: {total} of {total} words.")
            }
            AgeGroup::Youth => format!("Well done! Perfect recitation: {total} of {total} words."),
            AgeGroup::Adult => format!("Excellent. Every word was correct ({total} of {total})."),
        };
    }
    let mut s = format!(
        "You got {} of {} words right ({}%).",
        diff.matched_words.len(),
        total,
        diff.accuracy_pct
    );
    let missing = quoted_list(&diff.missing_words, |w| !has_tamil(w));
    if !missing.is_empty() {
        s.push_str(&format!(" Missed: {missing}."));
    } else if !diff.missing_words.is_empty() {
        s.push_str(&format!(" Missed words: {}.", diff.missing_words.len()));
    }
    if !diff.wrong_words.is_empty() {
        s.push_str(&format!(" Wrong words: {}.", diff.wrong_words.len()));
    }
    if !diff.extra_words.is_empty() {
        s.push_str(&format!(" Extra words: {}.", diff.extra_words.len()));
    }
    s.push_str(match tier {
        AgeGroup::Kids => " Let us try again!",
        AgeGroup::Youth => " Try once more.",
        AgeGroup::Adult => " Please review and retry.",
    });
    s
}

fn summary_ta(tier: AgeGroup, diff: &RecitationDiff) -> String {
    let total = diff.matched_words.len() + diff.missing_words.len() + diff.wrong_words.len();
    if diff.is_correct {
        return match tier {
            AgeGroup::Kids => {
                format!("அருமை! முழுக் குறளையும் சரியாகச் சொன்னீர்கள்: {total} / {total} சொற்கள்.")
            }
            AgeGroup::Youth => {
                format!("நன்று! சரியான ஓதல்: {total} / {total} சொற்கள்.")
            }
            AgeGroup::Adult => {
                format!("சிறப்பு. அனைத்துச் சொற்களும் சரி ({total} / {total}).")
            }
        };
    }
    let mut s = format!(
        "{total} சொற்களில் {} சரி ({}%).",
        diff.matched_words.len(),
        diff.accuracy_pct
    );
    let missing = quoted_list(&diff.missing_words, |w| !has_ascii_letter(w));
    if !missing.is_empty() {
        s.push_str(&format!(" விடுபட்டவை: {missing}."));
    } else if !diff.missing_words.is_empty() {
        s.push_str(&format!(" விடுபட்ட சொற்கள்: {}.", diff.missing_words.len()));
    }
    if !diff.wrong_words.is_empty() {
        s.push_str(&format!(" தவறான சொற்கள்: {}.", diff.wrong_words.len()));
    }
    if !diff.extra_words.is_empty() {
        s.push_str(&format!(" கூடுதல் சொற்கள்: {}.", diff.extra_words.len()));
    }
    s.push_str(match tier {
        AgeGroup::Kids => " மீண்டும் முயற்சி செய்வோம்!",
        AgeGroup::Youth => " மீண்டும் முயலுங்கள்.",
        AgeGroup::Adult => " மீளாய்வு செய்து மீண்டும் முயலுங்கள்.",
    });
    s
}

fn non_empty(s: &str) -> Option<&str> {
    let t = s.trim();
    if t.is_empty() { None } else { Some(t) }
}

fn verified_meaning(full: &FullKural, tier: AgeGroup, ui_lang: Language) -> String {
    let core = &full.kural;
    let kids = if tier == AgeGroup::Kids {
        full.child.as_ref().and_then(|c| match ui_lang {
            Language::Tamil => non_empty(&c.simple_meaning_ta),
            Language::English => non_empty(&c.simple_meaning_en),
        })
    } else {
        None
    };
    if let Some(m) = kids {
        return m.to_string();
    }
    match ui_lang {
        Language::Tamil => non_empty(&core.meaning_mu_va)
            .or_else(|| non_empty(&core.meaning_kalaignar))
            .or_else(|| non_empty(&core.meaning_solomon))
            .unwrap_or_default()
            .to_string(),
        Language::English => non_empty(&core.translation_en)
            .or_else(|| non_empty(&core.explanation_en))
            .unwrap_or_default()
            .to_string(),
    }
}

/// Build all spoken / displayed feedback artifacts for one evaluated recitation.
pub fn build_feedback_speech_and_summary(
    full: &FullKural,
    tier: AgeGroup,
    ui_lang: Language,
    recite_lang: Language,
    diff: &RecitationDiff,
) -> PracticeFeedbackBundle {
    let core = &full.kural;
    let full_kural_text = match recite_lang {
        Language::Tamil => format!("{}\n{}", core.line1_ta, core.line2_ta),
        Language::English => non_empty(&core.couplet_en).map_or_else(
            || format!("{}\n{}", core.transliteration1, core.transliteration2),
            str::to_string,
        ),
    };
    PracticeFeedbackBundle {
        cue_phrase: cue_phrase(tier, ui_lang, diff.is_correct).to_string(),
        mistake_replay: if diff.is_correct {
            None
        } else {
            mistake_replay(diff, ui_lang)
        },
        summary_ta: summary_ta(tier, diff),
        summary_en: summary_en(tier, diff),
        full_kural_text,
        verified_meaning: verified_meaning(full, tier, ui_lang),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::practice_diff::align_recitation;
    use kural_core::{Adhikaram, Division, Iyal};

    fn no_lines() -> Vec<(u16, String)> {
        Vec::new()
    }

    #[test]
    fn cue_matrix() {
        let l = Language::English;
        assert_eq!(
            select_feedback_cue(AgeGroup::Kids, l, true),
            PracticeMediaCue::KidsCorrect
        );
        assert_eq!(
            select_feedback_cue(AgeGroup::Youth, l, true),
            PracticeMediaCue::Clap
        );
        assert_eq!(
            select_feedback_cue(AgeGroup::Adult, l, true),
            PracticeMediaCue::Clap
        );
        assert_eq!(
            select_feedback_cue(AgeGroup::Kids, l, false),
            PracticeMediaCue::KidsOops
        );
        assert_eq!(
            select_feedback_cue(AgeGroup::Youth, l, false),
            PracticeMediaCue::YouthWrong
        );
        assert_eq!(
            select_feedback_cue(AgeGroup::Adult, l, false),
            PracticeMediaCue::AdultWrong
        );
    }

    #[test]
    fn rel_candidates_layout() {
        assert_eq!(
            PracticeMediaCue::Clap.rel_candidates(),
            vec!["sfx/clap.wav"]
        );
        assert_eq!(
            PracticeMediaCue::ChimeNext.rel_candidates(),
            vec!["sfx/chime_next.wav"]
        );
        assert_eq!(
            PracticeMediaCue::KidsOops.rel_candidates(),
            vec!["feedback/en/kids_oops.wav", "feedback/ta/kids_oops.wav"]
        );
        assert_eq!(
            PracticeMediaCue::AdultWrong.rel_candidates_for_lang(Language::Tamil)[0],
            "feedback/ta/adult_wrong.wav"
        );
        assert_eq!(
            PracticeMediaCue::StoryAudio {
                lang: Language::Tamil,
                kural_number: 7
            }
            .rel_candidates(),
            vec!["stories/ta/kural_0007.wav"]
        );
        assert_eq!(
            PracticeMediaCue::StoryAudio {
                lang: Language::English,
                kural_number: 1330
            }
            .rel_candidates(),
            vec!["stories/en/kural_1330.wav"]
        );
    }

    #[test]
    fn yes_no_story_intents() {
        for y in [
            "Yes!",
            "yeah",
            "one more",
            "another one",
            "ஆமாம்",
            "சரி",
            "இன்னொரு குறள்",
            "next",
        ] {
            assert_eq!(parse_yes_no_intent(y), YesNoIntent::Yes, "{y}");
        }
        for n in [
            "no",
            "Nope.",
            "stop",
            "enough",
            "இல்லை",
            "வேண்டாம்",
            "போதும்",
            "no story",
        ] {
            assert_eq!(parse_yes_no_intent(n), YesNoIntent::No, "{n}");
        }
        for s in ["story", "tell story", "கதை", "கதை சொல்"] {
            assert_eq!(parse_yes_no_intent(s), YesNoIntent::Story, "{s}");
        }
        assert_eq!(parse_yes_no_intent("banana"), YesNoIntent::Unclear);
        assert_eq!(parse_yes_no_intent(""), YesNoIntent::Unclear);
        // Tamil sandhi normalization strips trailing vallinam (`ப்`, `த்`, `க்`, `ச்`).
        assert_eq!(
            parse_yes_no_intent_in_lang("ஆமாம்ப்", Language::Tamil),
            YesNoIntent::Yes
        );
        assert_eq!(
            parse_yes_no_intent_in_lang("வேண்டாம்க்", Language::Tamil),
            YesNoIntent::No
        );
        assert_eq!(
            parse_yes_no_intent_in_lang("சரித்", Language::English),
            YesNoIntent::Yes
        );
    }

    #[test]
    fn expanded_anchor_words_and_english_opening_match() {
        for phrase in [
            "couplet 5",
            "verse 12",
            "thirukkural 1",
            "thirukural 42",
            "coral 7",
            "koral 9",
            "curl 3",
            "cural 8",
            "cura 10",
        ] {
            let parsed = parse_kural_selection_with_lines(phrase, Language::English, no_lines);
            assert!(
                matches!(parsed, KuralSelectionParse::SelectedOnly { .. }),
                "expected SelectedOnly for {phrase:?}, got {parsed:?}"
            );
        }

        let full = sample_full();
        let summary = kural_core::KuralSummary {
            number: full.kural.number,
            division_id: full.kural.division_id,
            adhikaram_id: full.kural.adhikaram_id,
            adhikaram_ta: String::new(),
            adhikaram_en: String::new(),
            line1_ta: full.kural.line1_ta.clone(),
            line2_ta: full.kural.line2_ta.clone(),
            transliteration1: full.kural.transliteration1.clone(),
            transliteration2: full.kural.transliteration2.clone(),
            translation_en: full.kural.translation_en.clone(),
        };
        assert_eq!(
            opening_match_text(&summary, Language::English),
            "A is the first of letters."
        );
        let en_lines = || {
            vec![
                (1u16, opening_match_text(&summary, Language::English)),
                (
                    2u16,
                    "No fruit have men of all their studied lore.".to_string(),
                ),
            ]
        };
        let matched = parse_kural_selection_with_lines(
            "A is the first of letters",
            Language::English,
            en_lines,
        );
        assert!(
            matches!(matched, KuralSelectionParse::SingleBreath { number: 1, .. }),
            "expected English opening-word match on Kural 1, got {matched:?}"
        );
    }

    #[test]
    fn single_breath_with_number() {
        let r = parse_kural_selection_with_lines(
            "குறள் 1 அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு",
            Language::Tamil,
            no_lines,
        );
        match r {
            KuralSelectionParse::SingleBreath {
                number,
                recitation_tail,
            } => {
                assert_eq!(number, 1);
                assert_eq!(recitation_tail, "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn selected_only_and_bare_numbers() {
        for (t, n) in [
            ("kural 5", 5),
            ("1", 1),
            ("423", 423),
            ("one", 1),
            ("ஒன்று", 1),
            ("குறள் 12", 12),
        ] {
            assert_eq!(
                parse_kural_selection_with_lines(t, Language::English, no_lines),
                KuralSelectionParse::SelectedOnly { number: n },
                "{t}"
            );
        }
    }

    #[test]
    fn out_of_range_and_unclear() {
        for t in ["kural 0", "1331", "குறள் 2000"] {
            assert_eq!(
                parse_kural_selection_with_lines(t, Language::English, no_lines),
                KuralSelectionParse::NeedsClarification { out_of_range: true },
                "{t}"
            );
        }
        assert_eq!(
            parse_kural_selection_with_lines("hello there", Language::English, no_lines),
            KuralSelectionParse::NeedsClarification {
                out_of_range: false
            }
        );
    }

    #[test]
    fn opening_words_without_number() {
        let lines = || {
            vec![
                (1u16, "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு".to_string()),
                (2u16, "அகர வரிசை வேறு குறள் இது".to_string()),
                (3u16, "கற்றதனால் ஆய பயன்என்கொல் வாலறிவன்".to_string()),
            ]
        };
        let r =
            parse_kural_selection_with_lines("அகர முதல எழுத்தெல்லாம் ஆதி பகவன்", Language::Tamil, lines);
        assert!(
            matches!(r, KuralSelectionParse::SingleBreath { number: 1, .. }),
            "{r:?}"
        );
        // Ambiguous 1-word opening is never guessed.
        let r = parse_kural_selection_with_lines("அகர", Language::Tamil, lines);
        assert_eq!(
            r,
            KuralSelectionParse::NeedsClarification {
                out_of_range: false
            }
        );
        // Shared 1-word prefix only: no unique strong match.
        let r = parse_kural_selection_with_lines("அகர வானம் நீலம்", Language::Tamil, lines);
        assert_eq!(
            r,
            KuralSelectionParse::NeedsClarification {
                out_of_range: false
            }
        );
    }

    fn assert_ta(s: &str) {
        assert!(
            !s.chars().any(|c| c.is_ascii_alphabetic()),
            "latin in ta: {s}"
        );
        assert!(!s.is_empty());
    }
    fn assert_en(s: &str) {
        assert!(
            !s.chars().any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c)),
            "tamil in en: {s}"
        );
        assert!(!s.is_empty());
    }

    #[test]
    fn prompts_are_script_pure() {
        assert_ta(ask_which_kural_prompt(Language::Tamil));
        assert_en(ask_which_kural_prompt(Language::English));
        assert_ta(&listen_recitation_prompt(1, Language::Tamil));
        assert_en(&listen_recitation_prompt(1, Language::English));
        assert_eq!(
            listen_recitation_prompt(1, Language::English),
            "Please recite Kural #1."
        );
        assert_eq!(
            listen_recitation_prompt(1, Language::Tamil),
            "குறள் 1 சொல்லுங்கள்."
        );
        for oor in [true, false] {
            assert_ta(clarify_prompt(oor, Language::Tamil));
            assert_en(clarify_prompt(oor, Language::English));
        }
        assert_ta(ask_another_prompt(Language::Tamil));
        assert_en(ask_another_prompt(Language::English));
    }

    const K1: &str = "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு";

    fn sample_full() -> FullKural {
        let mut full = crate_test_full();
        full.kural.line1_ta = "அகர முதல எழுத்தெல்லாம்".into();
        full.kural.line2_ta = "ஆதி பகவன் முதற்றே உலகு".into();
        full
    }

    fn crate_test_full() -> FullKural {
        use kural_core::{KuralChild, KuralCore};
        FullKural {
            kural: KuralCore {
                number: 1,
                division_id: 1,
                iyal_id: 1,
                adhikaram_id: 1,
                line1_ta: String::new(),
                line2_ta: String::new(),
                opening_letter_ta: "அ".into(),
                transliteration1: "akara mudhala".into(),
                transliteration2: "aadhi bhagavan".into(),
                meaning_mu_va: "எழுத்துகளுக்கு அகரம் முதல்.".into(),
                meaning_solomon: String::new(),
                meaning_kalaignar: String::new(),
                meaning_parimel: None,
                translation_en: "A is the first of letters.".into(),
                explanation_en: "Long explanation.".into(),
                couplet_en: "A, as its first of letters, every speech maintains.".into(),
                tts_kural_ta: String::new(),
                tts_kural_en: String::new(),
            },
            division: Division {
                id: 1,
                name_ta: "அறம்".into(),
                alt_name_ta: None,
                name_en: "Virtue".into(),
                transliteration: "Aram".into(),
                kural_start: 1,
                kural_end: 380,
            },
            iyal: Iyal {
                id: 1,
                division_id: 1,
                name_ta: "பாயிரம்".into(),
                alt_name_ta: None,
                name_en: "Prologue".into(),
                transliteration: "Payiram".into(),
                chapter_start: 1,
                chapter_end: 4,
            },
            adhikaram: Adhikaram {
                id: 1,
                division_id: 1,
                iyal_id: 1,
                name_ta: "கடவுள் வாழ்த்து".into(),
                name_en: "The Praise of God".into(),
                transliteration: "Kadavul".into(),
                kural_start: 1,
                kural_end: 10,
            },
            child: Some(KuralChild {
                kural_number: 1,
                kids_featured: true,
                simple_meaning_ta: "அ முதல் எழுத்து.".into(),
                simple_meaning_en: "A is the first letter.".into(),
                story_title_ta: String::new(),
                story_title_en: String::new(),
                kutty_story_ta: String::new(),
                kutty_story_en: String::new(),
                moral_ta: String::new(),
                moral_en: String::new(),
                game_blank_word_ta: String::new(),
                game_options_ta: Default::default(),
                game_options_en: Default::default(),
            }),
            youth: None,
            adult: None,
            tags: Vec::new(),
        }
    }

    #[test]
    fn feedback_bundle_purity_and_content() {
        let full = sample_full();
        let wrong = align_recitation(K1, "அகர முதல ஆதி அன்பு முதற்றே உலகு", Language::Tamil);
        let kids = build_feedback_speech_and_summary(
            &full,
            AgeGroup::Kids,
            Language::English,
            Language::Tamil,
            &wrong,
        );
        assert_eq!(kids.cue_phrase, "Oops!");
        assert_eq!(kids.verified_meaning, "A is the first letter.");
        assert_eq!(
            kids.full_kural_text,
            "அகர முதல எழுத்தெல்லாம்\nஆதி பகவன் முதற்றே உலகு"
        );
        assert!(kids.mistake_replay.is_some());
        assert_en(&kids.summary_en);
        assert_ta(&kids.summary_ta);
        let adult = build_feedback_speech_and_summary(
            &full,
            AgeGroup::Adult,
            Language::Tamil,
            Language::English,
            &wrong,
        );
        assert_eq!(adult.cue_phrase, "தவறு.");
        assert_eq!(adult.verified_meaning, "எழுத்துகளுக்கு அகரம் முதல்.");
        assert_eq!(
            adult.full_kural_text,
            "A, as its first of letters, every speech maintains."
        );
        let ok = align_recitation(K1, K1, Language::Tamil);
        let b = build_feedback_speech_and_summary(
            &full,
            AgeGroup::Youth,
            Language::English,
            Language::Tamil,
            &ok,
        );
        assert!(b.mistake_replay.is_none());
        assert_eq!(b.cue_phrase, "Well done!");
    }

    #[test]
    fn feedback_text_from_diff() {
        let wrong = align_recitation(K1, "அகர முதல ஆதி அன்பு முதற்றே உலகு", Language::Tamil);
        assert!(!wrong.is_correct);
        let ok = align_recitation(K1, K1, Language::Tamil);
        for tier in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
            for d in [&wrong, &ok] {
                assert_ta(&summary_ta(tier, d));
                assert_en(&summary_en(tier, d));
            }
        }
        assert_eq!(
            cue_phrase(AgeGroup::Kids, Language::English, false),
            "Oops!"
        );
        assert_eq!(cue_phrase(AgeGroup::Kids, Language::Tamil, false), "ஓப்ஸ்!");
        assert_eq!(
            cue_phrase(AgeGroup::Adult, Language::English, false),
            "Wrong."
        );
        assert_eq!(cue_phrase(AgeGroup::Youth, Language::Tamil, false), "தவறு.");
        for tier in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
            assert_ta(cue_phrase(tier, Language::Tamil, true));
            assert_en(cue_phrase(tier, Language::English, true));
        }
        let replay_en = mistake_replay(&wrong, Language::English).unwrap();
        assert!(replay_en.contains("You missed 'எழுத்தெல்லாம்'."));
        assert!(replay_en.contains("You said 'அன்பு' instead of 'பகவன்'."));
        assert!(mistake_replay(&ok, Language::Tamil).is_none());
        let replay_ta = mistake_replay(&wrong, Language::Tamil).unwrap();
        assert!(replay_ta.contains("என்ற வார்த்தையை விட்டுவிட்டீர்கள்"));
    }
}
