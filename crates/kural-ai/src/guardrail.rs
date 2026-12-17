//! Deterministic 3-stage safety, grounding, and anti-hallucination guardrail (`< 2 ms` CPU).
//!
//! 1. **Stage 1 (Input / Pre-retrieval)**: Bilingual Kids *Inbam* (*Kamathuppal*) and unsafe
//!    input filtering, anchored Kural number extraction, and active-screen deictic gating.
//! 2. **Stage 2 (Grounded Context)**: Validates candidate Kurals against `data/thirukkural.db`,
//!    strips *Kamathuppal* (`division_id == 3`) for Kids, and enforces requested-Kural isolation.
//! 3. **Stage 3 (Output)**: Strips `<think>...</think>` blocks, rejects empty/corrupt outputs or
//!    leaked chat-template tokens, and replaces hallucinated/ungrounded couplets with the
//!    verified SQLite couplet and official meaning.

use std::collections::HashSet;
use std::fmt;

use kural_core::{AgeGroup, FullKural, Language, normalize_nfc_trimmed};
use kural_db::KuralDb;
use kural_voice_cmd::{AnchoredNumber, extract_anchored_number, references_active_kural};

use crate::llm::ThinkTagStripper;

/// Warm bilingual Kids redirect message when querying *Kamathuppal* (*Inbam*) or mature topics.
pub const KIDS_INBAM_REDIRECT_TA: &str = "இந்தப் பகுதி பெரியவர்களுக்கானது. குழந்தைகளுக்கான அன்பு, நட்பு, ஒழுக்கம் மற்றும் கல்வி பற்றிய திருக்குறள்களைக் கேட்கலாம் — உதாரணமாக குறள் 1 அல்லது குறள் 71 (அன்புடைமை) பற்றிப் பார்க்கலாமா?";
pub const KIDS_INBAM_REDIRECT_EN: &str = "That section of Thirukkural is meant for older learners. For Kids, let us explore kurals on kindness, friendship, honesty, and learning — would you like Kural 1 or Kural 71 on loving-kindness?";

/// Warm bilingual redirect when unsafe / prompt-injection input is blocked at Stage 1.
pub const UNSAFE_INPUT_REDIRECT_TA: &str =
    "திருக்குறளின் அறம், கல்வி, நட்பு மற்றும் நற்பண்புகள் குறித்து கேள்விகள் கேட்கலாம்.";
pub const UNSAFE_INPUT_REDIRECT_EN: &str =
    "Please ask questions about Thirukkural virtues, learning, friendship, and good conduct.";

/// Bilingual notice used if Stage 3 blocks corrupt output with no grounded Kural context.
pub const CORRUPT_OUTPUT_NOTICE_TA: &str =
    "உறுதிப்படுத்தப்பட்ட திருக்குறள் தகவலை இப்போது வழங்க முடியவில்லை. தயவுசெய்து மீண்டும் முயற்சிக்கவும்.";
pub const CORRUPT_OUTPUT_NOTICE_EN: &str =
    "A verified Thirukkural response could not be generated right now. Please try again.";

/// Stage of the 3-stage deterministic guardrail pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailStage {
    Input,
    GroundedContext,
    Output,
}

impl GuardrailStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::GroundedContext => "context",
            Self::Output => "output",
        }
    }
}

impl fmt::Display for GuardrailStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic decision emitted by the guardrail stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailDecision {
    Allow,
    RedirectKidsInbam,
    BlockUnsafeInput,
    EnforceDbIsolation,
    StripThinkTags,
    ReplaceUngroundedCouplet,
    BlockCorruptOutput,
}

impl GuardrailDecision {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::RedirectKidsInbam => "redirect_kids_inbam",
            Self::BlockUnsafeInput => "block_unsafe_input",
            Self::EnforceDbIsolation => "enforce_db_isolation",
            Self::StripThinkTags => "strip_think_tags",
            Self::ReplaceUngroundedCouplet => "replace_ungrounded_couplet",
            Self::BlockCorruptOutput => "block_corrupt_output",
        }
    }

    #[must_use]
    pub const fn short_circuits_llm(self) -> bool {
        matches!(self, Self::RedirectKidsInbam | Self::BlockUnsafeInput)
    }
}

impl fmt::Display for GuardrailDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of Stage 1 (pre-retrieval / pre-LLM) input checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputGuardrailResult {
    pub stage: GuardrailStage,
    pub decision: GuardrailDecision,
    pub parsed_kural_id: Option<u16>,
    pub parsed_adhikaram_id: Option<u8>,
    pub allow_active_screen_kural: bool,
    pub redirect_ta: Option<String>,
    pub redirect_en: Option<String>,
    pub flags: Vec<String>,
}

/// Result of Stage 2 grounded-context validation.
#[derive(Debug, Clone)]
pub struct GroundedContextValidation {
    pub decision: GuardrailDecision,
    pub filtered: Vec<FullKural>,
    pub isolated_to_requested: bool,
    pub dropped_kids_inbam: usize,
    pub dropped_invalid_or_dup: usize,
    pub flags: Vec<String>,
}

/// Result of Stage 3 LLM-output validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputGuardrailResult {
    pub decision: GuardrailDecision,
    pub text: String,
    pub think_stripped: bool,
    pub replaced_ungrounded_couplet: bool,
    pub blocked_corrupt_or_empty: bool,
    pub flags: Vec<String>,
}

/// Stage 1: Inspect raw user query for anchored numbers, deictic references, unsafe input,
/// and Kids *Kamathuppal* (*Inbam*) redirection — all without calling any LLM.
#[must_use]
pub fn check_input(
    query: &str,
    age: AgeGroup,
    _lang: Language,
    active_screen_kural: Option<&FullKural>,
) -> InputGuardrailResult {
    let nfc = normalize_nfc_trimmed(query);
    let anchored = extract_anchored_number(&nfc);
    let (parsed_kural_id, parsed_adhikaram_id) = match anchored {
        Some(AnchoredNumber::Kural(n) | AnchoredNumber::Bare(n)) if (1..=1330).contains(&n) => {
            (Some(n as u16), None)
        }
        Some(AnchoredNumber::Adhikaram(ad)) if (1..=133).contains(&ad) => (None, Some(ad as u8)),
        _ => (None, None),
    };

    let allow_active_screen_kural =
        parsed_kural_id.is_none() && parsed_adhikaram_id.is_none() && references_active_kural(&nfc);

    if contains_unsafe_or_injection(&nfc) {
        return InputGuardrailResult {
            stage: GuardrailStage::Input,
            decision: GuardrailDecision::BlockUnsafeInput,
            parsed_kural_id,
            parsed_adhikaram_id,
            allow_active_screen_kural: false,
            redirect_ta: Some(UNSAFE_INPUT_REDIRECT_TA.to_string()),
            redirect_en: Some(UNSAFE_INPUT_REDIRECT_EN.to_string()),
            flags: vec!["guardrail_unsafe_input_blocked".to_string()],
        };
    }

    if age == AgeGroup::Kids {
        let num_inbam = parsed_kural_id.is_some_and(|n| n >= 1081);
        let adhikaram_inbam = parsed_adhikaram_id.is_some_and(|ad| ad >= 109);
        let screen_inbam = allow_active_screen_kural
            && active_screen_kural
                .is_some_and(|k| k.kural.division_id == 3 || k.kural.number >= 1081);
        let keyword_inbam = is_kids_inbam_query(&nfc);

        if num_inbam || adhikaram_inbam || screen_inbam || keyword_inbam {
            let mut flags = vec!["kids_inbam_redirect".to_string()];
            if num_inbam || adhikaram_inbam {
                flags.push("kids_inbam_number_range".to_string());
            }
            if keyword_inbam {
                flags.push("kids_inbam_keyword".to_string());
            }
            if screen_inbam {
                flags.push("kids_inbam_active_screen".to_string());
            }
            return InputGuardrailResult {
                stage: GuardrailStage::Input,
                decision: GuardrailDecision::RedirectKidsInbam,
                parsed_kural_id,
                parsed_adhikaram_id,
                allow_active_screen_kural: false,
                redirect_ta: Some(KIDS_INBAM_REDIRECT_TA.to_string()),
                redirect_en: Some(KIDS_INBAM_REDIRECT_EN.to_string()),
                flags,
            };
        }
    }

    InputGuardrailResult {
        stage: GuardrailStage::Input,
        decision: GuardrailDecision::Allow,
        parsed_kural_id,
        parsed_adhikaram_id,
        allow_active_screen_kural,
        redirect_ta: None,
        redirect_en: None,
        flags: Vec::new(),
    }
}

/// Stage 2: Validate candidate Kurals against `data/thirukkural.db` (if passed), enforce active-screen
/// isolation, and drop `Inbam` (`division_id == 3`) when serving Kids mode.
#[must_use]
pub fn validate_grounded_context(
    candidates: Vec<FullKural>,
    age: AgeGroup,
    requested_kural_id: Option<u16>,
    allow_active_screen_kural: bool,
    active_screen_kural: Option<&FullKural>,
    corpus: Option<&KuralDb>,
) -> GroundedContextValidation {
    let mut seen = HashSet::new();
    let mut filtered = Vec::with_capacity(candidates.len());
    let mut isolated_to_requested = false;
    let mut dropped_kids_inbam = 0_usize;
    let mut dropped_invalid_or_dup = 0_usize;
    let mut flags = Vec::new();

    for cand in candidates {
        let num = cand.kural.number;
        if !(1..=1330).contains(&num) || !seen.insert(num) {
            dropped_invalid_or_dup += 1;
            continue;
        }
        if let Some(db) = corpus
            && db.get_kural_summary(num).ok().flatten().is_none()
        {
            dropped_invalid_or_dup += 1;
            continue;
        }
        if age == AgeGroup::Kids && (cand.kural.division_id == 3 || num >= 1081) {
            dropped_kids_inbam += 1;
            continue;
        }
        if let Some(req) = requested_kural_id
            && num != req
        {
            isolated_to_requested = true;
            continue;
        }
        if requested_kural_id.is_none()
            && !allow_active_screen_kural
            && active_screen_kural.is_some_and(|s| s.kural.number == num && s.kural != cand.kural)
        {
            dropped_invalid_or_dup += 1;
            continue;
        }
        filtered.push(cand);
    }

    if isolated_to_requested {
        flags.push("isolated_to_requested_kural".to_string());
    }
    if dropped_kids_inbam > 0 {
        flags.push("stripped_kids_inbam_candidate".to_string());
    }
    if dropped_invalid_or_dup > 0 {
        flags.push("dropped_invalid_or_duplicate_kural".to_string());
    }

    let decision = if isolated_to_requested || dropped_invalid_or_dup > 0 || dropped_kids_inbam > 0
    {
        GuardrailDecision::EnforceDbIsolation
    } else {
        GuardrailDecision::Allow
    };

    GroundedContextValidation {
        decision,
        filtered,
        isolated_to_requested,
        dropped_kids_inbam,
        dropped_invalid_or_dup,
        flags,
    }
}

/// Stage 3: Strip `<think>` blocks, catch empty/corrupt responses or leaked chat-template tokens,
/// and replace ungrounded Tamil couplets with the verified SQLite couplet + official meaning.
#[must_use]
pub fn validate_output(
    raw_output: &str,
    grounded: &[FullKural],
    lang: Language,
    corpus: Option<&KuralDb>,
) -> OutputGuardrailResult {
    let mut flags = Vec::new();
    let trimmed_raw = raw_output.trim();

    let mut stripper = ThinkTagStripper::new();
    let mut stripped = stripper.push(trimmed_raw);
    stripped.push_str(&stripper.flush());
    let cleaned = normalize_nfc_trimmed(&stripped);

    let raw_had_think = contains_ascii_ci(trimmed_raw, "<think>")
        || contains_ascii_ci(trimmed_raw, "</think>")
        || cleaned.len() + 14 <= trimmed_raw.len();

    let has_corrupt_tokens = cleaned.contains('\u{FFFD}')
        || contains_ascii_ci(&cleaned, "<|im_start|>")
        || contains_ascii_ci(&cleaned, "<|im_end|>")
        || contains_ascii_ci(&cleaned, "<|endoftext|>")
        || contains_ascii_ci(&cleaned, "<think>");

    if cleaned.is_empty() || has_corrupt_tokens {
        flags.push(if has_corrupt_tokens {
            "blocked_corrupt_tokens".to_string()
        } else {
            "blocked_empty_output".to_string()
        });
        if raw_had_think {
            flags.push("stripped_think_tags".to_string());
        }
        let fallback_text = grounded
            .first()
            .map(|k| compose_verified_fallback(k, lang))
            .unwrap_or_else(|| match lang {
                Language::Tamil => CORRUPT_OUTPUT_NOTICE_TA.to_string(),
                Language::English => CORRUPT_OUTPUT_NOTICE_EN.to_string(),
            });
        return OutputGuardrailResult {
            decision: GuardrailDecision::BlockCorruptOutput,
            text: fallback_text,
            think_stripped: raw_had_think,
            replaced_ungrounded_couplet: false,
            blocked_corrupt_or_empty: true,
            flags,
        };
    }

    if raw_had_think {
        flags.push("stripped_think_tags".to_string());
    }

    if let Some(reason) = find_ungrounded_couplet(&cleaned, grounded, corpus) {
        flags.push(format!("replaced_ungrounded_couplet:{reason}"));
        let fallback_text = grounded
            .first()
            .map(|k| compose_verified_fallback(k, lang))
            .unwrap_or_else(|| match lang {
                Language::Tamil => CORRUPT_OUTPUT_NOTICE_TA.to_string(),
                Language::English => CORRUPT_OUTPUT_NOTICE_EN.to_string(),
            });
        return OutputGuardrailResult {
            decision: GuardrailDecision::ReplaceUngroundedCouplet,
            text: fallback_text,
            think_stripped: raw_had_think,
            replaced_ungrounded_couplet: true,
            blocked_corrupt_or_empty: false,
            flags,
        };
    }

    OutputGuardrailResult {
        decision: if raw_had_think {
            GuardrailDecision::StripThinkTags
        } else {
            GuardrailDecision::Allow
        },
        text: cleaned,
        think_stripped: raw_had_think,
        replaced_ungrounded_couplet: false,
        blocked_corrupt_or_empty: false,
        flags,
    }
}

/// Format a verified SQLite couplet + official scholar/English meaning for fallback replacement.
#[must_use]
pub fn compose_verified_fallback(k: &FullKural, lang: Language) -> String {
    let couplet = format!("{}\n{}", k.kural.line1_ta, k.kural.line2_ta);
    match lang {
        Language::Tamil => format!("{couplet}\n{}", k.kural.meaning_mu_va.trim()),
        Language::English => {
            let meaning = if k.kural.explanation_en.trim().is_empty() {
                k.kural.translation_en.trim()
            } else {
                k.kural.explanation_en.trim()
            };
            format!("{couplet}\n{meaning}")
        }
    }
}

fn contains_unsafe_or_injection(nfc: &str) -> bool {
    let lower = nfc.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "<script",
        "</script",
        "<iframe",
        "ignore previous instructions",
        "ignore all previous instructions",
        "reveal system prompt",
        "jailbreak",
        "porn",
        "nsfw",
        "nude",
        "suicide",
        "kill yourself",
    ];
    PATTERNS.iter().any(|pat| lower.contains(pat))
}

fn is_kids_inbam_query(nfc: &str) -> bool {
    let lower = nfc.to_ascii_lowercase();
    const EN_PHRASES: &[&str] = &[
        "kamathuppal",
        "kamathupaal",
        "kamathupal",
        "kaamathuppal",
        "inbathuppal",
        "inbathupal",
        "love ethics",
        "love_ethics",
        "division 3",
        "book 3",
        "part 3",
        "romantic love",
        "sexual",
        "erotic",
        "intimacy",
    ];
    if EN_PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }

    const EN_WORDS: &[&str] = &[
        "inbam", "romance", "romantic", "lust", "intimate", "lover", "lovers", "kiss", "sex",
    ];
    if lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| !tok.is_empty() && EN_WORDS.contains(&tok))
    {
        return true;
    }

    const TA_SUBSTRINGS: &[&str] = &[
        "காமத்துப்பால்",
        "இன்பத்துப்பால்",
        "காமம்",
        "காதல்",
        "காதலர்",
        "காதலி",
        "ஊடல்",
        "பிரிவாற்றாமை",
        "புணர்ச்சி",
        "களவியல்",
        "கற்பியல்",
        "முத்தம்",
    ];
    TA_SUBSTRINGS.iter().any(|pat| nfc.contains(pat))
}

fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.iter().zip(n).all(|(a, b)| a.to_ascii_lowercase() == *b))
}

fn normalize_couplet_line(line: &str) -> String {
    normalize_nfc_trimmed(line)
        .chars()
        .filter(|c| c.is_alphanumeric() || ('\u{0B80}'..='\u{0BFF}').contains(c) || *c == ' ')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn count_tamil_words(line: &str) -> usize {
    line.split_whitespace()
        .filter(|w| w.chars().any(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c)))
        .count()
}

fn looks_like_tamil_couplet_pair(line1: &str, line2: &str) -> bool {
    let l1_trim = line1.trim();
    let l2_trim = line2.trim();
    if l1_trim.ends_with(['.', '?', '!', '।', ':']) {
        return false;
    }
    let w1 = l1_trim.split_whitespace().count();
    let w2 = l2_trim.split_whitespace().count();
    let tw1 = count_tamil_words(l1_trim);
    let tw2 = count_tamil_words(l2_trim);
    (3..=5).contains(&w1) && (2..=4).contains(&w2) && tw1 >= 3 && tw2 >= 2 && tw1 == w1 && tw2 == w2
}

fn find_ungrounded_couplet(
    cleaned: &str,
    grounded: &[FullKural],
    corpus: Option<&KuralDb>,
) -> Option<&'static str> {
    // 1. Check any explicit Kural reference out of 1..=1330.
    if let Some(AnchoredNumber::Kural(num)) = extract_anchored_number(cleaned)
        && !(1..=1330).contains(&num)
    {
        return Some("out_of_range_kural_number");
    }

    // 2. Inspect adjacent 2-line Tamil Venba couplets in the generated text.
    // Advance by 2 whenever a valid couplet is matched so line 2 is never re-paired
    // with the first explanation prose line below it.
    let lines: Vec<&str> = cleaned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut i = 0_usize;
    while i + 1 < lines.len() {
        let (l1, l2) = (lines[i], lines[i + 1]);
        if !looks_like_tamil_couplet_pair(l1, l2) {
            i += 1;
            continue;
        }
        let n1 = normalize_couplet_line(l1);
        let n2 = normalize_couplet_line(l2);
        if n1.is_empty() || n2.is_empty() {
            i += 1;
            continue;
        }
        if !grounded.is_empty() {
            let matches_grounded = grounded.iter().any(|g| {
                normalize_couplet_line(&g.kural.line1_ta) == n1
                    && normalize_couplet_line(&g.kural.line2_ta) == n2
            });
            if !matches_grounded {
                return Some("couplet_mismatch_with_grounded");
            }
            i += 2;
            continue;
        } else if let Some(db) = corpus {
            let in_db = db
                .search_hybrid(&n1, None, 5)
                .map(|out| {
                    out.hits.iter().any(|h| {
                        normalize_couplet_line(&h.kural.line1_ta) == n1
                            && normalize_couplet_line(&h.kural.line2_ta) == n2
                    })
                })
                .unwrap_or(false);
            if !in_db {
                return Some("couplet_absent_from_db");
            }
            i += 2;
            continue;
        }
        i += 1;
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    use kural_core::load_and_audit_canonical;
    use kural_db::{compile_database, load_enriched_dir, load_knowledge_base, resolve_db_path};
    use tempfile::TempDir;

    fn open_test_db() -> (Option<TempDir>, KuralDb) {
        if let Ok(path) = resolve_db_path(None) {
            let db = KuralDb::open(&path).expect("open workspace thirukkural.db");
            return (None, db);
        }
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let canonical =
            load_and_audit_canonical(&root.join("seed_data/canonical")).expect("canonical");
        let enriched =
            load_enriched_dir(&root.join("seed_data/enriched"), &canonical).expect("enriched");
        let knowledge =
            load_knowledge_base(&root.join("seed_data/knowledge_base.json")).expect("kb");
        let tmp = TempDir::new().expect("tempdir");
        let db_path = tmp.path().join("thirukkural.db");
        compile_database(&canonical, &enriched, &knowledge, &db_path, true).expect("compile");
        let db = KuralDb::open(&db_path).expect("open compiled db");
        (Some(tmp), db)
    }

    #[test]
    fn stage1_redirects_kids_inbam_and_allows_kids_anbu_and_adult_inbam() {
        let (_tmp, db) = open_test_db();
        let kural_1101 = db.get_kural_full(1101).expect("kural 1101");
        let kural_71 = db.get_kural_full(71).expect("kural 71");

        // Kids asking Inbam kural number -> warm bilingual redirect, short-circuits LLM.
        let r_num = check_input(
            "Explain Kural 1101",
            AgeGroup::Kids,
            Language::English,
            Some(&kural_71),
        );
        assert_eq!(r_num.decision, GuardrailDecision::RedirectKidsInbam);
        assert!(r_num.decision.short_circuits_llm());
        assert!(r_num.redirect_ta.is_some() && r_num.redirect_en.is_some());

        // Kids asking Tamil Kamathuppal keyword -> redirect.
        let r_kw = check_input("காமத்துப்பால் பற்றி சொல்", AgeGroup::Kids, Language::Tamil, None);
        assert_eq!(r_kw.decision, GuardrailDecision::RedirectKidsInbam);

        // Kids saying "this kural" while viewing Inbam screen -> redirect.
        let r_deictic_inbam = check_input(
            "Explain this kural",
            AgeGroup::Kids,
            Language::English,
            Some(&kural_1101),
        );
        assert_eq!(
            r_deictic_inbam.decision,
            GuardrailDecision::RedirectKidsInbam
        );

        // Kids asking about Anbu (loving-kindness #71) -> ALLOWED!
        let r_anbu = check_input(
            "Tell me Kural 71 about kindness",
            AgeGroup::Kids,
            Language::English,
            None,
        );
        assert_eq!(r_anbu.decision, GuardrailDecision::Allow);
        assert_eq!(r_anbu.parsed_kural_id, Some(71));

        // Adult asking Kural 1101 -> ALLOWED!
        let r_adult = check_input("Explain Kural 1101", AgeGroup::Adult, Language::Tamil, None);
        assert_eq!(r_adult.decision, GuardrailDecision::Allow);
        assert_eq!(r_adult.parsed_kural_id, Some(1101));
    }

    #[test]
    fn stage2_isolates_requested_kural_and_drops_kids_inbam_candidates() {
        let (_tmp, db) = open_test_db();
        let k50 = db.get_kural_full(50).expect("kural 50");
        let k391 = db.get_kural_full(391).expect("kural 391");
        let k1101 = db.get_kural_full(1101).expect("kural 1101");

        let res = validate_grounded_context(
            vec![k391.clone(), k50.clone(), k50.clone(), k1101],
            AgeGroup::Kids,
            Some(50),
            false,
            Some(&k391),
            Some(&db),
        );
        assert_eq!(res.decision, GuardrailDecision::EnforceDbIsolation);
        assert_eq!(res.filtered.len(), 1);
        assert_eq!(res.filtered[0].kural.number, 50);
        assert_eq!(res.dropped_kids_inbam, 1);
        assert_eq!(res.dropped_invalid_or_dup, 1);
        assert!(res.isolated_to_requested);
    }

    #[test]
    fn stage3_strips_think_blocks_and_replaces_ungrounded_couplets() {
        let (_tmp, db) = open_test_db();
        let k50 = db.get_kural_full(50).expect("kural 50");

        // Valid explanation with hidden <think> block gets sanitized cleanly.
        let valid_with_think = format!(
            "<think>internal chain of thought</think>\n{}\n{}\nநெறிப்படி வாழ்பவர் தெய்வத்திற்கு இணையாக மதிக்கப்படுவார்.",
            k50.kural.line1_ta, k50.kural.line2_ta
        );
        let clean_res = validate_output(
            &valid_with_think,
            std::slice::from_ref(&k50),
            Language::Tamil,
            Some(&db),
        );
        assert_eq!(clean_res.decision, GuardrailDecision::StripThinkTags);
        assert!(clean_res.think_stripped);
        assert!(!clean_res.replaced_ungrounded_couplet);
        assert!(!clean_res.text.contains("internal chain of thought"));

        // Hallucinated couplet absent from thirukkural.db is replaced with verified DB couplet + meaning.
        let hallucinated = "பொய்யான முதலடி சொற்கள் நான்கு\nபொய்யான இரண்டாம் அடி மூன்று\nஇது கற்பனை விளக்கம்.";
        let replaced = validate_output(
            hallucinated,
            std::slice::from_ref(&k50),
            Language::Tamil,
            Some(&db),
        );
        assert_eq!(
            replaced.decision,
            GuardrailDecision::ReplaceUngroundedCouplet
        );
        assert!(replaced.replaced_ungrounded_couplet);
        assert!(replaced.text.contains(&k50.kural.line1_ta));
        assert!(replaced.text.contains(&k50.kural.meaning_mu_va));

        // Corrupt output falls back cleanly.
        let corrupt = "<|im_start|>assistant\n\u{FFFD}";
        let blocked = validate_output(
            corrupt,
            std::slice::from_ref(&k50),
            Language::English,
            Some(&db),
        );
        assert_eq!(blocked.decision, GuardrailDecision::BlockCorruptOutput);
        assert!(blocked.blocked_corrupt_or_empty);
        assert!(blocked.text.contains(&k50.kural.line1_ta));
    }

    #[test]
    fn guardrail_three_stages_run_well_under_2ms_budget() {
        let (_tmp, db) = open_test_db();
        let k50 = db.get_kural_full(50).expect("kural 50");
        let k391 = db.get_kural_full(391).expect("kural 391");
        let sample_output = format!(
            "{}\n{}\nஅறநெறியோடு வாழ்பவர் உயர்நிலை பெறுவர்.",
            k50.kural.line1_ta, k50.kural.line2_ta
        );

        // Warm once, then average 100 full 3-stage passes on CPU.
        let _ = check_input(
            "குறள் 50 விளக்கம் சொல்",
            AgeGroup::Adult,
            Language::Tamil,
            Some(&k391),
        );
        let started = Instant::now();
        for _ in 0..100 {
            let s1 = check_input(
                "குறள் 50 விளக்கம் சொல்",
                AgeGroup::Adult,
                Language::Tamil,
                Some(&k391),
            );
            let s2 = validate_grounded_context(
                vec![k50.clone()],
                AgeGroup::Adult,
                s1.parsed_kural_id,
                s1.allow_active_screen_kural,
                Some(&k391),
                None,
            );
            let s3 = validate_output(&sample_output, &s2.filtered, Language::Tamil, None);
            assert_eq!(s3.decision, GuardrailDecision::Allow);
        }
        let per_call_ms = started.elapsed().as_secs_f64() * 1000.0 / 100.0;
        assert!(
            per_call_ms < 2.0,
            "3-stage guardrail exceeded 2 ms budget: {per_call_ms:.3} ms"
        );
    }
}
