use crate::DbError;
use crate::embedder::TextEmbedder;
use crate::vector::VectorIndex;
use kural_core::{
    KnowledgeEntry, KuralSummary, SearchHit, SearchMatchKind, SearchOutcome, normalize_nfc_trimmed,
};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use strsim::normalized_damerau_levenshtein;

const FUZZY_THRESHOLD: f64 = 0.72;
/// Maximum FTS5 / dense candidates collected per retrieval modality before RRF fusion.
pub const RRF_CANDIDATE_LIMIT: usize = 50;

/// Clean `kurals_fts` columns queried via FTS5 column filter syntax.
///
/// Explicitly excludes `kutty_story_en`, `youth_analysis_en`, `kutty_story_ta`,
/// `youth_analysis_ta` (which contain boilerplate like `"studies, friendships, leadership, and digital choices"`
/// and `"friend"`/`"love"` across hundreds/all 1,330 rows) and `division_en`
/// (`"Book of Wealth & Polity"` / `"Book of Love & Affection"` across 250–700 rows)
/// so BM25 IDF stays sharp without altering `data/thirukkural.db`.
const FTS_CLEAN_COLUMNS: &str = "{adhikaram_ta adhikaram_en division_ta line1_ta line2_ta transliteration meaning_ta translation_en tags_text}";

/// Column-aligned BM25 weights matching `kurals_fts` (`schema.rs:131-146`):
/// 0: kural_number (UNINDEXED), 1: adhikaram_ta, 2: adhikaram_en,
/// 3: division_ta, 4: division_en, 5: line1_ta, 6: line2_ta,
/// 7: transliteration, 8: meaning_ta, 9: translation_en,
/// 10: kutty_story_ta, 11: kutty_story_en, 12: youth_analysis_ta,
/// 13: youth_analysis_en, 14: tags_text.
const KURALS_BM25_ARGS: &str =
    "0.0, 6.0, 6.0, 0.2, 0.0, 3.0, 3.0, 2.0, 1.5, 3.0, 0.0, 0.0, 0.0, 0.0, 2.0";

#[inline]
const fn is_tamil_char(c: char) -> bool {
    matches!(c, '\u{0B80}'..='\u{0BFF}')
}

/// Ranking and filtering parameters for RRF hybrid search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RrfSearchParams {
    pub division_id: Option<u8>,
    pub min_vec_cosine: f32,
    pub rrf_k: f32,
    pub limit: usize,
}

/// Stage-1 RRF candidate carrying FTS5 BM25 and dense cosine rank diagnostics for Stage-2 reranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RrfCandidate {
    pub kural: KuralSummary,
    pub rrf_score: f32,
    pub fts_rank: Option<usize>,
    pub bm25_score: Option<f64>,
    pub vec_rank: Option<usize>,
    pub vec_cosine: f32,
}

/// Stage-1 candidate slate outcome before Stage-2 reranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridRrfCandidatesOutcome {
    pub candidates: Vec<RrfCandidate>,
    pub max_vec_cosine: f32,
    pub max_rrf_score: f32,
    pub has_exact_or_fts_match: bool,
}

/// Combined hybrid search result carrying OOS confidence diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridRrfOutcome {
    pub outcome: SearchOutcome,
    pub max_vec_cosine: f32,
    pub max_rrf_score: f32,
    pub has_exact_or_fts_match: bool,
}

/// Ranked Knowledge Base match carrying cosine + FTS5 RRF scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeRrfResult {
    pub entry: KnowledgeEntry,
    pub vec_cosine: f32,
    pub rrf_score: f32,
    pub has_fts_match: bool,
}

#[derive(Clone)]
struct FuzzyCandidate {
    display: String,
    search_query: String,
    adhikaram_id: Option<u8>,
    has_tamil: bool,
    has_latin: bool,
}

fn is_digit_char(c: char) -> bool {
    c.is_ascii_digit() || ('\u{0BE6}'..='\u{0BEF}').contains(&c)
}

fn tokenize_for_number_matching(raw: &str) -> Vec<String> {
    let nfc = normalize_nfc_trimmed(raw);
    let mut spaced = String::with_capacity(nfc.len() + 8);
    let mut prev_kind: Option<u8> = None; // 1 = digit, 2 = letter/tamil

    for ch in nfc.chars().flat_map(char::to_lowercase) {
        if is_digit_char(ch) {
            if prev_kind == Some(2) {
                spaced.push(' ');
            }
            spaced.push(ch);
            prev_kind = Some(1);
        } else if ch.is_alphabetic() || is_tamil_char(ch) {
            if prev_kind == Some(1) {
                spaced.push(' ');
            }
            spaced.push(ch);
            prev_kind = Some(2);
        } else if prev_kind.is_some() {
            spaced.push(' ');
            prev_kind = None;
        }
    }

    spaced.split_whitespace().map(ToString::to_string).collect()
}

fn parse_digit_token(tok: &str) -> Option<u32> {
    let mut cleaned = tok
        .strip_suffix("வது")
        .or_else(|| tok.strip_suffix("ஆவது"))
        .or_else(|| tok.strip_suffix("ஆம்"))
        .or_else(|| tok.strip_suffix("ம்"))
        .unwrap_or(tok);

    for suffix in ["st", "nd", "rd", "th"] {
        if let Some(prefix) = cleaned.strip_suffix(suffix)
            && !prefix.is_empty()
            && prefix.chars().all(is_digit_char)
        {
            cleaned = prefix;
            break;
        }
    }

    if cleaned.is_empty() {
        return None;
    }

    let mut ascii_buf = String::with_capacity(cleaned.len());
    for ch in cleaned.chars() {
        if ch.is_ascii_digit() {
            ascii_buf.push(ch);
        } else if ('\u{0BE6}'..='\u{0BEF}').contains(&ch) {
            let d = (ch as u32 - '\u{0BE6}' as u32) as u8;
            ascii_buf.push((b'0' + d) as char);
        } else {
            return None;
        }
    }
    ascii_buf.parse::<u32>().ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPart {
    Unit(u32),
    Teen(u32),
    Ten(u32),
    HundredUnit(u32),
    Hundred,
    Thousand,
    Compound(u32),
    Digit(u32),
}

fn classify_english_number_word(word: &str) -> Option<NumPart> {
    match word {
        "one" | "first" => Some(NumPart::Unit(1)),
        "two" | "second" => Some(NumPart::Unit(2)),
        "three" | "third" => Some(NumPart::Unit(3)),
        "four" | "fourth" => Some(NumPart::Unit(4)),
        "five" | "fifth" => Some(NumPart::Unit(5)),
        "six" | "sixth" => Some(NumPart::Unit(6)),
        "seven" | "seventh" => Some(NumPart::Unit(7)),
        "eight" | "eighth" => Some(NumPart::Unit(8)),
        "nine" | "ninth" => Some(NumPart::Unit(9)),
        "ten" | "tenth" => Some(NumPart::Teen(10)),
        "eleven" | "eleventh" => Some(NumPart::Teen(11)),
        "twelve" | "twelfth" => Some(NumPart::Teen(12)),
        "thirteen" | "thirteenth" => Some(NumPart::Teen(13)),
        "fourteen" | "fourteenth" => Some(NumPart::Teen(14)),
        "fifteen" | "fifteenth" => Some(NumPart::Teen(15)),
        "sixteen" | "sixteenth" => Some(NumPart::Teen(16)),
        "seventeen" | "seventeenth" => Some(NumPart::Teen(17)),
        "eighteen" | "eighteenth" => Some(NumPart::Teen(18)),
        "nineteen" | "nineteenth" => Some(NumPart::Teen(19)),
        "twenty" | "twentieth" => Some(NumPart::Ten(20)),
        "thirty" | "thirtieth" => Some(NumPart::Ten(30)),
        "forty" | "fourty" | "fortieth" => Some(NumPart::Ten(40)),
        "fifty" | "fiftieth" => Some(NumPart::Ten(50)),
        "sixty" | "sixtieth" => Some(NumPart::Ten(60)),
        "seventy" | "seventieth" => Some(NumPart::Ten(70)),
        "eighty" | "eightieth" => Some(NumPart::Ten(80)),
        "ninety" | "ninetieth" => Some(NumPart::Ten(90)),
        "hundred" | "hundredth" => Some(NumPart::Hundred),
        "thousand" | "thousandth" => Some(NumPart::Thousand),
        _ => None,
    }
}

fn exact_tamil_number_word(tok: &str) -> Option<NumPart> {
    match tok {
        "ஒன்று" | "ஒண்ணு" | "ஒன்னு" | "முதல்" | "முதலாவது" | "முதலாம்" | "ஒன்றாவது" | "ஒன்றாம்" => {
            Some(NumPart::Unit(1))
        }
        "இரண்டு" | "ரெண்டு" | "இரண்டாவது" | "ரெண்டாவது" | "இரண்டாம்" | "ரெண்டாம்" => {
            Some(NumPart::Unit(2))
        }
        "மூன்று" | "மூணு" | "மூன்றாவது" | "மூணாவது" | "மூன்றாம்" | "மூணாம்" => {
            Some(NumPart::Unit(3))
        }
        "நான்கு" | "நாலு" | "நான்காவது" | "நாலாவது" | "நான்காம்" | "நாலாம்" => {
            Some(NumPart::Unit(4))
        }
        "ஐந்து" | "அஞ்சு" | "ஐந்தாவது" | "அஞ்சாவது" | "ஐந்தாம்" | "அஞ்சாம்" => {
            Some(NumPart::Unit(5))
        }
        "ஆறு" | "ஆறாவது" | "ஆறாம்" => Some(NumPart::Unit(6)),
        "ஏழு" | "ஏழாவது" | "ஏழாம்" => Some(NumPart::Unit(7)),
        "எட்டு" | "எட்டாவது" | "எட்டாம்" => {
            Some(NumPart::Unit(8))
        }
        "ஒன்பது" | "ஒன்பதாவது" | "ஒன்பதாம்" => {
            Some(NumPart::Unit(9))
        }
        "பத்து" | "பத்தாவது" | "பத்தாம்" => {
            Some(NumPart::Teen(10))
        }
        "பதினொன்று" | "பதினொண்ணு" | "பதினொன்னு" => {
            Some(NumPart::Teen(11))
        }
        "பன்னிரண்டு" | "பன்னெண்டு" | "பனிரண்டு" => {
            Some(NumPart::Teen(12))
        }
        "பதிமூன்று" | "பதிமூணு" => Some(NumPart::Teen(13)),
        "பதினான்கு" | "பதிநான்கு" | "பதினாலு" => {
            Some(NumPart::Teen(14))
        }
        "பதினைந்து" | "பதினஞ்சு" => Some(NumPart::Teen(15)),
        "பதினாறு" => Some(NumPart::Teen(16)),
        "பதினேழு" => Some(NumPart::Teen(17)),
        "பதினெட்டு" => Some(NumPart::Teen(18)),
        "பத்தொன்பது" => Some(NumPart::Teen(19)),
        "இருபது" | "இருவது" => Some(NumPart::Ten(20)),
        "முப்பது" => Some(NumPart::Ten(30)),
        "நாற்பது" | "நாப்பது" => Some(NumPart::Ten(40)),
        "ஐம்பது" | "அம்பது" => Some(NumPart::Ten(50)),
        "அறுபது" => Some(NumPart::Ten(60)),
        "எழுபது" => Some(NumPart::Ten(70)),
        "எண்பது" => Some(NumPart::Ten(80)),
        "தொண்ணூறு" => Some(NumPart::Ten(90)),
        "நூறு" | "நூறாவது" | "நூறாம்" => Some(NumPart::Hundred),
        "இருநூறு" => Some(NumPart::HundredUnit(200)),
        "முந்நூறு" | "முன்னூறு" => Some(NumPart::HundredUnit(300)),
        "நானூறு" => Some(NumPart::HundredUnit(400)),
        "ஐந்நூறு" | "ஐநூறு" => Some(NumPart::HundredUnit(500)),
        "அறுநூறு" => Some(NumPart::HundredUnit(600)),
        "எழுநூறு" => Some(NumPart::HundredUnit(700)),
        "எண்ணூறு" => Some(NumPart::HundredUnit(800)),
        "தொள்ளாயிரம்" => Some(NumPart::HundredUnit(900)),
        "ஆயிரம்" | "ஓராயிரம்" | "ஆயிரமாவது" => {
            Some(NumPart::Thousand)
        }
        _ => None,
    }
}

const TAMIL_NUM_STEMS: &[(&str, u32)] = &[
    ("ஆயிரத்த", 1000),
    ("தொள்ளாயிரத்த", 900),
    ("எண்ணூற்ற", 800),
    ("எழுநூற்ற", 700),
    ("அறுநூற்ற", 600),
    ("ஐந்நூற்ற", 500),
    ("ஐநூற்ற", 500),
    ("நானூற்ற", 400),
    ("முந்நூற்ற", 300),
    ("முன்னூற்ற", 300),
    ("இருநூற்ற", 200),
    ("நூற்ற", 100),
    ("நூத்த", 100),
    ("தொண்ணூற்ற", 90),
    ("எண்பத்த", 80),
    ("எழுபத்த", 70),
    ("அறுபத்த", 60),
    ("ஐம்பத்த", 50),
    ("நாற்பத்த", 40),
    ("முப்பத்த", 30),
    ("இருபத்த", 20),
];

fn tamil_sandhi_candidates(rest: &str) -> Vec<String> {
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return Vec::new();
    };
    let tail = chars.as_str();
    match first {
        '\u{0BC1}' => {
            let mut cands = vec![tail.to_string()];
            for prefix in ["ப்", "த்", "க்", "ச்"] {
                if let Some(stripped) = tail.strip_prefix(prefix) {
                    cands.push(stripped.to_string());
                }
            }
            cands
        }
        '\u{0BBF}' => {
            let mut cands = vec![tail.to_string(), format!("இ{tail}")];
            for prefix in ["ப்", "த்", "க்", "ச்"] {
                if let Some(stripped) = tail.strip_prefix(prefix) {
                    cands.push(stripped.to_string());
                }
            }
            cands
        }
        '\u{0BBE}' => vec![format!("ஆ{tail}")],
        '\u{0BC0}' => vec![format!("ஈ{tail}")],
        '\u{0BC6}' => vec![format!("எ{tail}")],
        '\u{0BC7}' => vec![format!("ஏ{tail}")],
        '\u{0BC8}' => vec![format!("ஐ{tail}")],
        '\u{0BCA}' => vec![format!("ஒ{tail}")],
        '\u{0BCB}' => vec![format!("ஓ{tail}")],
        '\u{0BCD}' => Vec::new(),
        _ => vec![format!("அ{rest}")],
    }
}

fn parse_tamil_number_word(tok: &str, depth: u8) -> Option<NumPart> {
    if tok.is_empty() || depth > 4 {
        return None;
    }
    if let Some(part) = exact_tamil_number_word(tok) {
        return Some(part);
    }
    for ord_suffix in ["\u{0BBE}வது", "\u{0BBE}ம்", "வது", "ம்"] {
        if let Some(stem) = tok.strip_suffix(ord_suffix) {
            if ord_suffix.starts_with('\u{0BBE}') {
                if let Some(part) = parse_tamil_number_word(&format!("{stem}\u{0BC1}"), depth + 1) {
                    return Some(part);
                }
                if let Some(part) = parse_tamil_number_word(&format!("{stem}ம்"), depth + 1) {
                    return Some(part);
                }
            } else if let Some(part) = parse_tamil_number_word(stem, depth + 1) {
                return Some(part);
            }
        }
    }
    for &(stem, stem_val) in TAMIL_NUM_STEMS {
        if let Some(rest) = tok.strip_prefix(stem) {
            if rest.is_empty() || matches!(rest, "\u{0BC1}" | "\u{0BBF}") {
                return Some(match stem_val {
                    100 => NumPart::Hundred,
                    1000 => NumPart::Thousand,
                    20..=90 => NumPart::Ten(stem_val),
                    200..=900 => NumPart::HundredUnit(stem_val),
                    _ => NumPart::Compound(stem_val),
                });
            }
            for sub_tok in tamil_sandhi_candidates(rest) {
                if let Some(sub_part) = parse_tamil_number_word(&sub_tok, depth + 1) {
                    let sub_val = match sub_part {
                        NumPart::Unit(v)
                        | NumPart::Teen(v)
                        | NumPart::Ten(v)
                        | NumPart::HundredUnit(v)
                        | NumPart::Compound(v)
                        | NumPart::Digit(v) => v,
                        NumPart::Hundred => 100,
                        NumPart::Thousand => 1000,
                    };
                    if sub_val > 0 && sub_val < stem_val {
                        return Some(NumPart::Compound(stem_val + sub_val));
                    }
                }
            }
        }
    }
    None
}

fn classify_number_token(tok: &str) -> Option<NumPart> {
    if let Some(n) = parse_digit_token(tok) {
        return (n > 0).then_some(NumPart::Digit(n));
    }
    classify_english_number_word(tok).or_else(|| parse_tamil_number_word(tok, 0))
}

fn try_parse_digit_sequence(tokens: &[String], allow_short: bool) -> Option<(u32, usize)> {
    let min_len = if allow_short { 2 } else { 3 };
    if tokens.len() < min_len {
        return None;
    }
    let mut digits = Vec::with_capacity(4);
    for tok in tokens.iter().take(4) {
        let digit = match classify_number_token(tok) {
            Some(NumPart::Unit(d) | NumPart::Digit(d)) if (1..=9).contains(&d) => d,
            _ => break,
        };
        digits.push(digit);
    }
    if digits.len() < min_len {
        return None;
    }
    if let Some(next_tok) = tokens.get(digits.len())
        && matches!(
            classify_number_token(next_tok),
            Some(
                NumPart::Hundred
                    | NumPart::Thousand
                    | NumPart::Ten(_)
                    | NumPart::Teen(_)
                    | NumPart::HundredUnit(_)
            )
        )
    {
        return None;
    }
    let mut value = 0u32;
    for d in &digits {
        value = value.checked_mul(10)?.checked_add(*d)?;
    }
    Some((value, digits.len()))
}

fn parse_number_span(tokens: &[String], allow_digit_seq: bool) -> Option<(u32, usize)> {
    if allow_digit_seq && let Some(seq) = try_parse_digit_sequence(tokens, true) {
        return Some(seq);
    }

    let mut total: u64 = 0;
    let mut current: u64 = 0;
    let mut saw_value = false;
    let mut last_consumed = 0usize;
    let mut idx = 0usize;

    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if matches!(tok, "and" | "அண்ட்") || ((tok == "a" || tok == "ஒரு") && !saw_value)
        {
            if idx + 1 < tokens.len()
                && let Some(next_part) = classify_number_token(&tokens[idx + 1])
            {
                if tok == "a" || tok == "ஒரு" {
                    if matches!(next_part, NumPart::Hundred | NumPart::Thousand) {
                        idx += 1;
                        continue;
                    }
                    break;
                }
                if saw_value {
                    idx += 1;
                    continue;
                }
            }
            break;
        }

        if saw_value && matches!(tok, "வது" | "ஆவது" | "ஆம்" | "ம்" | "st" | "nd" | "rd" | "th")
        {
            last_consumed = idx + 1;
            break;
        }

        let Some(part) = classify_number_token(tok) else {
            break;
        };

        match part {
            NumPart::Unit(v) => {
                if !current.is_multiple_of(10) {
                    break;
                }
                current += u64::from(v);
                saw_value = true;
            }
            NumPart::Teen(v) => {
                if current.is_multiple_of(100) {
                    current += u64::from(v);
                } else if total == 0 && (1..=13).contains(&current) {
                    current = current * 100 + u64::from(v);
                } else {
                    break;
                }
                saw_value = true;
            }
            NumPart::Ten(v) => {
                if current.is_multiple_of(100) {
                    current += u64::from(v);
                } else if total == 0 && (1..=13).contains(&current) {
                    current = current * 100 + u64::from(v);
                } else {
                    break;
                }
                saw_value = true;
            }
            NumPart::HundredUnit(v) => {
                if !current.is_multiple_of(1000) {
                    break;
                }
                current += u64::from(v);
                saw_value = true;
            }
            NumPart::Hundred => {
                if current >= 100 {
                    break;
                }
                current = if current == 0 { 100 } else { current * 100 };
                saw_value = true;
            }
            NumPart::Thousand => {
                if current >= 1000 {
                    break;
                }
                let factor = if current == 0 { 1 } else { current };
                total += factor * 1000;
                current = 0;
                saw_value = true;
            }
            NumPart::Compound(v) => {
                let v64 = u64::from(v);
                if (v < 100 && current.is_multiple_of(100))
                    || ((100..1000).contains(&v) && current.is_multiple_of(1000))
                    || (current == 0 && total == 0)
                {
                    current += v64;
                } else if v < 100 && total == 0 && (1..=13).contains(&current) {
                    current = current * 100 + v64;
                } else {
                    break;
                }
                saw_value = true;
            }
            NumPart::Digit(v) => {
                if current != 0 || total != 0 {
                    break;
                }
                current = u64::from(v);
                saw_value = true;
            }
        }

        idx += 1;
        last_consumed = idx;
    }

    if !saw_value || last_consumed == 0 {
        return None;
    }
    let val = u32::try_from(total + current).ok()?;
    Some((val, last_consumed))
}

fn is_singular_kural_anchor(tok: &str) -> bool {
    matches!(
        tok,
        "kural"
            | "couplet"
            | "verse"
            | "thirukkural"
            | "thirukural"
            | "குறள்"
            | "குறளின்"
            | "குறளுக்கு"
            | "குறளில்"
            | "குறளை"
            | "திருக்குறள்"
            | "திருக்குறளின்"
            | "திருக்குறளுக்கு"
            | "திருக்குறளில்"
            | "திருக்குறளை"
    )
}

fn is_adhikaram_or_division_anchor(tok: &str) -> bool {
    matches!(
        tok,
        "adhikaram"
            | "adhikaaram"
            | "chapter"
            | "iyal"
            | "division"
            | "paal"
            | "அதிகாரம்"
            | "அதிகார"
            | "இயல்"
            | "பால்"
            | "பிரிவு"
    )
}

fn to_valid_kural_u16(val: u32) -> Option<u16> {
    u16::try_from(val)
        .ok()
        .filter(|num| (1..=1330).contains(num))
}

/// Parse exact Kural number references like `"42"`, `"#135"`, `"Kural 135"`, `"kural 135?"`,
/// `"Explain Kural 135"`, `"135வது குறள்"`, `"135ம் குறள்"`, or `"kural one hundred thirty five"`.
pub fn parse_exact_kural_number(raw: &str) -> Option<u16> {
    let norm = normalize_nfc_trimmed(raw);
    if norm.is_empty()
        || norm.contains('*')
        || norm.contains('+')
        || norm.contains('/')
        || norm.contains('=')
    {
        return None;
    }

    let tokens = tokenize_for_number_matching(&norm);
    if tokens.is_empty() {
        return None;
    }

    if tokens.iter().any(|t| is_adhikaram_or_division_anchor(t)) {
        return None;
    }

    // Explicit `#135` marker anywhere in the query.
    for w in norm.split_whitespace() {
        let trimmed =
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '#' && !is_tamil_char(c));
        if let Some(after_hash) = trimmed.strip_prefix('#')
            && !after_hash.is_empty()
            && let Some(n) = parse_digit_token(after_hash).and_then(to_valid_kural_u16)
        {
            return Some(n);
        }
    }

    // Pure standalone number utterance (digits or English/Tamil number words).
    if let Some((n, consumed)) = parse_number_span(&tokens, false)
        && consumed == tokens.len()
        && let Some(valid) = to_valid_kural_u16(n)
    {
        return Some(valid);
    }

    // Explicit singular Kural anchor before or after a number span.
    for i in 0..tokens.len() {
        if is_singular_kural_anchor(&tokens[i]) {
            let mut j = i + 1;
            while j < tokens.len()
                && matches!(tokens[j].as_str(), "number" | "no" | "id" | "எண்" | "நம்பர்")
            {
                j += 1;
            }
            if j < tokens.len()
                && let Some((n, _)) = parse_number_span(&tokens[j..], true)
                && let Some(valid) = to_valid_kural_u16(n)
            {
                return Some(valid);
            }
            for start in 0..i {
                if let Some((n, consumed)) = parse_number_span(&tokens[start..i], true)
                    && start + consumed == i
                    && let Some(valid) = to_valid_kural_u16(n)
                {
                    return Some(valid);
                }
            }
        }
    }

    // Unambiguous explain/lookup wrapper around a bare Kural number (`"explain 135"`, `"135 விளக்கம்"`).
    let is_lookup_wrapper = |tok: &str| {
        matches!(
            tok,
            "explain"
                | "what"
                | "whats"
                | "is"
                | "meaning"
                | "of"
                | "about"
                | "tell"
                | "me"
                | "show"
                | "open"
                | "read"
                | "விளக்கம்"
                | "விளக்கு"
                | "பொருள்"
                | "என்ன"
                | "பற்றி"
                | "குறித்து"
                | "திற"
                | "காட்டு"
                | "படி"
        )
    };
    let non_wrapper_start = tokens.iter().position(|t| !is_lookup_wrapper(t));
    if let Some(start) = non_wrapper_start
        && start > 0
        && let Some((n, consumed)) = parse_number_span(&tokens[start..], false)
        && tokens[start + consumed..]
            .iter()
            .all(|t| is_lookup_wrapper(t))
        && let Some(valid) = to_valid_kural_u16(n)
    {
        return Some(valid);
    }
    if tokens.len() >= 2
        && let Some((n, consumed)) = parse_number_span(&tokens, false)
        && consumed < tokens.len()
        && tokens[consumed..].iter().all(|t| is_lookup_wrapper(t))
        && let Some(valid) = to_valid_kural_u16(n)
    {
        return Some(valid);
    }

    None
}

/// Parse explicit Adhikaram number references like `"அதிகாரம் 1"`, `"adhikaram 49"`, `"chapter 109"`.
pub fn parse_adhikaram_number(raw: &str) -> Option<u8> {
    let norm = normalize_nfc_trimmed(raw);
    let lowered = norm.to_ascii_lowercase();
    let stripped = lowered
        .strip_prefix("அதிகாரம்")
        .or_else(|| lowered.strip_prefix("adhikaram"))
        .or_else(|| lowered.strip_prefix("chapter"))
        .map(str::trim)?;

    let digits = stripped.trim_start_matches(['#', ':', '-', '.']).trim();
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let id: u8 = digits.parse().ok()?;
    if (1..=133).contains(&id) {
        Some(id)
    } else {
        None
    }
}

fn extract_search_tokens(raw: &str) -> Vec<String> {
    let norm = normalize_nfc_trimmed(raw);
    norm.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\''
                    | ','
                    | '.'
                    | ';'
                    | ':'
                    | '!'
                    | '?'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '/'
                    | '\\'
                    | '*'
                    | '+'
                    | '-'
                    | '^'
            )
    })
    .filter(|s| !s.is_empty())
    .map(ToString::to_string)
    .collect()
}

fn build_fts_query(tokens: &[String], joiner: &str) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    let parts: Vec<String> = tokens
        .iter()
        .map(|tok| {
            let escaped = tok.replace('"', "\"\"");
            if tok.chars().count() >= 3 {
                format!("\"{escaped}\"*")
            } else {
                format!("\"{escaped}\"")
            }
        })
        .collect();
    Some(parts.join(joiner))
}

pub(crate) fn row_to_kural_summary(
    row: &rusqlite::Row<'_>,
) -> Result<KuralSummary, rusqlite::Error> {
    Ok(KuralSummary {
        number: row.get(0)?,
        division_id: row.get(1)?,
        adhikaram_id: row.get(2)?,
        adhikaram_ta: row.get(3)?,
        adhikaram_en: row.get(4)?,
        line1_ta: row.get(5)?,
        line2_ta: row.get(6)?,
        transliteration1: row.get(7)?,
        transliteration2: row.get(8)?,
        translation_en: row.get(9)?,
    })
}

pub(crate) fn row_to_knowledge_entry(
    row: &rusqlite::Row<'_>,
) -> Result<KnowledgeEntry, rusqlite::Error> {
    Ok(KnowledgeEntry {
        id: row.get(0)?,
        category: row.get(1)?,
        question_ta: row.get(2)?,
        question_en: row.get(3)?,
        answer_ta: row.get(4)?,
        answer_en: row.get(5)?,
        keywords: row.get(6)?,
    })
}

pub(crate) fn fetch_kural_summary(
    conn: &Connection,
    number: u16,
) -> Result<Option<KuralSummary>, DbError> {
    let mut stmt = conn.prepare_cached(
        "SELECT k.number, k.division_id, k.adhikaram_id, a.name_ta, a.name_en,
                k.line1_ta, k.line2_ta, k.transliteration1, k.transliteration2, k.translation_en
         FROM kurals k
         JOIN adhikarams a ON a.id = k.adhikaram_id
         WHERE k.number = ?1",
    )?;
    let mut rows = stmt.query(params![number])?;
    if let Some(row) = rows.next()? {
        Ok(Some(row_to_kural_summary(row)?))
    } else {
        Ok(None)
    }
}

fn fetch_adhikaram_summaries(
    conn: &Connection,
    adhikaram_id: u8,
    division_id: Option<u8>,
    limit: usize,
) -> Result<Vec<KuralSummary>, DbError> {
    let limit_i64 = i64::try_from(limit).unwrap_or(100);
    let mut stmt = conn.prepare_cached(
        "SELECT k.number, k.division_id, k.adhikaram_id, a.name_ta, a.name_en,
                k.line1_ta, k.line2_ta, k.transliteration1, k.transliteration2, k.translation_en
         FROM kurals k
         JOIN adhikarams a ON a.id = k.adhikaram_id
         WHERE k.adhikaram_id = ?1
           AND (?2 IS NULL OR k.division_id = ?2)
         ORDER BY k.number ASC
         LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![adhikaram_id, division_id, limit_i64], |r| {
        row_to_kural_summary(r)
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

fn tamil_base_char_count(s: &str) -> usize {
    s.chars()
        .filter(|&c| is_tamil_char(c) && !matches!(c, '\u{0BBE}'..='\u{0BCD}' | '\u{0BD7}'))
        .count()
}

fn strip_tamil_vallinam_sandhi(tok: &str) -> &str {
    for sandhi in ["ப்", "த்", "க்", "ச்"] {
        if let Some(stem) = tok.strip_suffix(sandhi)
            && stem.chars().count() >= 3
            && tamil_base_char_count(stem) >= 2
        {
            return stem;
        }
    }
    tok
}

fn push_unique_tamil_stem(out: &mut Vec<String>, orig: &str, cand: String) {
    if cand != orig
        && cand.chars().count() >= 3
        && tamil_base_char_count(&cand) >= 2
        && !out.contains(&cand)
    {
        out.push(cand);
    }
}

/// Generate lightweight Tamil root-stem candidates for case-inflected or sandhi-suffixed tokens
/// (e.g. `"கல்வியைப்"` -> `["கல்வி", "கல்வியை"]`, `"அன்பைப்"` -> `["அன்பு", "அன்பை"]`,
/// `"குடும்பத்தில்"` -> `["குடும்பம்"]`). Returns empty for non-Tamil tokens and leaves short words intact.
fn tamil_stem_candidates(tok: &str) -> Vec<String> {
    if !tok.chars().any(is_tamil_char) || tok.chars().count() < 4 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let de_sandhi = strip_tamil_vallinam_sandhi(tok);

    // 1. Oblique `-த்த-` nouns derived from `-ம்` roots (e.g. குடும்பத்தில் -> குடும்பம்).
    for suf in ["த்துடன்", "த்திற்கு", "த்தை", "த்தில்", "த்தின்", "த்தால்", "த்தும்"]
    {
        if let Some(stem) = de_sandhi.strip_suffix(suf)
            && stem.chars().count() >= 3
            && tamil_base_char_count(stem) >= 2
        {
            push_unique_tamil_stem(&mut out, tok, format!("{stem}ம்"));
            break;
        }
    }

    // 2. Glide-`ய` / dative / trailing-word case suffixes leaving the root intact (e.g. கல்வியை -> கல்வி).
    for suf in [
        "பற்றிய",
        "யுடன்",
        "யிற்கு",
        "யை",
        "யில்",
        "யின்",
        "யால்",
        "யும்",
        "க்கு",
        "ஐப்",
        "ஐ",
        "இன்",
        "இல்",
        "ஆல்",
        "உம்",
        "உடன்",
    ] {
        if let Some(stem) = de_sandhi.strip_suffix(suf)
            && stem.chars().count() >= 3
            && tamil_base_char_count(stem) >= 2
        {
            push_unique_tamil_stem(&mut out, tok, stem.to_string());
            break;
        }
    }

    // 3. Combining-matra case suffixes (e.g. அன்பை -> அன்பு, காதலை -> காதல், அன்பிற்கு -> அன்பு).
    for suf in [
        "\u{0BBF}ற்கு",
        "\u{0BC1}க்கு",
        "\u{0BC1}டன்",
        "\u{0BBF}ல்",
        "\u{0BBF}ன்",
        "\u{0BBE}ல்",
        "\u{0BC1}ம்",
        "\u{0BC8}",
    ] {
        if let Some(stem) = de_sandhi.strip_suffix(suf)
            && stem.chars().count() >= 3
            && tamil_base_char_count(stem) >= 2
        {
            push_unique_tamil_stem(&mut out, tok, format!("{stem}\u{0BC1}"));
            push_unique_tamil_stem(&mut out, tok, format!("{stem}\u{0BCD}"));
            break;
        }
    }

    if de_sandhi != tok {
        push_unique_tamil_stem(&mut out, tok, de_sandhi.to_string());
    }
    out
}

fn is_generic_adhikaram_en_word(word: &str) -> bool {
    matches!(
        word,
        "without"
            | "possession"
            | "greatness"
            | "assertion"
            | "strength"
            | "declaration"
            | "investigation"
            | "utterance"
            | "conduct"
            | "presence"
            | "special"
            | "maintaining"
            | "doing"
            | "forming"
            | "praise"
            | "blessing"
    )
}

fn adhikaram_en_contains_word(name_en_lower: &str, word: &str) -> bool {
    name_en_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == word)
}

fn adhikaram_ta_contains_word(name_ta: &str, word: &str) -> bool {
    name_ta.split_whitespace().any(|w| w == word)
}

fn extract_substantive_tokens(raw: &str) -> Vec<String> {
    extract_search_tokens(raw)
        .into_iter()
        .filter(|t| !is_query_filler_token(t))
        .collect()
}

fn cleaned_topic_query(raw: &str) -> String {
    let substantive = extract_substantive_tokens(raw);
    if substantive.is_empty() {
        raw.to_string()
    } else {
        substantive.join(" ")
    }
}

fn find_matching_adhikaram(
    conn: &Connection,
    query: &str,
    division_id: Option<u8>,
) -> Result<Option<(u8, String)>, DbError> {
    if let Some(id) = parse_adhikaram_number(query) {
        let mut stmt =
            conn.prepare_cached("SELECT id, division_id, name_ta FROM adhikarams WHERE id = ?1")?;
        let mut rows = stmt.query(params![id])?;
        if let Some(row) = rows.next()? {
            let row_id: u8 = row.get(0)?;
            let row_div: u8 = row.get(1)?;
            let name_ta: String = row.get(2)?;
            if division_id.is_none_or(|d| d == row_div) {
                return Ok(Some((row_id, name_ta)));
            }
        }
        return Ok(None);
    }

    let q_norm = normalize_nfc_trimmed(query);
    if q_norm.chars().count() < 3 {
        return Ok(None);
    }
    let q_lower = q_norm.to_ascii_lowercase();

    let mut stmt = conn.prepare_cached(
        "SELECT id, division_id, name_ta, name_en, transliteration FROM adhikarams ORDER BY id ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, u8>(0)?,
            row.get::<_, u8>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, String>(4)?,
        ))
    })?;

    let mut adhikarams: Vec<(u8, String, String, String)> = Vec::new();
    let mut prefix_match: Option<(u8, String)> = None;
    for r in rows {
        let (id, div_id, name_ta, name_en, translit) = r?;
        if division_id.is_some_and(|d| d != div_id) {
            continue;
        }
        let en_lower = name_en.to_ascii_lowercase();
        let tr_lower = translit.to_ascii_lowercase();

        if name_ta == q_norm || en_lower == q_lower || tr_lower == q_lower {
            return Ok(Some((id, name_ta)));
        }
        if prefix_match.is_none()
            && (name_ta.starts_with(&q_norm)
                || en_lower.starts_with(&q_lower)
                || tr_lower.starts_with(&q_lower))
        {
            prefix_match = Some((id, name_ta.clone()));
        }
        adhikarams.push((id, name_ta, en_lower, tr_lower));
    }

    if prefix_match.is_some() {
        return Ok(prefix_match);
    }

    // Match filler-stripped & Tamil-stemmed topic phrases/single-word topics against adhikarams.
    let substantive = extract_substantive_tokens(&q_norm);
    if substantive.len() == 1 {
        let tok = &substantive[0];
        let mut cands = Vec::new();
        if tok.chars().count() >= 3 {
            cands.push(tok.clone());
        }
        for stem in tamil_stem_candidates(tok) {
            if !cands.contains(&stem) {
                cands.push(stem);
            }
        }
        for cand in &cands {
            let cand_lower = cand.to_ascii_lowercase();
            if let Some((id, name_ta, _, _)) = adhikarams
                .iter()
                .find(|(_, ta, en, tr)| ta == cand || en == &cand_lower || tr == &cand_lower)
            {
                return Ok(Some((*id, name_ta.clone())));
            }
        }
        for cand in &cands {
            let cand_lower = cand.to_ascii_lowercase();
            if let Some((id, name_ta, _, _)) = adhikarams.iter().find(|(_, ta, en, tr)| {
                ta.starts_with(cand) || en.starts_with(&cand_lower) || tr.starts_with(&cand_lower)
            }) {
                return Ok(Some((*id, name_ta.clone())));
            }
        }
        for cand in &cands {
            if cand.chars().count() < 4 {
                continue;
            }
            let cand_lower = cand.to_ascii_lowercase();
            if is_generic_adhikaram_en_word(&cand_lower) {
                continue;
            }
            if let Some((id, name_ta, _, _)) = adhikarams.iter().find(|(_, ta, en, _)| {
                adhikaram_ta_contains_word(ta, cand) || adhikaram_en_contains_word(en, &cand_lower)
            }) {
                return Ok(Some((*id, name_ta.clone())));
            }
        }
    } else if substantive.len() >= 2 {
        let cleaned = substantive.join(" ");
        if cleaned.chars().count() >= 3 {
            let cleaned_lower = cleaned.to_ascii_lowercase();
            if let Some((id, name_ta, _, _)) = adhikarams.iter().find(|(_, ta, en, tr)| {
                ta == &cleaned || en == &cleaned_lower || tr == &cleaned_lower
            }) {
                return Ok(Some((*id, name_ta.clone())));
            }
            if let Some((id, name_ta, _, _)) = adhikarams.iter().find(|(_, ta, en, tr)| {
                ta.starts_with(&cleaned)
                    || en.starts_with(&cleaned_lower)
                    || tr.starts_with(&cleaned_lower)
            }) {
                return Ok(Some((*id, name_ta.clone())));
            }
        }
    }

    Ok(None)
}

fn build_kurals_fts_query(tokens: &[String], joiner: &str) -> Option<String> {
    let inner = build_fts_query(tokens, joiner)?;
    Some(format!("{FTS_CLEAN_COLUMNS} : ({inner})"))
}

fn is_raw_query_filler_token(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "kural"
            | "kurals"
            | "kura"
            | "cura"
            | "cural"
            | "ural"
            | "curl"
            | "couplet"
            | "couplets"
            | "verse"
            | "verses"
            | "thirukkural"
            | "thirukural"
            | "explain"
            | "tell"
            | "say"
            | "says"
            | "said"
            | "me"
            | "about"
            | "based"
            | "related"
            | "regarding"
            | "what"
            | "whats"
            | "how"
            | "why"
            | "who"
            | "when"
            | "where"
            | "which"
            | "does"
            | "did"
            | "do"
            | "can"
            | "could"
            | "would"
            | "should"
            | "is"
            | "are"
            | "the"
            | "a"
            | "an"
            | "of"
            | "on"
            | "in"
            | "for"
            | "to"
            | "with"
            | "from"
            | "by"
            | "at"
            | "as"
            | "into"
            | "and"
            | "or"
            | "this"
            | "that"
            | "these"
            | "those"
            | "it"
            | "its"
            | "my"
            | "your"
            | "our"
            | "their"
            | "us"
            | "we"
            | "they"
            | "one"
            | "any"
            | "some"
            | "please"
            | "kindly"
            | "show"
            | "find"
            | "give"
            | "teach"
            | "teaches"
            | "taught"
            | "define"
            | "describe"
            | "mean"
            | "means"
            | "meaning"
            | "பற்றி"
            | "பற்றிய"
            | "குறித்து"
            | "சொல்"
            | "சொல்லு"
            | "சொல்லுங்கள்"
            | "கூறு"
            | "கூறுக"
            | "கொடு"
            | "தா"
            | "தருக"
            | "தரவும்"
            | "வேண்டு"
            | "வேண்டும்"
            | "ஒரு"
            | "எந்த"
            | "ஏதாவது"
            | "தயவுசெய்து"
            | "என்ன"
            | "எப்படி"
            | "யார்"
            | "எது"
            | "எவை"
            | "யாவை"
            | "எங்கே"
            | "எப்போது"
            | "ஏன்"
            | "எத்தனை"
            | "என்று"
            | "விளக்கம்"
            | "விளக்கு"
            | "விளக்குக"
            | "விளக்கவும்"
            | "இந்த"
            | "இந்தக்"
            | "அந்த"
            | "இதன்"
            | "அதன்"
            | "மற்றும்"
            | "உள்ள"
            | "ஆகும்"
            | "உள்ளதா"
            | "ஆகுமா"
            | "குறள்"
            | "குறள்கள்"
            | "குறளின்"
            | "குறளில்"
            | "குறளை"
            | "குறளுக்கு"
            | "திருக்குறள்"
            | "திருக்குறளின்"
            | "திருக்குறளில்"
            | "திருக்குறளை"
            | "திருக்குறளுக்கு"
    )
}

fn is_query_filler_token(tok: &str) -> bool {
    is_raw_query_filler_token(tok) || is_raw_query_filler_token(strip_tamil_vallinam_sandhi(tok))
}

fn query_kurals_fts(
    conn: &Connection,
    fts_expr: &str,
    division_id: Option<u8>,
    limit: usize,
) -> Result<Vec<(KuralSummary, f64)>, DbError> {
    let limit_i64 = i64::try_from(limit).unwrap_or(50);
    // Filter `k.division_id` BEFORE `LIMIT` so division-scoped searches never starve.
    let sql = format!(
        "SELECT k.number, k.division_id, k.adhikaram_id, a.name_ta, a.name_en,
                k.line1_ta, k.line2_ta, k.transliteration1, k.transliteration2, k.translation_en,
                -bm25(kurals_fts, {KURALS_BM25_ARGS}) AS rank_score
         FROM kurals_fts
         JOIN kurals k ON k.number = CAST(kurals_fts.kural_number AS INTEGER)
         JOIN adhikarams a ON a.id = k.adhikaram_id
         WHERE kurals_fts MATCH ?1
           AND (?2 IS NULL OR k.division_id = ?2)
         ORDER BY bm25(kurals_fts, {KURALS_BM25_ARGS}) ASC, k.number ASC
         LIMIT ?3"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt.query_map(params![fts_expr, division_id, limit_i64], |r| {
        Ok((row_to_kural_summary(r)?, r.get::<_, f64>(10)?))
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

fn strip_simple_meaning_boilerplate(raw: &str) -> &str {
    let trimmed = raw.trim();
    if (trimmed.starts_with("Little friend")
        || trimmed.starts_with("Young explorer")
        || trimmed.starts_with("Dear child"))
        && let Some((_, rest)) = trimmed.split_once(": ")
    {
        return rest.trim();
    }
    trimmed
}

fn strip_moral_boilerplate(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("Moral:")
        .map(str::trim)
        .unwrap_or(trimmed)
}

fn strip_reflection_boilerplate(raw: &str) -> String {
    let trimmed = raw.trim();
    let after_intro = trimmed
        .split_once("distills a foundational ethical insight:")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    after_intro.replace("Philosophically,", " ")
}

fn field_matches_english_prefix(field: &str, tok_lower: &str) -> bool {
    let tok_bytes = tok_lower.as_bytes();
    field.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
        let wb = w.as_bytes();
        wb.len() >= tok_bytes.len() && wb[..tok_bytes.len()].eq_ignore_ascii_case(tok_bytes)
    })
}

fn run_clean_like_supplement(
    conn: &Connection,
    tokens: &[String],
    division_id: Option<u8>,
    exclude_numbers: &HashSet<u16>,
    needed: usize,
    require_all_tokens: bool,
) -> Result<Vec<(KuralSummary, f64)>, DbError> {
    if needed == 0 {
        return Ok(Vec::new());
    }

    let en_tokens: Vec<String> = tokens
        .iter()
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| {
            t.chars().count() >= 3
                && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
                && t.chars().any(|c| c.is_ascii_alphabetic())
                && !is_query_filler_token(t)
        })
        .collect();
    if en_tokens.is_empty() {
        return Ok(Vec::new());
    }

    let mut prefilter_clauses = Vec::with_capacity(en_tokens.len());
    let mut sql_params: Vec<rusqlite::types::Value> = Vec::with_capacity(1 + en_tokens.len());
    sql_params.push(division_id.into());
    let haystack_expr = "lower(a.name_en || ' ' || k.translation_en || ' ' || k.couplet_en || ' ' || k.explanation_en || ' ' || COALESCE(kc.simple_meaning_en, '') || ' ' || COALESCE(kc.moral_en, '') || ' ' || COALESCE(ka.reflection_en, ''))";
    for (idx, tok) in en_tokens.iter().enumerate() {
        let param_idx = idx + 2;
        prefilter_clauses.push(format!("instr({haystack_expr}, ?{param_idx}) > 0"));
        sql_params.push(tok.clone().into());
    }
    let sql = format!(
        "SELECT k.number, k.division_id, k.adhikaram_id, a.name_ta, a.name_en,
                k.line1_ta, k.line2_ta, k.transliteration1, k.transliteration2, k.translation_en,
                k.explanation_en, k.couplet_en,
                COALESCE(kc.simple_meaning_en, ''),
                COALESCE(kc.moral_en, ''),
                COALESCE(ka.reflection_en, '')
         FROM kurals k
         JOIN adhikarams a ON a.id = k.adhikaram_id
         LEFT JOIN kural_child kc ON kc.kural_number = k.number
         LEFT JOIN kural_adult ka ON ka.kural_number = k.number
         WHERE (?1 IS NULL OR k.division_id = ?1)
           AND ({})
         ORDER BY k.number ASC",
        prefilter_clauses.join(" OR ")
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(sql_params), |r| {
        Ok((
            row_to_kural_summary(r)?,
            r.get::<_, String>(10)?,
            r.get::<_, String>(11)?,
            r.get::<_, String>(12)?,
            r.get::<_, String>(13)?,
            r.get::<_, String>(14)?,
        ))
    })?;

    let mut scored: Vec<(KuralSummary, f64)> = Vec::new();
    for r in rows {
        let (summary, explanation_en, couplet_en, simple_en, moral_en, reflection_en) = r?;
        if exclude_numbers.contains(&summary.number) {
            continue;
        }
        let clean_simple = strip_simple_meaning_boilerplate(&simple_en);
        let clean_moral = strip_moral_boilerplate(&moral_en);
        let clean_reflection = strip_reflection_boilerplate(&reflection_en);

        let mut matched_tokens = 0usize;
        let mut total_score = 0.0_f64;
        for tok in &en_tokens {
            let mut tok_score = 0.0_f64;
            if field_matches_english_prefix(&summary.adhikaram_en, tok) {
                tok_score += 4.0;
            }
            if field_matches_english_prefix(&couplet_en, tok) {
                tok_score += 3.0;
            }
            if field_matches_english_prefix(&summary.translation_en, tok) {
                tok_score += 3.0;
            }
            if field_matches_english_prefix(&explanation_en, tok) {
                tok_score += 2.0;
            }
            if field_matches_english_prefix(clean_simple, tok)
                || field_matches_english_prefix(clean_moral, tok)
                || field_matches_english_prefix(&clean_reflection, tok)
            {
                tok_score += 1.0;
            }
            if tok_score > 0.0 {
                matched_tokens += 1;
                total_score += tok_score;
            }
        }

        if matched_tokens == 0 || (require_all_tokens && matched_tokens < en_tokens.len()) {
            continue;
        }
        let rank_score = (matched_tokens as f64) * 10.0 + total_score;
        scored.push((summary, rank_score));
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.number.cmp(&b.0.number))
    });
    scored.truncate(needed);
    Ok(scored)
}

fn run_fts_search(
    conn: &Connection,
    query: &str,
    division_id: Option<u8>,
    limit: usize,
) -> Result<Vec<(KuralSummary, f64)>, DbError> {
    let tokens = extract_search_tokens(query);
    if tokens.is_empty() || limit == 0 {
        return Ok(Vec::new());
    }

    let substantive: Vec<String> = tokens
        .iter()
        .filter(|t| !is_query_filler_token(t))
        .cloned()
        .collect();
    let effective_tokens = if substantive.is_empty() {
        tokens.clone()
    } else {
        substantive
    };
    let has_numeric_tok = tokens
        .iter()
        .any(|t| parse_digit_token(t).and_then(to_valid_kural_u16).is_some());

    let mut hits = Vec::new();
    let mut matched_via_and = false;

    if effective_tokens.len() <= 4
        && let Some(and_expr) = build_kurals_fts_query(&effective_tokens, " AND ")
    {
        let and_hits = query_kurals_fts(conn, &and_expr, division_id, limit)?;
        if !and_hits.is_empty() {
            hits = and_hits;
            matched_via_and = effective_tokens.len() > 1;
        }
    }

    if hits.is_empty()
        && !has_numeric_tok
        && (effective_tokens.len() > 1 || effective_tokens.len() > 4)
        && let Some(or_expr) = build_kurals_fts_query(&effective_tokens, " OR ")
    {
        hits = query_kurals_fts(conn, &or_expr, division_id, limit)?;
    }

    // Tamil case-suffix / vallinam sandhi stem fallback when exact tokens yield 0 hits.
    if hits.is_empty() && !has_numeric_tok {
        let mut stemmed_tokens = Vec::with_capacity(effective_tokens.len());
        let mut changed = false;
        for tok in &effective_tokens {
            let stems = tamil_stem_candidates(tok);
            if stems.is_empty() {
                stemmed_tokens.push(tok.clone());
                continue;
            }
            let exact_ok = build_kurals_fts_query(std::slice::from_ref(tok), " AND ")
                .and_then(|expr| query_kurals_fts(conn, &expr, division_id, 1).ok())
                .is_some_and(|rows| !rows.is_empty());
            if exact_ok {
                stemmed_tokens.push(tok.clone());
                continue;
            }
            let mut replacement: Option<String> = None;
            for stem in stems {
                let stem_ok = build_kurals_fts_query(std::slice::from_ref(&stem), " AND ")
                    .and_then(|expr| query_kurals_fts(conn, &expr, division_id, 1).ok())
                    .is_some_and(|rows| !rows.is_empty());
                if stem_ok {
                    replacement = Some(stem);
                    break;
                }
            }
            if let Some(rep) = replacement {
                stemmed_tokens.push(rep);
                changed = true;
            } else {
                stemmed_tokens.push(tok.clone());
            }
        }
        if changed {
            if stemmed_tokens.len() <= 4
                && let Some(and_expr) = build_kurals_fts_query(&stemmed_tokens, " AND ")
            {
                let and_hits = query_kurals_fts(conn, &and_expr, division_id, limit)?;
                if !and_hits.is_empty() {
                    hits = and_hits;
                    matched_via_and = stemmed_tokens.len() > 1;
                }
            }
            if hits.is_empty()
                && (stemmed_tokens.len() > 1 || stemmed_tokens.len() > 4)
                && let Some(or_expr) = build_kurals_fts_query(&stemmed_tokens, " OR ")
            {
                hits = query_kurals_fts(conn, &or_expr, division_id, limit)?;
            }
        }
    }

    let supplement_target = limit.min(10);
    if hits.len() < supplement_target && !has_numeric_tok {
        let seen: HashSet<u16> = hits.iter().map(|(s, _)| s.number).collect();
        let min_fts_score = hits.iter().map(|(_, sc)| *sc).fold(f64::INFINITY, f64::min);
        let supplement = run_clean_like_supplement(
            conn,
            &effective_tokens,
            division_id,
            &seen,
            supplement_target - hits.len(),
            matched_via_and,
        )?;
        let cap = if min_fts_score.is_finite() {
            (min_fts_score * 0.5).max(0.01)
        } else {
            f64::MAX
        };
        for (summary, raw_score) in supplement {
            let scaled = if cap < f64::MAX {
                (raw_score / 100.0).min(cap)
            } else {
                raw_score
            };
            hits.push((summary, scaled));
        }
    }

    Ok(hits)
}

fn collect_fuzzy_candidates(conn: &Connection) -> Result<Vec<FuzzyCandidate>, DbError> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    let mut push_candidate = |display: String, search_query: String, adhikaram_id: Option<u8>| {
        let key = display.to_ascii_lowercase();
        if seen.insert(key) {
            let has_tamil = display.chars().any(is_tamil_char);
            let has_latin = display.chars().any(|c| c.is_ascii_alphabetic());
            out.push(FuzzyCandidate {
                display,
                search_query,
                adhikaram_id,
                has_tamil,
                has_latin,
            });
        }
    };

    for (display, search_query, adhikaram_id) in [
        ("Thiruvalluvar", "virtue", Some(1)),
        ("Thirukkural", "virtue", Some(1)),
        ("திருவள்ளுவர்", "கடவுள் வாழ்த்து", Some(1)),
        ("திருக்குறள்", "அறம்", Some(1)),
    ] {
        push_candidate(display.to_string(), search_query.to_string(), adhikaram_id);
    }

    {
        let mut stmt = conn.prepare_cached(
            "SELECT id, name_ta, name_en, transliteration FROM adhikarams ORDER BY id ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, u8>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        for r in rows {
            let (id, name_ta, name_en, translit) = r?;
            push_candidate(name_ta.clone(), name_ta, Some(id));
            push_candidate(name_en.clone(), name_en, Some(id));
            push_candidate(translit.clone(), translit, Some(id));
        }
    }

    {
        let mut stmt = conn.prepare_cached("SELECT slug, name_ta, name_en FROM tags")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        for r in rows {
            let (slug, name_ta, name_en) = r?;
            push_candidate(slug.clone(), slug, None);
            push_candidate(name_ta.clone(), name_ta, None);
            push_candidate(name_en.clone(), name_en, None);
        }
    }

    {
        let mut stmt = conn.prepare_cached(
            "SELECT name_ta, alt_name_ta, name_en, transliteration FROM divisions",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        for r in rows {
            let (name_ta, alt_ta, name_en, translit) = r?;
            push_candidate(name_ta.clone(), name_ta, None);
            if let Some(alt) = alt_ta {
                push_candidate(alt.clone(), alt, None);
            }
            push_candidate(name_en.clone(), name_en, None);
            push_candidate(translit.clone(), translit, None);
        }
    }

    Ok(out)
}

fn similarity_score(query: &str, candidate: &str) -> f64 {
    let q = query.to_ascii_lowercase();
    let c = candidate.to_ascii_lowercase();
    normalized_damerau_levenshtein(&q, &c)
}

fn run_fuzzy_fallback(
    conn: &Connection,
    clean_query: &str,
    division_id: Option<u8>,
    limit: usize,
) -> Result<SearchOutcome, DbError> {
    let candidates = collect_fuzzy_candidates(conn)?;
    let query_tokens = extract_search_tokens(clean_query);
    let q_has_tamil = clean_query.chars().any(is_tamil_char);
    let q_has_latin = clean_query.chars().any(|c| c.is_ascii_alphabetic());

    let mut best: Option<(&FuzzyCandidate, f64)> = None;
    for cand in &candidates {
        // Strict language/script isolation for `did_you_mean`:
        // English-script queries suggest ONLY English candidates; Tamil-script queries suggest ONLY Tamil candidates.
        if q_has_latin && !q_has_tamil && (cand.has_tamil || !cand.has_latin) {
            continue;
        }
        if q_has_tamil && !q_has_latin && (!cand.has_tamil || cand.has_latin) {
            continue;
        }
        let mut score = similarity_score(clean_query, &cand.display);
        for tok in &query_tokens {
            if tok.chars().count() >= 4 {
                score = score.max(similarity_score(tok, &cand.display));
            }
        }
        if score >= FUZZY_THRESHOLD
            && best
                .as_ref()
                .is_none_or(|(_, best_score)| score > *best_score)
        {
            best = Some((cand, score));
        }
    }

    if let Some((best_cand, sim_score)) = best {
        let mut hits = Vec::new();
        if let Some(ad_id) = best_cand.adhikaram_id {
            for kural in fetch_adhikaram_summaries(conn, ad_id, division_id, limit)? {
                hits.push(SearchHit {
                    kural,
                    match_kind: SearchMatchKind::FuzzyFallback,
                    score: sim_score,
                });
            }
        }
        if hits.is_empty() {
            for (kural, bm_score) in
                run_fts_search(conn, &best_cand.search_query, division_id, limit)?
            {
                hits.push(SearchHit {
                    kural,
                    match_kind: SearchMatchKind::FuzzyFallback,
                    score: (sim_score + bm_score).max(sim_score),
                });
            }
        }
        if !hits.is_empty() {
            return Ok(SearchOutcome {
                query: clean_query.to_string(),
                did_you_mean: Some(best_cand.display.clone()),
                hits,
            });
        }
    }

    Ok(SearchOutcome {
        query: clean_query.to_string(),
        did_you_mean: None,
        hits: Vec::new(),
    })
}

fn try_exact_or_adhikaram_match(
    conn: &Connection,
    clean_query: &str,
    division_id: Option<u8>,
    limit: usize,
) -> Result<Option<SearchOutcome>, DbError> {
    if let Some(num) = parse_exact_kural_number(clean_query)
        && let Some(summary) = fetch_kural_summary(conn, num)?
    {
        if division_id.is_none_or(|d| d == summary.division_id) {
            return Ok(Some(SearchOutcome {
                query: clean_query.to_string(),
                did_you_mean: None,
                hits: vec![SearchHit {
                    kural: summary,
                    match_kind: SearchMatchKind::ExactNumber,
                    score: 100.0,
                }],
            }));
        }
        // Explicit Kural number excluded by `division_id`: never fall back to blind OR queries
        // returning unrelated boilerplate Kurals.
        return Ok(Some(SearchOutcome {
            query: clean_query.to_string(),
            did_you_mean: None,
            hits: Vec::new(),
        }));
    }

    if let Some((adhikaram_id, _)) = find_matching_adhikaram(conn, clean_query, division_id)? {
        let summaries = fetch_adhikaram_summaries(conn, adhikaram_id, division_id, limit)?;
        if !summaries.is_empty() {
            let hits = summaries
                .into_iter()
                .map(|kural| SearchHit {
                    kural,
                    match_kind: SearchMatchKind::AdhikaramMatch,
                    score: 90.0,
                })
                .collect();
            return Ok(Some(SearchOutcome {
                query: clean_query.to_string(),
                did_you_mean: None,
                hits,
            }));
        }
    }

    Ok(None)
}

/// Execute the 4-tier hybrid search against `conn` (FTS5 + fuzzy).
pub fn execute_hybrid_search(
    conn: &Connection,
    query: &str,
    division_id: Option<u8>,
    limit: usize,
) -> Result<SearchOutcome, DbError> {
    let clean_query = normalize_nfc_trimmed(query);
    if clean_query.is_empty() || limit == 0 {
        return Ok(SearchOutcome {
            query: clean_query,
            did_you_mean: None,
            hits: Vec::new(),
        });
    }

    if let Some(outcome) = try_exact_or_adhikaram_match(conn, &clean_query, division_id, limit)? {
        return Ok(outcome);
    }

    let fts_hits = run_fts_search(conn, &clean_query, division_id, limit)?;
    if !fts_hits.is_empty() {
        let hits = fts_hits
            .into_iter()
            .map(|(kural, score)| SearchHit {
                kural,
                match_kind: SearchMatchKind::FullText,
                score,
            })
            .collect();
        return Ok(SearchOutcome {
            query: clean_query,
            did_you_mean: None,
            hits,
        });
    }

    run_fuzzy_fallback(conn, &clean_query, division_id, limit)
}

/// Execute cosine-filtered Reciprocal Rank Fusion combining FTS5 BM25 + INT8 embeddings.
pub fn execute_hybrid_rrf_search(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    query: &str,
    opts: RrfSearchParams,
) -> Result<HybridRrfOutcome, DbError> {
    execute_hybrid_rrf_inner(conn, vectors, embedder, query, opts, true)
}

/// Execute cosine-filtered RRF search without the O(N) fuzzy fallback scan when FTS + vector hits are empty.
pub fn execute_hybrid_rrf_search_no_fuzzy(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    query: &str,
    opts: RrfSearchParams,
) -> Result<HybridRrfOutcome, DbError> {
    execute_hybrid_rrf_inner(conn, vectors, embedder, query, opts, false)
}

/// Execute cosine-filtered Reciprocal Rank Fusion and return ranked Stage-1 candidates with rank/score metadata.
pub fn execute_hybrid_rrf_candidates(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    q_vec_precomputed: Option<(&[i8], f32)>,
    query: &str,
    opts: RrfSearchParams,
) -> Result<HybridRrfCandidatesOutcome, DbError> {
    let clean_query = normalize_nfc_trimmed(query);
    if clean_query.is_empty() || opts.limit == 0 {
        return Ok(HybridRrfCandidatesOutcome {
            candidates: Vec::new(),
            max_vec_cosine: 0.0,
            max_rrf_score: 0.0,
            has_exact_or_fts_match: false,
        });
    }

    if let Some(outcome) =
        try_exact_or_adhikaram_match(conn, &clean_query, opts.division_id, opts.limit)?
    {
        let candidates: Vec<RrfCandidate> = outcome
            .hits
            .into_iter()
            .enumerate()
            .map(|(idx, h)| RrfCandidate {
                kural: h.kural,
                rrf_score: 1.0 / (60.0 + (idx + 1) as f32),
                fts_rank: Some(idx + 1),
                bm25_score: Some(h.score),
                vec_rank: None,
                vec_cosine: 1.0,
            })
            .collect();
        let has_hits = !candidates.is_empty();
        return Ok(HybridRrfCandidatesOutcome {
            candidates,
            max_vec_cosine: if has_hits { 1.0 } else { 0.0 },
            max_rrf_score: if has_hits { 1.0 } else { 0.0 },
            has_exact_or_fts_match: has_hits,
        });
    }

    let (candidates, max_vec_cosine, max_rrf_score, has_fts) = compute_hybrid_rrf_candidates(
        conn,
        vectors,
        embedder,
        q_vec_precomputed,
        &clean_query,
        opts,
    )?;
    Ok(HybridRrfCandidatesOutcome {
        candidates,
        max_vec_cosine,
        max_rrf_score,
        has_exact_or_fts_match: has_fts,
    })
}

fn compute_hybrid_rrf_candidates(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    q_vec_precomputed: Option<(&[i8], f32)>,
    clean_query: &str,
    opts: RrfSearchParams,
) -> Result<(Vec<RrfCandidate>, f32, f32, bool), DbError> {
    let k = if opts.rrf_k > 0.0 { opts.rrf_k } else { 60.0 };
    let fts_hits = run_fts_search(conn, clean_query, opts.division_id, RRF_CANDIDATE_LIMIT)?;
    let has_fts = !fts_hits.is_empty();

    let owned_vec = match (q_vec_precomputed, vectors, embedder) {
        (Some((qv, qn)), Some(_), _) => Some((qv.to_vec(), qn)),
        (None, Some(_), Some(emb)) => Some(emb.embed_i8(&cleaned_topic_query(clean_query))?),
        _ => None,
    };

    let (vec_hits, max_vec_cosine) = match (vectors, owned_vec.as_ref()) {
        (Some(vi), Some((q_vec, q_norm))) => vi.search_kurals(
            q_vec,
            *q_norm,
            opts.division_id,
            None,
            opts.min_vec_cosine,
            RRF_CANDIDATE_LIMIT,
        ),
        _ => (Vec::new(), 0.0),
    };

    if fts_hits.is_empty() && vec_hits.is_empty() {
        return Ok((Vec::new(), max_vec_cosine, 0.0, false));
    }

    let mut summary_by_num: HashMap<u16, KuralSummary> = HashMap::new();
    let mut rrf_scores: HashMap<u16, f32> = HashMap::new();
    let mut fts_meta: HashMap<u16, (usize, f64)> = HashMap::new();
    let mut vec_meta: HashMap<u16, (usize, f32)> = HashMap::new();

    for (idx, (summary, bm25)) in fts_hits.into_iter().enumerate() {
        let rank_1 = idx + 1;
        *rrf_scores.entry(summary.number).or_insert(0.0) += 1.0 / (k + rank_1 as f32);
        fts_meta.insert(summary.number, (rank_1, bm25));
        summary_by_num.insert(summary.number, summary);
    }

    for (idx, (num, cos)) in vec_hits.into_iter().enumerate() {
        let rank_1 = idx + 1;
        *rrf_scores.entry(num).or_insert(0.0) += 1.0 / (k + rank_1 as f32);
        vec_meta.insert(num, (rank_1, cos));
    }

    let mut ranked: Vec<(u16, f32)> = rrf_scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_rrf_score = ranked.first().map(|&(_, s)| s).unwrap_or(0.0);
    let mut candidates = Vec::with_capacity(opts.limit.min(ranked.len()));
    for (num, rrf_score) in ranked.into_iter().take(opts.limit) {
        let kural = match summary_by_num.remove(&num) {
            Some(s) => s,
            None => match fetch_kural_summary(conn, num)? {
                Some(s) => s,
                None => continue,
            },
        };
        let fts = fts_meta.get(&num).copied();
        let vec_m = vec_meta.get(&num).copied();
        let exact_cos =
            vec_m
                .map(|(_, c)| c)
                .unwrap_or_else(|| match (vectors, owned_vec.as_ref()) {
                    (Some(vi), Some((qv, qn))) => vi.kural_cosine_i8(qv, *qn, num),
                    _ => 0.0,
                });
        candidates.push(RrfCandidate {
            kural,
            rrf_score,
            fts_rank: fts.map(|(r, _)| r),
            bm25_score: fts.map(|(_, b)| b),
            vec_rank: vec_m.map(|(r, _)| r),
            vec_cosine: exact_cos,
        });
    }

    Ok((candidates, max_vec_cosine, max_rrf_score, has_fts))
}

fn execute_hybrid_rrf_inner(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    query: &str,
    opts: RrfSearchParams,
    allow_fuzzy_fallback: bool,
) -> Result<HybridRrfOutcome, DbError> {
    let division_id = opts.division_id;
    let limit = opts.limit;
    let clean_query = normalize_nfc_trimmed(query);
    if clean_query.is_empty() || limit == 0 {
        return Ok(HybridRrfOutcome {
            outcome: SearchOutcome {
                query: clean_query,
                did_you_mean: None,
                hits: Vec::new(),
            },
            max_vec_cosine: 0.0,
            max_rrf_score: 0.0,
            has_exact_or_fts_match: false,
        });
    }

    if let Some(outcome) = try_exact_or_adhikaram_match(conn, &clean_query, division_id, limit)? {
        let has_hits = !outcome.hits.is_empty();
        return Ok(HybridRrfOutcome {
            outcome,
            max_vec_cosine: if has_hits { 1.0 } else { 0.0 },
            max_rrf_score: if has_hits { 1.0 } else { 0.0 },
            has_exact_or_fts_match: has_hits,
        });
    }

    let (candidates, max_vec_cosine, max_rrf_score, has_fts) =
        compute_hybrid_rrf_candidates(conn, vectors, embedder, None, &clean_query, opts)?;

    if candidates.is_empty() {
        let outcome = if allow_fuzzy_fallback {
            run_fuzzy_fallback(conn, &clean_query, division_id, limit)?
        } else {
            SearchOutcome {
                query: clean_query,
                did_you_mean: None,
                hits: Vec::new(),
            }
        };
        return Ok(HybridRrfOutcome {
            outcome,
            max_vec_cosine,
            max_rrf_score: 0.0,
            has_exact_or_fts_match: false,
        });
    }

    let hits: Vec<SearchHit> = candidates
        .into_iter()
        .map(|c| SearchHit {
            kural: c.kural,
            match_kind: SearchMatchKind::FullText,
            score: f64::from(c.rrf_score),
        })
        .collect();

    Ok(HybridRrfOutcome {
        outcome: SearchOutcome {
            query: clean_query,
            did_you_mean: None,
            hits,
        },
        max_vec_cosine,
        max_rrf_score,
        has_exact_or_fts_match: has_fts,
    })
}

fn run_knowledge_fts(
    conn: &Connection,
    clean_query: &str,
    limit: usize,
) -> Result<Vec<KnowledgeEntry>, DbError> {
    let limit_i64 = i64::try_from(limit).unwrap_or(50);
    let tokens = extract_search_tokens(clean_query);

    let run_kb_fts = |expr: &str| -> Result<Vec<KnowledgeEntry>, DbError> {
        let mut stmt = conn.prepare_cached(
            "SELECT kb.id, kb.category, kb.question_ta, kb.question_en, kb.answer_ta, kb.answer_en, kb.keywords
             FROM knowledge_fts
             JOIN knowledge_base kb ON kb.id = CAST(knowledge_fts.kb_id AS INTEGER)
             WHERE knowledge_fts MATCH ?1
             ORDER BY bm25(knowledge_fts) ASC, kb.id ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![expr, limit_i64], row_to_knowledge_entry)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    };

    if tokens.len() <= 4
        && let Some(and_expr) = build_fts_query(&tokens, " AND ")
    {
        let hits = run_kb_fts(&and_expr)?;
        if !hits.is_empty() {
            return Ok(hits);
        }
    }
    if tokens.len() > 1
        && let Some(or_expr) = build_fts_query(&tokens, " OR ")
    {
        return run_kb_fts(&or_expr);
    }
    Ok(Vec::new())
}

/// Search the curated offline `knowledge_base` via FTS5 with fuzzy fallback.
pub fn execute_knowledge_search(
    conn: &Connection,
    query: &str,
    limit: usize,
) -> Result<Vec<KnowledgeEntry>, DbError> {
    let clean_query = normalize_nfc_trimmed(query);
    if clean_query.is_empty() || limit == 0 {
        return Ok(Vec::new());
    }

    let fts_hits = run_knowledge_fts(conn, &clean_query, limit)?;
    if !fts_hits.is_empty() {
        return Ok(fts_hits);
    }

    let tokens = extract_search_tokens(&clean_query);
    let mut stmt = conn.prepare_cached(
        "SELECT id, category, question_ta, question_en, answer_ta, answer_en, keywords FROM knowledge_base",
    )?;
    let rows = stmt.query_map([], row_to_knowledge_entry)?;

    let mut scored: Vec<(f64, KnowledgeEntry)> = Vec::new();
    for r in rows {
        let entry = r?;
        let mut max_sim = 0.0_f64;
        let haystack = format!(
            "{} {} {}",
            entry.question_ta, entry.question_en, entry.keywords
        );
        for word in extract_search_tokens(&haystack) {
            if word.chars().count() < 4 {
                continue;
            }
            max_sim = max_sim.max(similarity_score(&clean_query, &word));
            for tok in &tokens {
                if tok.chars().count() >= 4 {
                    max_sim = max_sim.max(similarity_score(tok, &word));
                }
            }
        }
        if max_sim >= FUZZY_THRESHOLD {
            scored.push((max_sim, entry));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    Ok(scored.into_iter().take(limit).map(|(_, e)| e).collect())
}

/// Cosine-filtered Reciprocal Rank Fusion search over `knowledge_base`.
pub fn execute_knowledge_rrf_search(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    query: &str,
    min_vec_cosine: f32,
    rrf_k: f32,
    limit: usize,
) -> Result<Vec<KnowledgeRrfResult>, DbError> {
    execute_knowledge_rrf_search_with_vec(
        conn,
        vectors,
        embedder,
        None,
        query,
        min_vec_cosine,
        rrf_k,
        limit,
    )
}

/// Cosine-filtered Reciprocal Rank Fusion search over `knowledge_base`, reusing an optional
/// precomputed INT8 query vector when available.
#[allow(clippy::too_many_arguments)]
pub fn execute_knowledge_rrf_search_with_vec(
    conn: &Connection,
    vectors: Option<&VectorIndex>,
    embedder: Option<&dyn TextEmbedder>,
    q_vec_precomputed: Option<(&[i8], f32)>,
    query: &str,
    min_vec_cosine: f32,
    rrf_k: f32,
    limit: usize,
) -> Result<Vec<KnowledgeRrfResult>, DbError> {
    let clean_query = normalize_nfc_trimmed(query);
    if clean_query.is_empty() || limit == 0 {
        return Ok(Vec::new());
    }
    let k = if rrf_k > 0.0 { rrf_k } else { 60.0 };

    let fts_hits = run_knowledge_fts(conn, &clean_query, RRF_CANDIDATE_LIMIT)?;
    let owned_vec = match (q_vec_precomputed, vectors, embedder) {
        (Some((qv, qn)), Some(_), _) => Some((qv.to_vec(), qn)),
        (None, Some(_), Some(emb)) => Some(emb.embed_i8(&clean_query)?),
        _ => None,
    };
    let (vec_hits, _) = match (vectors, owned_vec.as_ref()) {
        (Some(vi), Some((q_vec, q_norm))) => {
            vi.search_knowledge(q_vec, *q_norm, min_vec_cosine, RRF_CANDIDATE_LIMIT)
        }
        _ => (Vec::new(), 0.0),
    };

    if fts_hits.is_empty() && vec_hits.is_empty() {
        return Ok(Vec::new());
    }

    let mut by_id: HashMap<i64, KnowledgeEntry> = HashMap::new();
    let mut rrf_scores: HashMap<i64, f32> = HashMap::new();
    let mut cos_by_id: HashMap<i64, f32> = HashMap::new();
    let mut fts_ids: HashSet<i64> = HashSet::new();

    for (idx, entry) in fts_hits.into_iter().enumerate() {
        let rank = (idx + 1) as f32;
        fts_ids.insert(entry.id);
        *rrf_scores.entry(entry.id).or_insert(0.0) += 1.0 / (k + rank);
        by_id.insert(entry.id, entry);
    }

    for (idx, (id, cos)) in vec_hits.into_iter().enumerate() {
        let rank = (idx + 1) as f32;
        *rrf_scores.entry(id).or_insert(0.0) += 1.0 / (k + rank);
        cos_by_id.insert(id, cos);
    }

    let mut ranked: Vec<(i64, f32)> = rrf_scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut out = Vec::with_capacity(limit.min(ranked.len()));
    for (id, rrf_score) in ranked.into_iter().take(limit) {
        let entry = match by_id.remove(&id) {
            Some(e) => e,
            None => {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, category, question_ta, question_en, answer_ta, answer_en, keywords
                     FROM knowledge_base WHERE id = ?1",
                )?;
                let mut rows = stmt.query(params![id])?;
                let Some(r) = rows.next()? else {
                    continue;
                };
                row_to_knowledge_entry(r)?
            }
        };
        out.push(KnowledgeRrfResult {
            entry,
            vec_cosine: cos_by_id.get(&id).copied().unwrap_or(0.0),
            rrf_score,
            has_fts_match: fts_ids.contains(&id),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_exact_kural_number_handles_bilingual_and_word_forms_safely() {
        for valid in [
            "135",
            "#135",
            "Kural 135",
            "kural 135?",
            "Explain Kural 135",
            "tell me about kural 135",
            "what is kural 135?",
            "135வது குறள்",
            "135ம் குறள்",
            "135th kural",
            "குறள் 135",
            "குறள்135",
            "kural135",
            "kural one hundred thirty five",
            "kural one hundred and thirty five",
            "explain 135",
            "135 விளக்கம்",
            "நூற்று முப்பத்தைந்தாவது குறள்",
            "குறள் நூற்று முப்பத்தைந்து",
        ] {
            assert_eq!(
                parse_exact_kural_number(valid),
                Some(135),
                "expected 135 for '{valid}'"
            );
        }

        assert_eq!(parse_exact_kural_number("42"), Some(42));
        assert_eq!(parse_exact_kural_number("குறள் 481"), Some(481));

        for invalid in [
            "",
            "0",
            "1331",
            "2025",
            "adhikaram 49",
            "chapter 10",
            "அதிகாரம் 1",
            "42 * 10",
            "135 + 1",
            "1330 kurals",
            "5 kurals on friendship",
            "explain 5 ways to build friendship",
            "friendship",
            "love",
        ] {
            assert_eq!(
                parse_exact_kural_number(invalid),
                None,
                "expected None for '{invalid}'"
            );
        }
    }

    #[test]
    fn tamil_stemmer_strips_case_suffixes_and_sandhi_safely() {
        assert_eq!(
            tamil_stem_candidates("கல்வியைப்").first().map(String::as_str),
            Some("கல்வி")
        );
        assert_eq!(
            tamil_stem_candidates("அன்பைப்").first().map(String::as_str),
            Some("அன்பு")
        );
        assert_eq!(
            tamil_stem_candidates("குடும்பத்தில்")
                .first()
                .map(String::as_str),
            Some("குடும்பம்")
        );
        assert_eq!(
            tamil_stem_candidates("நட்பைப்").first().map(String::as_str),
            Some("நட்பு")
        );
        assert!(tamil_stem_candidates("love").is_empty());
        assert!(tamil_stem_candidates("அறம்").is_empty());
        assert!(tamil_stem_candidates("கல்வி").is_empty());
        assert!(tamil_stem_candidates("அன்பு").is_empty());
        assert!(tamil_stem_candidates("நட்பு").is_empty());
        assert!(tamil_stem_candidates("பகை").is_empty());
    }

    #[test]
    fn bug3_topic_search_ranks_expected_adhikarams_over_fillers() {
        let db_path =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/thirukkural.db");
        let conn =
            Connection::open_with_flags(&db_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .expect("open data/thirukkural.db");

        // Tamil filler-heavy & inflected topic queries -> Adhikaram 8 (#71..=#80) & Adhikaram 40 (#391..=#400)
        for (query, expected_range, forbidden) in [
            ("அன்பு பற்றி குறள் சொல்", 71u16..=80, &[1009u16, 1232, 1276][..]),
            (
                "அன்பு பற்றி குறள் சொல்லு",
                71..=80,
                &[1232, 184, 1271, 1097][..],
            ),
            ("அன்பைப் பற்றி குறள்", 71..=80, &[1211][..]),
            ("கல்வி பற்றி குறள்", 391..=400, &[][..]),
            ("கல்வியைப் பற்றி குறள்", 391..=400, &[][..]),
            (
                "give Kura about family life",
                41..=50,
                &[657, 908, 1151][..],
            ),
        ] {
            let outcome = execute_hybrid_search(&conn, query, None, 10).expect(query);
            assert!(!outcome.hits.is_empty(), "expected hits for '{query}'");
            let top = outcome.hits[0].kural.number;
            assert!(
                expected_range.contains(&top),
                "expected top hit in {expected_range:?} for '{query}', got #{top} ({:?})",
                outcome
                    .hits
                    .iter()
                    .take(5)
                    .map(|h| h.kural.number)
                    .collect::<Vec<_>>()
            );
            assert!(
                !forbidden.contains(&top),
                "forbidden filler-hijack hit #{top} for '{query}'"
            );
        }

        // English filler-heavy love query -> love/affection Kural (Adhikaram 8), never #700
        let love_outcome =
            execute_hybrid_search(&conn, "tell kural based on love", None, 10).expect("love");
        assert!(!love_outcome.hits.is_empty());
        let love_top = &love_outcome.hits[0].kural;
        assert_ne!(love_top.number, 700, "filler 'based' hijacked love search");
        assert!(
            (71..=80).contains(&love_top.number),
            "expected Adhikaram 8 love Kural for 'tell kural based on love', got #{} (ad {})",
            love_top.number,
            love_top.adhikaram_id
        );

        // Kids-safe love division filtering vs DB-layer Inbam query
        let kids_love = execute_hybrid_search(&conn, "tell kural based on love", Some(1), 10)
            .expect("love div 1");
        assert!(!kids_love.hits.is_empty());
        assert!(
            kids_love
                .hits
                .iter()
                .all(|h| h.kural.division_id == 1 && (71..=80).contains(&h.kural.number))
        );

        let kaadhal = execute_hybrid_search(&conn, "காதல் குறள்", None, 10).expect("காதல் குறள்");
        assert!(!kaadhal.hits.is_empty());
        assert_eq!(
            kaadhal.hits[0].kural.division_id, 3,
            "expected division 3 (Inbam) top hit for 'காதல் குறள்', got #{} (div {})",
            kaadhal.hits[0].kural.number, kaadhal.hits[0].kural.division_id
        );
    }
}
