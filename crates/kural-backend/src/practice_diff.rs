//! Pure-Rust word-level recitation aligner for Practice mode.
//!
//! Uses full Wagner–Fischer dynamic-programming alignment (never index zipping) with light
//! offline STT tolerance for Tamil and English.
#![forbid(unsafe_code)]

use kural_core::{Language, PracticeWordDiff, RecitationDiff, WordDiffKind, normalize_nfc};

/// Tamil Unicode block.
fn is_tamil_char(c: char) -> bool {
    ('\u{0B80}'..='\u{0BFF}').contains(&c)
}

/// Tamil pulli (virama).
const PULLI: char = '\u{0BCD}';

/// Trailing vallinam consonants (`ப்`, `த்`, `க்`, `ச்`) stripped as sandhi.
const SANDHI_BASES: [char; 4] = ['ப', 'த', 'க', 'ச'];

/// Standalone leading STT fillers trimmed from the spoken side before alignment.
const LEADING_FILLERS: [&str; 14] = [
    "um",
    "uh",
    "umm",
    "uhh",
    "er",
    "erm",
    "ah",
    "hmm",
    "mm",
    "okay",
    "ok",
    "so",
    "well",
    "ம்ம்",
];

fn is_token_char(c: char) -> bool {
    c.is_alphanumeric() || is_tamil_char(c)
}

fn is_joiner(c: char) -> bool {
    matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}')
}

/// Tokenize `text` into `(raw_display_token, normalized_token)` pairs.
///
/// * NFC normalization, punctuation / quotes / hyphens stripped.
/// * English: lowercased. Tamil: trailing vallinam sandhi (`ப்`, `த்`, `க்`, `ச்`) removed from
///   the normalized token only (the raw display token is untouched).
/// * Tokens that normalize to nothing are dropped.
pub fn normalize_recitation_tokens(text: &str, lang: Language) -> Vec<(String, String)> {
    let nfc = normalize_nfc(text);
    let mut out = Vec::new();
    for word in nfc.split_whitespace() {
        let raw: String = word
            .trim_matches(|c: char| !is_token_char(c))
            .chars()
            .filter(|c| !is_joiner(*c))
            .collect();
        let mut norm: Vec<char> = raw
            .chars()
            .filter(|c| is_token_char(*c))
            .flat_map(char::to_lowercase)
            .collect();
        if lang == Language::Tamil {
            let n = norm.len();
            if n >= 4 && norm[n - 1] == PULLI && SANDHI_BASES.contains(&norm[n - 2]) {
                norm.truncate(n - 2);
            }
        }
        if norm.is_empty() {
            continue;
        }
        out.push((raw, norm.into_iter().collect()));
    }
    out
}

fn tamil_class(c: char) -> Option<u8> {
    match c {
        'ல' | 'ள' | 'ழ' => Some(0),
        'ன' | 'ண' | 'ந' => Some(1),
        'ர' | 'ற' => Some(2),
        _ => None,
    }
}

/// `true` when `a` and `b` have equal length and differ by at most one substitution that stays
/// within a Tamil STT confusion class.
fn tamil_single_class_substitution(a: &[char], b: &[char]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diffs = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        if x != y {
            match (tamil_class(*x), tamil_class(*y)) {
                (Some(cx), Some(cy)) if cx == cy => diffs += 1,
                _ => return false,
            }
            if diffs > 1 {
                return false;
            }
        }
    }
    true
}

/// Bounded character edit distance `<= 1` (substitution, insertion or deletion).
fn edit_distance_at_most_one(a: &[char], b: &[char]) -> bool {
    let (la, lb) = (a.len(), b.len());
    if la.abs_diff(lb) > 1 {
        return false;
    }
    let (mut i, mut j, mut edits) = (0usize, 0usize, 0u8);
    while i < la && j < lb {
        if a[i] == b[j] {
            i += 1;
            j += 1;
            continue;
        }
        edits += 1;
        if edits > 1 {
            return false;
        }
        match la.cmp(&lb) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => i += 1,
            std::cmp::Ordering::Less => j += 1,
        }
    }
    edits + (la - i) as u8 + (lb - j) as u8 <= 1
}

/// Word equality with light offline STT tolerance (see module docs).
pub fn words_match_with_stt_tolerance(
    expected_norm: &str,
    spoken_norm: &str,
    lang: Language,
) -> bool {
    if expected_norm == spoken_norm {
        return true;
    }
    let a: Vec<char> = expected_norm.chars().collect();
    let b: Vec<char> = spoken_norm.chars().collect();
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if lang == Language::Tamil && tamil_single_class_substitution(&a, &b) {
        return true;
    }
    a.len() >= 5 && b.len() >= 5 && edit_distance_at_most_one(&a, &b)
}

/// Remove standalone filler tokens at the start of `spoken` unless the expected text itself
/// starts with that word.
fn trim_leading_fillers(
    mut spoken: Vec<(String, String)>,
    expected_first: Option<&str>,
) -> Vec<(String, String)> {
    let mut skip = 0usize;
    for (_, norm) in &spoken {
        if LEADING_FILLERS.contains(&norm.as_str()) && Some(norm.as_str()) != expected_first {
            skip += 1;
        } else {
            break;
        }
    }
    spoken.drain(..skip);
    spoken
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Match,
    Sub,
    Del,
    Ins,
}

/// Align `spoken_text` against `expected_text` with word-level Wagner–Fischer and return a
/// structured [`RecitationDiff`].
pub fn align_recitation(expected_text: &str, spoken_text: &str, lang: Language) -> RecitationDiff {
    let expected = normalize_recitation_tokens(expected_text, lang);
    let spoken = trim_leading_fillers(
        normalize_recitation_tokens(spoken_text, lang),
        expected.first().map(|(_, n)| n.as_str()),
    );
    let (n, m) = (expected.len(), spoken.len());

    let is_match =
        |i: usize, j: usize| words_match_with_stt_tolerance(&expected[i].1, &spoken[j].1, lang);

    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i as u32;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
        *cell = j as u32;
    }
    for i in 1..=n {
        for j in 1..=m {
            let diag = dp[i - 1][j - 1] + u32::from(!is_match(i - 1, j - 1));
            let del = dp[i - 1][j] + 1;
            let ins = dp[i][j - 1] + 1;
            dp[i][j] = diag.min(del).min(ins);
        }
    }

    // Backtrack (prefer diagonal, then deletion, then insertion).
    let mut steps: Vec<(Step, Option<usize>, Option<usize>)> = Vec::with_capacity(n.max(m));
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            let matched = is_match(i - 1, j - 1);
            if dp[i][j] == dp[i - 1][j - 1] + u32::from(!matched) {
                let kind = if matched { Step::Match } else { Step::Sub };
                steps.push((kind, Some(i - 1), Some(j - 1)));
                i -= 1;
                j -= 1;
                continue;
            }
        }
        if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            steps.push((Step::Del, Some(i - 1), None));
            i -= 1;
        } else {
            steps.push((Step::Ins, None, Some(j - 1)));
            j -= 1;
        }
    }
    steps.reverse();

    let mut word_diffs = Vec::with_capacity(steps.len());
    let mut matched_words = Vec::new();
    let mut missing_words = Vec::new();
    let mut wrong_words = Vec::new();
    let mut extra_words = Vec::new();
    for (step, ei, sj) in steps {
        let exp = ei.map(|k| expected[k].0.clone());
        let spk = sj.map(|k| spoken[k].0.clone());
        match step {
            Step::Match => {
                matched_words.push(exp.clone().unwrap_or_default());
                word_diffs.push(PracticeWordDiff {
                    kind: WordDiffKind::Matched,
                    expected: exp,
                    spoken: spk,
                });
            }
            Step::Sub => {
                wrong_words.push((
                    exp.clone().unwrap_or_default(),
                    spk.clone().unwrap_or_default(),
                ));
                word_diffs.push(PracticeWordDiff {
                    kind: WordDiffKind::Wrong,
                    expected: exp,
                    spoken: spk,
                });
            }
            Step::Del => {
                missing_words.push(exp.clone().unwrap_or_default());
                word_diffs.push(PracticeWordDiff {
                    kind: WordDiffKind::Missing,
                    expected: exp,
                    spoken: None,
                });
            }
            Step::Ins => {
                extra_words.push(spk.clone().unwrap_or_default());
                word_diffs.push(PracticeWordDiff {
                    kind: WordDiffKind::Extra,
                    expected: None,
                    spoken: spk,
                });
            }
        }
    }

    let accuracy_pct = (matched_words.len() * 100)
        .checked_div(n)
        .unwrap_or(0)
        .min(100) as u8;
    // Strict: any missing, wrong, or extra word fails the recitation.
    let is_correct = !matched_words.is_empty()
        && missing_words.is_empty()
        && wrong_words.is_empty()
        && extra_words.is_empty();

    RecitationDiff {
        is_correct,
        matched_words,
        missing_words,
        wrong_words,
        extra_words,
        accuracy_pct,
        word_diffs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K1: &str = "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு";

    #[test]
    fn exact_seven_word_match() {
        let d = align_recitation(
            K1,
            "அகர முதல எழுத்தெல்லாம் ஆதி, பகவன் முதற்றே உலகு.",
            Language::Tamil,
        );
        assert!(d.is_correct);
        assert_eq!(d.matched_words.len(), 7);
        assert_eq!(d.accuracy_pct, 100);
        assert!(d.word_diffs.iter().all(|w| w.kind == WordDiffKind::Matched));
    }

    #[test]
    fn single_skipped_word_only_marks_that_word() {
        let d = align_recitation(K1, "அகர முதல ஆதி பகவன் முதற்றே உலகு", Language::Tamil);
        assert!(!d.is_correct);
        assert_eq!(d.missing_words, vec!["எழுத்தெல்லாம்".to_string()]);
        assert!(d.wrong_words.is_empty() && d.extra_words.is_empty());
        let kinds: Vec<_> = d.word_diffs.iter().map(|w| w.kind).collect();
        assert_eq!(kinds.len(), 7);
        assert_eq!(kinds[2], WordDiffKind::Missing);
        for (idx, k) in kinds.iter().enumerate() {
            if idx != 2 {
                assert_eq!(*k, WordDiffKind::Matched, "word {idx}");
            }
        }
        assert_eq!(d.accuracy_pct, 85);
    }

    #[test]
    fn single_wrong_word_captured() {
        let d = align_recitation(
            K1,
            "அகர முதல எழுத்தெல்லாம் ஆதி அன்பு முதற்றே உலகு",
            Language::Tamil,
        );
        assert_eq!(
            d.wrong_words,
            vec![("பகவன்".to_string(), "அன்பு".to_string())]
        );
        assert!(d.missing_words.is_empty() && d.extra_words.is_empty());
        assert!(!d.is_correct);
    }

    #[test]
    fn extra_word_detected_and_filler_trimmed() {
        let d = align_recitation(
            K1,
            "um அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு",
            Language::Tamil,
        );
        assert!(d.is_correct);
        let d = align_recitation(
            K1,
            "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு உலகு",
            Language::Tamil,
        );
        assert_eq!(d.extra_words.len(), 1);
        assert!(!d.is_correct);
    }

    #[test]
    fn stt_tolerance_rules() {
        let t = Language::Tamil;
        assert!(words_match_with_stt_tolerance("அகரமுதல", "அகரமுதள", t));
        assert!(words_match_with_stt_tolerance("வாழ", "வாள", t));
        assert!(words_match_with_stt_tolerance("மனம்", "மணம்", t));
        assert!(words_match_with_stt_tolerance("பகவன்", "பகவான்", t));
        assert!(!words_match_with_stt_tolerance("ஆதி", "ஓதி", t));
        assert!(!words_match_with_stt_tolerance("அன்பு", "அறிவு", t));
        let e = Language::English;
        assert!(words_match_with_stt_tolerance("recite", "recita", e));
        assert!(!words_match_with_stt_tolerance("cat", "car", e));
        assert!(!words_match_with_stt_tolerance("love", "live", e));
    }

    #[test]
    fn normalization_strips_punctuation_and_sandhi() {
        let toks = normalize_recitation_tokens("“Hello,” well-known!", Language::English);
        assert_eq!(toks[0], ("Hello".to_string(), "hello".to_string()));
        assert_eq!(toks[1].1, "wellknown");
        let toks = normalize_recitation_tokens("அவர்க் ஆதி", Language::Tamil);
        assert_eq!(toks[0].1, "அவர்");
        assert_eq!(toks[0].0, "அவர்க்");
        assert_eq!(toks[1].1, "ஆதி");
    }

    #[test]
    fn empty_inputs() {
        let d = align_recitation(K1, "", Language::Tamil);
        assert_eq!(d.missing_words.len(), 7);
        assert_eq!(d.accuracy_pct, 0);
        assert!(!d.is_correct);
        assert!(!align_recitation("", "", Language::English).is_correct);
    }
}
