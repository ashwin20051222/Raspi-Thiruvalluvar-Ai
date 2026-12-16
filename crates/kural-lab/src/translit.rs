//! Deterministic Tamil-to-Tanglish transliteration and simulated ASR noise helpers.

use rand::seq::IndexedRandom;
use unicode_normalization::UnicodeNormalization;

pub const PULLI: char = '\u{0bcd}';
pub const AYTHAM: char = 'ஃ';

fn lookup_vowel(ch: char) -> Option<&'static str> {
    match ch {
        'அ' => Some("a"),
        'ஆ' => Some("aa"),
        'இ' => Some("i"),
        'ஈ' => Some("ee"),
        'உ' => Some("u"),
        'ஊ' => Some("oo"),
        'எ' => Some("e"),
        'ஏ' => Some("ae"),
        'ஐ' => Some("ai"),
        'ஒ' => Some("o"),
        'ஓ' => Some("oo"),
        'ஔ' => Some("au"),
        _ => None,
    }
}

fn lookup_vowel_sign(ch: char) -> Option<&'static str> {
    match ch {
        'ா' => Some("aa"),
        'ி' => Some("i"),
        'ீ' => Some("ee"),
        'ு' => Some("u"),
        'ூ' => Some("oo"),
        'ெ' => Some("e"),
        'ே' => Some("ae"),
        'ை' => Some("ai"),
        'ொ' => Some("o"),
        'ோ' => Some("oo"),
        'ௌ' => Some("au"),
        _ => None,
    }
}

fn lookup_consonant(ch: char) -> Option<&'static str> {
    match ch {
        'க' => Some("k"),
        'ங' => Some("ng"),
        'ச' => Some("ch"),
        'ஞ' => Some("nj"),
        'ட' => Some("t"),
        'ண' => Some("n"),
        'த' => Some("th"),
        'ந' => Some("n"),
        'ப' => Some("p"),
        'ம' => Some("m"),
        'ய' => Some("y"),
        'ர' => Some("r"),
        'ல' => Some("l"),
        'வ' => Some("v"),
        'ழ' => Some("zh"),
        'ள' => Some("l"),
        'ற' => Some("r"),
        'ன' => Some("n"),
        'ஜ' => Some("j"),
        'ஷ' => Some("sh"),
        'ஸ' => Some("s"),
        'ஹ' => Some("h"),
        _ => None,
    }
}

fn lookup_voiced_pair(a: char, b: char) -> Option<&'static str> {
    match (a, b) {
        ('ங', 'க') => Some("ng"),
        ('ஞ', 'ச') => Some("nj"),
        ('ண', 'ட') => Some("nd"),
        ('ந', 'த') => Some("ndh"),
        ('ம', 'ப') => Some("mb"),
        ('ன', 'ற') => Some("ndr"),
        ('ற', 'ற') => Some("ttr"),
        ('ற', 'க') => Some("rk"),
        ('ட', 'க') => Some("tk"),
        _ => None,
    }
}

/// Convert Unicode Tamil script deterministically into Romanized Tanglish.
pub fn tamil_to_tanglish(text: &str, colloquial: bool) -> String {
    let chars: Vec<char> = text.nfc().collect();
    let n = chars.len();
    let mut out = String::with_capacity(n * 2);
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if i + 2 < n
            && lookup_consonant(ch).is_some()
            && chars[i + 1] == PULLI
            && lookup_consonant(chars[i + 2]).is_some()
            && let Some(base) = lookup_voiced_pair(ch, chars[i + 2])
        {
            let nxt = i + 3;
            if nxt < n && chars[nxt] == PULLI {
                out.push_str(base);
                i += 4;
            } else if nxt < n
                && let Some(vs) = lookup_vowel_sign(chars[nxt])
            {
                out.push_str(base);
                out.push_str(vs);
                i += 4;
            } else {
                out.push_str(base);
                out.push('a');
                i += 3;
            }
            continue;
        }

        if let Some(v) = lookup_vowel(ch) {
            out.push_str(v);
            i += 1;
        } else if ch == AYTHAM {
            out.push('h');
            i += 1;
        } else if let Some(mut cons) = lookup_consonant(ch) {
            if colloquial && ch == 'ச' && (i == 0 || chars[i - 1].is_whitespace()) {
                cons = "s";
            } else if colloquial && ch == 'ழ' {
                cons = "l";
            } else if colloquial
                && ch == 'ப'
                && i > 0
                && !chars[i - 1].is_whitespace()
                && chars[i - 1] != PULLI
            {
                cons = if i.is_multiple_of(2) { "v" } else { "p" };
            }
            let nxt = i + 1;
            if nxt < n && chars[nxt] == PULLI {
                out.push_str(cons);
                i += 2;
            } else if nxt < n
                && let Some(mut v) = lookup_vowel_sign(chars[nxt])
            {
                if colloquial && v == "aa" && chars[nxt] == 'ா' {
                    v = "a";
                } else if colloquial && v == "oo" && chars[nxt] == 'ோ' {
                    v = "o";
                } else if colloquial && v == "ae" && chars[nxt] == 'ே' {
                    v = "e";
                }
                out.push_str(cons);
                out.push_str(v);
                i += 2;
            } else {
                out.push_str(cons);
                out.push('a');
                i += 1;
            }
        } else if let Some(vs) = lookup_vowel_sign(ch) {
            out.push_str(vs);
            i += 1;
        } else if ch.is_alphanumeric() || ch.is_whitespace() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            i += 1;
        } else {
            out.push(' ');
            i += 1;
        }
    }

    let mut joined = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if colloquial {
        joined = joined
            .replace("zh", "l")
            .replace("ae", "e")
            .replace("aa", "a")
            .replace("kopam", "kovam")
            .replace("kobam", "kovam")
            .replace("vazhkai", "vaazhkkai");
    }
    joined
}

/// Introduce realistic IndicConformer ASR surface drift on Tamil text.
pub fn simulate_tamil_asr_noise<R: rand::Rng + ?Sized>(text: &str, rng: &mut R) -> String {
    let s: String = text.nfc().collect();
    const SWAPS: [(char, char); 6] = [
        ('ழ', 'ல'),
        ('ள', 'ல'),
        ('ற', 'ர'),
        ('ண', 'ன'),
        ('ந', 'ன'),
        ('ஷ', 'ச'),
    ];
    let mut out_tokens: Vec<String> = Vec::new();
    for tok in s.split_whitespace() {
        let mut t = tok.to_string();
        if rng.random::<f64>() < 0.35
            && let Some(&(src, dst)) = SWAPS.choose(rng)
            && let Some(pos) = t.find(src)
        {
            let mut replaced = String::with_capacity(t.len());
            replaced.push_str(&t[..pos]);
            replaced.push(dst);
            replaced.push_str(&t[pos + src.len_utf8()..]);
            t = replaced;
        }
        if rng.random::<f64>() < 0.20
            && t.chars().count() > 4
            && let Some(byte_idx) = t.rfind(PULLI)
        {
            let char_idx = t[..byte_idx].chars().count();
            if char_idx > 1 {
                let mut dropped = String::with_capacity(t.len());
                dropped.push_str(&t[..byte_idx]);
                dropped.push_str(&t[byte_idx + PULLI.len_utf8()..]);
                t = dropped;
            }
        }
        if rng.random::<f64>() < 0.10 && !out_tokens.is_empty() && t.chars().count() <= 3 {
            if let Some(last) = out_tokens.last_mut() {
                last.push_str(&t);
            }
            continue;
        }
        out_tokens.push(t);
    }

    let cleaned: String = out_tokens
        .join(" ")
        .chars()
        .map(|c| {
            if matches!(
                c,
                ',' | '.' | ';' | ':' | '!' | '?' | '\'' | '"' | '(' | ')'
            ) {
                ' '
            } else {
                c
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Introduce realistic Zipformer ASR spacing/stopword drops on English text.
pub fn simulate_english_asr_noise<R: rand::Rng + ?Sized>(text: &str, rng: &mut R) -> String {
    let cleaned: String = text
        .to_lowercase()
        .chars()
        .map(|c| {
            if matches!(
                c,
                ',' | '.' | ';' | ':' | '!' | '?' | '\'' | '"' | '(' | ')'
            ) {
                ' '
            } else {
                c
            }
        })
        .collect();
    let s = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    const DROPS: [&str; 10] = [
        "the", "a", "an", "of", "in", "on", "is", "are", "to", "that",
    ];
    let mut out: Vec<String> = Vec::new();
    for w in s.split_whitespace() {
        if DROPS.contains(&w) && rng.random::<f64>() < 0.6 {
            continue;
        }
        if w.len() >= 8 && rng.random::<f64>() < 0.25 {
            let split_at = w.len() / 2;
            if w.is_char_boundary(split_at) {
                out.push(w[..split_at].to_string());
                out.push(w[split_at..].to_string());
                continue;
            }
        }
        out.push(w.to_string());
    }
    if out.is_empty() { s } else { out.join(" ") }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn transliteration_and_asr_noise_helpers_match_parity_contract() {
        let tang = tamil_to_tanglish("அன்புடைமை", true);
        assert!(
            tang.starts_with("anpu"),
            "expected 'anpu...' prefix, got '{tang}'"
        );
        assert_eq!(tamil_to_tanglish("அன்பும் அறனும்", false), "anpum aranum");

        let mut rng_ta = StdRng::seed_from_u64(7);
        let noisy_ta = simulate_tamil_asr_noise("அகர முதல எழுத்தெல்லாம்", &mut rng_ta);
        assert!(!noisy_ta.is_empty());

        let mut rng_en = StdRng::seed_from_u64(7);
        let noisy_en = simulate_english_asr_noise("Learning is imperishable wealth", &mut rng_en);
        assert!(noisy_en.contains("wealth"));
        assert!(noisy_en.replace(' ', "").starts_with("learning"));
    }
}
