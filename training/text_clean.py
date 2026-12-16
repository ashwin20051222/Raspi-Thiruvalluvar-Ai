"""Spoken-prose normalization and Thirukkural Adi 1 / Adi 2 break formatting.

Ensures fine-tuning outputs produce clean spoken sentences free of markdown,
bullet lists, emojis, or `<think>` blocks, while preserving newline breaks between
Tamil Thirukkural Adi 1 (first 4 words) and Adi 2 (last 3 words) so the Phase 4
TTS engine injects the 220 ms classical couplet pause.
"""

from __future__ import annotations

import re
import unicodedata

from .prompts import LANG_ENGLISH, LANG_TAMIL

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think>", flags=re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_PREFIX_RE = re.compile(r"(?m)^\s*(?:[-•*▪◦●]|(?:\d{1,2}[.)]))\s+")
_BOLD_ASTERISK_RE = re.compile(r"\*\*([^*]+)\*\*")
_BOLD_UNDER_RE = re.compile(r"__([^_]+)__")
_ITALIC_ASTERISK_RE = re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_REF_PARENS_RE = re.compile(
    r"\s*\((?:(?:query|reference)\s+\d+|(?:Kids|Teenagers|Adults)\s+tip\s+\d+|"
    r"(?:குழந்தைகள்|பதின்ம வயதினர்|பெரியவர்கள்)\s*-\s*நடைமுறைக் குறிப்பு\s+\d+)\)",
    flags=re.IGNORECASE,
)

# Pictographs, emoticons, dingbats, variation selectors, ZWJ
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\u200D"
    "\uFE0E\uFE0F"
    "]+",
    flags=re.UNICODE,
)

# Quoted or standalone Tamil couplet separated by " / ":
# Left phrase: up to the last quote/colon/newline/dash/start before " / "
# Right phrase: up to closing quote, em-dash, sentence punctuation, or newline
_TAMIL_LETTER_RE = re.compile(r"[\u0B80-\u0BFF]")
_TAMIL_SLASH_COUPLET_RE = re.compile(
    r"([^/\n\"'—:()]{4,90}?)\s+/\s+([\u0B80-\u0BFF][^/\n\"'—.!?]{3,70}[.!?]?)"
)

_TERM_PUNCT = (".", "?", "!", "।", "…")


def _extract_tamil_words(text: str) -> list[str]:
    return [w for w in text.strip().split() if _TAMIL_LETTER_RE.search(w)]


def _split_slash_couplet_match(match: re.Match[str]) -> str:
    left = match.group(1).strip()
    right = match.group(2).strip()
    left_words = _extract_tamil_words(left)
    right_words = _extract_tamil_words(right)
    if 2 <= len(left_words) <= 6 and 2 <= len(right_words) <= 5:
        return f"{left}\n{right}"
    return match.group(0)


def strip_markdown_and_emojis(text: str) -> str:
    """Remove markdown syntax, bullet prefixes, emojis, and `<think>` blocks."""
    s = unicodedata.normalize("NFC", text or "")
    s = _THINK_BLOCK_RE.sub(" ", s)
    s = _THINK_TAG_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _BULLET_PREFIX_RE.sub("", s)
    s = _BOLD_ASTERISK_RE.sub(r"\1", s)
    s = _BOLD_UNDER_RE.sub(r"\1", s)
    s = _ITALIC_ASTERISK_RE.sub(r"\1", s)
    s = _ITALIC_UNDER_RE.sub(r"\1", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    # Remove any leftover raw markdown markers
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = _EMOJI_RE.sub("", s)
    s = _REF_PARENS_RE.sub("", s)
    s = re.sub(r"\.{2,}(?!\.)", ".", s)
    return s


def _normalize_whitespace_preserve_couplets(s: str) -> str:
    # Normalize CRLF/CR to LF
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # Convert Tamil "Adi 1 / Adi 2" patterns into newline separation
    if "/" in s:
        s = _TAMIL_SLASH_COUPLET_RE.sub(_split_slash_couplet_match, s)

    raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    lines = [ln for ln in raw_lines if ln]
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0]

    # Join lines, keeping a newline wherever adjacent lines form a Tamil Adi 1 -> Adi 2 pair
    merged: list[str] = [lines[0]]
    for ln in lines[1:]:
        prev = merged[-1]
        prev_tail = re.split(r"[\"'—:\n]", prev)[-1]
        cur_head = re.split(r"[\"'—.!?\n]", ln)[0]
        prev_words = _extract_tamil_words(prev_tail)
        cur_words = _extract_tamil_words(cur_head)
        is_adi_break = 2 <= len(prev_words) <= 6 and 2 <= len(cur_words) <= 5
        if is_adi_break:
            merged[-1] = f"{prev}\n{ln}"
        else:
            merged.append(ln)

    out = " ".join(merged)
    out = re.sub(r"[ \t]+([,.;:!?])", r"\1", out)
    return out.strip()


def clean_spoken_text(
    text: str,
    lang: str | None = None,
    *,
    preserve_couplets: bool = True,
) -> str:
    """Clean a question or answer into plain spoken prose suited for neural TTS."""
    s = strip_markdown_and_emojis(text)
    if preserve_couplets and (lang in (LANG_TAMIL, None) or _TAMIL_LETTER_RE.search(s)):
        s = _normalize_whitespace_preserve_couplets(s)
    else:
        s = re.sub(r"\s+", " ", s).strip()
        s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    return s


def _token_set(text: str) -> set[str]:
    cleaned = re.sub(r"[^\w\u0B80-\u0BFF]+", " ", text.casefold())
    return {tok for tok in cleaned.split() if len(tok) >= 2}


def _strip_takeaway_prefix(note: str) -> str:
    prefixes = (
        "Action step:",
        "Daily tip:",
        "Quick tip:",
        "Takeaway:",
        "Practical example:",
        "Practical tip:",
        "Try this:",
        "செயல்முறை:",
        "எளிய செயல்:",
        "இன்றைய செயல்:",
        "நடைமுறை உதாரணம்:",
        "உதாரணம்:",
    )
    trimmed = note.strip()
    low = trimmed.casefold()
    for p in prefixes:
        if low.startswith(p.casefold()):
            return trimmed[len(p) :].strip()
    return trimmed


def weave_practical_note(answer: str, note: str | None, lang: str) -> str:
    """Append a concise practical takeaway only if it adds non-duplicate content."""
    base = clean_spoken_text(answer, lang=lang, preserve_couplets=True)
    if not base:
        return ""
    if not note:
        return base

    cleaned_note = clean_spoken_text(note, lang=lang, preserve_couplets=False)
    core_note = _strip_takeaway_prefix(cleaned_note)
    if not core_note or len(core_note) < 8 or len(cleaned_note) > 200:
        return base

    base_cf = base.casefold()
    core_cf = core_note.casefold()
    if core_cf in base_cf or cleaned_note.casefold() in base_cf:
        return base

    # Also skip if >= 60% of the note's meaningful tokens are already in the answer
    note_tokens = _token_set(core_note)
    base_tokens = _token_set(base)
    if note_tokens and (len(note_tokens & base_tokens) / len(note_tokens)) >= 0.60:
        return base

    if not base.endswith(_TERM_PUNCT):
        base = f"{base}."
    if not core_note.endswith(_TERM_PUNCT):
        core_note = f"{core_note}."
    return f"{base} {core_note}"


def ensure_terminal_punctuation(text: str) -> str:
    """Ensure prose ends cleanly with sentence-terminal punctuation."""
    s = re.sub(r"([.!?])\)\.", r"\1)", text.strip())
    s = re.sub(r"\.{2,}(?!\.)", ".", s)
    if not s:
        return s
    if s.endswith(_TERM_PUNCT) or s.endswith(('"', "'", ".)", "!)", "?)")):
        return s
    return f"{s}."
