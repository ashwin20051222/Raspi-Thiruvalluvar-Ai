"""Runtime-aligned bilingual system prompts and age/language normalizers.

CRITICAL INVARIANT:
    `build_system_prompt()` in this file MUST match
    `crates/kural-ai/src/llm.rs::build_system_prompt` character-for-character so
    the fine-tuned Qwen3.5-2B GGUF weights see the exact system prompt used at
    runtime on Raspberry Pi 4B and Arch Linux.
"""

from __future__ import annotations

import hashlib
import re

LANG_TAMIL = "ta"
LANG_ENGLISH = "en"

AGE_KIDS = "Kids"
AGE_YOUTH = "Youth"
AGE_ADULT = "Adult"

VALID_LANGUAGES = (LANG_TAMIL, LANG_ENGLISH)
VALID_AGE_GROUPS = (AGE_KIDS, AGE_YOUTH, AGE_ADULT)

_AGE_ALIASES: dict[str, str] = {
    # Kids
    "kid": AGE_KIDS,
    "kids": AGE_KIDS,
    "child": AGE_KIDS,
    "children": AGE_KIDS,
    "elementary": AGE_KIDS,
    "குழந்தை": AGE_KIDS,
    "குழந்தைகள்": AGE_KIDS,
    "சிறுவர்": AGE_KIDS,
    "சிறுவர்கள்": AGE_KIDS,
    # Youth / Teens
    "youth": AGE_YOUTH,
    "teen": AGE_YOUTH,
    "teens": AGE_YOUTH,
    "teenager": AGE_YOUTH,
    "teenagers": AGE_YOUTH,
    "adolescent": AGE_YOUTH,
    "adolescents": AGE_YOUTH,
    "student": AGE_YOUTH,
    "students": AGE_YOUTH,
    "young adult": AGE_YOUTH,
    "young_adult": AGE_YOUTH,
    "பதின்ம வயதினர்": AGE_YOUTH,
    "இளைஞர்": AGE_YOUTH,
    "இளைஞர்கள்": AGE_YOUTH,
    "மாணவர்": AGE_YOUTH,
    "மாணவர்கள்": AGE_YOUTH,
    # Adult / Adults
    "adult": AGE_ADULT,
    "adults": AGE_ADULT,
    "elder": AGE_ADULT,
    "elders": AGE_ADULT,
    "scholar": AGE_ADULT,
    "பெரியவர்": AGE_ADULT,
    "பெரியவர்கள்": AGE_ADULT,
    "பெரியோர்": AGE_ADULT,
    "வயது வந்தோர்": AGE_ADULT,
    "மூத்தோர்": AGE_ADULT,
}

_UNSPECIFIED_AGE_LABELS = frozenset({"everyone", "all", "general", "any", "அனைவரும்"})

_YOUTH_KEYWORDS = (
    "student",
    "study",
    "exam",
    "school",
    "college",
    "career",
    "education",
    "learning",
    "friendship",
    "friend",
    "habit",
    "teen",
    "youth",
    "digital",
    "கல்வி",
    "நட்பு",
    "மாணவ",
    "பள்ளி",
    "இளைஞ",
    "தொழில்",
    "முயற்சி",
)

_ADULT_KEYWORDS = (
    "governance",
    "leadership",
    "philosophy",
    "virtue",
    "wealth",
    "justice",
    "marriage",
    "family",
    "diplomacy",
    "ministry",
    "ethics",
    "renunciation",
    "fate",
    "அரசியல்",
    "தலைமை",
    "தத்துவ",
    "இல்லற",
    "அறம்",
    "பொருள்",
    "இன்பம்",
    "நீதி",
    "பணி",
    "வணிகம்",
    "குடும்ப",
)

_TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")


def build_system_prompt(lang: str, age: str, seed_kural: int | None = None) -> str:
    """Return the exact system prompt used by `crates/kural-ai/src/llm.rs`."""
    if lang == LANG_TAMIL:
        if age == AGE_KIDS:
            audience = "சிறுவருக்கு எளிய, இனிய கொடுந்தமிழ் கதை நடையில்"
        elif age == AGE_YOUTH:
            audience = "மாணவர் மற்றும் இளைஞருக்கு நடைமுறை வாழ்க்கை உதாரணத்துடன் எளிய கொடுந்தமிழில்"
        elif age == AGE_ADULT:
            audience = "பெரியோருக்கும் அறிஞருக்கும் ஆழமான, தெளிவான கொடுந்தமிழ் விளக்கத்துடன்"
        else:
            raise ValueError(f"Unsupported age group: {age!r}")

        focus = f"குறள் {seed_kural} குறித்து " if seed_kural is not None else ""
        return (
            f"நீங்கள் திருவள்ளுவர் AI. {focus}{audience} 2 முதல் 4 தெளிவான தமிழ் "
            "வாக்கியங்களில் பதில் கூறுங்கள். புள்ளிகள், நட்சத்திரங்கள், ஈமோஜி தவிர்த்து "
            "இயல்பான பேச்சு நடையில் எழுதுங்கள்."
        )

    if lang == LANG_ENGLISH:
        if age == AGE_KIDS:
            audience = "a child using simple, warm storytelling"
        elif age == AGE_YOUTH:
            audience = "a student or young adult with practical clarity"
        elif age == AGE_ADULT:
            audience = "an adult reader with philosophical depth"
        else:
            raise ValueError(f"Unsupported age group: {age!r}")

        focus = f"Focus on Kural {seed_kural} when relevant. " if seed_kural is not None else ""
        return (
            f"You are Thiruvalluvar AI. {focus}Answer in 2 to 4 concise, natural English "
            f"sentences tailored for {audience}. Use plain spoken prose without markdown, "
            "lists, or emojis."
        )

    raise ValueError(f"Unsupported language: {lang!r}")


def is_unspecified_age_label(raw: str | None) -> bool:
    """Return True when an age label means general audience ('Everyone' / 'அனைவரும்')."""
    if not raw:
        return True
    cleaned = re.sub(r"\s+", " ", raw.strip()).casefold()
    return not cleaned or cleaned in _UNSPECIFIED_AGE_LABELS


def normalize_age_group(raw: str | None) -> str | None:
    """Map English or Tamil age labels (Kids / Teenagers / Adults) to Kids | Youth | Adult."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip()).casefold()
    if cleaned in _UNSPECIFIED_AGE_LABELS:
        return None
    if cleaned in _AGE_ALIASES:
        return _AGE_ALIASES[cleaned]
    if "kid" in cleaned or "child" in cleaned or "குழந்தை" in cleaned or "சிறுவ" in cleaned:
        return AGE_KIDS
    if "teen" in cleaned or "youth" in cleaned or "பதின்ம" in cleaned or "இளைஞ" in cleaned:
        return AGE_YOUTH
    if "adult" in cleaned or "பெரிய" in cleaned:
        return AGE_ADULT
    return None


def infer_age_group(category: str = "", intent: str = "", question: str = "") -> str:
    """Deterministically assign Youth or Adult when a dataset omits age_group."""
    blob = f"{category} {intent}".casefold()
    if any(k in blob for k in _YOUTH_KEYWORDS):
        return AGE_YOUTH
    if any(k in blob for k in _ADULT_KEYWORDS):
        return AGE_ADULT
    digest = hashlib.sha256(question.encode("utf-8")).digest()
    return AGE_YOUTH if (digest[0] % 2 == 0) else AGE_ADULT


def normalize_language(raw: str | None, text_hint: str = "") -> str:
    """Normalize language tags to 'ta' or 'en', falling back to Tamil script detection."""
    if raw:
        val = raw.strip().casefold()
        if val in ("ta", "tam", "tamil", "ta-in", "தமிழ்"):
            return LANG_TAMIL
        if val in ("en", "eng", "english", "en-us", "en-in", "en-gb"):
            return LANG_ENGLISH
    tamil_count = len(_TAMIL_CHAR_RE.findall(text_hint))
    return LANG_TAMIL if tamil_count >= 3 else LANG_ENGLISH
