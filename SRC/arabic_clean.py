"""
Deterministic, rule-based Arabic post-processing of the raw Whisper
transcript. Never adds, removes, or reorders words -- it only:

  1. strips tashkeel (diacritics) -- Whisper sprinkles them inconsistently,
     and for typing you want bare letters;
  2. normalizes punctuation to Arabic style: , -> ، ; -> ؛ ? -> ؟ and
     collapses spaces before punctuation / ensures one space after it;
  3. tidies whitespace (multiple spaces, stray spaces around quotes/brackets);
  4. optionally removes common spoken filler words (يعني، آه، إيه، ...).

Everything is plain string operations: no model load, no GPU, no network,
microseconds per call. If anything unexpected happens we return the raw text.
"""
import re  # regular expressions -- the whole cleanup is regex substitutions

import config

# Diacritics + Quranic annotation marks + tatweel.
# Matches Unicode ranges: U+0610-061A (Quranic marks), U+064B-065F (tashkeel
# like َ ُ ِ ّ), U+0670 (superscript alef), U+06D6-06ED (more Quranic marks).
_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

# Latin punctuation Whisper emits even in fully Arabic speech.
# Maps each Latin symbol to its proper Arabic equivalent.
_PUNCT_MAP = {
    ",": "،",   # Latin comma   -> Arabic comma
    ";": "؛",   # semicolon     -> Arabic semicolon
    "?": "؟",   # question mark -> Arabic question mark (mirrored glyph)
    "%": "٪",   # percent       -> Arabic percent sign
}

# Whitespace directly before any punctuation is never wanted; a space after
# sentence-enders always is (Arabic has no leading-space punctuation).
# \s+(punct) = one or more spaces immediately before a punctuation char
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،؛؟,.!؟:؛])")
# (punct) followed by a NON-space, NON-digit char = missing space after it.
# (?=[^\s\d]) is a lookahead: match without consuming the next character,
# and don't add a space between a number and its decimal point ("3.5").
_SPACE_AFTER_PUNCT_RE = re.compile(r"([،؛؟,.!])(?=[^\s\d])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")  # two or more spaces/tabs -> collapse to one

# Filler words that show up constantly in Egyptian/Levantine spontaneous
# speech. Standalone tokens only, so words like "آخر" are untouched.
_FILLER_TOKENS = {
    "يعني", "ايه", "إيه", "آه", "آهاه", "اه", "أه", "طب",
    "خلاص", "طيب", "امم", "أمم", "ااا", "هههه",
}
# Keep the list in sync with FILLER_WORDS in app.py / ARABIC_DICT in
# "Transcript Cleaning.py" at the repo root (see AGENTS.md).
# Build one big regex: (?:(?<=\s)|^)(?:word1|word2|...)(?=\s|$)
#   (?:(?<=\s)|^)  -> must be at line start or right after a space (no partial matches inside words)
#   (...|...)      -> any filler word, re.escape'd so special chars are literal; sorted() makes output deterministic
#   (?=\s|$)       -> must be followed by a space or end of line (again: whole-token only)
# re.MULTILINE makes ^ and $ apply per-line, not just per-string.
_FILLER_RE = re.compile(
    r"(?:(?<=\s)|^)(?:" + "|".join(map(re.escape, sorted(_FILLER_TOKENS))) + r")(?=\s|$)",
    re.MULTILINE,
)


def strip_tashkeel(text: str) -> str:
    """Remove every diacritic mark; letters stay untouched."""
    return _TASHKEEL_RE.sub("", text)  # replace each matched mark with nothing


def normalize_punctuation(text: str) -> str:
    """Convert to Arabic punctuation and fix spacing around it."""
    for latin, arabic in _PUNCT_MAP.items():  # pass 1: swap symbols
        text = text.replace(latin, arabic)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)  # pass 2: delete spaces before punctuation (keep the punct)
    text = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", text)  # pass 3: insert exactly one space after punctuation
    return text


def remove_fillers(text: str) -> str:
    """Delete standalone filler words (leaves single/double spaces for tidy_whitespace)."""
    return _FILLER_RE.sub("", text)


def tidy_whitespace(text: str) -> str:
    """Final cosmetic pass: collapse runs of spaces, trim the ends."""
    text = _MULTI_SPACE_RE.sub(" ", text)  # "a    b" -> "a b"
    return text.strip()                    # also drop leading/trailing whitespace


def clean_transcript(raw_text: str) -> str:
    """The pipeline entry point main.py calls. Applies enabled steps in order."""
    if not raw_text.strip():
        return raw_text            # empty input -> nothing to do
    try:
        if config.SKIP_CLEANUP:
            return raw_text.strip()          # AWF_SKIP_CLEANUP=1 -> raw transcript only
        if config.STRIP_TASHKEEL:
            raw_text = strip_tashkeel(raw_text)         # step 1: remove diacritics
        if config.REMOVE_FILLERS:
            raw_text = remove_fillers(raw_text)         # step 2: drop يعني / ايه ... (opt-in)
        if config.NORMALIZE_PUNCTUATION:
            raw_text = normalize_punctuation(raw_text)  # step 3: ، ؛ ؟ + spacing
        return tidy_whitespace(raw_text)                # step 4: final spacing pass
    except Exception as e:  # never let cleanup kill a transcription
        print(f"[arabic_clean] failed ({e}), using raw transcript")
        return raw_text.strip()
