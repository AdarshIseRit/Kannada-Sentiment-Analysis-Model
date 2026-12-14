"""
Single source of truth for Kannada text handling.

Both training (``DataAgent``) and inference (``PredictionAgent``) import from this
module, so the two can never drift apart.

Design decisions, stated explicitly so they can be defended in a review:

* **NFC normalisation** — the dataset contains 1.2% non-NFC rows; without this,
  visually identical strings produce different character n-grams.
* **Latin letters, ASCII digits and basic punctuation are kept.** The previous
  cleaner deleted every Latin character, which silently destroyed the
  code-mixed text the README promised to support.
* **Zero-width characters (ZWNJ/ZWJ) are removed deliberately**, not as a
  side-effect of a character-class whitelist.
* **A string with no Kannada letter is rejected** (``clean()`` returns ``""``).
  This is what stops ``"hello this is english"`` from being classified as
  ``disgust`` with 21% confidence.
* **Kannada danda ``।`` (U+0964) is kept** because it is used as a sentence
  separator in the corpus, and it is needed by the sentence-arc feature.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Tuple

# U+0C80-U+0CFF is the Kannada block; U+0CE6-U+0CEF are the Kannada digits,
# already inside that block but listed for documentation.
KANNADA_RANGE = "\u0C80-\u0CFF"

# Everything that survives normalisation. Anything else becomes a space.
_ALLOWED = re.compile(
    rf"[^{KANNADA_RANGE}\u0964 A-Za-z0-9.,!?;:'\"()\[\]%/\-]+"
)

# A Kannada letter/sign (not a digit, not a space).
_HAS_KANNADA = re.compile(r"[\u0C80-\u0CFF]")
_KANNADA_ONLY = re.compile(r"^[\u0C80-\u0CFF\u0964\s.,!?;:'\"()\[\]%/\-]+$")

_WHITESPACE = re.compile(r"\s+")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।])\s+|\n+")

MIN_CHARS = 3

#: Emotion words that literally name a class. Used by the shortcut-resistance
#: benchmark and available to the UI so it can *show* the shortcut instead of
#: pretending it does not exist. These are content words, not stopwords.
LABEL_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "anger": ("ಕೋಪ", "ಕೋಪಿಸಿಕೊಂಡ", "ಸಿಟ್ಟು"),
    "disgust": ("ಅಸಹ್ಯ", "ಜುಗುಪ್ಸೆ"),
    "fear": ("ಭಯ", "ಭೀತಿ", "ಆತಂಕ"),
    "happy": ("ಸಂತೋಷ", "ಸಂತಸ", "ಖುಷಿ", "ಹರ್ಷ"),
    "neutral": ("ತಟಸ್ಥ", "ಸಾಮಾನ್ಯ"),
    "sad": ("ದುಃಖ", "ನೋವು", "ವಿಷಾದ"),
}

ALL_LABEL_KEYWORDS: Tuple[str, ...] = tuple(
    word for words in LABEL_KEYWORDS.values() for word in words
)

#: Placeholder used when masking label words. Must itself be Kannada so the
#: masked text is still accepted by ``clean()``.
MASK_TOKEN = "\u0C95"  # ಕ


def normalize(text: object) -> str:
    """NFC-normalise, drop unsupported characters, and collapse whitespace."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = unicodedata.normalize("NFC", text)
    # Zero-width joiners are removed outright: replacing them with a space would
    # split a Kannada conjunct into two words.
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = _ALLOWED.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def has_kannada(text: object) -> bool:
    """True when the text contains at least one Kannada character."""
    return bool(_HAS_KANNADA.search(str(text or "")))


def clean(text: object, min_chars: int = MIN_CHARS) -> str:
    """
    Normalise *text* and return ``""`` when it is unusable.

    Unusable means: shorter than ``min_chars`` after cleaning, or containing no
    Kannada character at all. Returning ``""`` is the single signal every caller
    uses to decide "do not guess a label for this".
    """
    out = normalize(text)
    if len(out) < min_chars or not has_kannada(out):
        return ""
    return out


def clean_batch(texts: Iterable[object]) -> List[str]:
    """Vectorised :func:`clean`."""
    return [clean(t) for t in texts]


def is_valid(text: object) -> bool:
    """True when :func:`clean` would keep the text."""
    return bool(clean(text))


def reject_reason(text: object) -> str:
    """
    Machine-readable reason why ``clean(text)`` is empty.

    ``"empty"`` for blank input, ``"no_kannada_text"`` for text in another
    script (including the pandas artifact ``"nan"``), ``"too_short"`` otherwise.
    """
    normalised = normalize(text)
    if not normalised:
        return "empty"
    if not has_kannada(normalised):
        return "no_kannada_text"
    return "too_short"


def is_code_mixed(text: object) -> bool:
    """True when cleaned text mixes Kannada and Latin letters/signs."""
    normalised = normalize(text)
    return has_kannada(normalised) and bool(re.search(r"[A-Za-z]", normalised))


def split_sentences(text: object, min_chars: int = MIN_CHARS) -> List[str]:
    """Split cleaned text into sentences on Kannada danda and Western stops."""
    normalised = normalize(text)
    if not normalised:
        return []
    parts = [p.strip() for p in _SENTENCE_BOUNDARY.split(normalised) if p.strip()]
    sentences = [p for p in parts if has_kannada(p) and len(p) >= min_chars]
    return sentences or [normalised]


def word_tokens(text: object) -> List[str]:
    """Whitespace tokens of the normalised text."""
    return [tok for tok in normalize(text).split(" ") if tok]


def mask_label_words(text: str, mask: str = MASK_TOKEN) -> str:
    """Replace every emotion noun with a neutral Kannada placeholder."""
    masked = normalize(text)
    for word in ALL_LABEL_KEYWORDS:
        masked = masked.replace(word, mask)
    return masked


def keyword_predict(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Six-rule keyword baseline.

    Returns the label with the most emotion-word hits (``neutral`` on a tie with
    zero hits) and the raw hit counts. This is the baseline the ML model must
    beat, and it is reported next to the model metrics.
    """
    counts = {
        label: sum(normalize(text).count(word) for word in words)
        for label, words in LABEL_KEYWORDS.items()
    }
    best_label, best_count = "neutral", 0
    for label, count in counts.items():
        if count > best_count:
            best_label, best_count = label, count
    return best_label, counts


def contains_label_word(text: str) -> bool:
    """True when any emotion noun appears in the text."""
    return any(word in normalize(text) for word in ALL_LABEL_KEYWORDS)


def is_kannada_only(text: object) -> bool:
    """True when the normalised text has no Latin letters or ASCII digits."""
    return bool(_KANNADA_ONLY.match(normalize(text)))
