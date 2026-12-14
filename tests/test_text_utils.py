"""Shared cleaning behaviour — one definition for training and inference."""

from agents import text_utils


def test_rejects_empty_and_non_kannada():
    assert text_utils.clean("") == ""
    assert text_utils.clean(None) == ""
    assert text_utils.clean("nan") == ""
    assert text_utils.clean("hello this is english text") == ""
    assert text_utils.clean("I am very happy today") == ""
    assert text_utils.reject_reason("hello") == "no_kannada_text"
    assert text_utils.reject_reason("") == "empty"


def test_too_short_is_rejected_and_boundary_kept():
    assert text_utils.clean("ಅ") == ""
    assert text_utils.clean("ಸುಖ") != ""


def test_kannada_passes_through_nfc():
    text = "ನಾನು ಇಂದು ತುಂಬಾ ಸಂತೋಷವಾಗಿದ್ದೇನೆ"
    assert text_utils.clean(text) == text


def test_nfd_is_normalised_to_nfc():
    import unicodedata

    nfd = unicodedata.normalize("NFD", "ಸಂತೋಷ")
    cleaned = text_utils.clean(nfd)
    assert cleaned == unicodedata.normalize("NFC", cleaned)


def test_latin_and_digits_survive_for_code_mixing():
    cleaned = text_utils.clean("ಇವತ್ತು exam ತುಂಬಾ ಚೆನ್ನಾಗಿ ಹೋಯ್ತು 2024")
    assert "exam" in cleaned
    assert "2024" in cleaned
    assert text_utils.is_code_mixed(cleaned)


def test_zero_width_characters_removed():
    assert text_utils.clean("ಸಂತ\u200cೋಷ") == "ಸಂತೋಷ"


def test_whitespace_collapsed():
    assert text_utils.clean("  ನಾನು   ಇಂದು  ") == "ನಾನು ಇಂದು"


def test_mask_and_keyword_baseline():
    masked = text_utils.mask_label_words("ನನಗೆ ತುಂಬಾ ಕೋಪ ಬರುತ್ತಿದೆ")
    assert "ಕೋಪ" not in masked
    label, counts = text_utils.keyword_predict("ನನಗೆ ತುಂಬಾ ಕೋಪ ಬರುತ್ತಿದೆ")
    assert label == "anger"
    assert counts["anger"] == 1


def test_sentence_split():
    sentences = text_utils.split_sentences("ನಾನು ಸಂತೋಷ. ನನಗೆ ದುಃಖ! ಏನು?")
    assert len(sentences) == 3
