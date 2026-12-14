"""The benchmark must actually perturb the text, or it reports meaningless numbers."""

from agents import text_utils
from scripts.robustness_eval import ROTATION, WORD_TO_LABEL, negate_label_words, swap_label_words


def test_rotation_maps_every_class_to_a_different_class():
    assert set(ROTATION) == set(text_utils.LABEL_KEYWORDS)
    for label, target in ROTATION.items():
        assert target != label
        assert target in text_utils.LABEL_KEYWORDS


def test_swap_replaces_the_emotion_noun_with_another_class():
    text = "ನನಗೆ ತುಂಬಾ ಕೋಪ ಬರುತ್ತಿದೆ"
    swapped = swap_label_words(text)
    assert "ಕೋಪ" not in swapped
    assert swapped != text
    # The replacement must be a real emotion noun of the rotated class.
    replacement = next(token for token in swapped.split() if token in WORD_TO_LABEL)
    assert WORD_TO_LABEL[replacement] == ROTATION["anger"]


def test_negation_appends_ಇಲ್ಲ_after_the_emotion_noun():
    text = "ನನಗೆ ತುಂಬಾ ಕೋಪ ಬರುತ್ತಿದೆ"
    negated = negate_label_words(text)
    assert "ಕೋಪ ಇಲ್ಲ" in negated
    assert negated.count("ಇಲ್ಲ") == 1


def test_masking_removes_every_label_keyword():
    text = "ಸಂತೋಷ ಮತ್ತು ದುಃಖ ಎರಡೂ ಇದೆ"
    masked = text_utils.mask_label_words(text)
    for word in text_utils.ALL_LABEL_KEYWORDS:
        assert word not in masked
    assert text_utils.has_kannada(masked)
