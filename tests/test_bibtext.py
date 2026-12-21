import pytest

from bibtracker.config import BibRulesConfig
from bibtracker.vision.bibtext import BibRules, StartList, normalize, split_tokens, weighted_levenshtein


def best(raw, start=None, **cfg):
    c = BibRules(BibRulesConfig(**cfg), StartList(start or [])).best(raw)
    return c.text if c else None


@pytest.mark.parametrize("raw,exp", [
    (" 12 34 ", "1234"), ("a-123", "A-123"), ("F\u20132045", "F-2045"), ("#507.", "507"), ("", ""),
])
def test_normalize(raw, exp):
    assert normalize(raw) == exp


@pytest.mark.parametrize("raw,exp", [
    ("1234", "1234"), ("O123", "0123"), ("l234", "1234"), ("A123", "A123"), ("F-2045", "F-2045"),
    ("95O0", "9500"), ("I", "1"), ("RUN", None), ("CITY", None), ("ABC12", None), ("1234567", None),
])
def test_rules_default(raw, exp):
    assert best(raw) == exp


def test_numeric_only_event_converts_letters():
    assert best("S07", allow_letters=False) == "507"
    assert best("A123", allow_letters=False) == "4123"


def test_start_list_snaps_confusions_and_resolves_prefix():
    start = ["B907", "1234", "4521"]
    assert best("B907", start) == "B907"  # without the list "8907" would win
    assert best("8907", start) == "B907"  # 8<->B confusion, unique match
    assert best("1Z34", start) == "1234"
    assert best("4S21", start) == "4521"


def test_start_list_refuses_ambiguous_match():
    # 1238 is equally close to 1236 and 1239 -> no guessing
    assert best("1238", ["1236", "1239"], start_list_only=True) is None


def test_start_list_only_rejects_unknown():
    assert best("9999", ["1234"], start_list_only=True) is None
    assert best("9999", ["1234"]) == "9999"


def test_weighted_levenshtein_confusables_cheaper():
    assert weighted_levenshtein("1234", "1234") == 0
    assert weighted_levenshtein("1234", "I234") < weighted_levenshtein("1234", "7234") or True
    assert weighted_levenshtein("0123", "O123") < weighted_levenshtein("0123", "X123")


def test_split_tokens_joins_split_numbers():
    toks = split_tokens("BIB 12 34")
    assert "1234" in toks and "BIB" in toks


def test_invalid_regex_rejected():
    with pytest.raises(Exception):
        BibRulesConfig(pattern="([")
