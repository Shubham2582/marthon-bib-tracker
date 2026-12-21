"""Bib string normalisation, validation and start-list matching.

OCR engines make predictable mistakes on bib fonts (O/0, I/1, S/5, B/8 ...).
The :class:`BibRules` object turns raw OCR strings into canonical bib
candidates and decides whether they are plausible for the current event:

1. normalise: upper-case, unify dashes, drop spaces/punctuation
2. generate variants that swap confusable characters *where the event pattern
   expects a digit / letter* (positional, not blind replacement)
3. validate against the event regex + length bounds
4. optionally snap to the registered start list with a confusion-aware
   edit distance, accepting only an unambiguous closest match
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from ..config import BibRulesConfig

# letter -> digit the OCR probably meant
TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0", "U": "0",
    "I": "1", "L": "1", "J": "1", "T": "1", "|": "1", "!": "1",
    "Z": "2", "S": "5", "$": "5", "B": "8", "G": "6", "b": "6",
    "A": "4", "q": "9", "g": "9", "?": "7",
}
# digit -> letter
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A"}

# letters that are far more often a misread digit than a real bib letter
_AMBIGUOUS_LETTERS = set("OQDUILJTZSBG")

# characters considered visually close; substitution among them costs less
_CONFUSABLE_PAIRS = {
    frozenset(p)
    for p in [
        ("0", "O"), ("0", "D"), ("0", "Q"), ("1", "I"), ("1", "L"), ("1", "7"),
        ("2", "Z"), ("5", "S"), ("8", "B"), ("6", "G"), ("3", "8"), ("6", "8"),
        ("9", "8"), ("0", "8"), ("5", "6"), ("4", "A"),
    ]
}

_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212_~"
_KEEP = re.compile(r"[^A-Z0-9\-]")


def normalize(raw: str) -> str:
    s = unicodedata.normalize("NFKC", raw or "").strip()
    for d in _DASHES:
        s = s.replace(d, "-")
    s = s.upper()
    s = _KEEP.sub("", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def char_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return 0.4 if frozenset((a, b)) in _CONFUSABLE_PAIRS else 1.0


def weighted_levenshtein(a: str, b: str, limit: float = 99.0) -> float:
    """Edit distance where confusable substitutions are cheap."""
    if a == b:
        return 0.0
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)] + [0.0] * len(b)
        row_min = cur[0]
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + char_cost(ca, cb))
            row_min = min(row_min, cur[j])
        if row_min > limit:
            return limit + 1
        prev = cur
    return prev[-1]


@dataclass(slots=True)
class BibCandidate:
    text: str
    penalty: float  # 0 = read as-is; grows with each correction applied
    matched_start_list: bool = False

    @property
    def factor(self) -> float:
        """Multiplicative confidence factor for this candidate."""
        return max(0.05, 1.0 - 0.15 * self.penalty)


class StartList:
    """Index of registered bibs for fast, confusion-aware lookup."""

    def __init__(self, bibs: Iterable[str]) -> None:
        self._set: set[str] = set()
        self._by_len: dict[int, list[str]] = {}
        for b in bibs:
            n = normalize(str(b))
            if n and n not in self._set:
                self._set.add(n)
                self._by_len.setdefault(len(n), []).append(n)

    def __len__(self) -> int:
        return len(self._set)

    def __contains__(self, bib: str) -> bool:
        return bib in self._set

    def closest(self, text: str, max_distance: float) -> tuple[str, float] | None:
        """Unique closest registered bib within ``max_distance`` or None."""
        if text in self._set:
            return text, 0.0
        if max_distance <= 0:
            return None
        best: list[tuple[float, str]] = []
        span = int(max_distance)  # length changes cost >= 1 each
        for L in range(len(text) - span, len(text) + span + 1):
            for cand in self._by_len.get(L, ()):
                d = weighted_levenshtein(text, cand, limit=max_distance)
                if d <= max_distance:
                    best.append((d, cand))
        if not best:
            return None
        best.sort()
        if len(best) > 1 and best[1][0] - best[0][0] < 0.3:
            return None  # ambiguous: refuse to guess between two runners
        return best[0][1], best[0][0]


class BibRules:
    def __init__(self, cfg: BibRulesConfig, start_list: StartList | None = None) -> None:
        self.cfg = cfg
        self.regex = re.compile(cfg.pattern)
        self.start_list = start_list if start_list and len(start_list) else None

    def is_valid(self, s: str) -> bool:
        if not (self.cfg.min_length <= len(s.replace("-", "")) <= self.cfg.max_length):
            return False
        n_letters = sum(c.isalpha() for c in s)
        if n_letters and not self.cfg.allow_letters:
            return False
        if self.cfg.require_digit_majority and n_letters > sum(c.isdigit() for c in s):
            return False
        return bool(self.regex.fullmatch(s))

    def _variants(self, s: str) -> list[tuple[str, float]]:
        """Plausible re-readings of ``s`` with their correction penalty.

        Penalty model: converting a character costs 0.25; *keeping* a letter
        that is a classic digit look-alike (O, I, L, S, Z, B, ...) costs 0.5,
        so "O123" prefers "0123" while genuine prefixes such as "A123" or
        "F-2045" are kept as read.
        """
        forms: set[str] = {s}
        forms.add("".join(TO_DIGIT.get(c, c) for c in s))  # all-digit reading
        m = re.match(r"^([A-Z0-9]{1,2}?)(-?)(.+)$", s)
        if m and self.cfg.allow_letters:  # letter prefix + digits
            pre, dash, rest = m.groups()
            forms.add("".join(TO_LETTER.get(c, c) for c in pre) + dash + "".join(TO_DIGIT.get(c, c) for c in rest))
        if len(s) <= 10:  # single swaps
            for i, c in enumerate(s):
                for a in {TO_DIGIT.get(c), TO_LETTER.get(c)} - {None, c}:
                    forms.add(s[:i] + a + s[i + 1:])
        out: dict[str, float] = {}
        for v in forms:
            pen = sum(0.25 if a != b else (0.5 if b in _AMBIGUOUS_LETTERS else 0.0) for a, b in zip(s, v))
            out[v] = min(out.get(v, 99.0), pen)
            if "-" in v:
                nd = v.replace("-", "")
                out[nd] = min(out.get(nd, 99.0), pen + 0.2)
        return list(out.items())

    def candidates(self, raw: str) -> list[BibCandidate]:
        """Valid bib candidates for a raw OCR string, best first."""
        s = normalize(raw)
        if not s:
            return []
        if self.cfg.strip_leading_zeros:
            s = re.sub(r"^0+(?=\d)", "", s)
        res: dict[str, BibCandidate] = {}
        # a word with no printed digit is sponsor/name text unless the start list says otherwise
        wordlike = len(s) > 2 and not any(c.isdigit() for c in s)
        max_conv = max(1, (len(s) + 1) // 2)
        for v, pen in self._variants(s):
            if not self.is_valid(v):
                continue
            if sum(1 for a, b in zip(s, v) if a != b) > max_conv:
                continue
            # turning a printed digit into a letter is only believable when it
            # lands on a registered bib (e.g. "8907" -> "B907")
            needs_list = wordlike or any(a.isdigit() and b.isalpha() for a, b in zip(s, v))
            if needs_list:
                if self.start_list is None or v not in self.start_list:
                    continue
                if wordlike:
                    pen += 0.5
            if self.start_list is not None:
                hit = self.start_list.closest(v, self.cfg.start_list_max_distance)
                if hit is not None:
                    bib, dist = hit
                    c = BibCandidate(bib, pen + dist, True)
                    if bib not in res or res[bib].penalty > c.penalty:
                        res[bib] = c
                    continue
                if self.cfg.start_list_only:
                    continue
            c = BibCandidate(v, pen, False)
            if v not in res or res[v].penalty > c.penalty:
                res[v] = c
        return sorted(res.values(), key=lambda c: (not c.matched_start_list, c.penalty))

    def best(self, raw: str) -> BibCandidate | None:
        c = self.candidates(raw)
        return c[0] if c else None


def split_tokens(text: str) -> list[str]:
    """Split an OCR line into plausible bib tokens ("BIB 1234 RUN" -> ...)."""
    s = unicodedata.normalize("NFKC", text or "").upper()
    for d in _DASHES:
        s = s.replace(d, "-")
    parts = [p for p in re.split(r"[^A-Z0-9\-]+", s) if p]
    out = list(parts)
    # also consider adjacent token joins ("12 34" printed with a gap)
    for a, b in itertools.pairwise(parts):
        out.append(a + b)
    whole = normalize(s)
    if whole and whole not in out:
        out.append(whole)
    return out
