"""Temporal bib consensus for one tracked runner.

A single frame read is never trusted blindly. Reads are accumulated with
evidence weights (OCR score x detection score x image quality x start-list
match) and the bib is *confirmed* only when the leading candidate has enough
votes, enough total weight and a clear majority. Once confirmed the decision
is sticky: a challenger must clearly dominate to replace it, which prevents
flicker when a neighbour's bib is briefly misassociated.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..config import VotingConfig
from .types import BibRead


@dataclass
class BibConsensus:
    cfg: VotingConfig
    weights: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    best_score: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    n_reads: int = 0
    n_unreadable: int = 0
    locked: str | None = None

    def add(self, read: BibRead) -> None:
        if self.n_reads >= self.cfg.max_reads_per_track:
            return
        self.n_reads += 1
        if not read.text:
            self.n_unreadable += 1
            return
        self.weights[read.text] += read.weight
        self.counts[read.text] += 1
        self.best_score[read.text] = max(self.best_score[read.text], read.ocr_score)
        self._update_lock()

    @property
    def total_weight(self) -> float:
        return float(sum(self.weights.values()))

    def leader(self) -> tuple[str | None, float]:
        if not self.weights:
            return None, 0.0
        text = max(self.weights, key=lambda k: (self.weights[k], self.counts[k]))
        total = self.total_weight
        return text, (self.weights[text] / total if total > 0 else 0.0)

    def _qualifies(self, text: str, share: float) -> bool:
        c = self.cfg
        if self.counts[text] >= c.min_votes and self.weights[text] >= c.min_weight and share >= c.min_margin:
            return True
        # one very clean read (e.g. close-up photo) is enough when uncontested
        return len(self.weights) == 1 and self.best_score[text] >= c.single_read_confirm_score

    def _update_lock(self) -> None:
        text, share = self.leader()
        if text is None:
            return
        if self.locked is None:
            if self._qualifies(text, share):
                self.locked = text
        elif text != self.locked:
            # replace only on clear domination
            if self.weights[text] > 2.0 * self.weights[self.locked] and share >= 0.75 and self._qualifies(text, share):
                self.locked = text

    @property
    def confirmed(self) -> bool:
        return self.locked is not None

    def result(self) -> tuple[str | None, float, bool]:
        """(bib, confidence 0..1, confirmed)."""
        if self.locked is not None:
            total = self.total_weight
            share = self.weights[self.locked] / total if total else 0.0
            # confidence blends majority share with amount of evidence
            evidence = min(1.0, self.weights[self.locked] / max(self.cfg.min_weight * 2, 1e-6))
            return self.locked, round(0.6 * share + 0.4 * evidence, 4), True
        text, share = self.leader()
        if text is None:
            return None, 0.0, False
        evidence = min(1.0, self.weights[text] / max(self.cfg.min_weight * 2, 1e-6))
        return text, round(0.5 * (0.6 * share + 0.4 * evidence), 4), False

    def top(self, n: int = 5) -> list[dict]:
        total = self.total_weight or 1.0
        items = sorted(self.weights.items(), key=lambda kv: -kv[1])[:n]
        return [{"bib": k, "weight": round(v, 3), "share": round(v / total, 3), "count": self.counts[k]} for k, v in items]
