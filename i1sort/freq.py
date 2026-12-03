"""Word frequency for prioritising new words.

* Global: the word's rank (DictDB.word_rank): per [frequency] dictionary its best
  spelling with the reading i1sort_target shows, then the [frequency] mean over the
  dictionaries. Lower rank = more common. The frequency field shows the same number.
* In-deck: in how many of the deck's sentences the word is counted.

priority(word) = w_global * g + w_deck * d, both in [0, 1]:
  g = 1 - log10(rank) / log10(rank_floor)   (rank 1 → 1, rank >= rank_floor → 0, no data → 0)
  d = log(1 + count) / log(1 + max_count_in_deck)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from .dictdb import DictDB
from .parse.base import Word


class WordPriority:
    def __init__(self, db: DictDB, deck_counts: Counter, w_global: float = 1.0, w_deck: float = 1.0,
                 rank_floor: float = 100_000):
        self.db = db
        self.deck_counts = deck_counts
        self.w_global = w_global
        self.w_deck = w_deck
        self.rank_floor = rank_floor
        self.max_count = max(deck_counts.values(), default=1)

    def global_rank(self, w: Word, reading: str = "") -> float | None:
        """``w``'s rank read ``reading`` (the reading i1sort_target shows); None if unranked."""
        if w.seq is None or not w.key.startswith("j"):
            return None
        return self.db.word_rank(w.seq, reading, self.db.mean)

    def g(self, r: float | None) -> float:
        if r is None or r <= 0:
            return 0.0
        return max(0.0, 1.0 - math.log10(max(r, 1.0)) / math.log10(self.rank_floor))

    def d(self, key: str) -> float:
        c = self.deck_counts.get(key, 0)
        return math.log1p(c) / math.log1p(self.max_count) if self.max_count > 0 else 0.0

    def priority(self, w: Word, reading: str = "") -> float:
        return self.w_global * self.g(self.global_rank(w, reading)) + self.w_deck * self.d(w.key)

    def formula(self) -> str:
        if self.w_deck == 0:
            return f"priority = {self.w_global:g} × (1 − log10(rank) / log10({self.rank_floor:g}))"
        return (f"priority = {self.w_global:g} × (1 − log10(rank) / log10({self.rank_floor:g}))"
                f" + {self.w_deck:g} × ln(1 + deck count) / ln(1 + {self.max_count})")


def deck_counts(word_keys_per_sentence: Iterable[Iterable[str]]) -> Counter:
    """Number of sentences each word is counted in (duplicates within a sentence count once)."""
    c: Counter = Counter()
    for keys in word_keys_per_sentence:
        c.update(set(keys))
    return c
