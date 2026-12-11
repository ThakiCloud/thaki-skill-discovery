"""Pure-Python Okapi BM25 with a language-agnostic tokenizer.

Word tokens come from ``\\w+``. Runs of Hangul / CJK characters additionally emit
character bigrams, so Korean particles attached to a noun ("메모리를", "메모리는") still
share terms with the bare noun. No stemming, no stop words.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

_WORD = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[ᄀ-ᇿ぀-ヿ㄰-㆏㐀-鿿가-힯]+")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    tokens = _WORD.findall(text)
    for run in _CJK.findall(text):
        if len(run) > 1:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tfs: list[Counter[str]] = []
        self._lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl = 0.0

    def fit(self, docs: Iterable[str]) -> BM25:
        self._tfs = [Counter(tokenize(d)) for d in docs]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._df = Counter()
        for tf in self._tfs:
            self._df.update(tf.keys())
        n = len(self._tfs)
        self._avgdl = (sum(self._lens) / n) if n else 0.0
        return self

    def __len__(self) -> int:
        return len(self._tfs)

    def scores(self, query: str, subset: Sequence[int] | None = None) -> list[float]:
        """BM25 score of ``query`` against each document (or only ``subset`` indices)."""
        n = len(self._tfs)
        idx = range(n) if subset is None else subset
        q_terms = set(tokenize(query))
        if not n or not q_terms:
            return [0.0 for _ in idx]
        idf = {t: math.log(1.0 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5)) for t in q_terms}
        out: list[float] = []
        avgdl = self._avgdl or 1.0
        for i in idx:
            tf = self._tfs[i]
            norm = self.k1 * (1.0 - self.b + self.b * self._lens[i] / avgdl)
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f:
                    s += idf[t] * f * (self.k1 + 1.0) / (f + norm)
            out.append(s)
        return out
