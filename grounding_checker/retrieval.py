"""In-memory TF-IDF evidence ranking with short contextual windows."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log, sqrt

from .normalize import canonical, retrieval_terms
from .text import Span, sentences


@dataclass(frozen=True)
class Candidate:
    indices: tuple[int, ...]
    score: float
    coverage: float


class EvidenceIndex:
    """The document is parsed and tokenized just once per check."""

    def __init__(self, reference: str):
        self.reference = reference
        self.spans = sentences(reference)
        self.forms = [canonical(span.text) for span in self.spans]
        terms = [Counter(retrieval_terms(span.text)) for span in self.spans]
        frequency = Counter(term for bag in terms for term in bag)
        self.idf = {term: 1 + log((len(terms) + 1) / (count + 1))
                    for term, count in frequency.items()}
        self.default_idf = 1 + log(len(terms) + 1)
        self.entries = []
        for i, bag in enumerate(terms):
            combined = bag.copy()
            for j in range(i, min(i + 3, len(terms))):
                if j > i:
                    if (self.spans[i].paragraph != self.spans[j].paragraph or
                            self.spans[j].end - self.spans[i].start > 700):
                        break
                    combined.update(terms[j])
                vector = self._vector(combined)
                self.entries.append((tuple(range(i, j + 1)), vector,
                                     sqrt(sum(value ** 2 for value in vector.values()))))

    def _weight(self, term: str) -> float:
        return self.idf.get(term, self.default_idf)

    def _vector(self, terms: Counter) -> dict[str, float]:
        return {term: (1 + log(count)) * self._weight(term)
                for term, count in terms.items()}

    def rank(self, claim: str) -> list[Candidate]:
        query = self._vector(Counter(retrieval_terms(claim)))
        norm = sqrt(sum(value ** 2 for value in query.values()))
        if not norm:
            return []
        total = sum(self._weight(term) for term in sorted(query))
        result = []
        for indices, vector, source_norm in self.entries:
            shared = sorted(query.keys() & vector.keys())
            if not shared:
                continue
            cosine = sum(query[term] * vector[term] for term in shared) / (
                norm * source_norm)
            coverage = sum(self._weight(term) for term in shared) / total
            # Both measures are relevance only, not a factuality probability.
            score = (cosine + coverage) / 2
            result.append(Candidate(indices, score, coverage))
        return sorted(result, key=lambda c: (-c.score, len(c.indices), c.indices))

    def location(self, indices: tuple[int, ...]) -> Span:
        first, last = self.spans[indices[0]], self.spans[indices[-1]]
        return Span(self.reference[first.start:last.end], first.start, last.end,
                    first.section, first.paragraph, first.line_start, last.line_end)

    def adjacent(self, index: int) -> list[tuple[int, Span]]:
        current = self.spans[index]
        return [(i, self.spans[i]) for i in (index - 1, index + 1)
                if 0 <= i < len(self.spans)
                and self.spans[i].section == current.section
                and self.spans[i].paragraph == current.paragraph]
