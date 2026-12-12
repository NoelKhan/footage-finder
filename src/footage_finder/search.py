"""Hybrid shot search: FTS5 BM25 and embedding cosine, merged by reciprocal rank fusion.

RRF (from local-repo-assistant's ranker) needs no score calibration between the two lists.
Vectors are compared brute force with numpy: a few hundred thousand shots fit in memory, so
sqlite-vec is left for v2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .store import Shot, Store

MODES = ("hybrid", "bm25", "embed")
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have in into is it its of on or that the their this to was
    with shot shots footage clip clips show me find some any""".split()
)


def fts_query(text: str) -> str:
    """Any-term FTS5 query; every term quoted so user punctuation can't break the syntax."""
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]
    seen: List[str] = []
    for w in words:
        if w not in seen:
            seen.append(w)
    return " OR ".join('"%s"' % w.replace('"', "") for w in seen)


def fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    fused: Dict[int, float] = {}
    for ranking in rankings:
        for pos, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Hit:
    shot: Shot
    score: float
    bm25_rank: Optional[int] = None
    embed_rank: Optional[int] = None


class Searcher:
    def __init__(self, store: Store, embedder=None):
        self.store = store
        self.embedder = embedder
        self._matrix: Optional[Tuple[List[int], np.ndarray]] = None

    def _vectors(self):
        if self._matrix is None:
            name = self.embedder.name if self.embedder else None
            vecs = self.store.vectors(name) if name else {}
            ids = sorted(vecs)
            if ids:
                m = np.array([vecs[i] for i in ids], np.float32)
                m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
            else:
                m = np.zeros((0, 0), np.float32)
            self._matrix = (ids, m)
        return self._matrix

    def can_embed(self) -> bool:
        return self.embedder is not None and len(self._vectors()[0]) > 0

    def bm25_ids(self, query: str, depth: int) -> List[int]:
        return [sid for sid, _ in self.store.bm25(fts_query(query), depth)]

    def embed_ids(self, query: str, depth: int) -> List[int]:
        ids, m = self._vectors()
        if not ids:
            return []
        q = np.asarray(self.embedder.embed([query], "query")[0], np.float32)
        q /= np.linalg.norm(q) + 1e-9
        sims = m @ q
        order = np.argsort(-sims, kind="stable")[:depth]
        return [ids[i] for i in order]

    def search(self, query: str, k: int = 10, mode: str = "hybrid", depth: int = 50) -> List[Hit]:
        if mode not in MODES:
            raise ValueError("mode must be one of %s" % ", ".join(MODES))
        if mode != "bm25" and not self.can_embed():
            if mode == "embed":
                raise ValueError("no embeddings in this index for %s" % (self.embedder.name if self.embedder else "-"))
            mode = "bm25"
        lex = self.bm25_ids(query, depth) if mode in ("bm25", "hybrid") else []
        sem = self.embed_ids(query, depth) if mode in ("embed", "hybrid") else []
        if mode == "bm25":
            ranked = [(sid, 1.0 / (i + 1)) for i, sid in enumerate(lex)]
        elif mode == "embed":
            ranked = [(sid, 1.0 / (i + 1)) for i, sid in enumerate(sem)]
        else:
            ranked = fuse([lex, sem])
        ranked = ranked[:k]
        shots = self.store.shots([sid for sid, _ in ranked])
        lex_pos = {sid: i + 1 for i, sid in enumerate(lex)}
        sem_pos = {sid: i + 1 for i, sid in enumerate(sem)}
        by_id = {s.id: s for s in shots}
        return [
            Hit(by_id[sid], round(score, 5), lex_pos.get(sid), sem_pos.get(sid))
            for sid, score in ranked
            if sid in by_id
        ]
