"""Minimal deterministic ``MemoryStore`` reference and shared lexical ranking."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence

from reasoning_agent.schemas import MemoryItem, MemoryKind, MemoryMatch

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class InMemoryMemoryStore:
    """Lexical Jaccard retrieval reference; vector/BM25 adapters swap behind ``MemoryStore``."""

    def __init__(self, items: Sequence[MemoryItem] = ()) -> None:
        self._lock = asyncio.Lock()
        self._items = {item.id: item.model_copy(deep=True) for item in items}

    async def search(
        self,
        query: str,
        *,
        limit: int,
        kinds: frozenset[MemoryKind] | None = None,
    ) -> list[MemoryMatch]:
        if limit <= 0:
            return []
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        async with self._lock:
            candidates = list(self._items.values())

        matches: list[MemoryMatch] = []
        for item in candidates:
            if kinds is not None and item.kind not in kinds:
                continue
            doc_tokens = _tokens(item.content)
            union = query_tokens | doc_tokens
            if not union:
                continue
            score = len(query_tokens & doc_tokens) / len(union)
            if score > 0:
                matches.append(MemoryMatch(item=item, score=round(score, 6)))
        matches.sort(key=lambda match: (-match.score, match.item.id))
        return matches[:limit]

    async def put(self, items: Sequence[MemoryItem]) -> None:
        snapshots = [item.model_copy(deep=True) for item in items]
        async with self._lock:
            for item in snapshots:
                self._items[item.id] = item
