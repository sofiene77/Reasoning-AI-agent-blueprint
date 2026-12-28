"""Reference ``Checkpointer`` adapters. Replace with Postgres/Redis for cross-process durability."""

from __future__ import annotations

import asyncio

from reasoning_agent.schemas import Checkpoint


class InMemoryCheckpointer:
    """Atomic, deep-copying in-process checkpointer (single-process durability only)."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._items: dict[str, Checkpoint] = {}

    async def load(self, run_id: str) -> Checkpoint | None:
        async with self._lock:
            checkpoint = self._items.get(run_id)
            return checkpoint.model_copy(deep=True) if checkpoint is not None else None

    async def save(self, checkpoint: Checkpoint) -> None:
        snapshot = checkpoint.model_copy(deep=True)
        async with self._lock:
            self._items[checkpoint.run_id] = snapshot
