"""
common/task_queue.py — Async task queue for inter-agent work dispatch.

Agents publish tasks (e.g. "evaluate signal", "fetch whale data",
"compute probability") and consumers process them asynchronously.
Built on asyncio.Queue with priority support.

Part of AlphaMachine V2 infrastructure.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Optional

log = logging.getLogger("task_queue")


class Priority(IntEnum):
    """Task priority levels (lower number = higher priority)."""
    CRITICAL = 0   # Risk events, kill switch, circuit breakers
    HIGH = 1       # Trade execution, position management
    NORMAL = 2     # Signal evaluation, data processing
    LOW = 3        # Learning, analytics, reporting
    BACKGROUND = 4 # Housekeeping, cache refresh


@dataclass(order=True)
class Task:
    """A unit of work dispatched between agents."""
    priority: int
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12], compare=False)
    task_type: str = field(default="", compare=False)
    payload: dict = field(default_factory=dict, compare=False)
    source_agent: str = field(default="", compare=False)
    target_agent: str = field(default="", compare=False)
    created_at: float = field(default_factory=time.time, compare=False)
    timeout_s: float = field(default=30.0, compare=False)


class TaskQueue:
    """Priority-based async task queue for agent communication.

    Usage:
        q = TaskQueue()
        await q.put(Task(priority=Priority.NORMAL, task_type="evaluate_signal", payload={...}))
        task = await q.get()
    """

    def __init__(self, maxsize: int = 1000):
        self._queue: asyncio.PriorityQueue[Task] = asyncio.PriorityQueue(maxsize=maxsize)
        self._handlers: dict[str, Callable] = {}
        self._stats = {"enqueued": 0, "processed": 0, "errors": 0}

    async def put(self, task: Task) -> None:
        """Enqueue a task."""
        await self._queue.put(task)
        self._stats["enqueued"] += 1

    async def get(self) -> Task:
        """Dequeue highest-priority task."""
        return await self._queue.get()

    def register_handler(self, task_type: str, handler: Callable) -> None:
        """Register a handler function for a task type."""
        self._handlers[task_type] = handler

    async def process_one(self) -> Optional[Any]:
        """Get and process one task using registered handlers."""
        task = await self.get()
        handler = self._handlers.get(task.task_type)
        if handler is None:
            log.warning(f"No handler for task type: {task.task_type}")
            return None
        try:
            result = await handler(task)
            self._stats["processed"] += 1
            return result
        except Exception:
            self._stats["errors"] += 1
            log.exception(f"Error processing task {task.task_id} ({task.task_type})")
            return None

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    def stats(self) -> dict:
        return dict(self._stats)
