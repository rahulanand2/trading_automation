"""
common/result_bus.py — Pub/sub event bus for inter-agent result broadcasting.

Agents publish results (e.g. "signal scored", "whale detected",
"regime changed") and any interested agent can subscribe to topics.
Decouples producers from consumers.

Part of AlphaMachine V2 infrastructure.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

log = logging.getLogger("result_bus")


@dataclass
class Event:
    """An event published on the result bus."""
    topic: str
    payload: dict
    source_agent: str = ""
    timestamp: float = field(default_factory=time.time)


# Type alias for subscriber callbacks
Subscriber = Callable[[Event], Coroutine[Any, Any, None]]


class ResultBus:
    """Async pub/sub event bus for agent-to-agent communication.

    Usage:
        bus = ResultBus()

        async def on_signal(event: Event):
            print(event.payload)

        bus.subscribe("signal.scored", on_signal)
        await bus.publish(Event(topic="signal.scored", payload={"pair": "BTC-USD", "score": 0.85}))
    """

    def __init__(self, history_size: int = 500):
        self._subscribers: dict[str, list[Subscriber]] = defaultdict(list)
        self._history: list[Event] = []
        self._history_size = history_size
        self._stats = {"published": 0, "delivered": 0, "errors": 0}

    def subscribe(self, topic: str, callback: Subscriber) -> None:
        """Subscribe to a topic. Supports wildcard prefix matching with '*'."""
        self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Subscriber) -> None:
        """Remove a subscription."""
        if topic in self._subscribers:
            self._subscribers[topic] = [
                cb for cb in self._subscribers[topic] if cb is not callback
            ]

    async def publish(self, event: Event) -> int:
        """Publish an event to all matching subscribers. Returns delivery count."""
        self._stats["published"] += 1
        self._history.append(event)
        if len(self._history) > self._history_size:
            self._history = self._history[-self._history_size:]

        delivered = 0
        for topic, subs in self._subscribers.items():
            if topic == event.topic or (topic.endswith("*") and event.topic.startswith(topic[:-1])):
                for cb in subs:
                    try:
                        await cb(event)
                        delivered += 1
                    except Exception:
                        self._stats["errors"] += 1
                        log.exception(f"Subscriber error on topic={event.topic}")

        self._stats["delivered"] += delivered
        return delivered

    def recent(self, topic: str = "", limit: int = 50) -> list[Event]:
        """Get recent events, optionally filtered by topic."""
        events = self._history if not topic else [
            e for e in self._history if e.topic == topic
        ]
        return events[-limit:]

    @property
    def stats(self) -> dict:
        return dict(self._stats)
