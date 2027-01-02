"""
Event subscriptions — decoupled, process-local reactivity to engine events.

This is the pub/sub mechanism behind `Engine.subscribe()` / `Agent.on()`
(issue #8's motivating example: `on(approval pause) -> send_slack_message()`).

Two design constraints worth stating explicitly:

1. **Subscriptions are reactivity hooks, not durable state.** The event log
   and the CheckpointStore remain the only sources of truth. A handler that
   crashes must never corrupt a run, which is why handler exceptions are
   isolated (logged, never re-raised into the engine loop).

2. **No fire-and-forget tasks.** Async handlers are scheduled as tracked
   tasks (strong references, so the GC cannot collect them mid-flight — the
   exact bug class filed as #26 for the telemetry hook) and the engine
   drains them before returning control at every natural boundary: run
   completion, approval/input pause, expiry, approve, and provide_input.
   A handler is therefore guaranteed to have finished by the time the call
   that produced its event returns — "the Slack message was sent" is a real
   postcondition, not a hope.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Literal, Union

from .types import Event, EventType

logger = logging.getLogger("kestrion.subscriptions")

# A handler receives the event that matched its subscription. Sync handlers
# run inline in the event loop (they must be fast); async handlers run as
# tracked tasks drained by the engine before it returns control.
EventHandler = Callable[[Event], Any]

# What a subscriber can register interest in: a specific event type, or
# "*" for every event the engine appends. Since EventType is a str-Enum,
# plain strings equal to an event type's value (e.g. "tool_call_started")
# match that type.
EventFilter = Union[EventType, Literal["*"], str]

WILDCARD = "*"

Unsubscribe = Callable[[], None]


class SubscriberRegistry:
    """
    Ordered registry of event-type -> handler subscriptions.

    Kept separate from the Engine so the matching semantics are unit-testable
    in isolation and so `Engine` stays focused on the run loop. The engine
    owns one instance for its lifetime; subscriptions are process-local by
    design (a resumed run in a new process re-registers its own handlers).
    """

    def __init__(self) -> None:
        # Keyed by the string form of the event type (or "*"); insertion-
        # ordered lists keep delivery deterministic for tests and debugging.
        self._handlers: dict[str, list[EventHandler]] = {}

    @staticmethod
    def _key(event_filter: EventFilter) -> str:
        if isinstance(event_filter, EventType):
            return event_filter.value
        return str(event_filter)

    def subscribe(self, event_filter: EventFilter, handler: EventHandler) -> Unsubscribe:
        """
        Register ``handler`` for events matching ``event_filter``.

        Returns an idempotent unsubscribe callable, so callers can wire
        one-shot or short-lived handlers without leaking registry entries:

            stop = engine.subscribe(EventType.RUN_COMPLETED, notify)
            ...
            stop()
        """
        key = self._key(event_filter)
        self._handlers.setdefault(key, []).append(handler)

        def _unsubscribe() -> None:
            handlers = self._handlers.get(key)
            if handlers is None:
                return
            try:
                handlers.remove(handler)
            except ValueError:
                pass  # already unsubscribed — idempotent by contract
            if not handlers:
                self._handlers.pop(key, None)

        return _unsubscribe

    def handlers_for(self, event: Event) -> list[EventHandler]:
        """
        Handlers matching this event, in subscription order: exact-type
        matches first, then wildcard subscribers.
        """
        exact = self._handlers.get(event.type.value, [])
        wildcard = self._handlers.get(WILDCARD, [])
        return [*exact, *wildcard]

    def __len__(self) -> int:
        return sum(len(handlers) for handlers in self._handlers.values())


def is_async_handler(handler: EventHandler) -> bool:
    """
    True if ``handler`` should be scheduled as a task rather than called
    inline. Coroutine functions and any callable returning an awaitable
    (e.g. a bound ``WebhookForwarder.__call__``) both qualify.
    """
    if asyncio.iscoroutinefunction(handler):
        return True
    call = getattr(handler, "__call__", None)
    return asyncio.iscoroutinefunction(call)
