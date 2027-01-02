"""
HTTP webhook delivery for engine events — the "webhooks" half of issue #8.

``WebhookForwarder`` is an async subscriber handler that POSTs each event
as a JSON body, usable directly with ``Engine.subscribe``::

    from kestrion.core.types import EventType
    from kestrion.webhooks import WebhookForwarder

    engine.subscribe("*", WebhookForwarder("https://example.com/hooks/kestrion"))
    engine.subscribe(
        EventType.HUMAN_INTERVENTION,
        WebhookForwarder("https://hooks.slack.com/services/..."),
    )

Deliberate scope limits, stated up front (honest, not aspirational):

- **No retry, no dead-letter queue.** A failed POST raises inside the
  handler task; the engine logs the failure and keeps the run healthy.
  For production-grade guaranteed delivery, point the webhook at a queue
  (SQS, Kafka, a Slack Events gateway) rather than an end system.
- **Stdlib only** (urllib in a worker thread via ``asyncio.to_thread``) —
  Kestrion has zero hard dependencies and the webhook path must not
  quietly grow one. If you already run httpx for the Ollama provider,
  swapping the transport is a private change inside ``_post``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
from datetime import datetime
from enum import Enum
from typing import Any

from .core.subscriptions import EventFilter
from .core.types import Event

logger = logging.getLogger("kestrion.webhooks")

DEFAULT_TIMEOUT_SECONDS = 5.0


def _jsonable(obj: Any) -> Any:
    """
    Best-effort JSON-safe conversion for event payloads, which are typed
    ``dict[str, Any]`` and can carry datetimes, enums, or objects with a
    ``model_dump``/``dict`` method from tool results. Anything unknown
    degrades to its string form rather than failing the whole delivery.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return _jsonable(obj.model_dump())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _jsonable(obj.to_dict())
    return str(obj)


class WebhookForwarder:
    """
    Async callable that POSTs each received event as JSON to a fixed URL.

    Instances hold no per-event state, so one forwarder can serve many
    subscriptions and engines. Non-2xx responses raise (``urllib``
    treats them as ``HTTPError``) and the engine's drain isolates the
    failure — the run itself is never at risk from a misconfigured
    endpoint.
    """

    def __init__(
        self,
        url: str,
        event_types: EventFilter = "*",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.url = url
        self.event_types = event_types
        self.timeout = timeout
        self.headers = headers or {}

    async def __call__(self, event: Event) -> None:
        body = json.dumps(
            {
                "event_id": event.event_id,
                "run_id": event.run_id,
                "type": event.type.value,
                "timestamp": event.timestamp.isoformat(),
                "payload": _jsonable(event.payload),
                "node": event.node,
                "tokens_in": event.tokens_in,
                "tokens_out": event.tokens_out,
                "cost_usd": event.cost_usd,
            }
        ).encode("utf-8")
        # Blocking HTTP in a worker thread keeps the event loop free;
        # the engine schedules this handler as a tracked task and drains
        # it at the next boundary.
        await asyncio.to_thread(self._post, body)

    def _post(self, body: bytes) -> None:
        # User-supplied URL by design — webhook endpoints are arbitrary hosts.
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response.read()
        except urllib.error.URLError as exc:
            logger.warning("Webhook POST to %s failed: %s", self.url, exc)
            raise
