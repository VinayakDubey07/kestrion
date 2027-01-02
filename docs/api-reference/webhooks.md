# Webhooks

HTTP delivery for engine events — the out-of-the-box handler for `Engine.subscribe()` /
`Agent.on()`. Stdlib-only (urllib in a worker thread), no retries by design: point it at a
queue or events gateway for guaranteed delivery, and see `Engine.subscribe` for the drain
and error-isolation semantics that keep a misconfigured endpoint from ever corrupting a run.

::: kestrion.webhooks
