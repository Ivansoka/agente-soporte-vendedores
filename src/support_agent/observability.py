"""Langfuse at the edge of the app: the graph and the tools don't know it.

- Each turn is a trace. The session (thread_id) and the user (seller_id)
  are set by Agent in the config metadata; the CallbackHandler reads them.
- When the turn ends, scores with the result are recorded: escalated,
  tool errors, reply without text, cancellation confirmed/rejected and
  policy search result.
  They are the metrics to filter and chart in Langfuse.
- If Langfuse fails, it's logged and the agent continues: observing never breaks the app.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from support_agent.graph import Reply
from support_agent.tools import YES_ANSWERS

log = logging.getLogger(__name__)


class Observability:
    def __init__(self, client: Any, handler: Any):
        self._client = client  # langfuse.Langfuse
        self._handler = handler  # langfuse.langchain.CallbackHandler

    @classmethod
    def from_env(cls) -> Observability | None:
        if not os.getenv("LANGFUSE_PUBLIC_KEY"):
            return None
        from langfuse import get_client
        from langfuse.langchain import CallbackHandler

        return cls(get_client(), CallbackHandler())

    @property
    def callbacks(self) -> list:
        return [self._handler]

    def new_handler(self) -> Any:
        """One handler per request (API): with concurrent requests, the shared
        one would have another request's trace in last_trace_id."""
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()

    def record(
        self, result: Reply, confirmation: str | None = None, handler: Any = None
    ) -> None:
        # The trace of the turn that just ended: the request's handler, or the shared one.
        trace_id = (handler or self._handler).last_trace_id
        if not trace_id:
            return
        scores: list[tuple[str, Any, str]] = [
            ("escalated", 1 if result.escalated else 0, "BOOLEAN"),
            ("tool_errors", result.tool_errors, "NUMERIC"),
            ("rule_rejections", result.rule_rejections, "NUMERIC"),
        ]
        if result.policy:
            scores.append(("policy", result.policy, "CATEGORICAL"))
        if result.no_text:
            scores.append(("no_text", result.no_text, "CATEGORICAL"))
        if confirmation is not None:
            status = "confirmed" if confirmation.strip().lower() in YES_ANSWERS else "rejected"
            scores.append(("cancellation", status, "CATEGORICAL"))
        self._send(trace_id, scores)

    def record_eval(self, ok: bool, comment: str = "") -> None:
        """Result of an eval case on the last trace: filter eval_ok = 0."""
        trace_id = self._handler.last_trace_id
        if trace_id:
            self._send(trace_id, [("eval_ok", 1 if ok else 0, "BOOLEAN")], comment)

    def _send(self, trace_id: str, scores: list, comment: str = "") -> None:
        try:
            for name, value, data_type in scores:
                self._client.create_score(
                    trace_id=trace_id, name=name, value=value, data_type=data_type,
                    comment=comment or None,
                )
        except Exception:  # noqa: BLE001 — observability doesn't break the agent
            log.warning("No se pudieron registrar los scores en Langfuse", exc_info=True)

    def close(self) -> None:
        self._client.flush()
