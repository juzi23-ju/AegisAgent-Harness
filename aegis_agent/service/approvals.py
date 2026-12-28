"""Service-layer tool approval gate for the HTTP approval loop.

When :class:`aegis_agent.tools.AsyncToolDispatcher` needs approval for a
non-read-only tool and no approval token was supplied, an injected
``approval_hook`` is asked for one.  :class:`ToolApprovalGate` is the service
implementation of that hook: it registers a pending approval on the run
(``ExecutionService.create_approval``), moves the run to
``waiting_approval`` with an SSE event carrying ``approval_id`` and
``tool_name``, blocks (asynchronously) until the approval is decided or the
configured timeout elapses, and then either returns the H3 token issued by the
approval decision or raises a clear error without ever touching the tool.

The H3 :class:`ApprovalToken` remains the authoritative one-time execution
boundary: it is verified and atomically consumed by the dispatcher, bound to
the tool name/version, canonical parameter digest and H2 idempotency key.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from ..cancellation import CancellationToken
from ..env import env_candidates
from ..security import ApprovalToken, SecurityContext
from .models import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_EXPIRED,
    APPROVAL_STATUS_REJECTED,
)
from .runner import RunCancelled

DEFAULT_APPROVAL_TIMEOUT_SECONDS = 300.0
DEFAULT_APPROVAL_POLL_INTERVAL = 0.02
APPROVAL_TIMEOUT_ENV_VARS = (
    "AEGIS_APPROVAL_TIMEOUT",
    "AEGIS_APPROVAL_TIMEOUT_SECONDS",
)


def read_approval_timeout_env(
        default: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
) -> float:
    """Read the approval wait timeout (seconds) from the environment."""

    for name in env_candidates(APPROVAL_TIMEOUT_ENV_VARS):
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            continue
        try:
            value = float(raw.strip())
        except ValueError:
            return default
        if not math.isfinite(value) or value <= 0:
            return default
        return value
    return default


class ApprovalRejectedError(RuntimeError):
    """Raised when a pending tool approval is rejected; nothing executed."""

    def __init__(
            self,
            approval_id: str,
            tool_name: str,
            reason: str | None = None,
    ) -> None:
        self.approval_id = approval_id
        self.tool_name = tool_name
        self.reason = reason
        message = (
            f"approval `{approval_id}` for tool `{tool_name}` was rejected"
        )
        if reason:
            message += f": {reason}"
        message += "; the tool was not executed"
        super().__init__(message)


class ApprovalTimeoutError(RuntimeError):
    """Raised when waiting for a tool approval times out; nothing executed."""

    def __init__(self, approval_id: str, tool_name: str, timeout: float) -> None:
        self.approval_id = approval_id
        self.tool_name = tool_name
        self.timeout = timeout
        super().__init__(
            f"approval `{approval_id}` for tool `{tool_name}` timed out "
            f"after {timeout}s without a decision; the tool was not executed"
        )


class ToolApprovalGate:
    """Per-run async approval hook bridging dispatcher waits to the HTTP API."""

    def __init__(
            self,
            service: Any,
            *,
            run_id: str,
            cancellation_token: CancellationToken | None = None,
            timeout: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
            poll_interval: float = DEFAULT_APPROVAL_POLL_INTERVAL,
    ) -> None:
        self.service = service
        self.run_id = run_id
        self.cancellation_token = cancellation_token
        self.timeout = float(timeout)
        self.poll_interval = float(poll_interval)

    def _raise_if_cancelled(
            self,
            approval_id: str | None = None,
            *,
            expire_reason: str | None = None,
    ) -> None:
        token = self.cancellation_token
        if token is not None and token.cancelled:
            if approval_id is not None:
                self._expire_best_effort(
                    approval_id,
                    expire_reason or token.reason or "cancelled",
                )
            raise RunCancelled(token.reason or "cancelled")

    def _expire_best_effort(
            self,
            approval_id: str,
            reason: str | None,
    ) -> None:
        expire = getattr(self.service, "expire_approval", None)
        if not callable(expire):
            return
        try:
            expire(self.run_id, approval_id, reason=reason)
        except Exception:
            pass

    async def __call__(
            self,
            *,
            tool_name: str,
            tool_params: Mapping[str, Any] | None = None,
            side_effect: str | None = None,
            idempotency_key: str | None = None,
            tool_version: str | None = None,
            session_id: str | None = None,
            security_context: Any = None,
            **_ignored: Any,
    ) -> ApprovalToken:
        self._raise_if_cancelled()
        context = (
            security_context
            if isinstance(security_context, SecurityContext)
            else SecurityContext(user_id="service", run_id=self.run_id)
        )
        arguments = dict(tool_params or {})
        approval_id = f"apr_{uuid4().hex}"
        expires_at = (
            datetime.now(timezone.utc)
            + timedelta(seconds=self.timeout)
        ).isoformat()
        record = self.service.request_tool_approval(
            self.run_id,
            approval_id,
            tool_name=tool_name,
            arguments=arguments,
            context=context,
            metadata={
                "tool_name": tool_name,
                "side_effect": side_effect,
                "session_id": session_id,
            },
            reason=(
                f"tool `{tool_name}` requires approval "
                f"(side_effect={side_effect})"
            ),
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            expires_at=expires_at,
        )
        if record is None:
            raise RuntimeError(
                f"run `{self.run_id}` not found while requesting approval "
                f"for tool `{tool_name}`"
            )
        approval_id = record.approval_id
        deadline = time.monotonic() + self.timeout
        while True:
            self._raise_if_cancelled(approval_id)
            current = self.service.get_approval(self.run_id, approval_id)
            if current is None:
                raise RuntimeError(
                    f"approval `{approval_id}` for run `{self.run_id}` disappeared"
                )
            result = (
                current.result
                if isinstance(current.result, Mapping)
                else {}
            )
            if current.status == APPROVAL_STATUS_APPROVED:
                token_payload = result.get("token")
                if not isinstance(token_payload, Mapping):
                    raise RuntimeError(
                        f"approval `{approval_id}` was approved without an "
                        "approval token"
                    )
                # Cancellation wins over a concurrently approved token so no
                # tool executes after the run was cancelled.
                self._raise_if_cancelled()
                resumed = self.service.resume_after_approval(
                    self.run_id, approval_id
                )
                if resumed is None:
                    raise RuntimeError(
                        f"run `{self.run_id}` is no longer waiting for approval "
                        f"`{approval_id}`"
                    )
                return ApprovalToken.from_dict(token_payload)
            if current.status == APPROVAL_STATUS_REJECTED:
                raise ApprovalRejectedError(
                    approval_id,
                    tool_name,
                    result.get("reason"),
                )
            if current.status == APPROVAL_STATUS_EXPIRED:
                raise ApprovalTimeoutError(
                    approval_id, tool_name, self.timeout
                )
            if time.monotonic() >= deadline:
                self._expire_best_effort(
                    approval_id,
                    f"approval timed out after {self.timeout}s",
                )
                raise ApprovalTimeoutError(
                    approval_id, tool_name, self.timeout
                )
            await asyncio.sleep(self.poll_interval)


__all__ = [
    "APPROVAL_TIMEOUT_ENV_VARS",
    "ApprovalRejectedError",
    "ApprovalTimeoutError",
    "DEFAULT_APPROVAL_POLL_INTERVAL",
    "DEFAULT_APPROVAL_TIMEOUT_SECONDS",
    "ToolApprovalGate",
    "read_approval_timeout_env",
]