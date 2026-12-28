"""Runner protocol and the default adapter around ``AegisAgent.run``."""

from __future__ import annotations

import inspect
from dataclasses import asdict
from typing import Any, Callable, Protocol, runtime_checkable

from ..cancellation import CancellationToken
from ..result import RunResult
from ..security import SecurityContext
from ..tools import approval_runtime_context


class RunCancelled(Exception):
    """Raised by a cooperative runner when it observes its cancellation token."""


@runtime_checkable
class Runner(Protocol):
    """Callable interface accepted by :class:`ExecutionService`."""

    def __call__(
            self,
            input_value: Any,
            cancellation_token: CancellationToken,
    ) -> Any:
        ...


def extract_query(input_value: Any) -> str:
    """Extract the query string passed to ``AegisAgent.run`` from run input."""

    if isinstance(input_value, str):
        return input_value
    if isinstance(input_value, dict):
        for key in ("query", "input", "prompt"):
            value = input_value.get(key)
            if isinstance(value, str):
                return value
        raise ValueError(
            "run input object must contain a string 'query', 'input' or 'prompt'"
        )
    raise ValueError("run input must be a string or an object with a 'query' string")


class AegisAgentRunner:
    """Default runner adapting the existing synchronous ``AegisAgent.run``.

    Isolation semantics: every invocation creates a fresh agent — either by
    calling the injected ``agent_factory`` or by constructing ``AegisAgent()``
    from scratch — so concurrent runs handled by multiple workers never share
    agent state, session history, cancellation tokens or idempotency caches.
    Nothing is cached on the runner, so no lock is needed and no state leaks
    from one run into the next.

    Cost: one agent construction per run (plus whatever the factory and agent
    initialization do).  This is deliberate for correctness/isolation; if
    construction is expensive, inject an ``agent_factory`` that builds a
    cheap, isolated per-run agent (and pool expensive resources inside it
    rather than sharing an agent instance).

    Importing/creating the runner never contacts a model or requires
    credentials: ``AegisAgent`` is imported lazily and only when the default
    factory is actually used.  Tests inject a fake runner instead of using
    this adapter.

    Approval loop: ``ExecutionService`` passes a per-run ``approval_hook``
    keyword (only when the callable accepts it).  The runner installs it on
    the fresh agent's ``AsyncToolDispatcher`` and inside a run-scoped
    ``approval_runtime_context`` together with a trusted service
    ``SecurityContext`` bound to the run id, so non-read-only tools without a
    token can request and wait for HTTP approval through the service.
    """

    def __init__(self, agent_factory: Callable[[], Any] | None = None):
        self._agent_factory = agent_factory

    def _create_agent(self) -> Any:
        if self._agent_factory is not None:
            return self._agent_factory()
        from ..core import AegisAgent
        return AegisAgent()

    @staticmethod
    def _configure_approval(
            agent: Any,
            approval_hook: Callable[..., Any],
            cancellation_token: CancellationToken,
    ) -> SecurityContext:
        run_id = getattr(cancellation_token, "run_id", None)
        context = SecurityContext(user_id="service", run_id=run_id)
        dispatcher = getattr(agent, "tool_dispatcher", None)
        if dispatcher is not None:
            dispatcher.approval_hook = approval_hook
            existing = getattr(dispatcher, "security_context", None)
            if existing is None:
                dispatcher.security_context = context
            elif isinstance(existing, SecurityContext):
                context = existing
        return context

    @staticmethod
    def _consume_result(
            result: Any,
            cancellation_token: CancellationToken,
    ) -> Any:
        if inspect.isgenerator(result):
            chunks: list[str] = []
            for chunk in result:
                if cancellation_token.cancelled:
                    raise RunCancelled(cancellation_token.reason or "cancelled")
                chunks.append(str(chunk))
            return "".join(chunks)
        if isinstance(result, RunResult):
            return asdict(result)
        return result

    def __call__(
            self,
            input_value: Any,
            cancellation_token: CancellationToken,
            approval_hook: Callable[..., Any] | None = None,
    ) -> Any:
        query = extract_query(input_value)
        agent = self._create_agent()
        if approval_hook is None:
            return self._consume_result(
                agent.run(query, cancellation_token=cancellation_token),
                cancellation_token,
            )
        context = self._configure_approval(
            agent, approval_hook, cancellation_token
        )
        with approval_runtime_context(
            hook=approval_hook, security_context=context
        ):
            result = agent.run(query, cancellation_token=cancellation_token)
            return self._consume_result(result, cancellation_token)


__all__ = [
    "AegisAgentRunner",
    "RunCancelled",
    "Runner",
    "extract_query",
]