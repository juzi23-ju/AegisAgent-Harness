"""LiteLLM client wrapper with the same interface as OpenAI's client.

Provides ``client.chat.completions.create(**params)`` so all existing
call sites in core.py work unchanged while routing through litellm SDK.

H4 retry integration (opt-in):
Passing ``retry_policy`` (for example ``persistent.retries.h4_retry_policy()``)
enables bounded adapter-level retries for transient failures that happen before
any response content is delivered (HTTP 429/5xx and connection errors).  A
stream that breaks after at least one chunk has already been yielded is never
transparently replayed.  While adapter-level retries are active, ``num_retries``
is forced to ``0`` on the LiteLLM call so SDK-level retries cannot stack on top
of this layer; the attempt count is bounded solely by ``retry_policy`` and the
optional ``retry_deadline``.  Without ``retry_policy`` the wrapper keeps its
legacy pass-through behavior (no adapter retries and no extra request params),
so the LiteLLM SDK default applies alone and is not layered with this one.
"""

import math
import time
from types import SimpleNamespace

from .persistent.retries import (
    BackendFailure,
    classify_failure,
    classify_http_status,
    parse_retry_after,
)


def _extract_status_code(exc):
    candidates = (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    )
    for candidate in candidates:
        if type(candidate) is int:
            return candidate
    return None


def _extract_retry_after(exc):
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after")
        if value is None:
            value = headers.get("Retry-After")
    except Exception:
        return None
    return parse_retry_after(value)


def _is_connection_failure(exc):
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (TimeoutError, PermissionError)):
            return False
        if isinstance(current, (ConnectionError, OSError)):
            return True
        name = type(current).__name__.lower()
        if "connection" in name or "connecterror" in name:
            return True
        current = getattr(current, "__cause__", None) or getattr(
            current, "__context__", None
        )
    return False


def _classify_provider_failure(exc):
    """Map a provider exception to a structured BackendFailure.

    Only failures that occur before a response is delivered (HTTP 429/5xx and
    connection errors) map to retryable, safe-to-retry failures.
    """
    if isinstance(exc, BackendFailure):
        return exc
    status = _extract_status_code(exc)
    if status is not None:
        failure = classify_http_status(status)
        if failure.retryable:
            retry_after = _extract_retry_after(exc)
            if retry_after is not None:
                return BackendFailure(
                    str(failure),
                    category=failure.category,
                    retryable=True,
                    safe_to_retry=True,
                    retry_after=retry_after,
                )
        return failure
    if _is_connection_failure(exc):
        return BackendFailure(
            type(exc).__name__,
            category="transient",
            retryable=True,
            safe_to_retry=True,
        )
    return classify_failure(exc)


class _LiteLLMCompletions:
    def __init__(
        self,
        api_key=None,
        base_url=None,
        litellm_module=None,
        retry_policy=None,
        retry_clock=None,
        retry_sleep=None,
        retry_deadline=None,
        retry_random_value=None,
    ):
        self._api_key = api_key
        self._base_url = base_url
        if litellm_module is None:
            try:
                import litellm as litellm_module
            except ImportError as exc:
                raise ImportError(
                    "LiteLLM provider requires the optional `litellm` dependency. "
                    "Install it with `pip install aegis-agent-harness[litellm]`."
                ) from exc
        self._litellm = litellm_module
        if retry_policy is not None and not callable(
            getattr(retry_policy, "delay", None)
        ):
            raise TypeError("retry_policy must provide delay(exc, retry_number)")
        if retry_deadline is not None:
            if (
                isinstance(retry_deadline, bool)
                or not isinstance(retry_deadline, (int, float))
                or not math.isfinite(retry_deadline)
            ):
                raise ValueError("retry_deadline must be a finite timestamp or None")
        self._retry_policy = retry_policy
        self._retry_clock = retry_clock or time.monotonic
        self._retry_sleep = retry_sleep or time.sleep
        self._retry_deadline = retry_deadline
        self._retry_random_value = retry_random_value

    def create(self, **params):
        if self._api_key:
            params['api_key'] = self._api_key
        if self._base_url:
            params['api_base'] = self._base_url
        params.setdefault('drop_params', True)
        if self._retry_policy is None:
            return self._litellm.completion(**params)
        # This adapter owns the retry budget. Force LiteLLM SDK retries off so
        # hidden SDK attempts cannot stack on top of the bounded retries here.
        params['num_retries'] = 0
        if params.get('stream'):
            return self._stream_with_retry(params)
        return self._complete_with_retry(params)

    def _complete_with_retry(self, params):
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._litellm.completion(**params)
            except Exception as exc:
                delay = self._retry_delay(exc, attempt)
                if delay is None:
                    raise
                self._retry_sleep(delay)

    def _stream_with_retry(self, params):
        attempt = 0
        while True:
            attempt += 1
            stream = None
            delivered = False
            try:
                stream = self._litellm.completion(**params)
                for chunk in stream:
                    delivered = True
                    yield chunk
                return
            except Exception as exc:
                self._close_stream(stream)
                if delivered:
                    # Content was already handed to the caller; transparent
                    # replay would duplicate partial output, so surface the error.
                    raise
                delay = self._retry_delay(exc, attempt)
                if delay is None:
                    raise
                self._retry_sleep(delay)
            except BaseException:
                self._close_stream(stream)
                raise

    def _retry_delay(self, exc, retry_number):
        failure = _classify_provider_failure(exc)
        delay = self._retry_policy.delay(
            failure, retry_number, random_value=self._retry_random_value
        )
        if delay is None:
            return None
        if self._retry_deadline is not None:
            now = self._retry_clock()
            if now >= self._retry_deadline or now + delay > self._retry_deadline:
                return None
        return delay

    @staticmethod
    def _close_stream(stream):
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


class LiteLLMClient:
    """Drop-in replacement for ``openai.OpenAI`` that routes through LiteLLM SDK."""

    def __init__(
        self,
        api_key=None,
        base_url=None,
        litellm_module=None,
        *,
        retry_policy=None,
        retry_clock=None,
        retry_sleep=None,
        retry_deadline=None,
        retry_random_value=None,
    ):
        self.chat = SimpleNamespace(
            completions=_LiteLLMCompletions(
                api_key=api_key,
                base_url=base_url,
                litellm_module=litellm_module,
                retry_policy=retry_policy,
                retry_clock=retry_clock,
                retry_sleep=retry_sleep,
                retry_deadline=retry_deadline,
                retry_random_value=retry_random_value,
            )
        )