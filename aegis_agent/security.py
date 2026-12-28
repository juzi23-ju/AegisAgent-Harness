"""Unified identity, approval, and capability-gating contracts."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import json
import math
import secrets
import threading
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping
from uuid import uuid4

from .capabilities import (
    CapabilityRisk,
    CapabilityRegistry,
    CapabilitySpec,
    PermissionSet,
    PolicyDecision,
    PolicyEngine,
    PolicyRequest,
    RuntimeContext,
)


SECURITY_CONTEXT_SCHEMA_VERSION = 1
APPROVAL_TOKEN_SCHEMA_VERSION = 1
PROVIDER_MANIFEST_SCHEMA_VERSION = 1
DEFAULT_TOOL_VERSION = "1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=repr)


def canonical_digest(value: Any) -> str:
    """Return a stable SHA-256 digest for a JSON-compatible value."""

    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _secret_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            name = str(key)
            if any(token in name.lower() for token in ("key", "token", "secret", "password", "credential")):
                result[name] = {"secret_digest": canonical_digest(item)}
            else:
                result[name] = _secret_safe(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_secret_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class SecurityContext:
    """Trusted runtime identity and a narrowing-only permission snapshot."""

    user_id: str | None = None
    tenant_id: str | None = None
    project_id: str | None = None
    session_id: str | None = None
    run_id: str | None = None
    task_id: str | None = None
    attempt_id: str | None = None
    agent_id: str | None = None
    parent_agent_id: str | None = None
    permissions: PermissionSet = field(default_factory=PermissionSet)
    resources: frozenset[str] = field(default_factory=frozenset)
    network_allowed: bool = False
    sandbox_required: bool = False
    deadline: str | None = None
    policy_version: str = "1"
    approval_token_ids: frozenset[str] = field(default_factory=frozenset)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SECURITY_CONTEXT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SECURITY_CONTEXT_SCHEMA_VERSION:
            raise ValueError(f"unsupported SecurityContext schema version: {self.schema_version}")
        if self.deadline is not None:
            _parse_utc(self.deadline)
        object.__setattr__(self, "resources", frozenset(self.resources))
        object.__setattr__(self, "approval_token_ids", frozenset(self.approval_token_ids))
        object.__setattr__(self, "metadata", deepcopy(dict(self.metadata)))

    @property
    def expired(self) -> bool:
        if self.deadline is None:
            return False
        return datetime.now(timezone.utc) >= _parse_utc(self.deadline)

    def narrow(
            self,
            *,
            task_id: str | None = None,
            attempt_id: str | None = None,
            agent_id: str | None = None,
            allowed_capabilities: Iterable[str] | None = None,
            denied_capabilities: Iterable[str] | None = None,
            max_risk: Any = None,
            resources: Iterable[str] | None = None,
            network_allowed: bool | None = None,
            sandbox_required: bool | None = None,
            deadline: str | None = None,
            metadata: Mapping[str, Any] | None = None,
    ) -> "SecurityContext":
        requested_resources = frozenset(resources) if resources is not None else self.resources
        if self.resources and not requested_resources.issubset(self.resources):
            raise ValueError("child security context cannot add resources")
        requested_network = self.network_allowed if network_allowed is None else network_allowed
        if requested_network and not self.network_allowed:
            raise ValueError("child security context cannot enable network access")
        requested_sandbox = self.sandbox_required if sandbox_required is None else sandbox_required
        if self.sandbox_required and not requested_sandbox:
            raise ValueError("child security context cannot remove the sandbox requirement")
        resolved_deadline = deadline or self.deadline
        if self.deadline and resolved_deadline:
            parent_deadline = _parse_utc(self.deadline)
            child_deadline = _parse_utc(resolved_deadline)
            if child_deadline > parent_deadline:
                raise ValueError("child security context cannot extend the deadline")
        return replace(
            self,
            task_id=task_id if task_id is not None else self.task_id,
            attempt_id=attempt_id if attempt_id is not None else self.attempt_id,
            agent_id=agent_id if agent_id is not None else self.agent_id,
            parent_agent_id=self.agent_id or self.parent_agent_id,
            permissions=self.permissions.narrow(
                allowed=allowed_capabilities,
                denied=denied_capabilities,
                max_risk=max_risk,
            ),
            resources=requested_resources,
            network_allowed=requested_network,
            sandbox_required=requested_sandbox,
            deadline=resolved_deadline,
            metadata={**dict(self.metadata), **dict(metadata or {})},
        )

    def to_runtime_context(self) -> RuntimeContext:
        return RuntimeContext(
            session_id=self.session_id,
            agent_id=self.agent_id,
            user_id=self.user_id,
            tenant_id=self.tenant_id,
            project_id=self.project_id,
            run_id=self.run_id,
            task_id=self.task_id,
            attempt_id=self.attempt_id,
            permissions=self.permissions,
            security_context=self,
            metadata={
                **dict(self.metadata),
                "tenant_id": self.tenant_id,
                "project_id": self.project_id,
                "task_id": self.task_id,
                "attempt_id": self.attempt_id,
                "policy_version": self.policy_version,
                "security_context_schema": self.schema_version,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "permissions": {
                "allowed": sorted(self.permissions.allowed),
                "denied": sorted(self.permissions.denied),
                "max_risk": self.permissions.max_risk.value,
            },
            "resources": sorted(self.resources),
            "approval_token_ids": sorted(self.approval_token_ids),
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SecurityContext":
        payload = dict(value)
        permissions = payload.get("permissions") or {}
        if not isinstance(permissions, PermissionSet):
            permissions = PermissionSet(
                allowed=frozenset(permissions.get("allowed") or ()),
                denied=frozenset(permissions.get("denied") or ()),
                max_risk=CapabilityRisk(permissions.get("max_risk", CapabilityRisk.DESTRUCTIVE.value)),
            )
        payload["permissions"] = permissions
        payload["resources"] = frozenset(payload.get("resources") or ())
        payload["approval_token_ids"] = frozenset(payload.get("approval_token_ids") or ())
        return cls(**payload)


_APPROVAL_SERVICES_LOCK = threading.RLock()
_APPROVAL_SERVICES: dict[str, "ApprovalService"] = {}
_DEFAULT_APPROVAL_SERVICE: "ApprovalService | None" = None


def _approval_signing_fields(token: "ApprovalToken") -> dict[str, Any]:
    return {
        "schema_version": token.schema_version,
        "token_id": token.token_id,
        "operation": token.operation,
        "arguments_digest": token.arguments_digest,
        "policy_version": token.policy_version,
        "subject": token.subject,
        "user_id": token.user_id,
        "tenant_id": token.tenant_id,
        "project_id": token.project_id,
        "session_id": token.session_id,
        "agent_id": token.agent_id,
        "run_id": token.run_id,
        "task_id": token.task_id,
        "attempt_id": token.attempt_id,
        "resource": token.resource,
        "tool_name": token.tool_name,
        "tool_version": token.tool_version,
        "idempotency_key": token.idempotency_key,
        "issued_at": token.issued_at,
        "expires_at": token.expires_at,
        "reusable": token.reusable,
        "key_id": token.key_id,
        "metadata": token.metadata,
    }


def _approval_signature(secret: bytes, token: "ApprovalToken") -> str:
    payload = _canonical_json(_approval_signing_fields(token)).encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


@dataclass
class _ApprovalRecord:
    token_id: str
    signature: str
    fields_digest: str
    expires_at: datetime
    reusable: bool = False
    status: str = "issued"
    consumed_at: str | None = None


@dataclass
class ApprovalToken:
    """Versioned approval bound to one canonical operation and security identity.

    H3 phase 2 adds subject/user binding, tool name/version binding, the H2
    idempotency key, and a server-side signed record.  Tokens must be issued by
    a trusted :class:`ApprovalService` (or the compatibility ``issue`` factory);
    verification checks both the HMAC signature and the server-side record and
    atomically consumes the one-time token.
    """

    operation: str
    arguments_digest: str
    policy_version: str
    token_id: str = field(default_factory=lambda: uuid4().hex)
    tenant_id: str | None = None
    project_id: str | None = None
    run_id: str | None = None
    task_id: str | None = None
    attempt_id: str | None = None
    resource: str | None = None
    issued_at: str = field(default_factory=_utc_now)
    expires_at: str | None = None
    reusable: bool = False
    consumed_at: str | None = None
    schema_version: int = APPROVAL_TOKEN_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)
    subject: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    tool_name: str | None = None
    tool_version: str | None = DEFAULT_TOOL_VERSION
    idempotency_key: str | None = None
    key_id: str | None = None
    signature: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @classmethod
    def issue(
            cls,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            *,
            ttl_seconds: float = 300,
            resource: str | None = None,
            reusable: bool = False,
            metadata: Mapping[str, Any] | None = None,
            tool_name: str | None = None,
            tool_version: str | None = DEFAULT_TOOL_VERSION,
            idempotency_key: str | None = None,
            subject: str | None = None,
            session_id: str | None = None,
            idempotency_version: str | None = None,
    ) -> "ApprovalToken":
        """Compatibility factory backed by the trusted default issuer."""
        return _get_default_approval_service().issue(
            operation,
            arguments,
            context,
            ttl_seconds=ttl_seconds,
            resource=resource,
            reusable=reusable,
            metadata=metadata,
            tool_name=tool_name,
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            subject=subject,
            session_id=session_id,
            idempotency_version=idempotency_version,
        )

    @property
    def expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) >= _parse_utc(self.expires_at)

    def verify(
            self,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            *,
            resource: str | None = None,
            consume: bool = True,
            tool_name: str | None = None,
            tool_version: str | None = None,
            idempotency_key: str | None = None,
            subject: str | None = None,
            verifier: Any = None,
    ) -> None:
        if verifier is None:
            verifier = ApprovalVerifier(_resolve_approval_service(self))
        elif isinstance(verifier, ApprovalService):
            verifier = verifier.verifier()
        if not isinstance(verifier, ApprovalVerifier):
            raise TypeError("verifier must be an ApprovalVerifier or ApprovalService")
        verifier.verify_token(
            self,
            operation,
            arguments,
            context,
            resource=resource,
            consume=consume,
            tool_name=tool_name,
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            subject=subject,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "arguments_digest": self.arguments_digest,
            "policy_version": self.policy_version,
            "token_id": self.token_id,
            "tenant_id": self.tenant_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "resource": self.resource,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "reusable": self.reusable,
            "consumed_at": self.consumed_at,
            "schema_version": self.schema_version,
            "metadata": deepcopy(self.metadata),
            "subject": self.subject,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "idempotency_key": self.idempotency_key,
            "key_id": self.key_id,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ApprovalToken":
        payload = dict(value)
        payload["metadata"] = deepcopy(dict(payload.get("metadata") or {}))
        return cls(**payload)


class ApprovalVerifier:
    """Verification-only view of an :class:`ApprovalService`.

    This object deliberately exposes no ``issue``/signing API and only checks
    tokens already registered by the trusted issuer.
    """

    def __init__(self, service: "ApprovalService") -> None:
        if not isinstance(service, ApprovalService):
            raise TypeError("ApprovalVerifier requires an ApprovalService")
        self._service = service

    @property
    def key_id(self) -> str:
        return self._service.key_id

    def verify_token(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            *,
            resource: str | None = None,
            consume: bool = True,
            tool_name: str | None = None,
            tool_version: str | None = None,
            idempotency_key: str | None = None,
            subject: str | None = None,
    ) -> None:
        self._service._verify_token(
            token,
            operation,
            arguments,
            context,
            resource=resource,
            consume=consume,
            tool_name=tool_name,
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            subject=subject,
        )

    def verify(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            **kwargs: Any,
    ) -> None:
        self.verify_token(token, operation, arguments, context, **kwargs)

    def verify_and_consume(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            **kwargs: Any,
    ) -> None:
        kwargs["consume"] = True
        self.verify_token(token, operation, arguments, context, **kwargs)

    def validate(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            **kwargs: Any,
    ) -> None:
        kwargs["consume"] = False
        self.verify_token(token, operation, arguments, context, **kwargs)

    def consume(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            **kwargs: Any,
    ) -> None:
        kwargs["consume"] = True
        self.verify_token(token, operation, arguments, context, **kwargs)


class ApprovalService:
    """Trusted approval issuer and server-side one-time token registry.

    The service signs every issued token with an HMAC key kept only by the
    issuer and records the immutable issuance fields and consumption state in
    its server-side registry.  Call :meth:`verifier` to obtain an
    :class:`ApprovalVerifier` that can only verify/consume existing tokens and
    has no ability to issue or sign new ones.
    """

    def __init__(
            self,
            *,
            signing_key: bytes | str | None = None,
            key_id: str | None = None,
            clock: Callable[[], datetime] | None = None,
    ) -> None:
        if signing_key is None:
            signing_key = secrets.token_bytes(32)
        elif isinstance(signing_key, str):
            signing_key = signing_key.encode("utf-8")
        elif isinstance(signing_key, (bytes, bytearray)):
            signing_key = bytes(signing_key)
        else:
            raise TypeError("signing_key must be bytes, str, or None")
        if not signing_key:
            raise ValueError("signing_key must not be empty")
        self._secret = bytes(signing_key)
        if key_id is None:
            key_id = uuid4().hex
        if not isinstance(key_id, str) or not key_id.strip():
            raise ValueError("key_id must be a non-empty string")
        self._key_id = key_id
        self._clock = clock
        self._records: dict[str, _ApprovalRecord] = {}
        self._lock = threading.RLock()
        with _APPROVAL_SERVICES_LOCK:
            existing = _APPROVAL_SERVICES.get(self._key_id)
            if existing is not None and existing is not self:
                raise ValueError(f"approval service key_id already registered: {self._key_id}")
            _APPROVAL_SERVICES[self._key_id] = self

    @property
    def key_id(self) -> str:
        return self._key_id

    def _now(self) -> datetime:
        value = self._clock() if self._clock is not None else datetime.now(timezone.utc)
        if not isinstance(value, datetime):
            raise TypeError("approval clock must return a datetime")
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def verifier(self) -> ApprovalVerifier:
        """Return a verification-only view that cannot issue or sign tokens."""
        return ApprovalVerifier(self)

    def issue(
            self,
            operation: str | None = None,
            arguments: Mapping[str, Any] | None = None,
            context: SecurityContext | None = None,
            *,
            tool_name: str | None = None,
            tool_version: str | None = DEFAULT_TOOL_VERSION,
            idempotency_key: str | None = None,
            ttl_seconds: float = 300,
            resource: str | None = None,
            reusable: bool = False,
            metadata: Mapping[str, Any] | None = None,
            subject: str | None = None,
            session_id: str | None = None,
            idempotency_version: str | None = None,
    ) -> ApprovalToken:
        if operation is None:
            operation = tool_name
        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("approval operation must not be empty")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise TypeError("approval arguments must be a mapping")
        if not isinstance(context, SecurityContext):
            raise TypeError("approval context must be a SecurityContext")
        if tool_name is None:
            tool_name = operation
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("approval tool_name must not be empty")
        if tool_version is None:
            tool_version = DEFAULT_TOOL_VERSION
        if not isinstance(tool_version, str) or not tool_version.strip():
            raise ValueError("approval tool_version must not be empty")
        if (
                isinstance(ttl_seconds, bool)
                or not isinstance(ttl_seconds, (int, float))
                or not math.isfinite(ttl_seconds)
                or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive finite number")
        if resource is not None and not isinstance(resource, str):
            raise TypeError("resource must be a string or None")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")
        if subject is not None and not isinstance(subject, str):
            raise TypeError("subject must be a string or None")
        if idempotency_key is not None and (
                not isinstance(idempotency_key, str) or not idempotency_key
        ):
            raise ValueError("idempotency_key must be a non-empty string or None")
        arguments_dict = dict(arguments)
        if idempotency_key is None and session_id is not None:
            from .idempotency import IDEMPOTENCY_KEY_VERSION, build_idempotency_key

            idempotency_key = build_idempotency_key(
                version=idempotency_version or IDEMPOTENCY_KEY_VERSION,
                session_id=session_id,
                tool_name=operation,
                params=arguments_dict,
            )
        principal = subject if subject is not None else getattr(context, "user_id", None)
        now = self._now()
        expires = now + timedelta(seconds=float(ttl_seconds))
        token = ApprovalToken(
            operation=operation,
            arguments_digest=canonical_digest(arguments_dict),
            policy_version=context.policy_version,
            token_id=uuid4().hex,
            tenant_id=context.tenant_id,
            project_id=context.project_id,
            run_id=context.run_id,
            task_id=context.task_id,
            attempt_id=context.attempt_id,
            resource=resource,
            issued_at=now.isoformat(),
            expires_at=expires.isoformat(),
            reusable=bool(reusable),
            metadata=deepcopy(dict(metadata or {})),
            subject=principal,
            user_id=principal,
            session_id=getattr(context, "session_id", None),
            agent_id=getattr(context, "agent_id", None),
            tool_name=tool_name,
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            key_id=self._key_id,
            signature="",
        )
        signature = _approval_signature(self._secret, token)
        token.signature = signature
        record = _ApprovalRecord(
            token_id=token.token_id,
            signature=signature,
            fields_digest=canonical_digest(_approval_signing_fields(token)),
            expires_at=expires,
            reusable=bool(reusable),
        )
        with self._lock:
            self._records[token.token_id] = record
        return token

    def issue_for_tool(
            self,
            tool_name: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            *,
            session_id: str | None = None,
            idempotency_key: str | None = None,
            tool_version: str | None = DEFAULT_TOOL_VERSION,
            **kwargs: Any,
    ) -> ApprovalToken:
        """Issue a token bound to a tool invocation and its H2 idempotency key."""
        return self.issue(
            tool_name,
            arguments,
            context,
            tool_name=tool_name,
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            session_id=session_id,
            **kwargs,
        )

    def verify_token(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            **kwargs: Any,
    ) -> None:
        self._verify_token(token, operation, arguments, context, **kwargs)

    def verify(self, *args: Any, **kwargs: Any) -> None:
        return self.verifier().verify(*args, **kwargs)

    def _verify_token(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            *,
            resource: str | None = None,
            consume: bool = True,
            tool_name: str | None = None,
            tool_version: str | None = None,
            idempotency_key: str | None = None,
            subject: str | None = None,
    ) -> None:
        if not isinstance(token, ApprovalToken):
            raise PermissionError("approval token must be an ApprovalToken")
        if not isinstance(context, SecurityContext):
            raise PermissionError("a SecurityContext is required to verify an approval token")
        if token.schema_version != APPROVAL_TOKEN_SCHEMA_VERSION:
            raise PermissionError("unsupported approval token schema")
        if token.key_id != self._key_id:
            raise PermissionError("approval token was not issued by this approval service")
        if not isinstance(operation, str) or not operation:
            raise PermissionError("approval token does not match the current operation")
        now = self._now()
        parsed_expiry: datetime | None = None
        # Check an explicit expiry claim before signature verification so an
        # expired token (including one whose expires_at was adjusted) always
        # reports expiry; a forged future-dated token still fails signature and
        # server-record verification below.
        if token.expires_at is not None:
            try:
                parsed_expiry = _parse_utc(token.expires_at)
            except (TypeError, ValueError) as exc:
                raise PermissionError("approval token expiry is invalid") from exc
            if now >= parsed_expiry:
                raise PermissionError("approval token has expired")
        consumed_at: str | None = None
        with self._lock:
            record = self._records.get(token.token_id)
            if record is None:
                raise PermissionError(
                    "approval token is forged or was not issued by a trusted approval service"
                )
            expected_signature = _approval_signature(self._secret, token)
            if (
                    not token.signature
                    or not hmac.compare_digest(token.signature, expected_signature)
                    or not hmac.compare_digest(record.signature, token.signature)
            ):
                raise PermissionError(
                    "approval token signature is invalid (forged or tampered token)"
                )
            fields_digest = canonical_digest(_approval_signing_fields(token))
            if not hmac.compare_digest(record.fields_digest, fields_digest):
                raise PermissionError(
                    "approval token does not match its server-side approval record"
                )
            if parsed_expiry is None:
                raise PermissionError("approval token has no expiry")
            if now >= record.expires_at:
                raise PermissionError("approval token has expired")
            with token._lock:
                if token.consumed_at is not None and not token.reusable:
                    raise PermissionError("approval token has already been consumed")
            if record.status == "revoked":
                raise PermissionError("approval token has been revoked")
            if record.status == "consumed" and not token.reusable:
                raise PermissionError("approval token has already been consumed")
            if record.status not in ("issued", "consumed"):
                raise PermissionError("approval token is not active")
            self._verify_bindings(
                token,
                operation,
                arguments,
                context,
                resource=resource,
                tool_name=tool_name,
                tool_version=tool_version,
                idempotency_key=idempotency_key,
                subject=subject,
            )
            if consume and not token.reusable:
                consumed_at = now.isoformat()
                record.status = "consumed"
                record.consumed_at = consumed_at
        if consumed_at is not None:
            with token._lock:
                token.consumed_at = consumed_at

    def _verify_bindings(
            self,
            token: ApprovalToken,
            operation: str,
            arguments: Mapping[str, Any],
            context: SecurityContext,
            *,
            resource: str | None,
            tool_name: str | None,
            tool_version: str | None,
            idempotency_key: str | None,
            subject: str | None,
    ) -> None:
        expected_tool_name = operation if tool_name is None else tool_name
        expected_tool_version = token.tool_version if tool_version is None else tool_version
        expected_idempotency_key = (
            token.idempotency_key if idempotency_key is None else idempotency_key
        )
        expected_subject = context.user_id if subject is None else subject
        actual = (
            token.operation,
            token.tool_name if token.tool_name is not None else token.operation,
            token.tool_version,
            token.arguments_digest,
            token.idempotency_key,
            token.subject,
            token.user_id,
            token.policy_version,
            token.tenant_id,
            token.project_id,
            token.session_id,
            token.agent_id,
            token.run_id,
            token.task_id,
            token.attempt_id,
            token.resource,
        )
        expected = (
            operation,
            expected_tool_name,
            expected_tool_version,
            canonical_digest(arguments),
            expected_idempotency_key,
            expected_subject,
            context.user_id,
            context.policy_version,
            context.tenant_id,
            context.project_id,
            context.session_id,
            context.agent_id,
            context.run_id,
            context.task_id,
            context.attempt_id,
            resource,
        )
        if actual != expected:
            raise PermissionError("approval token does not match the current operation")

    def revoke(self, token_or_id: ApprovalToken | str) -> None:
        """Revoke a token so it can no longer be verified or consumed."""
        token_id = (
            token_or_id.token_id
            if isinstance(token_or_id, ApprovalToken)
            else token_or_id
        )
        if not isinstance(token_id, str) or not token_id:
            raise ValueError("token_id must be a non-empty string")
        with self._lock:
            record = self._records.get(token_id)
            if record is None:
                raise KeyError("unknown approval token")
            if record.status != "consumed":
                record.status = "revoked"


def _resolve_approval_service(token: ApprovalToken) -> ApprovalService:
    if not isinstance(token, ApprovalToken):
        raise PermissionError("approval token must be an ApprovalToken")
    key_id = token.key_id
    if not isinstance(key_id, str) or not key_id:
        raise PermissionError("approval token was not issued by a trusted approval service")
    with _APPROVAL_SERVICES_LOCK:
        service = _APPROVAL_SERVICES.get(key_id)
    if service is None:
        raise PermissionError("approval token was not issued by a trusted approval service")
    return service


def _get_default_approval_service() -> ApprovalService:
    global _DEFAULT_APPROVAL_SERVICE
    with _APPROVAL_SERVICES_LOCK:
        if _DEFAULT_APPROVAL_SERVICE is None:
            _DEFAULT_APPROVAL_SERVICE = ApprovalService()
        return _DEFAULT_APPROVAL_SERVICE


@dataclass(frozen=True)
class ProviderManifest:
    """Serializable Provider identity without raw configuration secrets."""

    name: str
    version: str
    capabilities: tuple[str, ...]
    configuration_digest: str
    capability_digest: str
    schema_version: int = PROVIDER_MANIFEST_SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_provider(cls, provider: Any) -> "ProviderManifest":
        capabilities = tuple(sorted(str(name) for name in provider.capabilities))
        safe_config = _secret_safe(getattr(provider, "config", {}) or {})
        capability_payload = {
            name: provider.capabilities[name].to_dict()
            for name in capabilities
        }
        binding = getattr(provider, "attestation_state", None)
        metadata = {"binding_digest": canonical_digest(_secret_safe(binding()))} if callable(binding) else {}
        return cls(
            name=str(provider.name),
            version=str(provider.version),
            capabilities=capabilities,
            configuration_digest=canonical_digest(safe_config),
            capability_digest=canonical_digest(capability_payload),
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["capabilities"] = list(self.capabilities)
        value["metadata"] = deepcopy(dict(self.metadata))
        return value


class CapabilityGate:
    """Apply identity, permission, policy, approval, and deadline checks."""

    def __init__(
            self,
            registry: CapabilityRegistry | None = None,
            *,
            policy_engine: PolicyEngine | None = None,
            audit: Callable[[str, dict[str, Any]], Any] | None = None,
    ):
        self.registry = registry
        self.policy_engine = policy_engine or (registry.policy_engine if registry else PolicyEngine())
        self.audit = audit

    async def authorize(
            self,
            capability: CapabilitySpec,
            provider_name: str,
            arguments: Mapping[str, Any] | None,
            context: SecurityContext,
            *,
            approval_token: ApprovalToken | None = None,
            resource: str | None = None,
    ) -> PolicyDecision:
        if context.expired:
            raise PermissionError("security context deadline has expired")
        if resource is not None and context.resources and resource not in context.resources:
            raise PermissionError(f"resource `{resource}` is outside the security context")
        if capability.network and not context.network_allowed:
            raise PermissionError(f"capability `{capability.name}` requires network access")
        if capability.requires_sandbox and not context.sandbox_required:
            raise PermissionError(f"capability `{capability.name}` requires a sandbox-bound context")

        requested_arguments = deepcopy(dict(arguments or {}))
        # Permission snapshot is checked before approval: an approval token can
        # never widen permissions, and an unauthorized request is denied
        # without consuming the token.
        if context.permissions and not context.permissions.allows(
                capability.name, capability.risk
        ):
            denied = PolicyDecision.block(
                f"capability `{capability.name}` is outside the permission snapshot"
            )
            self._audit("capability.gate", {
                "capability": capability.name,
                "provider": provider_name,
                "allowed": False,
                "requires_approval": False,
                "reason": denied.reason,
                "run_id": context.run_id,
                "task_id": context.task_id,
                "attempt_id": context.attempt_id,
                "policy_version": context.policy_version,
                "arguments_digest": canonical_digest(requested_arguments),
            })
            raise PermissionError(
                f"capability `{capability.name}` was denied: {denied.reason}"
            )
        policy_capability = capability
        if capability.requires_approval and approval_token is not None:
            approval_token.verify(
                capability.name,
                requested_arguments,
                context,
                resource=resource,
            )
            policy_capability = replace(capability, requires_approval=False)
        decision = await self.policy_engine.evaluate(PolicyRequest(
            capability=policy_capability,
            provider_name=provider_name,
            arguments=requested_arguments,
            context=context.to_runtime_context(),
        ))
        self._audit("capability.gate", {
            "capability": capability.name,
            "provider": provider_name,
            "allowed": decision.allowed,
            "requires_approval": decision.requires_approval,
            "reason": decision.reason,
            "run_id": context.run_id,
            "task_id": context.task_id,
            "attempt_id": context.attempt_id,
            "policy_version": context.policy_version,
            "arguments_digest": canonical_digest(requested_arguments),
        })
        if not decision.allowed:
            state = "requires approval" if decision.requires_approval else "was denied"
            raise PermissionError(
                f"capability `{capability.name}` {state}: {decision.reason or 'policy decision'}"
            )
        return decision

    async def invoke(
            self,
            capability_name: str,
            arguments: Mapping[str, Any] | None,
            context: SecurityContext,
            *,
            approval_token: ApprovalToken | None = None,
            resource: str | None = None,
    ) -> Any:
        if self.registry is None:
            raise RuntimeError("CapabilityGate.invoke requires a CapabilityRegistry")
        runtime_context = context.to_runtime_context()
        provider = self.registry.resolve(capability_name, runtime_context)
        capability = provider.capabilities[capability_name]
        decision = await self.authorize(
            capability,
            provider.name,
            arguments,
            context,
            approval_token=approval_token,
            resource=resource,
        )
        invoke = getattr(provider, "invoke", None)
        if not callable(invoke):
            raise TypeError(f"provider `{provider.name}` does not implement invoke()")
        result = invoke(capability_name, **(decision.arguments or dict(arguments or {})))
        if inspect.isawaitable(result):
            result = await asyncio.wait_for(result, timeout=capability.timeout) if capability.timeout else await result
        if capability.output_limit is not None and len(str(result)) > capability.output_limit:
            result = str(result)[:capability.output_limit]
        return result

    def authorize_sync(self, *args: Any, **kwargs: Any) -> PolicyDecision:
        from .capabilities import _run_sync

        return _run_sync(self.authorize(*args, **kwargs))

    def _audit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.audit:
            self.audit(event_type, deepcopy(data))


__all__ = [
    "SECURITY_CONTEXT_SCHEMA_VERSION",
    "APPROVAL_TOKEN_SCHEMA_VERSION",
    "PROVIDER_MANIFEST_SCHEMA_VERSION",
    "DEFAULT_TOOL_VERSION",
    "canonical_digest",
    "SecurityContext",
    "ApprovalToken",
    "ApprovalService",
    "ApprovalVerifier",
    "ProviderManifest",
    "CapabilityGate",
]
