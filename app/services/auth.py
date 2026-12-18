from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Optional, Tuple

from fastapi import Depends, Header, HTTPException, status

from app.config import BackendSettings, settings


@dataclass(frozen=True)
class AuthenticatedCaller:
    owner_id: str
    is_worker: bool = False


def _parse_token_entries(raw: str, default_prefix: str) -> list[Tuple[str, str]]:
    entries: list[Tuple[str, str]] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if ":" in cleaned:
            owner_part, token_part = cleaned.split(":", 1)
            owner_id = owner_part.strip() or f"{default_prefix}_default"
            token = token_part.strip()
        else:
            token = cleaned
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
            owner_id = f"{default_prefix}_{digest}"
        if token:
            entries.append((owner_id, token))
    return entries


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def authenticate_user_token(
    cfg: BackendSettings,
    authorization: Optional[str],
) -> AuthenticatedCaller:
    configured = _parse_token_entries(cfg.api_auth_tokens, default_prefix="user")
    if not configured:
        if cfg.allow_unauthenticated_dev:
            return AuthenticatedCaller(owner_id="local_dev", is_worker=False)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Cloud API authentication is required. Configure S2V_API_AUTH_TOKENS on the server.",
        )

    presented = _extract_bearer(authorization)
    if not presented:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization: Bearer token.",
        )

    for owner_id, expected_token in configured:
        if hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8")):
            return AuthenticatedCaller(owner_id=owner_id, is_worker=False)

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API access token.",
    )


def authenticate_worker_token(
    cfg: BackendSettings,
    authorization: Optional[str],
) -> AuthenticatedCaller:
    configured = _parse_token_entries(cfg.worker_auth_tokens, default_prefix="worker")
    if not configured:
        if cfg.allow_unauthenticated_dev:
            return AuthenticatedCaller(owner_id="dev_worker", is_worker=True)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Worker authentication is required. Configure S2V_WORKER_AUTH_TOKENS on the server.",
        )

    presented = _extract_bearer(authorization)
    if not presented:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid worker Authorization: Bearer token.",
        )

    for worker_owner, expected_token in configured:
        if hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8")):
            return AuthenticatedCaller(owner_id=worker_owner, is_worker=True)

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid worker token.",
    )


def require_user_auth(
    authorization: Optional[str] = Header(default=None),
) -> AuthenticatedCaller:
    return authenticate_user_token(settings, authorization)


def require_worker_auth(
    authorization: Optional[str] = Header(default=None),
) -> AuthenticatedCaller:
    return authenticate_worker_token(settings, authorization)


def auth_is_enabled(cfg: BackendSettings = settings) -> bool:
    return bool(_parse_token_entries(cfg.api_auth_tokens, "user")) or not cfg.allow_unauthenticated_dev
