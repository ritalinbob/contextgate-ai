"""JWT authentication and RBAC authorization dependencies."""

from datetime import datetime, timedelta, timezone
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from jwt import PyJWTError

from contextgate.config import Settings, get_settings
from contextgate.models import UserContext

ALLOWED_DEMO_ROLES: tuple[str, ...] = ("public", "engineering", "hr", "admin")
REVIEWER_ROLES: frozenset[str] = frozenset({"hr", "admin"})

_bearer_scheme = HTTPBearer(auto_error=False)


def create_access_token(
    user_id: str,
    roles: list[str],
    settings: Settings,
    expires_minutes: int = 120,
) -> str:
    """Mint a signed HS256 JWT carrying subject and RBAC roles."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "roles": roles,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> UserContext:
    """Validate JWT signature/expiry and return UserContext."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        ) from exc

    sub = payload.get("sub")
    roles = payload.get("roles")
    if (
        not isinstance(sub, str)
        or not sub
        or not isinstance(roles, list)
        or not roles
        or not all(isinstance(r, str) and r.strip() for r in roles)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token claims",
        )
    return UserContext(user_id=sub, roles=[r.strip() for r in roles])


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> UserContext:
    """FastAPI dependency extracting the authenticated caller."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )
    return decode_access_token(credentials.credentials, settings)


def require_reviewer(
    user: UserContext = Depends(get_current_user),
) -> UserContext:
    """FastAPI dependency enforcing HR or Admin reviewer privileges."""
    if not (REVIEWER_ROLES & set(user.roles)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer role required",
        )
    return user
