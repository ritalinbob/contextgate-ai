import jwt
import pytest
from fastapi import HTTPException

from contextgate.auth import (
    ALLOWED_DEMO_ROLES,
    create_access_token,
    decode_access_token,
    get_current_user,
    require_reviewer,
)
from contextgate.config import Settings
from contextgate.models import UserContext

_TEST_SECRET = "super-secret-jwt-key-1234567890-abcdef"


def test_jwt_roundtrip_and_demo_roles():
    assert ALLOWED_DEMO_ROLES == ("public", "engineering", "hr", "admin")
    settings = Settings(jwt_secret=_TEST_SECRET)
    token = create_access_token("eng-1", ["engineering"], settings)
    user = decode_access_token(token, settings)
    assert user.user_id == "eng-1"
    assert user.roles == ["engineering"]


def test_expired_and_tampered_tokens_raise_401():
    settings = Settings(jwt_secret=_TEST_SECRET)
    expired = create_access_token("eng-1", ["engineering"], settings, expires_minutes=-1)
    with pytest.raises(HTTPException) as exc_exp:
        decode_access_token(expired, settings)
    assert exc_exp.value.status_code == 401

    other_settings = Settings(jwt_secret="wrong-secret-key-0987654321-abcdefgh")
    valid = create_access_token("eng-1", ["engineering"], settings)
    with pytest.raises(HTTPException) as exc_tampered:
        decode_access_token(valid, other_settings)
    assert exc_tampered.value.status_code == 401


def test_non_string_or_empty_roles_claim_raises_401():
    settings = Settings(jwt_secret=_TEST_SECRET)
    for bad_roles in ([123], [""], ["engineering", ""]):
        tok = jwt.encode(
            {"sub": "u1", "roles": bad_roles},
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
        with pytest.raises(HTTPException) as exc:
            decode_access_token(tok, settings)
        assert exc.value.status_code == 401


def test_missing_bearer_header_raises_401():
    settings = Settings(jwt_secret=_TEST_SECRET)
    with pytest.raises(HTTPException) as exc_missing:
        get_current_user(credentials=None, settings=settings)
    assert exc_missing.value.status_code == 401


def test_require_reviewer_allows_hr_and_admin_blocks_others():
    hr_user = UserContext(user_id="hr-1", roles=["hr"])
    admin_user = UserContext(user_id="adm-1", roles=["admin"])
    assert require_reviewer(hr_user) == hr_user
    assert require_reviewer(admin_user) == admin_user

    for role in ("public", "engineering"):
        with pytest.raises(HTTPException) as exc_denied:
            require_reviewer(UserContext(user_id="u", roles=[role]))
        assert exc_denied.value.status_code == 403
