"""
Unit and Integration Tests for Firebase Authentication & Google Sign-In Flow.
"""
import os
import json
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src import auth_manager
from src import firebase_auth
from src.api import app


def test_firebase_config_and_validation(tmp_path, monkeypatch):
    """Verify Firebase config loading, env overrides, and completeness checks."""
    cfg_file = tmp_path / "firebase_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "apiKey": "",
                "authDomain": "infosys-tedtalk-project.firebaseapp.com",
                "projectId": "infosys-tedtalk-project",
                "appId": "",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("FIREBASE_API_KEY", raising=False)
    monkeypatch.delenv("FIREBASE_APP_ID", raising=False)

    cfg = firebase_auth.get_firebase_web_config(str(cfg_file))
    assert cfg["projectId"] == "infosys-tedtalk-project"
    assert firebase_auth.is_firebase_configured(cfg) is False

    monkeypatch.setenv("FIREBASE_API_KEY", "AIzaSyTestKey123")
    monkeypatch.setenv("FIREBASE_APP_ID", "1:646655804132:web:abc123")
    cfg_env = firebase_auth.get_firebase_web_config(str(cfg_file))
    assert firebase_auth.is_firebase_configured(cfg_env) is True


def test_verify_firebase_id_token_success_and_errors():
    """Verify Firebase ID token claim normalization and error handling."""
    with pytest.raises(ValueError):
        firebase_auth.verify_firebase_id_token("")

    fake_claims = {
        "user_id": "firebase_uid_123",
        "email": "GoogleUser@Gmail.com ",
        "email_verified": True,
        "name": "Google User",
        "picture": "https://example.com/avatar.png",
        "firebase": {"sign_in_provider": "google.com"},
    }
    with patch("src.firebase_auth.google_id_token.verify_firebase_token", return_value=fake_claims):
        res = firebase_auth.verify_firebase_id_token("header.payload.signature", project_id="infosys-tedtalk-project")

    assert res["uid"] == "firebase_uid_123"
    assert res["email"] == "googleuser@gmail.com"
    assert res["email_verified"] is True
    assert res["name"] == "Google User"
    assert res["provider"] == "Google (Firebase)"

    with patch("src.firebase_auth.google_id_token.verify_firebase_token", side_effect=RuntimeError("bad signature")):
        with pytest.raises(ValueError, match="Invalid Firebase ID token"):
            firebase_auth.verify_firebase_id_token("bad.token.value")


def test_one_time_auth_code_store():
    """Verify auth codes are single-use and expire cleanly."""
    store = firebase_auth.OneTimeAuthCodeStore(ttl_seconds=60)
    code = store.create_code({"user": {"email": "a@b.com"}, "is_new_user": True})
    assert store.consume_code(code) == {"user": {"email": "a@b.com"}, "is_new_user": True}
    # Second consumption must fail
    assert store.consume_code(code) is None

    short_store = firebase_auth.OneTimeAuthCodeStore(ttl_seconds=0)
    expired_code = short_store.create_code({"user": {"email": "a@b.com"}})
    time.sleep(0.01)
    assert short_store.consume_code(expired_code) is None


def test_redirect_url_validation():
    """Verify open-redirect protection on /auth/google next parameter."""
    assert firebase_auth.is_allowed_redirect_url("http://localhost:8501") is True
    assert firebase_auth.is_allowed_redirect_url("http://127.0.0.1:8501/?foo=bar") is True
    assert firebase_auth.is_allowed_redirect_url("https://evil.example.com/steal") is False
    assert firebase_auth.is_allowed_redirect_url("javascript:alert(1)") is False


def test_sync_firebase_user_preserves_existing_preferences(tmp_path, monkeypatch):
    """Verify syncing a Firebase user creates new records and preserves existing favorites/interests."""
    temp_db_file = tmp_path / "user_accounts.json"
    monkeypatch.setattr(auth_manager, "USERS_FILE", str(temp_db_file))

    first = auth_manager.sync_firebase_user(
        uid="uid_001",
        email="learner@gmail.com",
        name="TED Learner",
        photo_url="https://example.com/pic.jpg",
    )
    assert first["success"] is True
    assert first["is_new_user"] is True
    assert first["user"]["firebase_uid"] == "uid_001"

    auth_manager.toggle_user_favorite("learner@gmail.com", 1001)
    auth_manager.update_user_interests("learner@gmail.com", ["Psychology", "Design"])

    second = auth_manager.sync_firebase_user(
        uid="uid_001",
        email="learner@gmail.com",
        name="TED Learner Updated",
    )
    assert second["success"] is True
    assert second["is_new_user"] is False
    assert second["user"]["name"] == "TED Learner Updated"
    assert 1001 in second["user"]["favorites"]
    assert second["user"]["interests"] == ["Psychology", "Design"]


def test_fastapi_firebase_auth_endpoints(tmp_path, monkeypatch):
    """Integration test for /auth/google, /api/auth/firebase/verify, and /api/auth/firebase/exchange."""
    temp_db_file = tmp_path / "user_accounts.json"
    monkeypatch.setattr(auth_manager, "USERS_FILE", str(temp_db_file))
    monkeypatch.setenv("FIREBASE_API_KEY", "AIzaSyTestKey123")
    monkeypatch.setenv("FIREBASE_APP_ID", "1:646655804132:web:abc123")

    with TestClient(app) as client:
        # 1. Config endpoint
        cfg_resp = client.get("/api/auth/firebase/config")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["configured"] is True
        assert cfg_resp.json()["projectId"] == "infosys-tedtalk-project"
        assert cfg_resp.json()["providers"] == ["google"]

        # 2. Google Sign-In HTML page + 404 on removed/unknown providers
        page_resp = client.get("/auth/google?next=http://localhost:8501")
        assert page_resp.status_code == 200
        assert "Continue with Google" in page_resp.text
        assert "signInWithPopup" in page_resp.text
        assert "infosys-tedtalk-project" in page_resp.text

        empty_pw_resp = client.post("/api/auth/email/login", json={"email": "user@gmail.com", "password": ""})
        assert empty_pw_resp.status_code == 400
        assert isinstance(empty_pw_resp.json()["detail"], str)

        assert client.get("/auth/phone").status_code == 404
        assert client.get("/auth/apple").status_code == 404
        assert client.get("/auth/facebook").status_code == 404
        assert client.get("/auth/unknown").status_code == 404

        # 3. Verify endpoint with mocked Firebase ID token
        mocked_claims = {
            "uid": "fb_uid_999",
            "email": "firebase.tester@gmail.com",
            "email_verified": True,
            "name": "Firebase Tester",
            "picture": "https://example.com/fb.png",
            "sign_in_provider": "google.com",
            "provider": "Google (Firebase)",
        }
        with patch("src.firebase_auth.verify_firebase_id_token", return_value=mocked_claims):
            verify_resp = client.post(
                "/api/auth/firebase/verify",
                json={"id_token": "valid.mocked.firebase.jwt"},
            )
        assert verify_resp.status_code == 200
        v_data = verify_resp.json()
        assert v_data["success"] is True
        assert "auth_code" in v_data
        assert "password_hash" not in v_data["user"]
        assert v_data["user"]["email"] == "firebase.tester@gmail.com"

        # 4. Exchange auth code (succeeds once, fails on replay)
        ex_resp = client.post("/api/auth/firebase/exchange", json={"auth_code": v_data["auth_code"]})
        assert ex_resp.status_code == 200
        assert ex_resp.json()["user"]["firebase_uid"] == "fb_uid_999"

        replay_resp = client.post("/api/auth/firebase/exchange", json={"auth_code": v_data["auth_code"]})
        assert replay_resp.status_code == 401

        # 5. Invalid token returns 401
        with patch("src.firebase_auth.verify_firebase_id_token", side_effect=ValueError("Token expired")):
            bad_resp = client.post("/api/auth/firebase/verify", json={"id_token": "expired.mocked.jwt"})
        assert bad_resp.status_code == 401


def test_local_password_reset_lifecycle(tmp_path, monkeypatch):
    """Verify local password reset token creation, verification, consumption, and replay rejection."""
    temp_db_file = tmp_path / "user_accounts.json"
    monkeypatch.setattr(auth_manager, "USERS_FILE", str(temp_db_file))

    auth_manager.register_user("Reset User", "reset.user@gmail.com", "OldPass123")
    tok_res = auth_manager.create_password_reset_token("reset.user@gmail.com")
    assert tok_res["success"] is True
    token = tok_res["token"]

    check = auth_manager.verify_password_reset_token(token)
    assert check["valid"] is True
    assert check["email"] == "reset.user@gmail.com"

    # Short password must be rejected without consuming token
    bad_reset = auth_manager.consume_password_reset_token(token, "123")
    assert bad_reset["success"] is False
    assert auth_manager.verify_password_reset_token(token)["valid"] is True

    # Valid reset updates password and invalidates token
    ok_reset = auth_manager.consume_password_reset_token(token, "NewPass456")
    assert ok_reset["success"] is True
    assert auth_manager.verify_password_reset_token(token)["valid"] is False
    assert auth_manager.authenticate_user("reset.user@gmail.com", "NewPass456")["success"] is True
    assert auth_manager.authenticate_user("reset.user@gmail.com", "OldPass123")["success"] is False


def test_extract_reset_code_from_url():
    """Verify extraction of oobCode or token from pasted reset URLs."""
    assert firebase_auth._extract_reset_code("abc123") == "abc123"
    assert (
        firebase_auth._extract_reset_code(
            "https://infosys-tedtalk-project.firebaseapp.com/__/auth/action?mode=resetPassword&oobCode=XYZ_OOB_99&apiKey=k"
        )
        == "XYZ_OOB_99"
    )
    assert firebase_auth._extract_reset_code("http://localhost:8000/auth/reset-password?token=TOK_11") == "TOK_11"


def test_fastapi_email_and_password_reset_endpoints(tmp_path, monkeypatch):
    """Integration test for Email/Password signup, login, forgot password, verify, and reset endpoints."""
    temp_db_file = tmp_path / "user_accounts.json"
    monkeypatch.setattr(auth_manager, "USERS_FILE", str(temp_db_file))
    monkeypatch.setenv("FIREBASE_API_KEY", "AIzaSyTestKey123")
    monkeypatch.setenv("FIREBASE_APP_ID", "1:646655804132:web:abc123")

    with TestClient(app) as client:
        # 1. Reset password HTML page is not shadowed by /auth/{provider}
        reset_html = client.get("/auth/reset-password?oobCode=SAMPLE_OOB")
        assert reset_html.status_code == 200
        assert "Update Password" in reset_html.text
        assert "SAMPLE_OOB" in reset_html.text

        # 2. Local-only account forgot/verify/reset flow (Firebase returns EMAIL_NOT_FOUND)
        auth_manager.register_user("Local User", "local.only@gmail.com", "Initial123")
        with patch(
            "src.firebase_auth.firebase_send_password_reset_email",
            side_effect=ValueError("EMAIL_NOT_FOUND: No account found."),
        ):
            forgot_local = client.post("/api/auth/password/forgot", json={"email": "local.only@gmail.com"})
        assert forgot_local.status_code == 200
        fl_data = forgot_local.json()
        assert fl_data["delivery"] == "local_token"
        local_token = fl_data["reset_token"]

        verify_local = client.get(f"/api/auth/password/verify?reset_code={local_token}")
        assert verify_local.status_code == 200
        assert verify_local.json()["method"] == "local"

        # Mismatched confirm_password fails cleanly
        mismatch = client.post(
            "/api/auth/password/reset",
            json={"reset_code": local_token, "new_password": "NewPass999", "confirm_password": "Other999"},
        )
        assert mismatch.status_code == 400

        reset_local = client.post(
            "/api/auth/password/reset",
            json={"reset_code": local_token, "new_password": "NewPass999", "confirm_password": "NewPass999"},
        )
        assert reset_local.status_code == 200
        assert reset_local.json()["method"] == "local"
        assert auth_manager.authenticate_user("local.only@gmail.com", "NewPass999")["success"] is True

        # 3. Firebase Email signup, login, forgot password, and oobCode reset (mocked REST calls)
        with patch(
            "src.firebase_auth.firebase_email_signup",
            return_value={
                "uid": "fb_email_uid_1",
                "email": "fb.email@gmail.com",
                "name": "FB Email User",
                "id_token": "tok",
                "provider": "Email & Password (Firebase)",
            },
        ):
            su_resp = client.post(
                "/api/auth/email/signup",
                json={"name": "FB Email User", "email": "fb.email@gmail.com", "password": "Secret123"},
            )
        assert su_resp.status_code == 200
        assert su_resp.json()["auth_backend"] == "firebase"
        assert "password_hash" not in su_resp.json()["user"]

        with patch(
            "src.firebase_auth.firebase_email_signin",
            return_value={
                "uid": "fb_email_uid_1",
                "email": "fb.email@gmail.com",
                "name": "FB Email User",
                "id_token": "tok",
                "provider": "Email & Password (Firebase)",
            },
        ):
            li_resp = client.post(
                "/api/auth/email/login",
                json={"email": "fb.email@gmail.com", "password": "Secret123"},
            )
        assert li_resp.status_code == 200
        assert li_resp.json()["user"]["email"] == "fb.email@gmail.com"

        with patch(
            "src.firebase_auth.firebase_send_password_reset_email",
            return_value={"success": True, "email": "fb.email@gmail.com"},
        ):
            fp_resp = client.post("/api/auth/password/forgot", json={"email": "fb.email@gmail.com"})
        assert fp_resp.status_code == 200
        assert fp_resp.json()["delivery"] == "firebase_email"
        assert fp_resp.json()["firebase_email_sent"] is True

        with patch(
            "src.firebase_auth.firebase_confirm_password_reset",
            return_value={"success": True, "email": "fb.email@gmail.com"},
        ):
            rp_resp = client.post(
                "/api/auth/password/reset",
                json={
                    "reset_code": "https://infosys-tedtalk-project.firebaseapp.com/__/auth/action?mode=resetPassword&oobCode=OOB_LIVE_123",
                    "new_password": "UpdatedPass789",
                    "confirm_password": "UpdatedPass789",
                },
            )
        assert rp_resp.status_code == 200
        assert rp_resp.json()["method"] == "firebase"
        assert auth_manager.authenticate_user("fb.email@gmail.com", "UpdatedPass789")["success"] is True
