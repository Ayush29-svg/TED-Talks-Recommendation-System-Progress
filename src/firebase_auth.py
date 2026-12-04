"""
Firebase Authentication Helper for TalkWise
Provides Firebase Web SDK configuration loading, cryptographic ID token verification,
one-time auth code exchange for Streamlit, and the Google Sign-In browser page.
"""
import os
import html
import json
import time
import socket
import secrets
import threading
import urllib.parse
from typing import Any, Dict, List, Optional

import requests as http_requests
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "firebase_config.json")
DEFAULT_PROJECT_ID = "infosys-tedtalk-project"
DEFAULT_MESSAGING_SENDER_ID = "646655804132"


def get_firebase_web_config(config_path: Optional[str] = None) -> Dict[str, str]:
    """Load public Firebase Web SDK configuration from file and environment variables."""
    file_cfg: Dict[str, Any] = {}
    path = config_path or os.environ.get("FIREBASE_CONFIG_PATH", DEFAULT_CONFIG_PATH)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    file_cfg = loaded
        except Exception:
            file_cfg = {}

    project_id = (
        os.environ.get("FIREBASE_PROJECT_ID", "").strip()
        or str(file_cfg.get("projectId", "")).strip()
        or DEFAULT_PROJECT_ID
    )
    auth_domain = (
        os.environ.get("FIREBASE_AUTH_DOMAIN", "").strip()
        or str(file_cfg.get("authDomain", "")).strip()
        or f"{project_id}.firebaseapp.com"
    )
    storage_bucket = (
        os.environ.get("FIREBASE_STORAGE_BUCKET", "").strip()
        or str(file_cfg.get("storageBucket", "")).strip()
        or f"{project_id}.firebasestorage.app"
    )
    messaging_sender_id = (
        os.environ.get("FIREBASE_MESSAGING_SENDER_ID", "").strip()
        or str(file_cfg.get("messagingSenderId", "")).strip()
        or DEFAULT_MESSAGING_SENDER_ID
    )
    api_key = (
        os.environ.get("FIREBASE_API_KEY", "").strip()
        or str(file_cfg.get("apiKey", "")).strip()
    )
    app_id = (
        os.environ.get("FIREBASE_APP_ID", "").strip()
        or str(file_cfg.get("appId", "")).strip()
    )

    return {
        "apiKey": api_key,
        "authDomain": auth_domain,
        "projectId": project_id,
        "storageBucket": storage_bucket,
        "messagingSenderId": messaging_sender_id,
        "appId": app_id,
    }


def is_firebase_configured(config: Optional[Dict[str, str]] = None) -> bool:
    """Return True when required Firebase Web SDK fields are populated."""
    cfg = config if config is not None else get_firebase_web_config()
    required = ("apiKey", "authDomain", "projectId", "appId")
    for key in required:
        val = str(cfg.get(key, "")).strip()
        if not val or val.startswith("YOUR_") or val.startswith("REPLACE_"):
            return False
    return True


FIREBASE_PROVIDERS: Dict[str, Dict[str, str]] = {
    "google": {
        "key": "google",
        "sign_in_provider": "google.com",
        "label": "Google (Firebase)",
        "display_name": "Google",
        "button_text": "Continue with Google",
        "console_hint": "Ensure Google is enabled in Firebase Console > Authentication > Sign-in method.",
        "icon_svg": (
            '<svg width="20" height="20" viewBox="0 0 48 48" aria-hidden="true">'
            '<path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>'
            '<path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>'
            '<path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>'
            '<path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>'
            '</svg>'
        ),
    },
}

PROVIDER_LABELS_BY_ID: Dict[str, str] = {
    meta["sign_in_provider"]: meta["label"]
    for meta in FIREBASE_PROVIDERS.values()
}


def verify_firebase_id_token(
    id_token_str: str,
    project_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify a Firebase ID token against Google's public certs and return user claims."""
    if not id_token_str or not id_token_str.strip():
        raise ValueError("Missing Firebase ID token.")

    target_project = project_id or get_firebase_web_config().get("projectId") or DEFAULT_PROJECT_ID
    request_adapter = google_requests.Request()
    try:
        claims = google_id_token.verify_firebase_token(
            id_token_str.strip(),
            request_adapter,
            audience=target_project,
        )
    except Exception as exc:
        raise ValueError(f"Invalid Firebase ID token: {exc}") from exc

    if not claims:
        raise ValueError("Empty claims returned from Firebase ID token.")

    uid = claims.get("user_id") or claims.get("sub")
    email = (claims.get("email") or "").strip().lower()
    if not uid or not email:
        raise ValueError("Firebase ID token is missing required user_id or email claims.")

    firebase_info = claims.get("firebase") or {}
    sign_in_provider = firebase_info.get("sign_in_provider", "google.com")
    provider_label = PROVIDER_LABELS_BY_ID.get(sign_in_provider, f"Firebase ({sign_in_provider})")

    return {
        "uid": uid,
        "email": email,
        "email_verified": bool(claims.get("email_verified", False)),
        "name": (claims.get("name") or email.split("@")[0]).strip(),
        "picture": (claims.get("picture") or "").strip(),
        "sign_in_provider": sign_in_provider,
        "provider": provider_label,
    }


class OneTimeAuthCodeStore:
    """Thread-safe, short-lived single-use auth code store for Streamlit redirects."""

    def __init__(self, ttl_seconds: int = 120):
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._codes: Dict[str, Dict[str, Any]] = {}

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, v in self._codes.items() if v["expires_at"] <= now]
        for key in expired:
            self._codes.pop(key, None)

    def create_code(self, payload: Dict[str, Any]) -> str:
        """Create and store a single-use auth code mapped to a verified user payload."""
        code = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock:
            self._purge_expired(now)
            self._codes[code] = {
                "payload": payload,
                "expires_at": now + self.ttl_seconds,
            }
        return code

    def consume_code(self, code: str) -> Optional[Dict[str, Any]]:
        """Consume and return the payload for a valid code, or None if missing/expired."""
        if not code:
            return None
        now = time.time()
        with self._lock:
            self._purge_expired(now)
            entry = self._codes.pop(code, None)
        if not entry or entry["expires_at"] <= now:
            return None
        return entry["payload"]


def is_allowed_redirect_url(url: str) -> bool:
    """Validate redirect URLs to prevent open redirects (allows local Streamlit origins or configured hosts)."""
    if not url:
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    hostname = (parsed.hostname or "").lower()
    if hostname in ("localhost", "127.0.0.1"):
        return True
    allowed_env = os.environ.get("ALLOWED_REDIRECT_ORIGINS", "")
    allowed_origins = {o.strip().rstrip("/") for o in allowed_env.split(",") if o.strip()}
    origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
    return origin in allowed_origins


def _render_auth_page_shell(
    firebase_config: Dict[str, str],
    redirect_url: str,
    title: str,
    subtitle: str,
    body_html: str,
    module_script: str,
) -> str:
    """Shared HTML/CSS shell for TalkWise Firebase Sign-In pages."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #111827 100%);
      color: #f8fafc;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }}
    .card {{
      width: 100%;
      max-width: 440px;
      background: #ffffff;
      color: #0f172a;
      border-radius: 18px;
      padding: 36px 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
      text-align: center;
    }}
    .logo {{
      font-size: 1.9rem;
      font-weight: 800;
      letter-spacing: -0.5px;
      margin-bottom: 6px;
    }}
    .logo span {{ color: #e62b1e; }}
    .subtitle {{
      color: #475569;
      font-size: 0.95rem;
      margin-bottom: 22px;
      line-height: 1.5;
    }}
    .oauth-btn, .primary-btn {{
      width: 100%;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 12px;
      padding: 13px 20px;
      border-radius: 10px;
      border: 1px solid #cbd5e1;
      background: #ffffff;
      color: #0f172a;
      font-size: 0.98rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .primary-btn {{
      background: #e62b1e;
      color: #ffffff;
      border-color: #e62b1e;
    }}
    .oauth-btn:hover:not(:disabled) {{
      background: #f8fafc;
      border-color: #94a3b8;
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    }}
    .primary-btn:hover:not(:disabled) {{
      background: #c82318;
    }}
    .oauth-btn:disabled, .primary-btn:disabled {{
      opacity: 0.6;
      cursor: not-allowed;
    }}
    .field-group {{
      text-align: left;
      margin-bottom: 14px;
    }}
    .field-label {{
      display: block;
      font-size: 0.84rem;
      font-weight: 600;
      color: #334155;
      margin-bottom: 6px;
    }}
    .text-input {{
      width: 100%;
      padding: 11px 14px;
      border-radius: 9px;
      border: 1px solid #cbd5e1;
      font-size: 0.96rem;
      font-family: inherit;
      color: #0f172a;
    }}
    .text-input:focus {{
      outline: none;
      border-color: #e62b1e;
      box-shadow: 0 0 0 3px rgba(230, 43, 30, 0.12);
    }}
    .field-hint {{
      font-size: 0.78rem;
      color: #64748b;
      margin-top: 5px;
    }}
    .status {{
      margin-top: 18px;
      font-size: 0.88rem;
      color: #475569;
      min-height: 22px;
      line-height: 1.45;
    }}
    .status.error {{
      color: #b91c1c;
      background: #fef2f2;
      border: 1px solid #fecaca;
      border-radius: 8px;
      padding: 10px 12px;
      text-align: left;
    }}
    .status.success {{
      color: #15803d;
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .back-link {{
      display: inline-block;
      margin-top: 20px;
      font-size: 0.86rem;
      color: #64748b;
      text-decoration: none;
    }}
    .back-link:hover {{ color: #0f172a; text-decoration: underline; }}
    .project-pill {{
      display: inline-block;
      margin-bottom: 18px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      background: #f1f5f9;
      color: #334155;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="logo">TalkWise<span>.</span></div>
    <div class="project-pill">Firebase Authentication &bull; {firebase_config.get("projectId", DEFAULT_PROJECT_ID)}</div>
    <p class="subtitle">{subtitle}</p>
    {body_html}
    <div id="statusBox" class="status"></div>
    <a id="backLink" class="back-link" href="{redirect_url}">&larr; Return to TalkWise</a>
  </div>
  <script type="module">
    {module_script}
  </script>
</body>
</html>
"""


def render_provider_signin_html(
    firebase_config: Dict[str, str],
    redirect_url: str,
    provider_key: str = "google",
    verify_path: str = "/api/auth/firebase/verify",
) -> str:
    """Render a Firebase Sign-In page for Google Sign-In."""
    normalized_key = provider_key.strip().lower()
    if normalized_key not in FIREBASE_PROVIDERS:
        raise ValueError(f"Unsupported Firebase auth provider: {provider_key}")

    provider_meta = FIREBASE_PROVIDERS[normalized_key]
    display_name = provider_meta["display_name"]
    button_text = provider_meta["button_text"]
    icon_svg = provider_meta["icon_svg"]
    console_hint = provider_meta["console_hint"]

    config_json = json.dumps(firebase_config)
    redirect_json = json.dumps(redirect_url)
    verify_json = json.dumps(verify_path)
    provider_key_json = json.dumps(normalized_key)
    display_name_json = json.dumps(display_name)
    console_hint_json = json.dumps(console_hint)
    configured = is_firebase_configured(firebase_config)
    config_flag_json = json.dumps(configured)

    shared_helpers_js = f"""
    import {{ initializeApp }} from "https://www.gstatic.com/firebasejs/11.10.0/firebase-app.js";
    import {{
      getAuth,
      GoogleAuthProvider,
      signInWithPopup,
      signInWithRedirect,
      getRedirectResult
    }} from "https://www.gstatic.com/firebasejs/11.10.0/firebase-auth.js";

    const firebaseConfig = {config_json};
    const redirectUrl = {redirect_json};
    const verifyPath = {verify_json};
    const providerKey = {provider_key_json};
    const displayName = {display_name_json};
    const consoleHint = {console_hint_json};
    const isConfigured = {config_flag_json};
    const statusBox = document.getElementById("statusBox");

    function setStatus(message, type = "") {{
      statusBox.className = "status" + (type ? " " + type : "");
      statusBox.textContent = message;
    }}

    async function completeBackendLogin(user) {{
      setStatus(`Verifying ${{displayName}} identity with TalkWise backend...`);
      const idToken = await user.getIdToken();
      const resp = await fetch(verifyPath, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ id_token: idToken }})
      }});
      const data = await resp.json();
      if (!resp.ok || !data.auth_code) {{
        throw new Error(data.detail || "Backend verification failed.");
      }}
      setStatus("Signed in! Redirecting back to TalkWise...", "success");
      const target = new URL(redirectUrl);
      target.searchParams.set("auth_code", data.auth_code);
      window.location.replace(target.toString());
    }}
    """

    body_html = f"""
    <button id="providerSignInBtn" class="oauth-btn" type="button">
      {icon_svg}
      <span>{button_text}</span>
    </button>
    """
    oauth_js = shared_helpers_js + """
    const btn = document.getElementById("providerSignInBtn");

    function buildProvider(key) {
      if (key === "google") {
        const p = new GoogleAuthProvider();
        p.setCustomParameters({ prompt: "select_account" });
        return p;
      }
      throw new Error("Unsupported OAuth provider: " + key);
    }

    if (!isConfigured) {
      btn.disabled = true;
      setStatus(
        "Firebase Web SDK config (apiKey / appId) is not configured yet in firebase_config.json or environment variables.",
        "error"
      );
    } else {
      const app = initializeApp(firebaseConfig);
      const auth = getAuth(app);
      const provider = buildProvider(providerKey);

      getRedirectResult(auth)
        .then(async (result) => {
          if (result && result.user) {
            btn.disabled = true;
            await completeBackendLogin(result.user);
          }
        })
        .catch((err) => {
          setStatus(`${displayName} Sign-In error: ${err.code || err.message}`, "error");
        });

      btn.addEventListener("click", async () => {
        btn.disabled = true;
        setStatus(`Opening ${displayName} Sign-In...`);
        try {
          const result = await signInWithPopup(auth, provider);
          await completeBackendLogin(result.user);
        } catch (err) {
          if (err && err.code === "auth/popup-blocked") {
            setStatus("Popup blocked by browser. Switching to redirect sign-in...");
            await signInWithRedirect(auth, provider);
            return;
          }
          btn.disabled = false;
          if (err && err.code === "auth/unauthorized-domain") {
            setStatus(
              "Unauthorized domain (auth/unauthorized-domain). Ensure '" + window.location.hostname + "' is in Firebase Console > Authentication > Settings > Authorized domains.",
              "error"
            );
          } else if (err && err.code === "auth/operation-not-allowed") {
            setStatus(
              `${displayName} Sign-In blocked (${err.message || err.code}). ${consoleHint}`,
              "error"
            );
          } else if (err && err.code === "auth/account-exists-with-different-credential") {
            setStatus(
              "An account already exists with this email using another sign-in provider. Sign in with that provider first.",
              "error"
            );
          } else {
            setStatus(err.message || `${displayName} Sign-In failed. Please try again.`, "error");
          }
        }
      });
    }
    """
    return _render_auth_page_shell(
        firebase_config=firebase_config,
        redirect_url=redirect_url,
        title=f"TalkWise - Sign in with {display_name}",
        subtitle=f"Sign in with your {display_name} account to unlock personalized TED Talk recommendations.",
        body_html=body_html,
        module_script=oauth_js,
    )


def render_google_signin_html(
    firebase_config: Dict[str, str],
    redirect_url: str,
    verify_path: str = "/api/auth/firebase/verify",
) -> str:
    """Backward-compatible wrapper for rendering the Google Sign-In page."""
    return render_provider_signin_html(
        firebase_config=firebase_config,
        redirect_url=redirect_url,
        provider_key="google",
        verify_path=verify_path,
    )


def render_inline_google_oauth_widget(
    firebase_config: Dict[str, str],
    redirect_url: str,
    dark_mode: bool = False,
) -> str:
    """Render an embeddable Google Sign-In button that sends Firebase ID tokens directly back to Streamlit."""
    meta = FIREBASE_PROVIDERS["google"]
    config_json = json.dumps(firebase_config)
    redirect_json = json.dumps(redirect_url)
    bg = "#1c1c1e" if dark_mode else "#ffffff"
    fg = "#f5f5f5" if dark_mode else "#121212"
    border = "#2a2a2e" if dark_mode else "#d4d4d4"
    err_fg = "#fca5a5" if dark_mode else "#b91c1c"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      background: transparent;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    .oauth-btn {{
      width: 100%;
      height: 44px;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      border-radius: 6px;
      border: 1px solid {border};
      background: {bg};
      color: {fg};
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
      box-sizing: border-box;
      transition: border-color 0.15s ease;
    }}
    .oauth-btn:hover {{
      border-color: #eb0028;
    }}
    .oauth-btn:disabled {{
      opacity: 0.65;
      cursor: wait;
    }}
    .hint {{
      margin-top: 6px;
      font-size: 0.78rem;
      color: {err_fg};
      text-align: center;
      line-height: 1.35;
      min-height: 16px;
    }}
  </style>
</head>
<body>
  <button id="stGoogleBtn" class="oauth-btn" type="button">
    {meta["icon_svg"]}
    <span>{html.escape(meta["button_text"])}</span>
  </button>
  <div id="stGoogleStatus" class="hint"></div>
  <script type="module">
    import {{ initializeApp }} from "https://www.gstatic.com/firebasejs/11.10.0/firebase-app.js";
    import {{
      getAuth,
      GoogleAuthProvider,
      signInWithPopup,
      signInWithRedirect,
      getRedirectResult
    }} from "https://www.gstatic.com/firebasejs/11.10.0/firebase-auth.js";

    const firebaseConfig = {config_json};
    const redirectUrl = {redirect_json};
    const btn = document.getElementById("stGoogleBtn");
    const statusEl = document.getElementById("stGoogleStatus");

    function completeLogin(idToken) {{
      const baseTarget = redirectUrl || window.top.location.origin;
      const target = new URL(baseTarget);
      target.searchParams.set("fb_id_token", idToken);
      (window.top || window).location.replace(target.toString());
    }}

    const app = initializeApp(firebaseConfig);
    const auth = getAuth(app);
    const provider = new GoogleAuthProvider();
    provider.setCustomParameters({{ prompt: "select_account" }});

    getRedirectResult(auth).then(async (res) => {{
      if (res && res.user) {{
        btn.disabled = true;
        statusEl.textContent = "Completing Google Sign-In...";
        completeLogin(await res.user.getIdToken());
      }}
    }}).catch((err) => {{
      statusEl.textContent = err.message || "Google Sign-In failed.";
    }});

    btn.addEventListener("click", async () => {{
      btn.disabled = true;
      statusEl.textContent = "Opening Google Sign-In...";
      try {{
        const res = await signInWithPopup(auth, provider);
        completeLogin(await res.user.getIdToken());
      }} catch (err) {{
        if (err && err.code === "auth/popup-blocked") {{
          statusEl.textContent = "Redirecting to Google Sign-In...";
          await signInWithRedirect(auth, provider);
          return;
        }}
        btn.disabled = false;
        if (err && err.code === "auth/unauthorized-domain") {{
          statusEl.textContent = "Add '" + (window.top || window).location.hostname + "' to Firebase Authorized Domains to finish Google Sign-In.";
        }} else {{
          statusEl.textContent = (err && err.message) ? err.message : "Google Sign-In failed.";
        }}
      }}
    }});
  </script>
</body>
</html>"""


IDENTITY_TOOLKIT_BASE = "https://identitytoolkit.googleapis.com/v1"

FIREBASE_REST_ERRORS: Dict[str, str] = {
    "EMAIL_EXISTS": "An account with this email already exists. Please sign in or reset your password.",
    "EMAIL_NOT_FOUND": "No account found with this email address.",
    "INVALID_PASSWORD": "Incorrect password. Please try again or use Forgot Password.",
    "INVALID_LOGIN_CREDENTIALS": "Invalid email or password. Please try again or use Forgot Password.",
    "WEAK_PASSWORD": "Password must be at least 6 characters long.",
    "INVALID_EMAIL": "Please enter a valid email address.",
    "INVALID_OOB_CODE": "This password reset code is invalid or has already been used.",
    "EXPIRED_OOB_CODE": "This password reset code has expired. Please request a new one.",
    "USER_DISABLED": "This account has been disabled.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "Too many attempts. Please wait a moment and try again.",
    "OPERATION_NOT_ALLOWED": "Email/Password sign-in is not enabled in Firebase Authentication.",
}


def _extract_reset_code(raw_code: str) -> str:
    """Extract oobCode or token if the user pasted a full Firebase/TalkWise reset URL."""
    cleaned = (raw_code or "").strip()
    if "oobCode=" in cleaned or "token=" in cleaned:
        parsed = urllib.parse.urlparse(cleaned)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("oobCode"):
            return qs["oobCode"][0].strip()
        if qs.get("token"):
            return qs["token"][0].strip()
    return cleaned


def _identity_toolkit_post(
    endpoint: str,
    payload: Dict[str, Any],
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Call Firebase Auth Identity Toolkit REST API and normalize error responses."""
    key = (api_key or get_firebase_web_config().get("apiKey") or "").strip()
    if not key:
        raise ValueError("Firebase Web API key is not configured.")

    url = f"{IDENTITY_TOOLKIT_BASE}/{endpoint}?key={urllib.parse.quote(key, safe='')}"
    try:
        resp = http_requests.post(url, json=payload, timeout=10)
    except http_requests.RequestException as exc:
        raise ValueError(f"Could not reach Firebase Authentication service: {exc}") from exc

    data = resp.json() if resp.content else {}
    if resp.status_code >= 400:
        raw_msg = str((data.get("error") or {}).get("message") or "Firebase Auth request failed.")
        code_key = raw_msg.split(":")[0].strip()
        friendly = FIREBASE_REST_ERRORS.get(code_key, raw_msg)
        raise ValueError(f"{code_key}: {friendly}")
    return data


def firebase_email_signup(
    email: str,
    password: str,
    display_name: str = "",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a Firebase Auth Email/Password user via Identity Toolkit REST API."""
    cfg = get_firebase_web_config()
    key = api_key or cfg.get("apiKey", "")
    data = _identity_toolkit_post(
        "accounts:signUp",
        {"email": email.strip().lower(), "password": password, "returnSecureToken": True},
        api_key=key,
    )
    id_token = data.get("idToken", "")
    clean_name = display_name.strip()
    if id_token and clean_name:
        try:
            _identity_toolkit_post(
                "accounts:update",
                {"idToken": id_token, "displayName": clean_name, "returnSecureToken": False},
                api_key=key,
            )
        except ValueError:
            pass
    return {
        "uid": data.get("localId", ""),
        "email": (data.get("email") or email).strip().lower(),
        "name": clean_name or email.strip().split("@")[0],
        "id_token": id_token,
        "provider": "Email & Password (Firebase)",
    }


def firebase_email_signin(
    email: str,
    password: str,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Authenticate a Firebase Auth Email/Password user via Identity Toolkit REST API."""
    cfg = get_firebase_web_config()
    key = api_key or cfg.get("apiKey", "")
    data = _identity_toolkit_post(
        "accounts:signInWithPassword",
        {"email": email.strip().lower(), "password": password, "returnSecureToken": True},
        api_key=key,
    )
    clean_email = (data.get("email") or email).strip().lower()
    return {
        "uid": data.get("localId", ""),
        "email": clean_email,
        "name": (data.get("displayName") or clean_email.split("@")[0]).strip(),
        "id_token": data.get("idToken", ""),
        "provider": "Email & Password (Firebase)",
    }


def firebase_send_password_reset_email(
    email: str,
    continue_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a Firebase password reset email via Identity Toolkit accounts:sendOobCode."""
    payload: Dict[str, Any] = {
        "requestType": "PASSWORD_RESET",
        "email": email.strip().lower(),
    }
    if continue_url:
        payload["continueUrl"] = continue_url
    data = _identity_toolkit_post("accounts:sendOobCode", payload, api_key=api_key)
    return {"success": True, "email": data.get("email", email.strip().lower())}


def firebase_verify_password_reset_code(oob_code: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Verify a Firebase password reset oobCode without consuming it."""
    code = _extract_reset_code(oob_code)
    if not code:
        raise ValueError("INVALID_OOB_CODE: Missing password reset code.")
    data = _identity_toolkit_post("accounts:resetPassword", {"oobCode": code}, api_key=api_key)
    return {"valid": True, "email": (data.get("email") or "").strip().lower()}


def firebase_confirm_password_reset(
    oob_code: str,
    new_password: str,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Complete a Firebase password reset using oobCode and new_password."""
    code = _extract_reset_code(oob_code)
    if not code:
        raise ValueError("INVALID_OOB_CODE: Missing password reset code.")
    if len(new_password or "") < 6:
        raise ValueError("WEAK_PASSWORD: Password must be at least 6 characters long.")
    data = _identity_toolkit_post(
        "accounts:resetPassword",
        {"oobCode": code, "newPassword": new_password},
        api_key=api_key,
    )
    return {"success": True, "email": (data.get("email") or "").strip().lower()}


def render_password_reset_html(
    firebase_config: Dict[str, str],
    redirect_url: str,
    initial_code: str = "",
) -> str:
    """Render the TalkWise password reset web page supporting Firebase oobCode and local reset tokens."""
    initial_code_json = json.dumps(initial_code)
    redirect_json = json.dumps(redirect_url)
    body_html = """
    <div id="resetForm">
      <div class="field-group">
        <label class="field-label" for="codeInput">Reset Code / Token</label>
        <input id="codeInput" class="text-input" type="text" placeholder="Paste oobCode or reset token" />
      </div>
      <div class="field-group">
        <label class="field-label" for="newPassInput">New Password</label>
        <input id="newPassInput" class="text-input" type="password" placeholder="Minimum 6 characters" autocomplete="new-password" />
      </div>
      <div class="field-group">
        <label class="field-label" for="confirmPassInput">Confirm New Password</label>
        <input id="confirmPassInput" class="text-input" type="password" placeholder="Re-enter new password" autocomplete="new-password" />
      </div>
      <button id="resetSubmitBtn" class="primary-btn" type="button">Update Password</button>
    </div>
    """
    reset_js = f"""
    const initialCode = {initial_code_json};
    const redirectUrl = {redirect_json};
    const codeInput = document.getElementById("codeInput");
    const newPassInput = document.getElementById("newPassInput");
    const confirmPassInput = document.getElementById("confirmPassInput");
    const resetBtn = document.getElementById("resetSubmitBtn");
    const statusBox = document.getElementById("statusBox");

    function setStatus(message, type = "") {{
      statusBox.className = "status" + (type ? " " + type : "");
      statusBox.textContent = message;
    }}

    if (initialCode) {{
      codeInput.value = initialCode;
    }}

    resetBtn.addEventListener("click", async () => {{
      const resetCode = codeInput.value.trim();
      const newPassword = newPassInput.value;
      const confirmPassword = confirmPassInput.value;
      if (!resetCode) {{
        setStatus("Please enter your password reset code or token.", "error");
        return;
      }}
      if (newPassword.length < 6) {{
        setStatus("Password must be at least 6 characters long.", "error");
        return;
      }}
      if (newPassword !== confirmPassword) {{
        setStatus("Passwords do not match.", "error");
        return;
      }}
      resetBtn.disabled = true;
      setStatus("Updating your password...");
      try {{
        const resp = await fetch("/api/auth/password/reset", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            reset_code: resetCode,
            new_password: newPassword,
            confirm_password: confirmPassword
          }})
        }});
        const data = await resp.json();
        if (!resp.ok || !data.success) {{
          throw new Error(data.detail || "Password reset failed.");
        }}
        setStatus("Password updated successfully! Redirecting to TalkWise Sign In...", "success");
        setTimeout(() => window.location.replace(redirectUrl), 1500);
      }} catch (err) {{
        resetBtn.disabled = false;
        setStatus(err.message || "Failed to reset password.", "error");
      }}
    }});
    """
    return _render_auth_page_shell(
        firebase_config=firebase_config,
        redirect_url=redirect_url,
        title="TalkWise - Reset Password",
        subtitle="Enter your reset code and choose a new password for your TalkWise account.",
        body_html=body_html,
        module_script=reset_js,
    )


class FirebaseVerifyRequest(BaseModel):
    id_token: str = Field(..., min_length=10, description="Firebase Auth ID token (JWT) returned by Sign-In")


class AuthCodeExchangeRequest(BaseModel):
    auth_code: str = Field(..., min_length=8, description="Single-use auth code issued after Firebase verification")


class EmailSignupRequest(BaseModel):
    name: str = Field(..., description="Full name")
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="Account password (min 6 chars)")


class EmailLoginRequest(BaseModel):
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="Account password")


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., description="Account email address")


class ResetPasswordRequest(BaseModel):
    reset_code: str = Field(..., description="Firebase oobCode, reset URL, or local reset token")
    new_password: str = Field(..., description="New password (min 6 chars)")
    confirm_password: Optional[str] = Field(None, description="Optional password confirmation")


def create_auth_router(auth_code_store: OneTimeAuthCodeStore, user_sync_fn) -> APIRouter:
    """Create a FastAPI APIRouter for Firebase Google Auth, Email/Password, and Password Reset."""
    router = APIRouter(tags=["Authentication"])

    def _get_auth_manager():
        try:
            from src import auth_manager as am
        except ImportError:
            import auth_manager as am
        return am

    @router.get("/auth/reset-password", response_class=HTMLResponse)
    def password_reset_page(
        oobCode: Optional[str] = Query(None, description="Firebase password reset oobCode"),
        token: Optional[str] = Query(None, description="Local backend password reset token"),
        next: Optional[str] = Query(None, description="Streamlit return URL"),
    ):
        """Serve the web password reset page for email links."""
        default_redirect = os.environ.get("STREAMLIT_URL", "http://localhost:8501")
        redirect_target = next if (next and is_allowed_redirect_url(next)) else default_redirect
        cfg = get_firebase_web_config()
        initial_code = (oobCode or token or "").strip()
        return HTMLResponse(
            content=render_password_reset_html(cfg, redirect_target, initial_code=initial_code)
        )

    @router.get("/auth/{provider}", response_class=HTMLResponse)
    def provider_signin_page(
        provider: str,
        next: Optional[str] = Query(None, description="Streamlit return URL after OAuth Sign-In"),
    ):
        """Serve the Firebase Sign-In page for Google."""
        provider_key = provider.strip().lower()
        if provider_key not in FIREBASE_PROVIDERS:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unsupported authentication provider '{provider}'.",
            )
        default_redirect = os.environ.get("STREAMLIT_URL", "http://localhost:8501")
        redirect_target = next if (next and is_allowed_redirect_url(next)) else default_redirect
        cfg = get_firebase_web_config()
        return HTMLResponse(
            content=render_provider_signin_html(cfg, redirect_target, provider_key=provider_key)
        )

    @router.get("/api/auth/firebase/config")
    def get_firebase_auth_status():
        """Return non-sensitive Firebase project status for the frontend."""
        cfg = get_firebase_web_config()
        return {
            "configured": is_firebase_configured(cfg),
            "projectId": cfg.get("projectId", ""),
            "authDomain": cfg.get("authDomain", ""),
            "providers": list(FIREBASE_PROVIDERS.keys()),
        }

    @router.post("/api/auth/email/signup")
    def email_signup(req: EmailSignupRequest):
        """Register a new Email & Password user in Firebase Auth and sync local profile."""
        am = _get_auth_manager()
        if not req.name.strip():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Please enter your full name.")
        email_clean = req.email.strip().lower()
        if not am.is_valid_email(email_clean):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid email address format.")
        if len(req.password or "") < 6:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Password must be at least 6 characters long.")

        cfg = get_firebase_web_config()
        if is_firebase_configured(cfg):
            try:
                fb_user = firebase_email_signup(email_clean, req.password, display_name=req.name, api_key=cfg["apiKey"])
                sync_res = user_sync_fn(
                    uid=fb_user["uid"],
                    email=fb_user["email"],
                    name=fb_user["name"],
                    provider=fb_user["provider"],
                    email_verified=False,
                )
                if not sync_res.get("success"):
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=sync_res.get("error", "User sync failed."))
                # Store hashed password locally too so legacy checks remain consistent
                am.update_user_password(email_clean, req.password)
                fresh_user = am.load_user_db().get(email_clean, sync_res["user"])
                safe_user = {k: v for k, v in fresh_user.items() if k != "password_hash"}
                return {"success": True, "user": safe_user, "auth_backend": "firebase", "is_new_user": True}
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        reg_res = am.register_user(req.name, email_clean, req.password, provider="Email & Password")
        if not reg_res.get("success"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reg_res.get("error", "Registration failed."))
        safe_user = {k: v for k, v in reg_res["user"].items() if k != "password_hash"}
        return {"success": True, "user": safe_user, "auth_backend": "local", "is_new_user": True}

    @router.post("/api/auth/email/login")
    def email_login(req: EmailLoginRequest):
        """Authenticate an Email & Password user via Firebase Auth with local fallback."""
        am = _get_auth_manager()
        email_clean = req.email.strip().lower()
        if not am.is_valid_email(email_clean):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid email address format.")
        if not req.password:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Please enter your password.")

        cfg = get_firebase_web_config()
        if is_firebase_configured(cfg):
            try:
                fb_user = firebase_email_signin(email_clean, req.password, api_key=cfg["apiKey"])
                sync_res = user_sync_fn(
                    uid=fb_user["uid"],
                    email=fb_user["email"],
                    name=fb_user["name"],
                    provider=fb_user["provider"],
                    email_verified=False,
                )
                safe_user = {k: v for k, v in sync_res["user"].items() if k != "password_hash"}
                return {"success": True, "user": safe_user, "auth_backend": "firebase"}
            except ValueError as exc:
                err_text = str(exc)
                # Fall back to local credentials only for legacy local-only accounts
                local_res = am.authenticate_user(email_clean, req.password)
                if local_res.get("success"):
                    safe_user = {k: v for k, v in local_res["user"].items() if k != "password_hash"}
                    return {"success": True, "user": safe_user, "auth_backend": "local"}
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=err_text) from exc

        local_res = am.authenticate_user(email_clean, req.password)
        if not local_res.get("success"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=local_res.get("error", "Authentication failed."))
        safe_user = {k: v for k, v in local_res["user"].items() if k != "password_hash"}
        return {"success": True, "user": safe_user, "auth_backend": "local"}

    @router.post("/api/auth/password/forgot")
    def forgot_password(req: ForgotPasswordRequest):
        """Initiate password reset via Firebase reset email and/or local reset token."""
        am = _get_auth_manager()
        email_clean = req.email.strip().lower()
        if not am.is_valid_email(email_clean):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Please enter a valid email address.")

        cfg = get_firebase_web_config()
        firebase_email_sent = False
        firebase_error = ""
        if is_firebase_configured(cfg):
            try:
                firebase_send_password_reset_email(email_clean, api_key=cfg["apiKey"])
                firebase_email_sent = True
            except ValueError as exc:
                firebase_error = str(exc)
                if not firebase_error.startswith("EMAIL_NOT_FOUND") and not am.user_exists(email_clean):
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=firebase_error) from exc

        if firebase_email_sent:
            return {
                "success": True,
                "delivery": "firebase_email",
                "firebase_email_sent": True,
                "local_reset_available": False,
                "message": (
                    f"Password reset email sent to {email_clean} via Firebase Authentication. "
                    "Check your inbox (and spam folder) for the reset link or oobCode."
                ),
            }

        if am.user_exists(email_clean):
            tok_res = am.create_password_reset_token(email_clean)
            if tok_res.get("success"):
                token = tok_res["token"]
                return {
                    "success": True,
                    "delivery": "local_token",
                    "firebase_email_sent": False,
                    "local_reset_available": True,
                    "reset_token": token,
                    "reset_url": f"http://localhost:8000/auth/reset-password?token={token}",
                    "expires_in": tok_res["expires_in"],
                    "message": (
                        f"Generated a 15-minute password reset token for local account {email_clean}. "
                        "Use the token below or open the reset link to set a new password."
                    ),
                }

        return {
            "success": True,
            "delivery": "none",
            "firebase_email_sent": False,
            "local_reset_available": False,
            "message": f"If an account exists for {email_clean}, password reset instructions have been issued.",
        }

    @router.get("/api/auth/password/verify")
    def verify_password_reset(
        reset_code: str = Query(..., min_length=4, description="Firebase oobCode or local reset token"),
    ):
        """Verify a Firebase oobCode or local reset token before confirming password reset."""
        am = _get_auth_manager()
        code = _extract_reset_code(reset_code)
        local_check = am.verify_password_reset_token(code)
        if local_check.get("valid"):
            return {"valid": True, "email": local_check["email"], "method": "local"}

        cfg = get_firebase_web_config()
        if is_firebase_configured(cfg):
            try:
                fb_check = firebase_verify_password_reset_code(code, api_key=cfg["apiKey"])
                return {"valid": True, "email": fb_check["email"], "method": "firebase"}
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=local_check.get("error", "Invalid reset code."))

    @router.post("/api/auth/password/reset")
    def confirm_password_reset(req: ResetPasswordRequest):
        """Reset password using either a Firebase oobCode or a local password reset token."""
        if req.confirm_password is not None and req.new_password != req.confirm_password:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Passwords do not match.")

        am = _get_auth_manager()
        code = _extract_reset_code(req.reset_code)

        local_check = am.verify_password_reset_token(code)
        if local_check.get("valid"):
            consume_res = am.consume_password_reset_token(code, req.new_password)
            if not consume_res.get("success"):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=consume_res.get("error", "Reset failed."))
            return {
                "success": True,
                "email": consume_res["email"],
                "method": "local",
                "message": "Your password has been updated. You can now sign in with your new password.",
            }

        cfg = get_firebase_web_config()
        if is_firebase_configured(cfg):
            try:
                fb_res = firebase_confirm_password_reset(code, req.new_password, api_key=cfg["apiKey"])
                email_clean = fb_res.get("email", "")
                if email_clean and am.user_exists(email_clean):
                    am.update_user_password(email_clean, req.new_password)
                return {
                    "success": True,
                    "email": email_clean,
                    "method": "firebase",
                    "message": "Your Firebase password has been reset. You can now sign in with your new password.",
                }
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=local_check.get("error", "Invalid or expired password reset code."),
        )

    @router.post("/api/auth/firebase/verify")
    def verify_firebase_login(req: FirebaseVerifyRequest):
        """Verify a Firebase ID token, sync user profile, and issue a single-use Streamlit auth code."""
        cfg = get_firebase_web_config()
        try:
            claims = verify_firebase_id_token(req.id_token, project_id=cfg.get("projectId"))
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

        sync_res = user_sync_fn(
            uid=claims["uid"],
            email=claims["email"],
            name=claims["name"],
            provider=claims["provider"],
            photo_url=claims.get("picture", ""),
            email_verified=claims.get("email_verified", True),
        )
        if not sync_res.get("success"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=sync_res.get("error", "User sync failed."))

        safe_user = {k: v for k, v in sync_res["user"].items() if k != "password_hash"}
        payload = {
            "user": safe_user,
            "is_new_user": bool(sync_res.get("is_new_user", False)),
        }
        auth_code = auth_code_store.create_code(payload)
        return {
            "success": True,
            "auth_code": auth_code,
            "user": safe_user,
            "is_new_user": payload["is_new_user"],
        }

    @router.post("/api/auth/firebase/exchange")
    def exchange_firebase_auth_code(req: AuthCodeExchangeRequest):
        """Exchange a short-lived single-use auth code for the verified user profile."""
        payload = auth_code_store.consume_code(req.auth_code)
        if not payload:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired authentication code.")
        return {
            "success": True,
            "user": payload["user"],
            "is_new_user": payload["is_new_user"],
        }

    return router


def is_port_listening(port: int = 8000) -> bool:
    """Return True if any local loopback address (IPv4 or IPv6) is listening on port."""
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.4)
                if sock.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            continue
    return False


def create_dual_stack_sockets(port: int = 8000) -> List[socket.socket]:
    """Bind both 127.0.0.1 and ::1 on the given port so http://localhost works on Windows."""
    bound: List[socket.socket] = []
    targets = [
        (socket.AF_INET, ("127.0.0.1", port)),
        (socket.AF_INET6, ("::1", port, 0, 0)),
    ]
    for family, addr in targets:
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind(addr)
            sock.listen(128)
            sock.setblocking(False)
            bound.append(sock)
        except OSError:
            sock.close()
    return bound


def start_embedded_auth_server(user_sync_fn, port: int = 8000) -> bool:
    """Start a lightweight FastAPI auth-only server in a background thread if port is free."""
    if is_port_listening(port):
        return False

    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn

    sockets = create_dual_stack_sockets(port)
    if not sockets:
        return is_port_listening(port)

    auth_app = FastAPI(title="TalkWise Firebase Auth Server")
    auth_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    store = OneTimeAuthCodeStore(ttl_seconds=120)
    auth_app.include_router(create_auth_router(store, user_sync_fn))

    config = uvicorn.Config(auth_app, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()

    for _ in range(30):
        if is_port_listening(port):
            return True
        time.sleep(0.1)
    return is_port_listening(port)
