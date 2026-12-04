"""
TalkWise Authentication & User Profile Management System
Handles persistent user registration, authentication, Firebase identity sync, password resets,
and profile state management.
Author: Ayush Gupta
"""
import os
import json
import hashlib
import re
import secrets
import time
from datetime import datetime
from typing import Optional, Dict, Any, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USERS_FILE = os.path.join(BASE_DIR, 'data', 'processed', 'user_accounts.json')

def hash_password(password: str, salt: str = "talkwise_salt_2026") -> str:
    """Return SHA-256 hashed password with static salt."""
    return hashlib.sha256((password + salt).encode('utf-8')).hexdigest()

def is_valid_email(email: str) -> bool:
    """Basic regex verification for email addresses."""
    pattern = r'^[\w\.-]+@[\w\.-]+\.\w+$'
    return bool(re.match(pattern, email.strip()))

def load_user_db() -> Dict[str, Any]:
    """Load users database from JSON, initializing with default accounts if empty."""
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    if not os.path.exists(USERS_FILE):
        default_db = {
            "ayush.gupta@gmail.com": {
                "name": "Ayush Gupta",
                "username": "@ayush_gupta",
                "email": "ayush.gupta@gmail.com",
                "password_hash": hash_password("Ayush@123"),
                "provider": "Google",
                "avatar": "A",
                "created_at": "2026-10-15",
                "interests": ["Technology", "Science", "Design", "Innovation"],
                "favorites": [1001, 1002, 1005],
                "watch_history": [1001, 1003, 1010]
            },
            "shivam.yadav@gmail.com": {
                "name": "Shivam Yadav",
                "username": "@shivam_yadav",
                "email": "shivam.yadav@gmail.com",
                "password_hash": hash_password("Shivam@123"),
                "provider": "Google",
                "avatar": "S",
                "created_at": "2026-10-20",
                "interests": ["Business", "Culture", "Psychology"],
                "favorites": [1004, 1008],
                "watch_history": [1004, 1007]
            }
        }
        with open(USERS_FILE, 'w', encoding='utf-8') as f:
            json.dump(default_db, f, indent=2)
        return default_db
    
    try:
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}

def save_user_db(db: Dict[str, Any]):
    """Persist users database to disk."""
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(db, f, indent=2)

def register_user(name: str, email: str, password: str, provider: str = "Email", interests: Optional[List[str]] = None) -> Dict[str, Any]:
    """Create a new genuine user account."""
    email_clean = email.strip().lower()
    if not is_valid_email(email_clean):
        return {"success": False, "error": "Invalid email address format."}
    
    if len(password) < 6:
        return {"success": False, "error": "Password must be at least 6 characters long."}
    
    db = load_user_db()
    if email_clean in db:
        return {"success": False, "error": "An account with this email already exists. Please sign in."}
    
    username_base = email_clean.split('@')[0]
    username = f"@{username_base}"
    avatar_char = name[0].upper() if name else username_base[0].upper()
    
    user_record = {
        "name": name.strip(),
        "username": username,
        "email": email_clean,
        "password_hash": hash_password(password),
        "provider": provider,
        "avatar": avatar_char,
        "created_at": datetime.now().strftime("%Y-%m-%d"),
        "interests": interests or ["Technology", "Science"],
        "favorites": [],
        "watch_history": []
    }
    db[email_clean] = user_record
    save_user_db(db)
    return {"success": True, "user": user_record}

def authenticate_user(email: str, password: str) -> Dict[str, Any]:
    """Verify user credentials against stored hash."""
    email_clean = email.strip().lower()
    db = load_user_db()
    if email_clean not in db:
        return {"success": False, "error": "No account found with this email. Please sign up."}
    
    user = db[email_clean]
    if user.get("password_hash") != hash_password(password):
        return {"success": False, "error": "Incorrect password. Please try again."}
    
    return {"success": True, "user": user}

def oauth_login(provider: str, email: str, name: str) -> Dict[str, Any]:
    """Authenticate or register user via OAuth."""
    email_clean = email.strip().lower()
    db = load_user_db()
    if email_clean in db:
        return {"success": True, "user": db[email_clean]}
    
    # Auto-register OAuth user
    username_base = email_clean.split('@')[0]
    user_record = {
        "name": name.strip() or username_base.capitalize(),
        "username": f"@{username_base}",
        "email": email_clean,
        "password_hash": "",
        "provider": provider,
        "avatar": name[0].upper() if name else "G",
        "created_at": datetime.now().strftime("%Y-%m-%d"),
        "interests": ["Technology", "Science", "Innovation"],
        "favorites": [],
        "watch_history": []
    }
    db[email_clean] = user_record
    save_user_db(db)
    return {"success": True, "user": user_record}

def sync_firebase_user(
    uid: str,
    email: str,
    name: str,
    provider: str = "Google (Firebase)",
    photo_url: str = "",
    email_verified: bool = True,
) -> Dict[str, Any]:
    """Create or update a local user profile from a verified Firebase Auth identity."""
    email_clean = email.strip().lower()
    if not is_valid_email(email_clean):
        return {"success": False, "error": "Invalid email address from Firebase token."}

    db = load_user_db()
    username_base = email_clean.split('@')[0]
    display_name = name.strip() or username_base.capitalize()
    now_date = datetime.now().strftime("%Y-%m-%d")

    if email_clean in db:
        user_record = db[email_clean]
        user_record["firebase_uid"] = uid
        user_record["provider"] = provider
        user_record["email_verified"] = email_verified
        user_record["last_login"] = now_date
        if display_name:
            user_record["name"] = display_name
        if photo_url:
            user_record["photo_url"] = photo_url
        save_user_db(db)
        return {"success": True, "user": user_record, "is_new_user": False}

    user_record = {
        "name": display_name,
        "username": f"@{username_base}",
        "email": email_clean,
        "firebase_uid": uid,
        "password_hash": "",
        "provider": provider,
        "avatar": display_name[0].upper() if display_name else "T",
        "photo_url": photo_url,
        "email_verified": email_verified,
        "created_at": now_date,
        "last_login": now_date,
        "interests": ["Technology", "Science", "Innovation"],
        "favorites": [],
        "watch_history": [],
    }
    db[email_clean] = user_record
    save_user_db(db)
    return {"success": True, "user": user_record, "is_new_user": True}

def update_user_interests(email: str, interests: List[str]) -> bool:
    """Update topic interests for a given user."""
    email_clean = email.strip().lower()
    db = load_user_db()
    if email_clean in db:
        db[email_clean]["interests"] = interests
        save_user_db(db)
        return True
    return False

def toggle_user_favorite(email: str, talk_id: int) -> List[int]:
    """Toggle a talk ID in user favorites list."""
    email_clean = email.strip().lower()
    db = load_user_db()
    if email_clean in db:
        favs = db[email_clean].get("favorites", [])
        if talk_id in favs:
            favs.remove(talk_id)
        else:
            favs.append(talk_id)
        db[email_clean]["favorites"] = favs
        save_user_db(db)
        return favs
    return []

def record_watch_history(email: str, talk_id: int):
    """Add a talk to user's interaction/watch history."""
    email_clean = email.strip().lower()
    db = load_user_db()
    if email_clean in db:
        history = db[email_clean].get("watch_history", [])
        if talk_id not in history:
            history.insert(0, talk_id)
            db[email_clean]["watch_history"] = history[:50]
            save_user_db(db)


def _get_reset_tokens_file() -> str:
    """Resolve password reset token storage path alongside USERS_FILE."""
    return os.path.join(os.path.dirname(USERS_FILE), "password_reset_tokens.json")


def _load_reset_tokens() -> Dict[str, Any]:
    path = _get_reset_tokens_file()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_reset_tokens(tokens: Dict[str, Any]) -> None:
    path = _get_reset_tokens_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tokens, f, indent=2)


def user_exists(email: str) -> bool:
    """Return True if an account exists for the given email in local user storage."""
    email_clean = email.strip().lower()
    if not email_clean:
        return False
    db = load_user_db()
    return email_clean in db


def update_user_password(email: str, new_password: str) -> Dict[str, Any]:
    """Update a user's hashed password in local storage."""
    email_clean = email.strip().lower()
    if not is_valid_email(email_clean):
        return {"success": False, "error": "Invalid email address format."}
    if len(new_password or "") < 6:
        return {"success": False, "error": "Password must be at least 6 characters long."}

    db = load_user_db()
    if email_clean not in db:
        return {"success": False, "error": "No account found with this email."}

    db[email_clean]["password_hash"] = hash_password(new_password)
    db[email_clean]["password_updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_user_db(db)
    return {"success": True, "email": email_clean}


def create_password_reset_token(email: str, ttl_seconds: int = 900) -> Dict[str, Any]:
    """Generate and persist a hashed single-use password reset token with TTL."""
    email_clean = email.strip().lower()
    if not is_valid_email(email_clean):
        return {"success": False, "error": "Invalid email address format."}

    db = load_user_db()
    if email_clean not in db:
        return {"success": False, "error": "No account found with this email."}

    raw_token = secrets.token_urlsafe(24)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = time.time()

    tokens = _load_reset_tokens()
    # Purge expired or used tokens
    tokens = {
        k: v for k, v in tokens.items()
        if not v.get("used") and float(v.get("expires_at", 0)) > now
    }
    tokens[token_hash] = {
        "email": email_clean,
        "expires_at": now + ttl_seconds,
        "used": False,
    }
    _save_reset_tokens(tokens)
    return {"success": True, "token": raw_token, "email": email_clean, "expires_in": ttl_seconds}


def verify_password_reset_token(token: str) -> Dict[str, Any]:
    """Verify whether a local password reset token is valid and unexpired."""
    if not token or not token.strip():
        return {"valid": False, "error": "Missing password reset token."}
    token_hash = hashlib.sha256(token.strip().encode("utf-8")).hexdigest()
    tokens = _load_reset_tokens()
    entry = tokens.get(token_hash)
    if not entry or entry.get("used") or float(entry.get("expires_at", 0)) <= time.time():
        return {"valid": False, "error": "Invalid or expired password reset token."}
    return {"valid": True, "email": entry["email"]}


def consume_password_reset_token(token: str, new_password: str) -> Dict[str, Any]:
    """Consume a valid local password reset token and update the user's password."""
    if len(new_password or "") < 6:
        return {"success": False, "error": "Password must be at least 6 characters long."}

    check = verify_password_reset_token(token)
    if not check.get("valid"):
        return {"success": False, "error": check.get("error", "Invalid or expired password reset token.")}

    email_clean = check["email"]
    update_res = update_user_password(email_clean, new_password)
    if not update_res.get("success"):
        return update_res

    token_hash = hashlib.sha256(token.strip().encode("utf-8")).hexdigest()
    tokens = _load_reset_tokens()
    tokens.pop(token_hash, None)
    _save_reset_tokens(tokens)
    return {"success": True, "email": email_clean}


DEFAULT_USER_SETTINGS: Dict[str, Any] = {
    "theme": "light",
    "cards_per_page": 9,
    "auto_hide_watched": False,
    "show_sentiment": True,
    "hybrid_alpha": 0.65,
}


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Return stored user record by email, or None if not found."""
    email_clean = (email or "").strip().lower()
    if not email_clean:
        return None
    return load_user_db().get(email_clean)


def update_user_settings(email: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Persist user display & recommendation settings (theme, page size, alpha, toggles)."""
    merged = {**DEFAULT_USER_SETTINGS, **(settings or {})}
    email_clean = (email or "").strip().lower()
    if not email_clean:
        return {"success": True, "settings": merged}
    db = load_user_db()
    if email_clean in db:
        curr = {**DEFAULT_USER_SETTINGS, **db[email_clean].get("settings", {})}
        curr.update(settings or {})
        db[email_clean]["settings"] = curr
        save_user_db(db)
        return {"success": True, "settings": curr}
    return {"success": False, "settings": merged}


def update_user_profile(email: str, name: str) -> Dict[str, Any]:
    """Update a user's display name and avatar initial."""
    email_clean = (email or "").strip().lower()
    clean_name = (name or "").strip()
    if len(clean_name) < 2:
        return {"success": False, "error": "Display name must be at least 2 characters."}
    db = load_user_db()
    if email_clean not in db:
        return {"success": False, "error": "User account not found."}
    db[email_clean]["name"] = clean_name
    db[email_clean]["avatar"] = clean_name[0].upper()
    save_user_db(db)
    return {"success": True, "user": db[email_clean]}


def change_user_password(email: str, current_password: str, new_password: str) -> Dict[str, Any]:
    """Verify existing password and update to a new hashed password."""
    email_clean = (email or "").strip().lower()
    if len(new_password or "") < 6:
        return {"success": False, "error": "New password must be at least 6 characters long."}
    db = load_user_db()
    if email_clean not in db:
        return {"success": False, "error": "User account not found."}
    existing_hash = db[email_clean].get("password_hash", "")
    if existing_hash and existing_hash != hash_password(current_password):
        return {"success": False, "error": "Current password is incorrect."}
    db[email_clean]["password_hash"] = hash_password(new_password)
    db[email_clean]["password_updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_user_db(db)
    return {"success": True}


def toggle_user_watched(email: str, talk_id: int) -> List[int]:
    """Toggle a talk ID in user's persistent watched talks list."""
    email_clean = (email or "").strip().lower()
    db = load_user_db()
    if email_clean in db:
        watched = db[email_clean].get("watched_talks", [])
        if talk_id in watched:
            watched.remove(talk_id)
        else:
            watched.append(talk_id)
        db[email_clean]["watched_talks"] = watched
        save_user_db(db)
        return watched
    return []


def set_user_rating(email: str, talk_id: int, stars: int) -> Dict[str, int]:
    """Persist user's 1-5 star rating for a talk."""
    email_clean = (email or "").strip().lower()
    db = load_user_db()
    if email_clean in db:
        ratings = db[email_clean].get("user_ratings", {})
        ratings[str(talk_id)] = int(max(1, min(5, stars)))
        db[email_clean]["user_ratings"] = ratings
        save_user_db(db)
        return ratings
    return {}


def clear_user_history(email: str) -> bool:
    """Clear a user's watch_history list cleanly."""
    email_clean = (email or "").strip().lower()
    db = load_user_db()
    if email_clean in db:
        db[email_clean]["watch_history"] = []
        save_user_db(db)
        return True
    return False
