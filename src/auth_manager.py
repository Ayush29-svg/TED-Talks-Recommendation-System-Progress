"""
TalkWise Authentication & User Profile Management System
Handles persistent user registration, authentication, OAuth staging (Google, Apple, Facebook),
and profile state management.
Author: Ayush Gupta
"""
import os
import json
import hashlib
import re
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
    """Authenticate or register user via simulated Google, Apple, or Facebook OAuth."""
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
