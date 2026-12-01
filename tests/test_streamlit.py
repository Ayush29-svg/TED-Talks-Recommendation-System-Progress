"""
Unit and Integration Tests for Phase 4: Streamlit Application Components & Authentication.
Author: Ayush Gupta
"""
import os
import time
import pytest
import pandas as pd
from src import auth_manager
from src.auth_manager import (
    register_user,
    authenticate_user,
    toggle_user_favorite,
    update_user_interests,
    load_user_db,
    hash_password,
    is_valid_email,
    oauth_login
)
from src.search_engine import load_search_engine


@pytest.fixture(autouse=True)
def isolated_user_db(tmp_path, monkeypatch):
    """Isolate auth tests from the persisted project user_accounts.json file."""
    monkeypatch.setattr(auth_manager, "USERS_FILE", str(tmp_path / "user_accounts.json"))

def test_password_hashing():
    """Verify cryptographic password hashing with SHA-256."""
    password = "SuperSecretPassword123!"
    hashed = hash_password(password)
    assert len(hashed) == 64, "Expected 64-character SHA-256 hex digest"
    assert hashed == hash_password(password), "Hashing should be deterministic for identical input"
    assert hashed != hash_password("DifferentPassword"), "Different passwords must yield distinct hashes"

def test_is_valid_email():
    """Verify email format validation."""
    assert is_valid_email("user@example.com") is True
    assert is_valid_email("john.doe@ted.org") is True
    assert is_valid_email("notanemail") is False
    assert is_valid_email("missing@domain") is False
    assert is_valid_email("@nodomain.com") is False

def test_user_registration_and_authentication():
    """Verify user registration flow, duplicate prevention, and authentication."""
    unique_email = f"test_user_{int(time.time()*1000)}@example.com"
    name = "Test QA User"
    password = "StrongPassword456"
    interests = ["Technology", "Science"]

    # 1. Successful registration
    reg_result = register_user(name, unique_email, password, interests=interests)
    assert reg_result["success"] is True
    user = reg_result["user"]
    assert user["name"] == name
    assert user["email"] == unique_email
    assert user["interests"] == interests

    # 2. Duplicate registration attempt must fail
    dup_result = register_user("Another Name", unique_email, "SomeOtherPass", interests=interests)
    assert dup_result["success"] is False
    assert "already exists" in dup_result["error"].lower()

    # 3. Successful authentication
    auth_result = authenticate_user(unique_email, password)
    assert auth_result["success"] is True
    auth_user = auth_result["user"]
    assert auth_user["name"] == name
    assert auth_user["email"] == unique_email

    # 4. Failed authentication (wrong password)
    wrong_auth = authenticate_user(unique_email, "IncorrectPassword")
    assert wrong_auth["success"] is False
    assert "incorrect password" in wrong_auth["error"].lower()

    # 5. Failed authentication (non-existent email)
    ghost_auth = authenticate_user("ghost_unregistered@example.com", password)
    assert ghost_auth["success"] is False
    assert "no account found" in ghost_auth["error"].lower()

def test_user_favorites_toggle():
    """Verify bookmarking and removing talks from user favorites."""
    unique_email = f"fav_user_{int(time.time()*1000)}@example.com"
    register_user("Favorites Tester", unique_email, "Pass12345", interests=["Design"])
    
    # Add talk 1001 to favorites
    favs_1 = toggle_user_favorite(unique_email, 1001)
    assert 1001 in favs_1, "Expected talk 1001 to be added to favorites"

    # Toggle off talk 1001
    favs_2 = toggle_user_favorite(unique_email, 1001)
    assert 1001 not in favs_2, "Expected talk 1001 to be removed from favorites"

def test_user_interests_update():
    """Verify updating user interest tags."""
    unique_email = f"interests_user_{int(time.time()*1000)}@example.com"
    register_user("Interest Tester", unique_email, "Pass12345", interests=["Art"])
    
    new_interests = ["Business", "Innovation", "Global Issues"]
    success = update_user_interests(unique_email, new_interests)
    assert success is True
    
    db = load_user_db()
    assert db[unique_email]["interests"] == new_interests

def test_oauth_login_flow():
    """Verify Google OAuth simulated authentication and registration."""
    unique_email = f"oauth_{int(time.time()*1000)}@gmail.com"
    res = oauth_login("Google", unique_email, "Google Tester")
    assert res["success"] is True
    assert res["user"]["provider"] == "Google"
    assert res["user"]["email"] == unique_email

def test_semantic_search_engine_queries(semantic_search_engine):
    """Verify semantic search returns relevant talk hits and quotes for diverse queries."""
    # Keyword search for artificial intelligence
    ai_results = semantic_search_engine.search("artificial intelligence machine learning", top_n=5)
    assert len(ai_results) > 0
    assert 'title' in ai_results.columns
    assert 'search_score' in ai_results.columns
    assert 'matched_quote' in ai_results.columns
    assert ai_results['search_score'].iloc[0] > 0.0

    # Natural language sentence & quote search
    quote_results = semantic_search_engine.search("creativity education school", top_n=3)
    assert len(quote_results) > 0
    assert 'matched_quote' in quote_results.columns
    assert 'main_speaker' in quote_results.columns

def test_category_filtering_and_sorting(df_talks):
    """Verify category filtering and sorting logic matching YouTube-style navigation."""
    # Filter by topic
    tech_talks = df_talks[df_talks['tags_string'].str.contains('technology', case=False, na=False)]
    assert len(tech_talks) > 100

    # Sort by Most Viewed
    sorted_views = tech_talks.sort_values(by='views', ascending=False)
    assert sorted_views['views'].iloc[0] >= sorted_views['views'].iloc[1]

    # Sort by Shortest Duration
    sorted_duration = tech_talks.sort_values(by='duration_minutes', ascending=True)
    assert sorted_duration['duration_minutes'].iloc[0] <= sorted_duration['duration_minutes'].iloc[1]
