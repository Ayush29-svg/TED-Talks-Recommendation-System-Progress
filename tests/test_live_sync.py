"""
Tests for Live TED RSS Ingestion, Online Profile Personalization & User Settings Persistence.
Author: Ayush Gupta
"""
import os
import tempfile
from unittest.mock import patch
import pandas as pd
from fastapi.testclient import TestClient

from src import auth_manager, live_updater
from src.api import app


def test_live_duration_and_slug_helpers():
    """Verify RSS duration parser and canonical slug extraction."""
    assert live_updater._parse_duration_str("15:35") == 935
    assert live_updater._parse_duration_str("1:02:10") == 3730
    assert live_updater._parse_duration_str("780") == 780
    assert live_updater._parse_duration_str("") == 900
    assert (
        live_updater._extract_slug("https://www.ted.com/talks/ken_robinson_says_schools_kill_creativity/")
        == "ken_robinson_says_schools_kill_creativity"
    )


def test_infer_sentiment_and_tags():
    """Verify automatic sentiment and topic inference for newly fetched talks."""
    sentiment, tags = live_updater.infer_sentiment_and_tags(
        "How artificial intelligence is fighting climate change",
        "A breakthrough algorithm reduces clean energy waste and protects the ocean.",
    )
    assert sentiment in {"Persuasive", "Fascinating", "Inspiring", "Informative", "Courageous", "Funny"}
    assert "technology" in tags
    assert "environment" in tags


def test_sync_live_ted_talks_dedup_and_append(df_talks):
    """Verify live RSS sync deduplicates existing talks and appends brand-new ones cleanly."""
    existing_title = str(df_talks.iloc[0]["title"])
    mock_rss = pd.DataFrame([
        {
            "title": existing_title,
            "main_speaker": "Duplicate Speaker",
            "description": "Should be skipped because title matches.",
            "duration": 600,
            "published_date": 1764000000,
            "url": str(df_talks.iloc[0]["url"]),
            "thumbnail_url": "",
            "views": 10000,
            "comments": 5,
        },
        {
            "title": "Unit Test Live Talk Quantum Future 2026",
            "main_speaker": "Dr. Test Speaker",
            "description": "Exploring quantum computing and artificial intelligence breakthroughs in 2026.",
            "duration": 840,
            "published_date": 1764800000,
            "url": "https://www.ted.com/talks/unit_test_live_talk_quantum_future_2026",
            "thumbnail_url": "https://pi.tedcdn.com/r/talkstar-assets.s3.amazonaws.com/test.jpg",
            "views": 250000,
            "comments": 40,
        },
    ])

    with patch("src.live_updater.fetch_live_ted_rss", return_value=mock_rss):
        updated_df, new_df = live_updater.sync_live_ted_talks(df_talks.copy(), max_new_oembed=0)

    assert len(new_df) == 1
    assert new_df.iloc[0]["title"] == "Unit Test Live Talk Quantum Future 2026"
    assert int(new_df.iloc[0]["talk_id"]) == int(df_talks["talk_id"].max()) + 1
    assert len(updated_df) == len(df_talks) + 1
    assert list(updated_df.columns) == list(df_talks.columns)


def test_content_model_why_recommended_and_profile(content_model):
    """Verify explainable reasons and real-time online taste profile recommendations."""
    recs = content_model.recommend_by_talk_id(1001, top_n=5)
    assert "why_recommended" in recs.columns
    assert all(isinstance(r, str) and len(r) > 5 for r in recs["why_recommended"])

    prof_recs = content_model.recommend_for_profile(
        liked_ids=[1001, 1005],
        disliked_ids=[1002],
        interest_terms=["creativity", "education"],
        top_n=8,
    )
    assert len(prof_recs) == 8
    rec_ids = set(prof_recs["talk_id"].astype(int).tolist())
    assert 1001 not in rec_ids
    assert 1005 not in rec_ids
    assert 1002 not in rec_ids


def test_search_engine_duration_filter():
    """Verify semantic search duration cap works cleanly."""
    from src.search_engine import load_search_engine
    s_eng = load_search_engine()
    res = s_eng.search("artificial intelligence future", top_n=10, max_duration=15)
    assert not res.empty
    assert (res["duration_minutes"] <= 15.0 + 1e-6).all()


def test_fastapi_live_sync_endpoint():
    """Verify POST /api/live/sync responds cleanly with mocked RSS feed."""
    with TestClient(app) as client:
        with patch("src.live_updater.fetch_live_ted_rss", return_value=pd.DataFrame()):
            sync_resp = client.post("/api/live/sync")
        assert sync_resp.status_code == 200
        payload = sync_resp.json()
        assert payload["status"] == "synced"
        assert payload["total_talks"] >= 7500


def test_user_settings_and_profile_persistence():
    """Verify dark/light theme settings, profile name edit, watched talks, ratings, and password updates persist."""
    orig_file = auth_manager.USERS_FILE
    with tempfile.TemporaryDirectory() as tmpdir:
        auth_manager.USERS_FILE = os.path.join(tmpdir, "user_accounts.json")
        try:
            reg = auth_manager.register_user("Settings Tester", "settings@gmail.com", "OldPass@123")
            assert reg["success"] is True

            res = auth_manager.update_user_settings(
                "settings@gmail.com",
                {"theme": "dark", "cards_per_page": 12, "auto_hide_watched": True, "hybrid_alpha": 0.75},
            )
            assert res["success"] is True
            assert res["settings"]["theme"] == "dark"
            assert res["settings"]["cards_per_page"] == 12

            prof = auth_manager.update_user_profile("settings@gmail.com", "Updated Tester")
            assert prof["success"] is True
            assert prof["user"]["name"] == "Updated Tester"

            watched = auth_manager.toggle_user_watched("settings@gmail.com", 1001)
            assert 1001 in watched

            ratings = auth_manager.set_user_rating("settings@gmail.com", 1001, 5)
            assert ratings["1001"] == 5

            bad_pw = auth_manager.change_user_password("settings@gmail.com", "WrongOld", "NewPass@123")
            assert bad_pw["success"] is False

            ok_pw = auth_manager.change_user_password("settings@gmail.com", "OldPass@123", "NewPass@123")
            assert ok_pw["success"] is True

            auth_new = auth_manager.authenticate_user("settings@gmail.com", "NewPass@123")
            assert auth_new["success"] is True
            assert auth_new["user"]["settings"]["theme"] == "dark"
        finally:
            auth_manager.USERS_FILE = orig_file
