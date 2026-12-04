"""
Tests for Live TED RSS Ingestion, Online Profile Personalization, Semantic Map & Gradio AI Studio.
Author: Ayush Gupta
"""
from unittest.mock import patch
import pandas as pd
import plotly.graph_objects as go
from fastapi.testclient import TestClient

from src import live_updater
from src import gradio_app
from src.api import app


def test_live_duration_and_slug_helpers():
    """Verify RSS duration parser and canonical slug extraction."""
    assert live_updater._parse_duration_str("15:35") == 935
    assert live_updater._parse_duration_str("1:02:10") == 3730
    assert live_updater._parse_duration_str("780") == 780
    assert live_updater._parse_duration_str("") == 900
    assert live_updater._extract_slug("https://www.ted.com/talks/ken_robinson_says_schools_kill_creativity/") == "ken_robinson_says_schools_kill_creativity"


def test_infer_sentiment_and_tags():
    """Verify automatic sentiment & topic inference for freshly fetched TED talks."""
    sentiment, tags = live_updater.infer_sentiment_and_tags(
        "How artificial intelligence is fighting climate change",
        "A breakthrough algorithm reduces clean energy waste and protects the ocean."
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


def test_search_engine_duration_filter_and_live_append(df_talks):
    """Verify semantic search duration cap works cleanly."""
    from src.search_engine import load_search_engine
    s_eng = load_search_engine()
    res = s_eng.search("artificial intelligence future", top_n=10, max_duration=15)
    assert not res.empty
    assert (res["duration_minutes"] <= 15.0 + 1e-6).all()


def test_gradio_studio_functions_and_mount():
    """Verify Gradio callbacks generate valid HTML + Plotly figures and /gradio mounts on FastAPI."""
    cards_html, mood_fig = gradio_app.run_mood_recommender(
        "inspiring talk about overcoming fear and building confidence",
        max_minutes=20,
        topic_filter="All Topics",
        top_k=6,
    )
    assert "tw-card" in cards_html
    assert isinstance(mood_fig, go.Figure)

    map_fig, map_cards = gradio_app.run_semantic_map("Do schools kill creativity?", top_k=10)
    assert isinstance(map_fig, go.Figure)
    assert "tw-card" in map_cards

    with TestClient(app) as client:
        gradio_resp = client.get("/gradio")
        assert gradio_resp.status_code == 200

        with patch("src.live_updater.fetch_live_ted_rss", return_value=pd.DataFrame()):
            sync_resp = client.post("/api/live/sync")
        assert sync_resp.status_code == 200
        payload = sync_resp.json()
        assert payload["status"] == "synced"
        assert payload["total_talks"] >= 7500
