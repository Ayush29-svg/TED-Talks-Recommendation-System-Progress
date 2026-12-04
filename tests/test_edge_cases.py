"""
Unit and Integration Tests for Phase 4: Edge Cases, Boundary Conditions & Robustness.
Author: Ayush Gupta
"""
import pytest
import pandas as pd
import numpy as np

def test_invalid_talk_id_inputs(content_model):
    """Verify that negative, non-existent, or malformed talk IDs return empty DataFrames safely."""
    invalid_ids = [-1, 0, 999999, "invalid_id", None, 3.14]
    for bad_id in invalid_ids:
        recs = content_model.recommend_by_talk_id(bad_id, top_n=10)
        assert isinstance(recs, pd.DataFrame), f"Expected DataFrame for input {bad_id}"
        assert recs.empty, f"Expected empty DataFrame for invalid talk_id {bad_id}"

def test_invalid_title_inputs(content_model):
    """Verify non-existent, empty, or whitespace titles return empty DataFrames safely."""
    invalid_titles = [
        "",
        "   ",
        "This talk definitely does not exist in the TED dataset xyz12345",
        "!@#$%^&*()",
        "___"
    ]
    for bad_title in invalid_titles:
        recs = content_model.recommend_by_title(bad_title, top_n=10)
        assert isinstance(recs, pd.DataFrame)
        assert recs.empty, f"Expected empty DataFrame for invalid title '{bad_title}'"

def test_extreme_top_n_values(content_model):
    """Verify recommendation behavior under boundary top_n values (0, 1, 100)."""
    # top_n = 0
    recs_0 = content_model.recommend_by_talk_id(1001, top_n=0)
    assert len(recs_0) == 0

    # top_n = 1
    recs_1 = content_model.recommend_by_talk_id(1001, top_n=1)
    assert len(recs_1) == 1

    # top_n = 50
    recs_50 = content_model.recommend_by_talk_id(1001, top_n=50)
    assert len(recs_50) == 50
    assert 1001 not in recs_50['talk_id'].values

def test_cold_start_unseen_user_cf(cf_model, df_talks):
    """Verify collaborative filtering handles unseen/cold-start users gracefully."""
    unseen_user = "U9999"
    # Predicting rating for unknown user should return dataset mean rating
    pred = cf_model.predict_rating(unseen_user, 1001)
    assert np.isclose(pred, cf_model.mean_rating, atol=1e-2)

    # Calling recommend_for_user on unknown user should return empty DataFrame without crashing
    recs = cf_model.recommend_for_user(unseen_user, df_talks, top_n=10)
    assert recs.empty

def test_cold_start_unseen_user_hybrid(hybrid_model):
    """Verify hybrid recommender works for cold-start users by falling back to mean ratings."""
    unseen_user = "U9999"
    query_talk_id = 1001
    recs = hybrid_model.recommend(unseen_user, query_talk_id, top_n=5)
    assert not recs.empty
    assert len(recs) == 5
    assert query_talk_id not in recs['talk_id'].values
    assert 'hybrid_score' in recs.columns

def test_non_existent_watched_talks_filter(hybrid_model):
    """Verify that passing non-existent or out-of-catalog IDs in watched_talks does not cause error."""
    recs = hybrid_model.recommend("U0001", 1001, top_n=5, watched_talks=[-999, 888888, "ghost"])
    assert not recs.empty
    assert len(recs) == 5

def test_semantic_search_edge_cases(semantic_search_engine):
    """Verify semantic search engine gracefully handles gibberish, empty strings, and symbols."""
    # Empty string
    assert len(semantic_search_engine.search("", top_n=5)) == 0
    # Whitespace
    assert len(semantic_search_engine.search("   ", top_n=5)) == 0
    # Random symbols
    assert len(semantic_search_engine.search("!@#$%^&*", top_n=5)) == 0
