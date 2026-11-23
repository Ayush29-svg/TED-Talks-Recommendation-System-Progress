"""
Unit and Integration Tests for Phase 4: Recommendation Engine (Content, Collaborative, Hybrid).
Author: Ayush Gupta
"""
import pytest
import pandas as pd
import numpy as np

def test_content_recommend_by_talk_id(content_model, sample_talk_ids):
    """Verify content-based recommender returns top_n results for multiple query talks."""
    for tid in sample_talk_ids:
        recs = content_model.recommend_by_talk_id(tid, top_n=10)
        assert not recs.empty, f"No recommendations returned for talk_id {tid}"
        assert len(recs) == 10, f"Expected 10 recommendations, got {len(recs)}"
        
        # Self-exclusion check: query talk must never appear in its own recommendations
        assert tid not in recs['talk_id'].values, f"Self-recommendation bug: {tid} appeared in results"
        
        # Deduplication check: every recommended talk must be unique
        assert recs['talk_id'].nunique() == len(recs), "Found duplicate talk IDs in recommendations"

def test_content_recommendation_schema(content_model):
    """Verify output DataFrame schema of content-based recommendations."""
    recs = content_model.recommend_by_talk_id(1001, top_n=5)
    expected_cols = ['talk_id', 'title', 'main_speaker', 'speaker_occupation', 'tags_string', 'similarity_score']
    for col in expected_cols:
        assert col in recs.columns, f"Expected column '{col}' missing from recommendation output"
    assert pd.api.types.is_float_dtype(recs['similarity_score']), "similarity_score must be float"

def test_content_recommend_by_title(content_model):
    """Verify title-based recommendation query resolution (exact, case-insensitive, and partial)."""
    # Exact title
    recs = content_model.recommend_by_title("Do schools kill creativity?", top_n=5)
    assert not recs.empty
    assert len(recs) == 5
    assert 1001 not in recs['talk_id'].values

    # Lowercase title
    recs_lower = content_model.recommend_by_title("do schools kill creativity?", top_n=5)
    assert not recs_lower.empty
    assert list(recs['talk_id']) == list(recs_lower['talk_id'])

    # Partial substring title
    recs_partial = content_model.recommend_by_title("kill creativity", top_n=5)
    assert not recs_partial.empty

def test_collaborative_filtering_predictions(cf_model):
    """Verify latent factor SVD predicted ratings are strictly bounded between 1.0 and 5.0."""
    sample_users = ['U0001', 'U0050', 'U0100', 'U0250', 'U0500']
    sample_talks = [1001, 1050, 1100, 1200, 1500]
    
    for u in sample_users:
        for t in sample_talks:
            pred = cf_model.predict_rating(u, t)
            assert isinstance(pred, (float, np.floating)), "Rating prediction must be float"
            assert 1.0 <= pred <= 5.0, f"Predicted rating {pred} outside valid bounds [1.0, 5.0]"

def test_collaborative_user_recommendations(cf_model, df_talks):
    """Verify personalized recommendation list generation for a known user."""
    user_id = 'U0001'
    recs = cf_model.recommend_for_user(user_id, df_talks, top_n=10)
    assert not recs.empty
    assert len(recs) == 10
    assert 'predicted_rating' in recs.columns
    # Ensure descending sort
    ratings = recs['predicted_rating'].values
    assert all(ratings[i] >= ratings[i+1] for i in range(len(ratings)-1)), "Ratings not sorted descending"

def test_collaborative_excludes_interacted(cf_model, df_talks):
    """Verify collaborative filtering respects exclude_interacted and user_history."""
    user_id = 'U0005'
    history = {user_id: {1001, 1002, 1003}}
    recs = cf_model.recommend_for_user(user_id, df_talks, top_n=10, exclude_interacted=True, user_history=history)
    rec_ids = set(recs['talk_id'].values)
    for tid in history[user_id]:
        assert tid not in rec_ids, f"Watched talk {tid} was not excluded from recommendations"

def test_hybrid_recommendation_blending(hybrid_model, cf_model):
    """Verify hybrid recommendation score matches weighted formula: alpha * sim + (1 - alpha) * cf_norm."""
    user_id = 'U0010'
    query_talk_id = 1001
    top_n = 5
    recs = hybrid_model.recommend(user_id, query_talk_id, top_n=top_n)
    assert not recs.empty
    assert len(recs) == top_n
    
    # Check that query talk is excluded
    assert query_talk_id not in recs['talk_id'].values
    
    # Check hybrid score formula consistency
    alpha = hybrid_model.alpha
    for _, row in recs.iterrows():
        sim = row['similarity_score']
        cf_raw = cf_model.predict_rating(user_id, row['talk_id'])
        cf_norm = (cf_raw - 1.0) / 4.0
        expected_score = round(float((alpha * sim) + ((1.0 - alpha) * cf_norm)), 4)
        assert abs(row['hybrid_score'] - expected_score) <= 1e-3, f"Mismatch in hybrid score: {row['hybrid_score']} vs {expected_score}"

def test_hybrid_respects_watched_talks(hybrid_model):
    """Verify hybrid recommender excludes talks in watched_talks list."""
    user_id = 'U0010'
    query_talk_id = 1001
    watched = [1005, 1010, 1020]
    recs = hybrid_model.recommend(user_id, query_talk_id, top_n=10, watched_talks=watched)
    for tid in watched:
        assert tid not in recs['talk_id'].values, f"Watched talk {tid} was recommended in hybrid mode"

def test_topic_coherence_relevance(content_model, df_talks):
    """Verify semantic relevance: recommendations for education talk contain related education/teaching themes."""
    # Talk 1001: Ken Robinson: Do schools kill creativity? (tags: children, creativity, education, teaching)
    recs = content_model.recommend_by_talk_id(1001, top_n=5)
    all_rec_tags = " ".join(recs['tags_string'].values).lower()
    educational_keywords = ['education', 'teaching', 'creativity', 'school', 'children', 'learning']
    found_keywords = [kw for kw in educational_keywords if kw in all_rec_tags]
    assert len(found_keywords) >= 2, f"Expected education-related tags, found keywords: {found_keywords}"
