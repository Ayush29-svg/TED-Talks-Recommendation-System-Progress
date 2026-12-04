"""
Unit and Integration Tests for Phase 4: Cosine Similarity Calculations & Ranking.
Author: Ayush Gupta
"""
import pytest
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def test_cosine_similarity_mathematical_bounds():
    """Verify that cosine similarity of non-negative vectors strictly resides in [0.0, 1.0]."""
    v1 = np.array([[1.0, 2.0, 0.0, 4.0]])
    v2 = np.array([[0.0, 1.0, 3.0, 2.0]])
    sim = cosine_similarity(v1, v2)[0, 0]
    assert 0.0 <= sim <= 1.0, f"Similarity {sim} out of bounds"

def test_cosine_similarity_identity_and_orthogonality():
    """Verify self-similarity equals 1.0 and completely disjoint vectors yield 0.0."""
    v1 = np.array([[0.5, 0.5, 0.5, 0.5]])
    assert np.isclose(cosine_similarity(v1, v1)[0, 0], 1.0)
    
    # Orthogonal vectors (zero term overlap)
    v_a = np.array([[1.0, 2.0, 0.0, 0.0]])
    v_b = np.array([[0.0, 0.0, 3.0, 4.0]])
    assert np.isclose(cosine_similarity(v_a, v_b)[0, 0], 0.0)

def test_similarity_matrix_properties(feature_artifacts, df_talks):
    """Verify on-the-fly soup TF-IDF and 256-dim LSA cosine similarity shape, symmetry, and diagonal values."""
    soup_mat = feature_artifacts['soup_matrix']
    lsa_mat = feature_artifacts['lsa_embeddings']
    assert soup_mat.shape[0] == len(df_talks)
    assert lsa_mat.shape == (len(df_talks), 256)

    sim_mat = cosine_similarity(soup_mat[:200], soup_mat[:200])
    assert sim_mat.shape == (200, 200), f"Expected (200, 200), got {sim_mat.shape}"

    # Check diagonal elements are ~1.0
    diag = np.diag(sim_mat)
    assert np.allclose(diag, 1.0, atol=1e-3), "Diagonal self-similarity elements must be 1.0"

    # Check bounds
    assert sim_mat.min() >= -1e-5, f"Found negative similarity: {sim_mat.min()}"
    assert sim_mat.max() <= 1.0 + 1e-4, f"Similarity exceeds 1.0: {sim_mat.max()}"

    # Check symmetry: S[i, j] == S[j, i] on sample index pairs
    sample_pairs = [(10, 50), (20, 120), (45, 180), (80, 195)]
    for i, j in sample_pairs:
        assert np.isclose(sim_mat[i, j], sim_mat[j, i], atol=1e-4), f"Asymmetry detected at ({i}, {j})"

def test_ranking_monotonicity(content_model, sample_talk_ids):
    """Verify that returned similarity scores are monotonically decreasing."""
    for tid in sample_talk_ids:
        recs = content_model.recommend_by_talk_id(tid, top_n=10)
        scores = recs['similarity_score'].values
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], f"Ranking violation for talk {tid}: score {scores[i]} < {scores[i+1]}"

def test_similarity_score_distribution(feature_artifacts):
    """Verify realistic global distribution of TF-IDF similarities (off-diagonal mean < 0.25)."""
    soup_mat = feature_artifacts['soup_matrix']
    np.random.seed(42)
    sample_rows = np.random.choice(soup_mat.shape[0], size=200, replace=False)
    sample_sub = cosine_similarity(soup_mat[sample_rows], soup_mat)

    mean_val = float(sample_sub.mean())
    # Content soup TF-IDF similarities across heterogeneous talks are generally sparse / low on average
    assert 0.005 <= mean_val <= 0.25, f"Unexpected mean similarity across talks: {mean_val:.4f}"
