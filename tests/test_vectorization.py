"""
Unit and Integration Tests for Phase 3: TF-IDF Vectorization & Matrix Generation.
Author: Ayush Gupta
"""
import pytest
import numpy as np
from scipy import sparse

def test_soup_tfidf_vectorizer_config(feature_artifacts):
    """Verify content soup TF-IDF vectorizer configuration parameters."""
    vec = feature_artifacts['tfidf_soup']
    assert vec.max_features == 8000, f"Expected 8,000 max features, got {vec.max_features}"
    assert vec.ngram_range == (1, 2), f"Expected (1, 2) n-gram range, got {vec.ngram_range}"
    assert vec.stop_words == 'english', "Expected english stopwords"
    assert vec.sublinear_tf is True, "Expected sublinear_tf=True for log frequency scaling"

def test_transcript_tfidf_vectorizer_config(feature_artifacts):
    """Verify transcript TF-IDF vectorizer configuration parameters."""
    vec = feature_artifacts['tfidf_transcripts']
    assert vec.max_features == 8000, f"Expected 8,000 max features, got {vec.max_features}"
    assert vec.stop_words == 'english', "Expected english stopwords"
    assert vec.sublinear_tf is True, "Expected sublinear_tf=True"

def test_vector_matrix_dimensions(feature_artifacts, df_talks):
    """Verify exact dimensions of feature matrices and LSA embeddings match talk counts."""
    n_talks = len(df_talks)
    soup_mat = feature_artifacts['soup_matrix']
    transcript_mat = feature_artifacts['transcript_matrix']
    tags_mat = feature_artifacts['tags_matrix']
    lsa_mat = feature_artifacts['lsa_embeddings']

    assert soup_mat.shape == (n_talks, 8000), f"Unexpected soup matrix shape: {soup_mat.shape}"
    assert transcript_mat.shape == (n_talks, 8000), f"Unexpected transcript matrix shape: {transcript_mat.shape}"
    assert tags_mat.shape[0] == n_talks, f"Unexpected tags matrix row count: {tags_mat.shape[0]}"
    assert lsa_mat.shape == (n_talks, 256), f"Unexpected LSA embedding shape: {lsa_mat.shape}"

def test_no_nan_or_inf_in_feature_matrices(feature_artifacts):
    """Verify feature matrices contain zero NaN or Inf values."""
    for key in ['soup_matrix', 'transcript_matrix', 'tags_matrix', 'lsa_embeddings']:
        mat = feature_artifacts[key]
        if sparse.issparse(mat):
            assert not np.isnan(mat.data).any(), f"Found NaN values in {key}"
            assert not np.isinf(mat.data).any(), f"Found Inf values in {key}"
        else:
            assert not np.isnan(mat).any(), f"Found NaN values in {key}"
            assert not np.isinf(mat).any(), f"Found Inf values in {key}"

def test_tfidf_weights_non_negative_and_bounded(feature_artifacts):
    """Verify TF-IDF feature weights are non-negative and bounded within [0.0, 1.0]."""
    soup_mat = feature_artifacts['soup_matrix']
    assert soup_mat.data.min() >= 0.0, "TF-IDF weights must be non-negative"
    assert soup_mat.data.max() <= 1.0 + 1e-5, "Normalized TF-IDF weights should not exceed 1.0"

def test_matrix_sparsity(feature_artifacts):
    """Verify that text feature matrices exhibit realistic high-dimensional sparsity (>95%)."""
    soup_mat = feature_artifacts['soup_matrix']
    density = soup_mat.nnz / (soup_mat.shape[0] * soup_mat.shape[1])
    sparsity = (1.0 - density) * 100
    assert sparsity > 95.0, f"Expected >95% sparsity for soup matrix, got {sparsity:.2f}%"

def test_vectorizer_unseen_and_empty_text(feature_artifacts):
    """Verify vectorizer handles unseen vocabulary and empty strings gracefully without crashing."""
    vec = feature_artifacts['tfidf_soup']
    # Transform unseen gibberish
    unseen_vec = vec.transform(["xyzzy plugh foobarbaz"])
    assert unseen_vec.shape == (1, 8000)
    assert unseen_vec.nnz == 0, "Unseen tokens should yield a zero vector"

    # Transform empty string
    empty_vec = vec.transform([""])
    assert empty_vec.shape == (1, 8000)
    assert empty_vec.nnz == 0

def test_sparse_user_item_matrix_properties(feature_artifacts, df_talks):
    """Verify user-item interaction CSR matrix properties."""
    mat = feature_artifacts['interaction_sparse']
    assert sparse.issparse(mat)
    assert mat.shape == (500, len(df_talks)), f"Expected (500, {len(df_talks)}), got {mat.shape}"
    assert mat.nnz >= 15000, f"Expected >= 15,000 ratings, got {mat.nnz}"
    assert mat.data.min() >= 1.0, "Ratings below minimum 1.0"
    assert mat.data.max() <= 5.0, "Ratings exceed maximum 5.0"
