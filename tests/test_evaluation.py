"""
Unit and Integration Tests for Recommendation Evaluation Metrics.
Author: Ayush Gupta
"""
import pytest
import numpy as np
from src.evaluation_metrics import (
    precision_at_k,
    recall_at_k,
    average_precision_at_k,
    ndcg_at_k
)

def test_precision_at_k():
    """Verify Precision@K calculation under various hit scenarios."""
    recommended = [101, 102, 103, 104, 105]
    relevant = {101, 103, 105, 107}
    
    # 3 hits in top 5 -> 3/5 = 0.6
    assert np.isclose(precision_at_k(recommended, relevant, k=5), 0.6)
    
    # top 2: 101 is hit -> 1/2 = 0.5
    assert np.isclose(precision_at_k(recommended, relevant, k=2), 0.5)
    
    # zero hits
    assert precision_at_k(recommended, {999, 888}, k=5) == 0.0
    
    # edge case: k=0 or empty list
    assert precision_at_k([], relevant, k=5) == 0.0
    assert precision_at_k(recommended, relevant, k=0) == 0.0

def test_recall_at_k():
    """Verify Recall@K calculation."""
    recommended = [101, 102, 103, 104, 105]
    relevant = {101, 103, 105, 107}  # 4 relevant items
    
    # 3 hits out of 4 relevant items -> 3/4 = 0.75
    assert np.isclose(recall_at_k(recommended, relevant, k=5), 0.75)
    
    # top 2: 1 hit out of 4 -> 1/4 = 0.25
    assert np.isclose(recall_at_k(recommended, relevant, k=2), 0.25)
    
    # empty relevant set
    assert recall_at_k(recommended, set(), k=5) == 0.0

def test_average_precision_at_k():
    """Verify Average Precision@K (AP@K) ranking quality."""
    # Hit at pos 1 (p=1/1=1.0) and pos 3 (p=2/3=0.6667)
    recommended = [101, 102, 103, 104, 105]
    relevant = {101, 103}
    # ap = (1.0 + 2/3) / 2 = 1.6667 / 2 = 0.8333
    ap = average_precision_at_k(recommended, relevant, k=5)
    assert np.isclose(ap, 5.0 / 6.0)

    # Empty relevant set
    assert average_precision_at_k(recommended, set(), k=5) == 0.0

def test_ndcg_at_k():
    """Verify Normalized Discounted Cumulative Gain@K."""
    recommended = [101, 102, 103]
    # Ratings 1 to 5
    relevant_scores = {101: 5.0, 102: 3.0, 103: 1.0}
    
    # Perfect ranking -> NDCG should be 1.0
    assert np.isclose(ndcg_at_k(recommended, relevant_scores, k=3), 1.0)
    
    # Inverted ranking
    inverted = [103, 102, 101]
    ndcg_inverted = ndcg_at_k(inverted, relevant_scores, k=3)
    assert 0.0 < ndcg_inverted < 1.0
    
    # No relevant items found
    assert ndcg_at_k([901, 902], relevant_scores, k=2) == 0.0
