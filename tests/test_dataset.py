"""
Unit and Integration Tests for Phase 2: Dataset Validation & Quality Assurance.
Author: Ayush Gupta
"""
import os
import pytest
import pandas as pd
import numpy as np

def test_raw_dataset_files_exist(base_dir):
    """Verify raw dataset files are present in data/raw/."""
    ted_main_path = os.path.join(base_dir, 'data', 'raw', 'ted_main.csv')
    transcripts_path = os.path.join(base_dir, 'data', 'raw', 'transcripts.csv')
    assert os.path.exists(ted_main_path), "Missing raw file: data/raw/ted_main.csv"
    assert os.path.exists(transcripts_path), "Missing raw file: data/raw/transcripts.csv"

def test_cleaned_dataset_dimensions(df_talks):
    """Verify cleaned dataset contains the expanded 7,500+ talk catalog and expected columns."""
    assert len(df_talks) >= 7500, f"Expected >= 7,500 talks, found {len(df_talks)}"
    assert df_talks.shape[1] >= 40, f"Expected at least 40 features, found {df_talks.shape[1]}"

def test_required_columns_present(df_talks):
    """Verify all features required by the recommendation engine and UI are present."""
    required_cols = [
        'talk_id', 'title', 'main_speaker', 'speaker_occupation',
        'tags_string', 'description', 'views', 'duration_minutes',
        'url', 'content_soup', 'cleaned_title', 'clean_speaker',
        'cleaned_description', 'cleaned_transcript', 'dominant_sentiment'
    ]
    for col in required_cols:
        assert col in df_talks.columns, f"Required column '{col}' is missing from cleaned dataset."

def test_no_critical_missing_values(df_talks):
    """Verify 0 missing values across all critical recommendation and display fields."""
    critical_fields = ['talk_id', 'title', 'main_speaker', 'content_soup', 'cleaned_title', 'clean_speaker']
    for field in critical_fields:
        null_count = df_talks[field].isnull().sum()
        assert null_count == 0, f"Critical field '{field}' contains {null_count} null entries."

def test_no_duplicate_talk_ids(df_talks):
    """Verify that every talk_id in the catalog is strictly unique."""
    unique_count = df_talks['talk_id'].nunique()
    total_count = len(df_talks)
    assert unique_count == total_count, f"Found {total_count - unique_count} duplicate talk_id entries."

def test_talk_id_range_and_datatype(df_talks):
    """Verify talk_id is integer type starting from 1001 sequentially through the full catalog."""
    assert pd.api.types.is_numeric_dtype(df_talks['talk_id']), "talk_id must be numeric."
    assert df_talks['talk_id'].min() == 1001, f"Expected min talk_id 1001, got {df_talks['talk_id'].min()}"
    expected_max = 1000 + len(df_talks)
    assert df_talks['talk_id'].max() == expected_max, f"Expected max talk_id {expected_max}, got {df_talks['talk_id'].max()}"

def test_views_and_duration_positive(df_talks):
    """Verify views and duration_minutes are strictly positive real numbers."""
    assert (df_talks['views'] > 0).all(), "Found talks with zero or negative views."
    assert (df_talks['duration_minutes'] > 0).all(), "Found talks with zero or negative duration."

def test_user_interaction_matrix_integrity(df_interactions):
    """Verify 500-user interaction benchmark matrix structure and rating values."""
    assert len(df_interactions) >= 15000, f"Expected >=15,000 interactions, found {len(df_interactions)}"
    assert 'user_id' in df_interactions.columns
    assert 'talk_id' in df_interactions.columns
    assert 'rating' in df_interactions.columns
    assert df_interactions['rating'].min() >= 1, "Ratings below minimum allowed (1)."
    assert df_interactions['rating'].max() <= 5, "Ratings exceed maximum allowed (5)."
    assert df_interactions['user_id'].nunique() == 500, "Expected exactly 500 unique user personas."
