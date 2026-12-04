"""
Unit and Integration Tests for Phase 3: Data Preprocessing Pipeline.
Author: Ayush Gupta
"""
import pytest
import pandas as pd
import numpy as np
from src.data_preprocessing import clean_text, parse_literal, parse_ratings

def test_clean_text_basic():
    """Verify standard text cleaning: lowercasing, punctuation removal, stopword filtering."""
    raw = "The quick BROWN fox jumps over the lazy dog! 123"
    cleaned = clean_text(raw, remove_stopwords=True)
    assert "brown" in cleaned
    assert "THE" not in cleaned
    assert "!" not in cleaned
    # Stopwords like 'the' and 'over' should be filtered out
    tokens = cleaned.split()
    assert "the" not in tokens
    assert "over" not in tokens

def test_clean_text_stage_cues_removal():
    """Verify that audience reactions and stage cues like (Laughter) and [Applause] are stripped."""
    raw = "I want to share an idea (Laughter). It changed my life [Applause] completely."
    cleaned = clean_text(raw, remove_stopwords=False)
    assert "laughter" not in cleaned
    assert "applause" not in cleaned
    assert "share" in cleaned
    assert "idea" in cleaned
    assert "completely" in cleaned

def test_clean_text_url_removal():
    """Verify that web links and URLs are stripped from text."""
    raw = "Check our website https://www.ted.com/talks or http://example.org/study for details."
    cleaned = clean_text(raw, remove_stopwords=False)
    assert "https" not in cleaned
    assert "www.ted.com" not in cleaned
    assert "example.org" not in cleaned
    assert "details" in cleaned

def test_clean_text_edge_cases():
    """Verify handling of empty strings, None, numbers, and whitespace."""
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""
    assert clean_text(12345) == ""
    assert clean_text("!!! ??? ...") == ""

def test_parse_literal_valid_and_invalid():
    """Verify ast.literal_eval wrapper gracefully parses valid strings and catches malformed data."""
    valid_list_str = "['technology', 'design', 'future']"
    assert parse_literal(valid_list_str, []) == ['technology', 'design', 'future']
    
    valid_dict_str = "{'count': 150, 'name': 'Inspiring'}"
    assert parse_literal(valid_dict_str, {}) == {'count': 150, 'name': 'Inspiring'}
    
    # Malformed string should return default
    assert parse_literal("['unclosed string", []) == []
    assert parse_literal(None, []) == []
    assert parse_literal(float('nan'), {}) == {}

def test_parse_ratings():
    """Verify parsing of TED community rating breakdowns."""
    ratings_sample = [
        {'id': 1, 'name': 'Beautiful', 'count': 450},
        {'id': 2, 'name': 'Inspiring', 'count': 1200},
        {'id': 3, 'name': 'Funny', 'count': 300}
    ]
    total_votes, top_sentiment, breakdown = parse_ratings(ratings_sample)
    assert total_votes == 1950
    assert top_sentiment == 'Inspiring'
    assert breakdown['Inspiring'] == 1200
    assert breakdown['Beautiful'] == 450
    assert breakdown['Funny'] == 300

def test_parse_ratings_empty_and_invalid():
    """Verify graceful handling of empty or invalid rating structures."""
    total, sentiment, breakdown = parse_ratings([])
    assert total == 0
    assert sentiment == 'Inspiring'
    assert breakdown == {}
    
    total, sentiment, breakdown = parse_ratings(None)
    assert total == 0
    assert sentiment == 'Inspiring'
    assert breakdown == {}

def test_imputed_transcripts_integrity(df_talks):
    """Verify all catalog talks have a valid, non-empty transcript (imputed where raw was missing)."""
    assert df_talks['transcript'].notnull().all(), "Found null transcripts in cleaned dataset."
    assert (df_talks['transcript'].str.len() >= 5).all(), "Found talks with suspiciously short or empty transcripts."
    # Check that talks flagged as having no raw transcript were properly imputed
    imputed_talks = df_talks[~df_talks['has_transcript']]
    assert len(imputed_talks) >= 86, f"Expected at least 86 imputed talks, found {len(imputed_talks)}"
    for _, row in imputed_talks.iterrows():
        assert len(row['transcript']) > 0
        assert row['title'] in row['transcript']

def test_content_soup_construction(df_talks):
    """Verify that content soup properly combines title, speaker, occupation, tags, and description."""
    assert 'content_soup' in df_talks.columns
    sample = df_talks.iloc[0]
    soup = sample['content_soup']
    assert isinstance(soup, str)
    assert len(soup.split()) >= 5
    # Cleaned title words should appear in soup
    title_words = sample['cleaned_title'].split()
    if title_words:
        assert any(w in soup for w in title_words)
