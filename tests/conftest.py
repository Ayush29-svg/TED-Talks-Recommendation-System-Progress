"""
Pytest configuration and shared fixtures for TED Talks Recommender Test Suite.
Author: Ayush Gupta
"""
import os
import sys
import pickle
import pytest
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import recommendation_engine
from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
import search_engine
from search_engine import SemanticSearchEngine, load_search_engine
import auth_manager

# Ensure __main__ references map to recommendation_engine during unpickling
current_module = sys.modules[__name__]
setattr(current_module, 'ContentBasedRecommender', ContentBasedRecommender)
setattr(current_module, 'CollaborativeFilteringRecommender', CollaborativeFilteringRecommender)
setattr(current_module, 'HybridRecommender', HybridRecommender)

class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('__main__', 'recommendation_engine'):
            module = 'src.recommendation_engine'
        elif module == 'search_engine':
            module = 'src.search_engine'
        return super().find_class(module, name)

@pytest.fixture(scope="session")
def base_dir():
    return BASE_DIR

@pytest.fixture(scope="session")
def df_talks():
    """Load cleaned dataset of 2,628 talks."""
    path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    return pd.read_csv(path)

@pytest.fixture(scope="session")
def df_interactions():
    """Load 500-user interaction benchmark dataset."""
    path = os.path.join(BASE_DIR, 'data', 'processed', 'user_item_interactions.csv')
    return pd.read_csv(path)

@pytest.fixture(scope="session")
def models_bundle():
    """Load serialized recommendation models bundle."""
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
    with open(models_path, 'rb') as f:
        bundle = ModelUnpickler(f).load()
    return bundle

@pytest.fixture(scope="session")
def feature_artifacts():
    """Load serialized feature engineering artifacts."""
    artifacts_path = os.path.join(BASE_DIR, 'models', 'feature_artifacts.pkl')
    with open(artifacts_path, 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts

@pytest.fixture(scope="session")
def content_model(models_bundle):
    return models_bundle['content_model']

@pytest.fixture(scope="session")
def cf_model(models_bundle):
    return models_bundle['cf_model']

@pytest.fixture(scope="session")
def hybrid_model(models_bundle):
    return models_bundle['hybrid_model']

@pytest.fixture(scope="session")
def semantic_search_engine():
    """Load trained semantic & quote search engine."""
    return load_search_engine()

@pytest.fixture(scope="session")
def sample_talk_ids():
    """Sample diverse talk IDs for testing."""
    return [1001, 1002, 1005, 1008, 1010, 1050, 1100]
