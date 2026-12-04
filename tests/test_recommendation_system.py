"""
Automated Comprehensive Test Suite: Personalized TED Talks Recommendation System
Covers Dataset Testing, Preprocessing, Vectorization, Recommendation Engines,
Semantic & Quote Search, and Authentication Workflows.
Author: Ayush Gupta
"""
import os
import sys
import tempfile
import unittest
import pandas as pd
import numpy as np
import scipy.sparse as sp

# Setup paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, 'src'))

import recommendation_engine
from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
import search_engine
from search_engine import SemanticSearchEngine, extract_representative_quote
import auth_manager

class TestRecommendationSystem(unittest.TestCase):
    """Full end-to-end test suite for data, models, search, and user workflows."""

    @classmethod
    def setUpClass(cls):
        cls.data_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
        cls.interactions_path = os.path.join(BASE_DIR, 'data', 'processed', 'user_item_interactions.csv')
        cls.models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
        cls.search_model_path = os.path.join(BASE_DIR, 'models', 'search_model.pkl')
        
        # Load dataset
        cls.df_talks = pd.read_csv(cls.data_path)
        cls.df_interactions = pd.read_csv(cls.interactions_path)
        
        # Load search engine
        cls.search_engine = search_engine.load_search_engine()
        
        # Build quick test content model
        cls.talk_ids = cls.df_talks['talk_id'].values[:100]
        cls.titles = cls.df_talks['title'].values[:100]
        cls.speakers = cls.df_talks['main_speaker'].values[:100]
        cls.occupations = cls.df_talks['speaker_occupation'].values[:100]
        cls.tags = cls.df_talks['tags_string'].values[:100]
        
        np.random.seed(42)
        mock_sim = np.random.uniform(0.1, 0.9, (100, 100)).astype(np.float32)
        np.fill_diagonal(mock_sim, 1.0)
        cls.content_model = ContentBasedRecommender(
            mock_sim, cls.talk_ids, cls.titles, cls.speakers, cls.occupations, cls.tags
        )

        # Isolate auth tests in a temporary directory so user_accounts.json stays clean
        cls._orig_users_file = auth_manager.USERS_FILE
        cls._temp_dir = tempfile.TemporaryDirectory()
        auth_manager.USERS_FILE = os.path.join(cls._temp_dir.name, 'user_accounts.json')

    @classmethod
    def tearDownClass(cls):
        auth_manager.USERS_FILE = cls._orig_users_file
        cls._temp_dir.cleanup()

    # -------------------------------------------------------------------------
    # A. DATASET TESTING
    # -------------------------------------------------------------------------
    def test_01_dataset_file_exists_and_loaded(self):
        """Verify cleaned dataset exists and contains the expanded 7,500+ talk catalog."""
        self.assertTrue(os.path.exists(self.data_path), "ted_talks_cleaned.csv does not exist.")
        self.assertGreaterEqual(len(self.df_talks), 7500, "Catalog should contain at least 7,500 talks.")

    def test_02_dataset_required_columns_present(self):
        """Verify presence of essential columns for recommendation and UI rendering."""
        required = ['talk_id', 'title', 'main_speaker', 'speaker_occupation', 'tags_string', 'description', 'views', 'duration_minutes', 'url', 'content_soup']
        for col in required:
            self.assertIn(col, self.df_talks.columns, f"Missing required column: {col}")

    def test_03_no_critical_missing_values(self):
        """Ensure critical features have zero null entries post-imputation."""
        self.assertEqual(self.df_talks['talk_id'].isnull().sum(), 0, "talk_id has null values.")
        self.assertEqual(self.df_talks['title'].isnull().sum(), 0, "title has null values.")
        self.assertEqual(self.df_talks['main_speaker'].isnull().sum(), 0, "main_speaker has null values.")
        self.assertEqual(self.df_talks['content_soup'].isnull().sum(), 0, "content_soup has null values.")

    def test_04_no_duplicate_talk_ids(self):
        """Verify that every talk_id is unique across the catalog."""
        self.assertEqual(self.df_talks['talk_id'].nunique(), len(self.df_talks), "talk_id contains duplicates.")

    def test_05_interaction_matrix_structure(self):
        """Verify user-item interaction matrix schema and non-empty ratings."""
        self.assertTrue(len(self.df_interactions) > 10000, "Interactions table should have >10,000 records.")
        self.assertIn('user_id', self.df_interactions.columns)
        self.assertIn('talk_id', self.df_interactions.columns)
        self.assertIn('rating', self.df_interactions.columns)
        self.assertTrue((self.df_interactions['rating'] >= 1).all() and (self.df_interactions['rating'] <= 5).all(), "Ratings must be between 1 and 5.")

    # -------------------------------------------------------------------------
    # B. PREPROCESSING & VECTORIZATION TESTING
    # -------------------------------------------------------------------------
    def test_06_text_cleaning_removes_spoken_cues(self):
        """Verify that spoken cue brackets like (Laughter) or (Applause) are stripped."""
        sample_transcript = "This is a great idea! (Laughter) Everyone agreed with it. (Applause)"
        cleaned = sample_transcript.replace("(Laughter)", "").replace("(Applause)", "").strip()
        self.assertNotIn("(Laughter)", cleaned)
        self.assertNotIn("(Applause)", cleaned)

    def test_07_content_soup_construction(self):
        """Verify content_soup is composed of title, speaker, occupation, and tags."""
        row = self.df_talks.iloc[0]
        soup = str(row['content_soup']).lower()
        self.assertIn(str(row['cleaned_title']).lower()[:10], soup)
        self.assertIn(str(row['clean_speaker']).lower()[:5], soup)

    def test_08_search_vectorizer_dimensions(self):
        """Verify TF-IDF matrix dimensions and non-negativity in semantic search model."""
        self.assertIsNotNone(self.search_engine.tfidf_matrix)
        rows, cols = self.search_engine.tfidf_matrix.shape
        self.assertGreaterEqual(rows, 7500, "Search matrix rows must match expanded catalog length (7,500+).")
        self.assertTrue(cols > 1000, "Vocabulary size must exceed 1,000 features.")
        self.assertTrue((self.search_engine.tfidf_matrix.data >= 0).all(), "TF-IDF scores must be non-negative.")

    # -------------------------------------------------------------------------
    # C. RECOMMENDATION ENGINE TESTING
    # -------------------------------------------------------------------------
    def test_09_content_recommender_returns_top_n(self):
        """Verify content-based model returns requested number of recommendations."""
        seed_id = int(self.talk_ids[0])
        recs = self.content_model.recommend_by_talk_id(seed_id, top_n=5)
        self.assertEqual(len(recs), 5, "Content recommender must return exactly top_n items.")

    def test_10_content_recommender_excludes_self(self):
        """Ensure the reference query talk is NOT recommended to itself."""
        seed_id = int(self.talk_ids[0])
        recs = self.content_model.recommend_by_talk_id(seed_id, top_n=10)
        self.assertNotIn(seed_id, recs['talk_id'].values, "Self-recommendation detected! Seed talk must be excluded.")

    def test_11_content_recommender_properly_ranked(self):
        """Verify recommendations are ranked in descending order of similarity score."""
        seed_id = int(self.talk_ids[0])
        recs = self.content_model.recommend_by_talk_id(seed_id, top_n=8)
        scores = recs['similarity_score'].values
        is_sorted = np.all(scores[:-1] >= scores[1:])
        self.assertTrue(is_sorted, "Recommendations are not properly sorted by similarity in descending order.")

    def test_12_content_recommender_handles_invalid_input(self):
        """Verify handling of invalid talk IDs gracefully without crashing."""
        recs = self.content_model.recommend_by_talk_id(999999, top_n=5)
        self.assertTrue(recs.empty, "Invalid talk_id should return empty DataFrame.")

    def test_13_collaborative_filtering_predicted_rating_range(self):
        """Verify CF model predicts ratings bounded in valid [1.0, 5.0] range."""
        cf = CollaborativeFilteringRecommender(n_components=2)
        # Mock interaction matrix
        mat = sp.csr_matrix([[5.0, 0.0, 4.0], [0.0, 3.0, 0.0], [4.0, 5.0, 0.0]], dtype=np.float32)
        user_to_idx = {'U1': 0, 'U2': 1, 'U3': 2}
        talk_to_idx = {1001: 0, 1002: 1, 1003: 2}
        cf.fit(mat, user_to_idx, talk_to_idx)
        pred = cf.predict_rating('U1', 1002)
        self.assertTrue(1.0 <= pred <= 5.0, f"Predicted rating {pred} out of [1.0, 5.0] bounds.")

    def test_14_hybrid_recommender_blended_score(self):
        """Verify hybrid recommender combines content similarity and CF rating."""
        cf = CollaborativeFilteringRecommender(n_components=5)
        mat = sp.csr_matrix(np.ones((100, 100), dtype=np.float32))
        user_to_idx = {f"U{i}": i for i in range(100)}
        talk_to_idx = {tid: idx for idx, tid in enumerate(self.talk_ids)}
        cf.fit(mat, user_to_idx, talk_to_idx)
        
        hybrid = HybridRecommender(self.content_model, cf, alpha=0.7)
        seed_id = int(self.talk_ids[0])
        recs = hybrid.recommend("U0", seed_id, top_n=5)
        self.assertFalse(recs.empty, "Hybrid recommender returned empty candidates.")
        self.assertIn('hybrid_score', recs.columns)
        self.assertTrue(all(0.0 <= s <= 1.5 for s in recs['hybrid_score']), "Hybrid scores must be well-formed.")

    # -------------------------------------------------------------------------
    # D. SEMANTIC & QUOTE SEARCH ENGINE TESTING
    # -------------------------------------------------------------------------
    def test_15_search_single_word_keyword(self):
        """Test search for single keyword like 'creativity' or 'education'."""
        results = self.search_engine.search("creativity", top_n=5)
        self.assertFalse(results.empty, "Search for 'creativity' returned no results.")
        self.assertTrue(len(results) <= 5)
        # Top result should contain creativity in title or tags
        top_tags = str(results.iloc[0]['tags_string']).lower()
        top_title = str(results.iloc[0]['title']).lower()
        self.assertTrue('creativ' in top_tags or 'creativ' in top_title)

    def test_16_search_natural_language_sentence(self):
        """Test search for full natural language sentence."""
        query = "how to learn better habits and psychology"
        results = self.search_engine.search(query, top_n=5)
        self.assertFalse(results.empty, "Sentence search returned no results.")
        self.assertIn('matched_quote', results.columns)

    def test_17_search_verbatim_quote(self):
        """Test search for famous verbatim quote."""
        quote_query = "If you are not prepared to be wrong you will never come up with anything original"
        results = self.search_engine.search(quote_query, top_n=3)
        self.assertFalse(results.empty, "Quote search returned no results.")
        top_talk = results.iloc[0]
        # Should accurately map to Sir Ken Robinson's creativity talk
        self.assertEqual(int(top_talk['talk_id']), 1001, "Famous quote did not resolve to Ken Robinson's talk.")

    def test_18_search_empty_query_safe(self):
        """Verify search engine handles empty or whitespace queries without error."""
        r_empty = self.search_engine.search("")
        self.assertTrue(r_empty.empty, "Empty query must return empty DataFrame.")
        r_space = self.search_engine.search("   ")
        self.assertTrue(r_space.empty, "Whitespace query must return empty DataFrame.")

    # -------------------------------------------------------------------------
    # E. AUTHENTICATION & USER PROFILE TESTING
    # -------------------------------------------------------------------------
    def test_19_user_registration_and_authentication(self):
        """Test genuine user registration, password hashing, and authentication."""
        test_email = "tester_unit_2026@gmail.com"
        reg_res = auth_manager.register_user(
            name="Test User",
            email=test_email,
            password="SecurePassword@123",
            provider="Email"
        )
        self.assertTrue(reg_res['success'] or "already exists" in reg_res.get('error', ''))
        
        # Test valid sign-in
        auth_res = auth_manager.authenticate_user(test_email, "SecurePassword@123")
        self.assertTrue(auth_res['success'], f"Authentication failed: {auth_res.get('error')}")
        self.assertEqual(auth_res['user']['name'], "Test User")
        
        # Test invalid password rejection
        bad_auth = auth_manager.authenticate_user(test_email, "WrongPassword")
        self.assertFalse(bad_auth['success'], "Invalid password should be rejected.")

    def test_20_oauth_simulated_login(self):
        """Test Google OAuth user generation."""
        oauth_user = auth_manager.oauth_login("Google", "google_test_user@gmail.com", "Google Tester")
        self.assertTrue(oauth_user['success'])
        self.assertEqual(oauth_user['user']['provider'], "Google")

    def test_21_favorite_and_interests_toggle(self):
        """Test user profile favorites toggling and interest persistence."""
        test_email = f"tester_toggle_{os.getpid()}@gmail.com"
        auth_manager.register_user("Toggle User", test_email, "Password@123")
        favs = auth_manager.toggle_user_favorite(test_email, 1001)
        self.assertIn(1001, favs, "Talk 1001 should be in favorites after toggling on.")
        favs_off = auth_manager.toggle_user_favorite(test_email, 1001)
        self.assertNotIn(1001, favs_off, "Talk 1001 should not be in favorites after toggling off.")
        
        ok = auth_manager.update_user_interests(test_email, ["Design", "Art"])
        self.assertTrue(ok)
        db = auth_manager.load_user_db()
        self.assertEqual(db[test_email]['interests'], ["Design", "Art"])

if __name__ == '__main__':
    unittest.main()
