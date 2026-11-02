"""
Module 3: Feature Engineering & Vectorization
Converts text data (content soup, transcripts, and tags) into numerical TF-IDF
representations and constructs sparse user-item interaction matrices for collaborative filtering.
"""
import os
import pickle
import logging
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def build_vectorizers():
    """
    Fits TF-IDF models on:
    1. content_soup (title, speaker, occupation, tags, description)
    2. talk transcripts
    3. tags string
    Saves fitted vectorizers, feature matrices, and computes talk similarity matrices.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    cleaned_csv = os.path.join(PROCESSED_DATA_DIR, 'ted_talks_cleaned.csv')
    logging.info(f"Loading cleaned TED talks dataset from {cleaned_csv}...")
    df = pd.read_csv(cleaned_csv)
    
    # 1. Content Soup TF-IDF Vectorizer
    logging.info("Fitting TF-IDF vectorizer on content soup (ngram_range=(1,2), max_features=5000)...")
    tfidf_soup = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        sublinear_tf=True
    )
    soup_matrix = tfidf_soup.fit_transform(df['content_soup'].fillna(''))
    logging.info(f"Content soup matrix shape: {soup_matrix.shape}")
    
    # 2. Transcripts TF-IDF Vectorizer (for deep transcript text matching)
    logging.info("Fitting TF-IDF vectorizer on transcripts (max_features=8000)...")
    tfidf_transcripts = TfidfVectorizer(
        max_features=8000,
        stop_words='english',
        sublinear_tf=True
    )
    transcript_matrix = tfidf_transcripts.fit_transform(df['cleaned_transcript'].fillna(''))
    logging.info(f"Transcript matrix shape: {transcript_matrix.shape}")
    
    # 3. Tags TF-IDF Vectorizer
    logging.info("Fitting TF-IDF vectorizer on topic tags...")
    tfidf_tags = TfidfVectorizer(
        token_pattern=r'(?u)\b\w+\b',
        stop_words='english'
    )
    tags_matrix = tfidf_tags.fit_transform(df['tags_string'].fillna(''))
    logging.info(f"Tags matrix shape: {tags_matrix.shape}")
    
    # 4. Compute Content-Based Cosine Similarity Matrix
    logging.info("Computing cosine similarity matrix for content soup...")
    soup_sim_matrix = cosine_similarity(soup_matrix, soup_matrix).astype(np.float32)
    
    # 5. User-Item Interaction Matrix Construction (Collaborative Filtering)
    interactions_csv = os.path.join(PROCESSED_DATA_DIR, 'user_item_interactions.csv')
    logging.info(f"Loading user interactions from {interactions_csv}...")
    df_interactions = pd.read_csv(interactions_csv)
    
    # Build unique mapping indices
    user_ids = sorted(df_interactions['user_id'].unique())
    talk_ids = sorted(df['talk_id'].unique())
    
    user_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
    talk_to_idx = {tid: idx for idx, tid in enumerate(talk_ids)}
    idx_to_talk = {idx: tid for tid, idx in talk_to_idx.items()}
    idx_to_user = {idx: uid for uid, idx in user_to_idx.items()}
    
    rows = df_interactions['user_id'].map(user_to_idx).values
    cols = df_interactions['talk_id'].map(talk_to_idx).values
    ratings = df_interactions['rating'].values
    
    # Sparse CSR interaction matrix
    interaction_sparse = sparse.csr_matrix(
        (ratings, (rows, cols)),
        shape=(len(user_ids), len(talk_ids)),
        dtype=np.float32
    )
    logging.info(f"Sparse user-item interaction matrix shape: {interaction_sparse.shape} with {interaction_sparse.nnz} non-zeros")
    
    # Save all vectorization models and matrices
    model_artifacts = {
        'tfidf_soup': tfidf_soup,
        'soup_matrix': soup_matrix,
        'soup_sim_matrix': soup_sim_matrix,
        'tfidf_transcripts': tfidf_transcripts,
        'transcript_matrix': transcript_matrix,
        'tfidf_tags': tfidf_tags,
        'tags_matrix': tags_matrix,
        'user_to_idx': user_to_idx,
        'talk_to_idx': talk_to_idx,
        'idx_to_talk': idx_to_talk,
        'idx_to_user': idx_to_user,
        'interaction_sparse': interaction_sparse
    }
    
    artifacts_path = os.path.join(MODELS_DIR, 'feature_artifacts.pkl')
    with open(artifacts_path, 'wb') as f:
        pickle.dump(model_artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(f"All feature engineering artifacts saved to {artifacts_path}")
    
    return model_artifacts

if __name__ == '__main__':
    build_vectorizers()
