"""
Module 3: Feature Engineering & Vectorization
Converts text data (content soup, transcripts, and tags) into TF-IDF representations,
256-dimensional LSA semantic embeddings, and sparse user-item interaction matrices.
"""
import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')


def build_vectorizers():
    """
    Fits TF-IDF models and dense LSA semantic embeddings on the merged TED/TEDx catalog:
    1. content_soup TF-IDF (max_features=8000, ngram_range=(1,2))
    2. 256-dim L2-normalized LSA semantic embeddings for conceptual/synonym matching
    3. transcript TF-IDF (max_features=8000)
    4. tags TF-IDF + sparse user-item CSR interaction matrix
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    cleaned_csv = os.path.join(PROCESSED_DATA_DIR, 'ted_talks_cleaned.csv')
    logging.info(f"Loading cleaned TED talks dataset from {cleaned_csv}...")
    df = pd.read_csv(cleaned_csv)

    # 1. Content Soup TF-IDF Vectorizer
    logging.info("Fitting TF-IDF vectorizer on content soup (ngram_range=(1,2), max_features=8000)...")
    tfidf_soup = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        stop_words='english',
        sublinear_tf=True,
        dtype=np.float32,
    )
    soup_matrix = tfidf_soup.fit_transform(df['content_soup'].fillna(''))
    logging.info(f"Content soup matrix shape: {soup_matrix.shape}")

    # 2. Dense 256-dim LSA Semantic Embeddings (captures synonyms & latent topics cleanly)
    n_lsa = min(256, max(2, soup_matrix.shape[1] - 1))
    logging.info(f"Training {n_lsa}-dim LSA Semantic Embeddings via TruncatedSVD...")
    lsa_svd = TruncatedSVD(n_components=n_lsa, random_state=42)
    lsa_raw = lsa_svd.fit_transform(soup_matrix)
    lsa_embeddings = normalize(lsa_raw, norm='l2').astype(np.float16)
    logging.info(f"LSA embeddings shape: {lsa_embeddings.shape}")

    # 3. Transcripts TF-IDF Vectorizer
    logging.info("Fitting TF-IDF vectorizer on transcripts (max_features=8000)...")
    tfidf_transcripts = TfidfVectorizer(
        max_features=8000,
        stop_words='english',
        sublinear_tf=True,
        dtype=np.float32,
    )
    transcript_matrix = tfidf_transcripts.fit_transform(df['cleaned_transcript'].fillna(''))
    logging.info(f"Transcript matrix shape: {transcript_matrix.shape}")

    # 4. Tags TF-IDF Vectorizer
    logging.info("Fitting TF-IDF vectorizer on topic tags...")
    tfidf_tags = TfidfVectorizer(
        token_pattern=r'(?u)\b\w+\b',
        stop_words='english',
        dtype=np.float32,
    )
    tags_matrix = tfidf_tags.fit_transform(df['tags_string'].fillna(''))
    logging.info(f"Tags matrix shape: {tags_matrix.shape}")

    # 5. Load real TED related-videos graph if available
    graph_path = os.path.join(PROCESSED_DATA_DIR, 'ted_related_graph.json')
    related_graph = {}
    if os.path.exists(graph_path):
        with open(graph_path, 'r', encoding='utf-8') as gf:
            raw_g = json.load(gf)
            related_graph = {int(k): [int(x) for x in v] for k, v in raw_g.items()}
    logging.info(f"Loaded TED related-videos ground-truth graph for {len(related_graph):,} talks.")

    # 6. User-Item Interaction Matrix Construction (Collaborative Filtering)
    interactions_csv = os.path.join(PROCESSED_DATA_DIR, 'user_item_interactions.csv')
    logging.info(f"Loading user interactions from {interactions_csv}...")
    df_interactions = pd.read_csv(interactions_csv)

    user_ids = sorted(df_interactions['user_id'].unique())
    talk_ids = sorted(df['talk_id'].unique())

    user_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
    talk_to_idx = {int(tid): idx for idx, tid in enumerate(talk_ids)}
    idx_to_talk = {idx: int(tid) for tid, idx in talk_to_idx.items()}
    idx_to_user = {idx: uid for uid, idx in user_to_idx.items()}

    # Filter interactions to catalog talks safely
    valid_mask = df_interactions['talk_id'].isin(talk_to_idx)
    df_int_valid = df_interactions[valid_mask]
    rows = df_int_valid['user_id'].map(user_to_idx).values
    cols = df_int_valid['talk_id'].map(talk_to_idx).values
    ratings = df_int_valid['rating'].values

    interaction_sparse = sparse.csr_matrix(
        (ratings, (rows, cols)),
        shape=(len(user_ids), len(talk_ids)),
        dtype=np.float32,
    )
    logging.info(f"Sparse user-item interaction matrix shape: {interaction_sparse.shape} with {interaction_sparse.nnz} non-zeros")

    model_artifacts = {
        'tfidf_soup': tfidf_soup,
        'soup_matrix': soup_matrix,
        'lsa_svd': lsa_svd,
        'lsa_embeddings': lsa_embeddings,
        'tfidf_transcripts': tfidf_transcripts,
        'transcript_matrix': transcript_matrix,
        'tfidf_tags': tfidf_tags,
        'tags_matrix': tags_matrix,
        'related_graph': related_graph,
        'user_to_idx': user_to_idx,
        'talk_to_idx': talk_to_idx,
        'idx_to_talk': idx_to_talk,
        'idx_to_user': idx_to_user,
        'interaction_sparse': interaction_sparse,
    }

    artifacts_path = os.path.join(MODELS_DIR, 'feature_artifacts.pkl')
    with open(artifacts_path, 'wb') as f:
        pickle.dump(model_artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(f"All compact feature artifacts saved to {artifacts_path} ({os.path.getsize(artifacts_path):,} bytes)")

    return model_artifacts


if __name__ == '__main__':
    build_vectorizers()
