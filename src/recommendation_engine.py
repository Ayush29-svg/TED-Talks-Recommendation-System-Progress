"""
Module 4: Recommendation Engine Development (Optimized Artifacts)
Saves compact recommendation models avoiding redundant large matrix duplication,
keeping file sizes under 25 MB for seamless git tracking.
"""
import os
import pickle
import logging
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

class ContentBasedRecommender:
    """Recommends TED Talks based on content-soup cosine similarity."""
    def __init__(self, soup_sim_matrix, talk_ids, titles, speakers, occupations, tags):
        self.soup_sim_matrix = soup_sim_matrix.astype(np.float32)
        self.talk_ids = np.array(talk_ids)
        self.titles = np.array(titles)
        self.speakers = np.array(speakers)
        self.occupations = np.array(occupations)
        self.tags = np.array(tags)
        self.talk_id_to_idx = {tid: idx for idx, tid in enumerate(self.talk_ids)}
        self.title_to_talk_id = {t.strip().lower(): tid for t, tid in zip(self.titles, self.talk_ids)}

    def recommend_by_talk_id(self, talk_id, top_n=10):
        if talk_id not in self.talk_id_to_idx:
            return pd.DataFrame()
        
        idx = self.talk_id_to_idx[talk_id]
        sim_scores = self.soup_sim_matrix[idx]
        # Top indices excluding query item
        top_indices = np.argsort(sim_scores)[::-1]
        top_indices = [i for i in top_indices if i != idx][:top_n]
        
        results = pd.DataFrame({
            'talk_id': self.talk_ids[top_indices],
            'title': self.titles[top_indices],
            'main_speaker': self.speakers[top_indices],
            'speaker_occupation': self.occupations[top_indices],
            'tags_string': self.tags[top_indices],
            'similarity_score': np.round(sim_scores[top_indices], 4)
        })
        return results

    def recommend_by_title(self, title, top_n=10):
        if not isinstance(title, str):
            return pd.DataFrame()
        clean = title.strip().lower()
        if not clean:
            return pd.DataFrame()
        if clean not in self.title_to_talk_id:
            matches = [t for t in self.title_to_talk_id if clean in t]
            if not matches:
                return pd.DataFrame()
            clean = matches[0]
        return self.recommend_by_talk_id(self.title_to_talk_id[clean], top_n=top_n)

class CollaborativeFilteringRecommender:
    """Matrix factorization using Truncated SVD for rating predictions."""
    def __init__(self, n_components=25, random_state=42):
        self.n_components = n_components
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.user_factors = None
        self.item_factors = None
        self.predicted_ratings = None
        self.user_to_idx = None
        self.talk_to_idx = None
        self.idx_to_talk = None
        self.mean_rating = 0.0

    def fit(self, interaction_matrix, user_to_idx, talk_to_idx):
        self.user_to_idx = user_to_idx
        self.talk_to_idx = talk_to_idx
        self.idx_to_talk = {idx: tid for tid, idx in talk_to_idx.items()}
        
        dense = interaction_matrix.toarray()
        mask = dense > 0
        self.mean_rating = float(dense[mask].mean()) if mask.any() else 3.5
        
        centered = dense.astype(np.float32).copy()
        centered[mask] -= self.mean_rating
        
        self.user_factors = self.svd.fit_transform(centered).astype(np.float32)
        self.item_factors = self.svd.components_.astype(np.float32)
        self.predicted_ratings = np.clip(np.dot(self.user_factors, self.item_factors) + self.mean_rating, 1.0, 5.0).astype(np.float32)
        return self

    def predict_rating(self, user_id, talk_id):
        if user_id not in self.user_to_idx or talk_id not in self.talk_to_idx:
            return self.mean_rating
        return float(self.predicted_ratings[self.user_to_idx[user_id], self.talk_to_idx[talk_id]])

    def recommend_for_user(self, user_id, df_talks, top_n=10, exclude_interacted=True, user_history=None):
        if user_id not in self.user_to_idx:
            return pd.DataFrame()
            
        uidx = self.user_to_idx[user_id]
        scores = self.predicted_ratings[uidx].copy()
        
        if exclude_interacted and user_history:
            for tid in user_history.get(user_id, set()):
                if tid in self.talk_to_idx:
                    scores[self.talk_to_idx[tid]] = -1.0
                    
        top_indices = np.argsort(scores)[::-1][:top_n]
        top_tids = [self.idx_to_talk[i] for i in top_indices]
        
        recs = df_talks[df_talks['talk_id'].isin(top_tids)].copy()
        recs['predicted_rating'] = recs['talk_id'].map(dict(zip(top_tids, scores[top_indices])))
        return recs.sort_values(by='predicted_rating', ascending=False)

class HybridRecommender:
    """Blends content similarity and collaborative user affinity signals."""
    def __init__(self, content_model, cf_model, alpha=0.6):
        self.content_model = content_model
        self.cf_model = cf_model
        self.alpha = alpha

    def recommend(self, user_id, query_talk_id, top_n=10, watched_talks=None):
        candidates = self.content_model.recommend_by_talk_id(query_talk_id, top_n=40)
        if candidates.empty:
            return pd.DataFrame()
            
        rows = []
        for _, row in candidates.iterrows():
            tid = row['talk_id']
            if watched_talks and tid in watched_talks:
                continue
            sim = row['similarity_score']
            cf_val = self.cf_model.predict_rating(user_id, tid)
            cf_norm = (cf_val - 1.0) / 4.0
            hybrid_score = (self.alpha * sim) + ((1.0 - self.alpha) * cf_norm)
            rows.append({
                'talk_id': tid,
                'title': row['title'],
                'main_speaker': row['main_speaker'],
                'similarity_score': sim,
                'cf_predicted_rating': round(cf_val, 2),
                'hybrid_score': round(float(hybrid_score), 4)
            })
        return pd.DataFrame(rows).sort_values(by='hybrid_score', ascending=False).head(top_n)

def train_and_evaluate_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    cleaned_csv = os.path.join(PROCESSED_DATA_DIR, 'ted_talks_cleaned.csv')
    artifacts_path = os.path.join(MODELS_DIR, 'feature_artifacts.pkl')
    interactions_csv = os.path.join(PROCESSED_DATA_DIR, 'user_item_interactions.csv')
    
    df_talks = pd.read_csv(cleaned_csv)
    df_interactions = pd.read_csv(interactions_csv)
    
    with open(artifacts_path, 'rb') as f:
        artifacts = pickle.load(f)
        
    soup_sim_matrix = artifacts['soup_sim_matrix']
    user_to_idx = artifacts['user_to_idx']
    talk_to_idx = artifacts['talk_to_idx']
    
    # 1. Content Model
    logging.info("Building Content-Based Model...")
    content_model = ContentBasedRecommender(
        soup_sim_matrix=soup_sim_matrix,
        talk_ids=df_talks['talk_id'].values,
        titles=df_talks['title'].values,
        speakers=df_talks['main_speaker'].values,
        occupations=df_talks['speaker_occupation'].values,
        tags=df_talks['tags_string'].values
    )
    
    # 2. CF Offline Evaluation on Train/Test split
    logging.info("Evaluating Collaborative Filtering with 80/20 split...")
    train_df, test_df = train_test_split(df_interactions, test_size=0.20, random_state=42)
    n_users = len(user_to_idx)
    n_talks = len(talk_to_idx)
    
    train_rows = train_df['user_id'].map(user_to_idx).values
    train_cols = train_df['talk_id'].map(talk_to_idx).values
    train_ratings = train_df['rating'].values
    
    train_sparse = sparse.csr_matrix((train_ratings, (train_rows, train_cols)), shape=(n_users, n_talks), dtype=np.float32)
    
    cf_eval = CollaborativeFilteringRecommender(n_components=25, random_state=42)
    cf_eval.fit(train_sparse, user_to_idx, talk_to_idx)
    
    test_actuals = test_df['rating'].values
    test_preds = [cf_eval.predict_rating(r['user_id'], r['talk_id']) for _, r in test_df.iterrows()]
    rmse = root_mean_squared_error(test_actuals, test_preds)
    logging.info(f"Collaborative Filtering Test RMSE: {rmse:.4f}")
    
    # 3. Fit Production CF Model on Full Sparse Matrix
    logging.info("Fitting Production CF Model on full data...")
    cf_prod = CollaborativeFilteringRecommender(n_components=25, random_state=42)
    cf_prod.fit(artifacts['interaction_sparse'], user_to_idx, talk_to_idx)
    
    # 4. Hybrid Recommender
    hybrid_model = HybridRecommender(content_model, cf_prod, alpha=0.6)
    
    saved_bundle = {
        'content_model': content_model,
        'cf_model': cf_prod,
        'hybrid_model': hybrid_model,
        'evaluation_metrics': {
            'cf_test_rmse': round(float(rmse), 4),
            'n_train_interactions': int(len(train_df)),
            'n_test_interactions': int(len(test_df)),
            'latent_components': 25,
            'hybrid_alpha': 0.6
        }
    }
    
    models_file = os.path.join(MODELS_DIR, 'recommendation_models.pkl')
    with open(models_file, 'wb') as f:
        pickle.dump(saved_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(f"Saved compact models bundle to {models_file} ({os.path.getsize(models_file):,} bytes)")
    return saved_bundle

if __name__ == '__main__':
    train_and_evaluate_models()
