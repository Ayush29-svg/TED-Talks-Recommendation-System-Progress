"""
Module 4: Recommendation Engine Development (Multi-Signal LSA + TF-IDF + Graph + SVD)
Computes fast on-the-fly cosine similarity over sparse TF-IDF & 256-dim LSA embeddings,
blends real TED related-video links, provides explainable reasons, and supports live updates.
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
from sklearn.preprocessing import normalize

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')


def _build_reason_string(seed_tags: str, cand_tags: str, seed_speaker: str, cand_speaker: str, is_related: bool) -> str:
    """Create a human-readable explanation for why a talk is recommended."""
    parts = []
    if is_related:
        parts.append("TED Watch Next")
    if seed_speaker and cand_speaker and seed_speaker.strip().lower() == cand_speaker.strip().lower():
        parts.append(f"Same speaker ({cand_speaker})")
    s_set = {t for t in str(seed_tags).lower().split() if len(t) > 2 and t not in {'ted', 'ideas'}}
    c_set = {t for t in str(cand_tags).lower().split() if len(t) > 2 and t not in {'ted', 'ideas'}}
    shared = sorted(s_set & c_set)[:3]
    if shared:
        parts.append("Shared topics: " + ", ".join(shared))
    elif not parts:
        parts.append("Semantic theme match")
    return " · ".join(parts)


class ContentBasedRecommender:
    """Multi-signal Content + LSA Semantic + Related-Graph Recommender."""

    def __init__(
        self,
        soup_sim_matrix=None,
        talk_ids=None,
        titles=None,
        speakers=None,
        occupations=None,
        tags=None,
        soup_matrix=None,
        lsa_embeddings=None,
        related_graph=None,
        tfidf_soup=None,
        lsa_svd=None,
    ):
        self.soup_sim_matrix = soup_sim_matrix.astype(np.float32) if soup_sim_matrix is not None else None
        self.soup_matrix = soup_matrix
        self.lsa_embeddings = lsa_embeddings.astype(np.float16) if lsa_embeddings is not None else None
        self.related_graph = related_graph or {}
        self.tfidf_soup = tfidf_soup
        self.lsa_svd = lsa_svd

        self.talk_ids = np.array(talk_ids, dtype=np.int64)
        self.titles = np.array(titles)
        self.speakers = np.array(speakers)
        self.occupations = np.array(occupations)
        self.tags = np.array(tags)
        self.talk_id_to_idx = {int(tid): idx for idx, tid in enumerate(self.talk_ids)}
        self.title_to_talk_id = {str(t).strip().lower(): int(tid) for t, tid in zip(self.titles, self.talk_ids)}

    def _compute_similarity_vector(self, idx: int) -> np.ndarray:
        """Compute fast blended similarity across TF-IDF, LSA semantics, speaker affinity, and Watch-Next links."""
        if self.soup_matrix is not None:
            q_tfidf = self.soup_matrix[idx]
            tfidf_scores = (self.soup_matrix @ q_tfidf.T).toarray().ravel().astype(np.float32)

            if self.lsa_embeddings is not None:
                lsa_f32 = self.lsa_embeddings.astype(np.float32)
                lsa_scores = np.clip(lsa_f32 @ lsa_f32[idx], 0.0, 1.0)
                blended = (0.55 * tfidf_scores) + (0.45 * lsa_scores)
            else:
                blended = tfidf_scores

            seed_speaker = str(self.speakers[idx]).strip().lower()
            if seed_speaker:
                for cand_i, cand_sp in enumerate(self.speakers):
                    if cand_i != idx and str(cand_sp).strip().lower() == seed_speaker:
                        blended[cand_i] += 0.06

            seed_tid = int(self.talk_ids[idx])
            rel_ids = self.related_graph.get(seed_tid, [])
            if rel_ids:
                for r_tid in rel_ids:
                    r_idx = self.talk_id_to_idx.get(int(r_tid))
                    if r_idx is not None:
                        blended[r_idx] = min(0.99, float(blended[r_idx]) + 0.28)
                    for hop2_tid in self.related_graph.get(int(r_tid), [])[:6]:
                        h2_idx = self.talk_id_to_idx.get(int(hop2_tid))
                        if h2_idx is not None and h2_idx != idx:
                            blended[h2_idx] = min(0.96, float(blended[h2_idx]) + 0.08)
            return np.clip(blended, 0.0, 1.0)

        if self.soup_sim_matrix is not None:
            return self.soup_sim_matrix[idx]

        return np.zeros(len(self.talk_ids), dtype=np.float32)

    def recommend_by_talk_id(self, talk_id, top_n=10):
        try:
            tid_int = int(talk_id)
        except (ValueError, TypeError):
            return pd.DataFrame()

        if tid_int not in self.talk_id_to_idx:
            return pd.DataFrame()
        if top_n <= 0:
            return pd.DataFrame()

        idx = self.talk_id_to_idx[tid_int]
        sim_scores = self._compute_similarity_vector(idx)

        # Exclude self and pick top_n descending
        sim_scores = sim_scores.copy()
        sim_scores[idx] = -1.0
        k = min(int(top_n), len(sim_scores) - 1)
        if k <= 0:
            return pd.DataFrame()

        top_indices = np.argpartition(sim_scores, -k)[-k:]
        top_indices = top_indices[np.argsort(sim_scores[top_indices])[::-1]]

        rel_set = set(self.related_graph.get(tid_int, []))
        seed_tags = self.tags[idx]
        seed_speaker = self.speakers[idx]

        reasons = [
            _build_reason_string(
                seed_tags,
                self.tags[i],
                seed_speaker,
                self.speakers[i],
                int(self.talk_ids[i]) in rel_set,
            )
            for i in top_indices
        ]

        results = pd.DataFrame({
            'talk_id': self.talk_ids[top_indices],
            'title': self.titles[top_indices],
            'main_speaker': self.speakers[top_indices],
            'speaker_occupation': self.occupations[top_indices],
            'tags_string': self.tags[top_indices],
            'similarity_score': np.round(sim_scores[top_indices], 4),
            'why_recommended': reasons,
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

    def recommend_for_profile(self, liked_ids, disliked_ids=None, interest_terms=None, top_n=20):
        """Real-time online personalization using liked-talk TF-IDF/LSA centroids and interest query."""
        if self.soup_matrix is None or self.tfidf_soup is None:
            return pd.DataFrame()

        excluded = set(int(x) for x in (liked_ids or []) + (disliked_ids or []))
        scores = np.zeros(len(self.talk_ids), dtype=np.float32)

        valid_liked = [self.talk_id_to_idx[int(tid)] for tid in (liked_ids or []) if int(tid) in self.talk_id_to_idx]
        if valid_liked:
            profile_vec = np.asarray(self.soup_matrix[valid_liked].mean(axis=0))
            tfidf_sim = (self.soup_matrix @ profile_vec.T).ravel().astype(np.float32)
            scores += 0.65 * tfidf_sim

            if self.lsa_embeddings is not None:
                lsa_f32 = self.lsa_embeddings.astype(np.float32)
                lsa_centroid = lsa_f32[valid_liked].mean(axis=0)
                norm = np.linalg.norm(lsa_centroid)
                if norm > 0:
                    lsa_centroid /= norm
                scores += 0.35 * np.clip(lsa_f32 @ lsa_centroid, 0.0, 1.0)

        if interest_terms:
            q_str = " ".join(str(t).lower() for t in interest_terms)
            q_vec = self.tfidf_soup.transform([q_str])
            interest_sim = (self.soup_matrix @ q_vec.T).toarray().ravel().astype(np.float32)
            weight = 0.45 if valid_liked else 1.0
            scores = (0.55 * scores + weight * interest_sim) if valid_liked else interest_sim

        for tid in excluded:
            idx = self.talk_id_to_idx.get(tid)
            if idx is not None:
                scores[idx] = -1.0

        k = min(int(top_n), len(scores))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return pd.DataFrame({
            'talk_id': self.talk_ids[top_indices],
            'title': self.titles[top_indices],
            'main_speaker': self.speakers[top_indices],
            'speaker_occupation': self.occupations[top_indices],
            'tags_string': self.tags[top_indices],
            'similarity_score': np.round(np.clip(scores[top_indices], 0.0, 1.0), 4),
        })

    def add_live_talks(self, df_new: pd.DataFrame):
        """Incrementally index newly synced live TED RSS talks into the recommender."""
        if df_new.empty or self.tfidf_soup is None or self.soup_matrix is None:
            return
        new_tids = [int(x) for x in df_new['talk_id'].values if int(x) not in self.talk_id_to_idx]
        if not new_tids:
            return
        sub = df_new[df_new['talk_id'].isin(new_tids)]
        new_soup = self.tfidf_soup.transform(sub['content_soup'].fillna(''))
        self.soup_matrix = sparse.vstack([self.soup_matrix, new_soup], format='csr')

        if self.lsa_svd is not None and self.lsa_embeddings is not None:
            new_lsa = normalize(self.lsa_svd.transform(new_soup), norm='l2').astype(np.float16)
            self.lsa_embeddings = np.vstack([self.lsa_embeddings, new_lsa])

        base_len = len(self.talk_ids)
        self.talk_ids = np.concatenate([self.talk_ids, sub['talk_id'].values.astype(np.int64)])
        self.titles = np.concatenate([self.titles, sub['title'].values])
        self.speakers = np.concatenate([self.speakers, sub['main_speaker'].values])
        self.occupations = np.concatenate([self.occupations, sub['speaker_occupation'].values])
        self.tags = np.concatenate([self.tags, sub['tags_string'].values])
        for offset, (_, r) in enumerate(sub.iterrows()):
            idx = base_len + offset
            tid = int(r['talk_id'])
            self.talk_id_to_idx[tid] = idx
            self.title_to_talk_id[str(r['title']).strip().lower()] = tid


class CollaborativeFilteringRecommender:
    """Regularized user/item bias + Truncated SVD matrix factorization for rating prediction."""

    def __init__(self, n_components=40, random_state=42):
        self.n_components = n_components
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.user_factors = None
        self.item_factors = None
        self.predicted_ratings = None
        self.user_to_idx = None
        self.talk_to_idx = None
        self.idx_to_talk = None
        self.mean_rating = 3.5

    def fit(self, interaction_matrix, user_to_idx, talk_to_idx):
        self.user_to_idx = user_to_idx
        self.talk_to_idx = talk_to_idx
        self.idx_to_talk = {idx: tid for tid, idx in talk_to_idx.items()}

        dense = interaction_matrix.toarray().astype(np.float32)
        mask = dense > 0
        self.mean_rating = float(dense[mask].mean()) if mask.any() else 3.5

        reg = 5.0
        u_counts = mask.sum(axis=1).astype(np.float32)
        u_sums = np.where(mask, dense - self.mean_rating, 0.0).sum(axis=1)
        u_bias = u_sums / (u_counts + reg)

        i_counts = mask.sum(axis=0).astype(np.float32)
        i_sums = np.where(mask, dense - self.mean_rating - u_bias[:, None], 0.0).sum(axis=0)
        i_bias = i_sums / (i_counts + reg)

        baseline = self.mean_rating + u_bias[:, None] + i_bias[None, :]
        residuals = np.where(mask, dense - baseline, 0.0).astype(np.float32)

        eff_k = min(int(self.n_components), max(1, min(residuals.shape) - 1))
        if eff_k != self.svd.n_components:
            self.svd = TruncatedSVD(n_components=eff_k, random_state=self.random_state)

        self.user_factors = self.svd.fit_transform(residuals).astype(np.float32)
        self.item_factors = self.svd.components_.astype(np.float32)
        self.predicted_ratings = np.clip(
            baseline + np.dot(self.user_factors, self.item_factors), 1.0, 5.0
        ).astype(np.float32)
        return self

    def predict_rating(self, user_id, talk_id):
        if user_id not in self.user_to_idx or talk_id not in self.talk_to_idx:
            return self.mean_rating
        return float(self.predicted_ratings[self.user_to_idx[user_id], self.talk_to_idx[talk_id]])

    def predict_batch(self, user_id, talk_ids) -> np.ndarray:
        """Vectorized rating prediction across an array of candidate talk IDs."""
        if user_id not in self.user_to_idx:
            return np.full(len(talk_ids), self.mean_rating, dtype=np.float32)
        uidx = self.user_to_idx[user_id]
        row = self.predicted_ratings[uidx]
        return np.array(
            [float(row[self.talk_to_idx[int(tid)]]) if int(tid) in self.talk_to_idx else self.mean_rating for tid in talk_ids],
            dtype=np.float32,
        )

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
    """Blends multi-signal content similarity and collaborative user affinity signals."""

    def __init__(self, content_model, cf_model, alpha=0.65):
        self.content_model = content_model
        self.cf_model = cf_model
        self.alpha = alpha

    def recommend(self, user_id, query_talk_id, top_n=10, watched_talks=None):
        candidates = self.content_model.recommend_by_talk_id(query_talk_id, top_n=max(60, top_n * 4))
        if candidates.empty:
            return pd.DataFrame()

        watched_set = set(watched_talks) if watched_talks else set()
        rows = []
        for _, row in candidates.iterrows():
            tid = int(row['talk_id'])
            if tid in watched_set:
                continue
            sim = float(row['similarity_score'])
            cf_val = self.cf_model.predict_rating(user_id, tid)
            cf_norm = (cf_val - 1.0) / 4.0
            hybrid_score = (self.alpha * sim) + ((1.0 - self.alpha) * cf_norm)
            rows.append({
                'talk_id': tid,
                'title': row['title'],
                'main_speaker': row['main_speaker'],
                'similarity_score': sim,
                'cf_predicted_rating': round(cf_val, 2),
                'hybrid_score': round(float(hybrid_score), 4),
                'why_recommended': row.get('why_recommended', 'Topic & taste match'),
            })
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values(by='hybrid_score', ascending=False).head(top_n)

    def recommend_for_user(self, user_id, seed_history, top_n=10, watched_talks=None):
        """Personalized user-level hybrid ranking uniting profile centroid semantics and CF SVD."""
        watched_set = set(int(x) for x in (watched_talks or []))
        prof_df = self.content_model.recommend_for_profile(
            liked_ids=list(seed_history or []),
            disliked_ids=list(watched_set),
            top_n=max(80, top_n * 5),
        )
        sim_map = (
            dict(zip(prof_df['talk_id'].astype(int), prof_df['similarity_score'].astype(float)))
            if not prof_df.empty
            else {}
        )

        # Include top CF candidates for full hybrid coverage
        cand_ids = list(sim_map.keys())
        if user_id in (self.cf_model.user_to_idx or {}):
            uidx = self.cf_model.user_to_idx[user_id]
            cf_row = self.cf_model.predicted_ratings[uidx]
            top_cf_idx = np.argpartition(cf_row, -max(80, top_n * 5))[-max(80, top_n * 5):]
            for cidx in top_cf_idx:
                tid = int(self.cf_model.idx_to_talk[int(cidx)])
                if tid not in watched_set and tid not in sim_map:
                    cand_ids.append(tid)

        rows = []
        for tid in cand_ids:
            if tid in watched_set or tid not in self.content_model.talk_id_to_idx:
                continue
            c_idx = self.content_model.talk_id_to_idx[tid]
            sim = float(sim_map.get(tid, 0.20))
            cf_val = self.cf_model.predict_rating(user_id, tid)
            cf_norm = (cf_val - 1.0) / 4.0
            hybrid_score = (self.alpha * sim) + ((1.0 - self.alpha) * cf_norm)
            rows.append({
                'talk_id': tid,
                'title': str(self.content_model.titles[c_idx]),
                'main_speaker': str(self.content_model.speakers[c_idx]),
                'similarity_score': round(sim, 4),
                'cf_predicted_rating': round(cf_val, 2),
                'hybrid_score': round(float(hybrid_score), 4),
            })
        if not rows:
            return pd.DataFrame()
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

    user_to_idx = artifacts['user_to_idx']
    talk_to_idx = artifacts['talk_to_idx']

    logging.info("Building Multi-Signal Content + LSA + Related-Graph Model...")
    content_model = ContentBasedRecommender(
        soup_sim_matrix=None,
        talk_ids=df_talks['talk_id'].values,
        titles=df_talks['title'].values,
        speakers=df_talks['main_speaker'].values,
        occupations=df_talks['speaker_occupation'].values,
        tags=df_talks['tags_string'].values,
        soup_matrix=artifacts['soup_matrix'],
        lsa_embeddings=artifacts.get('lsa_embeddings'),
        related_graph=artifacts.get('related_graph'),
        tfidf_soup=artifacts.get('tfidf_soup'),
        lsa_svd=artifacts.get('lsa_svd'),
    )

    logging.info("Evaluating Collaborative Filtering with 80/20 split...")
    train_df, test_df = train_test_split(df_interactions, test_size=0.20, random_state=42)
    n_users = len(user_to_idx)
    n_talks = len(talk_to_idx)

    valid_train = train_df[train_df['talk_id'].isin(talk_to_idx)]
    train_rows = valid_train['user_id'].map(user_to_idx).values
    train_cols = valid_train['talk_id'].map(talk_to_idx).values
    train_ratings = valid_train['rating'].values

    train_sparse = sparse.csr_matrix((train_ratings, (train_rows, train_cols)), shape=(n_users, n_talks), dtype=np.float32)

    cf_eval = CollaborativeFilteringRecommender(n_components=40, random_state=42)
    cf_eval.fit(train_sparse, user_to_idx, talk_to_idx)

    test_actuals = test_df['rating'].values
    test_preds = [cf_eval.predict_rating(r['user_id'], int(r['talk_id'])) for _, r in test_df.iterrows()]
    rmse = root_mean_squared_error(test_actuals, test_preds)
    logging.info(f"Collaborative Filtering Test RMSE: {rmse:.4f}")

    logging.info("Fitting Production CF Model on full interaction matrix...")
    cf_prod = CollaborativeFilteringRecommender(n_components=40, random_state=42)
    cf_prod.fit(artifacts['interaction_sparse'], user_to_idx, talk_to_idx)

    hybrid_model = HybridRecommender(content_model, cf_prod, alpha=0.50)

    saved_bundle = {
        'content_model': content_model,
        'cf_model': cf_prod,
        'hybrid_model': hybrid_model,
        'evaluation_metrics': {
            'cf_test_rmse': round(float(rmse), 4),
            'n_train_interactions': int(len(train_df)),
            'n_test_interactions': int(len(test_df)),
            'latent_components': 40,
            'hybrid_alpha': 0.50,
            'catalog_size': int(len(df_talks)),
        }
    }

    models_file = os.path.join(MODELS_DIR, 'recommendation_models.pkl')
    with open(models_file, 'wb') as f:
        pickle.dump(saved_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(f"Saved compact models bundle to {models_file} ({os.path.getsize(models_file):,} bytes)")
    return saved_bundle


if __name__ == '__main__':
    train_and_evaluate_models()
