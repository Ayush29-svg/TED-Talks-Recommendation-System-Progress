"""
Semantic & Quote Search Engine for TED Talks
Combines TF-IDF Lexical Search + 192-dim LSA Dense Semantic Embeddings + Quote Boosting
to match single keywords, conceptual prompts, natural language questions, and verbatim quotes.
Author: Ayush Gupta
"""
import os
import re
import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from typing import List, Dict, Any, Optional
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
SEARCH_MODEL_PATH = os.path.join(MODELS_DIR, 'search_model.pkl')

FAMOUS_QUOTES = {
    1001: "If you're not prepared to be wrong, you'll never come up with anything original. We are educating people out of their creative capacities.",
    1002: "There's no point in being a pessimist. It couldn't possibly work. We are facing a planetary emergency, but we also have the capacity to solve it.",
    1003: "Simplicity is about subtracting the obvious and adding the meaningful.",
    1004: "The currency of the new economy is trust. What we are seeing is an explosion of collaborative consumption.",
    1005: "Vulnerability is not winning or losing; it's having the courage to show up and be seen when we have no control over the outcome.",
    1006: "Body language affects how others see us, but it may also change how we see ourselves. Tiny tweaks can lead to big changes.",
    1007: "People don't buy what you do; they buy why you do it. And what you do simply proves what you believe.",
    1008: "There's zero correlation between being the best talker and having the best ideas. Solitude matters, and for some people, it is the air that they breathe.",
    1009: "Grit is passion and perseverance for very long-term goals. Grit is having stamina. Grit is sticking with your future.",
    1010: "Can we break bad habits by being more curious about them? Curiosity feels good, and craving feels bad."
}


def extract_representative_quote(title: str, description: str, transcript: str, talk_id: int) -> str:
    """Extract or select the most memorable quote/sentence for a talk."""
    if talk_id in FAMOUS_QUOTES:
        return FAMOUS_QUOTES[talk_id]

    desc_sentences = re.split(r'(?<=[.!?])\s+', str(description))
    for s in desc_sentences:
        s_clean = s.strip()
        if 20 <= len(s_clean) <= 180 and not s_clean.startswith("Filmed at") and not s_clean.startswith("In this"):
            return s_clean

    if isinstance(transcript, str) and len(transcript) > 50:
        trans_sentences = re.split(r'(?<=[.!?])\s+', transcript[:1500])
        for s in trans_sentences:
            s_clean = s.strip()
            if 30 <= len(s_clean) <= 160:
                return f'"{s_clean}"'

    return f'"{title}" — an exploration of ideas worth spreading.'


class SemanticSearchEngine:
    """Dual TF-IDF + LSA Semantic Space Search Engine for words, sentences, moods, and quotes."""

    def __init__(self, max_features: int = 10000, n_lsa: int = 192):
        self.max_features = max_features
        self.n_lsa = n_lsa
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.lsa_svd: Optional[TruncatedSVD] = None
        self.lsa_matrix: Optional[np.ndarray] = None
        self.df_talks: Optional[pd.DataFrame] = None
        self.talk_quotes: Dict[int, str] = {}
        self.quotes_lower: Dict[int, str] = {}

    def _build_doc_text(self, row) -> str:
        tid = int(row['talk_id'])
        title = str(row.get('title', ''))
        speaker = str(row.get('main_speaker', ''))
        occ = str(row.get('speaker_occupation', ''))
        tags = str(row.get('tags_string', ''))
        desc = str(row.get('description', ''))
        quote = self.talk_quotes.get(tid, '')
        trans_snippet = str(row.get('cleaned_transcript', ''))[:1200]
        return f"{title} {title} {speaker} {occ} {tags} {tags} {quote} {quote} {desc} {trans_snippet}"

    def fit(self, df_talks: pd.DataFrame):
        """Train TF-IDF + LSA embeddings on full multi-field corpus."""
        essential_cols = [
            'talk_id', 'title', 'main_speaker', 'speaker_occupation',
            'tags_string', 'duration_minutes', 'views', 'url',
            'dominant_sentiment', 'description', 'film_year', 'thumbnail_url',
        ]
        avail_cols = [c for c in essential_cols if c in df_talks.columns]
        self.df_talks = df_talks[avail_cols].copy()

        for _, row in df_talks.iterrows():
            tid = int(row['talk_id'])
            q = extract_representative_quote(
                row.get('title', ''),
                row.get('description', ''),
                row.get('cleaned_transcript', ''),
                tid,
            )
            self.talk_quotes[tid] = q
            self.quotes_lower[tid] = q.lower()

        self.df_talks['representative_quote'] = self.df_talks['talk_id'].map(self.talk_quotes)

        corpus = [self._build_doc_text(row) for _, row in df_talks.iterrows()]

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            sublinear_tf=True,
            stop_words='english',
            dtype=np.float32,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        n_comp = min(self.n_lsa, max(2, self.tfidf_matrix.shape[1] - 1))
        self.lsa_svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.lsa_matrix = normalize(self.lsa_svd.fit_transform(self.tfidf_matrix), norm='l2').astype(np.float16)
        return self

    def add_live_talks(self, df_new: pd.DataFrame):
        """Incrementally index newly fetched live talks in-memory in milliseconds."""
        if df_new.empty or self.vectorizer is None or self.df_talks is None:
            return
        existing_ids = set(self.df_talks['talk_id'].astype(int).values)
        sub = df_new[~df_new['talk_id'].astype(int).isin(existing_ids)].copy()
        if sub.empty:
            return

        new_corpus = []
        for _, row in sub.iterrows():
            tid = int(row['talk_id'])
            q = extract_representative_quote(
                row.get('title', ''),
                row.get('description', ''),
                row.get('cleaned_transcript', ''),
                tid,
            )
            self.talk_quotes[tid] = q
            self.quotes_lower[tid] = q.lower()
            new_corpus.append(self._build_doc_text(row))

        avail_cols = [c for c in self.df_talks.columns if c in sub.columns or c == 'representative_quote']
        sub['representative_quote'] = sub['talk_id'].map(self.talk_quotes)
        for c in self.df_talks.columns:
            if c not in sub.columns:
                sub[c] = ''
        self.df_talks = pd.concat([self.df_talks, sub[self.df_talks.columns]], ignore_index=True)

        new_tfidf = self.vectorizer.transform(new_corpus)
        self.tfidf_matrix = sparse.vstack([self.tfidf_matrix, new_tfidf], format='csr')
        if self.lsa_svd is not None and self.lsa_matrix is not None:
            new_lsa = normalize(self.lsa_svd.transform(new_tfidf), norm='l2').astype(np.float16)
            self.lsa_matrix = np.vstack([self.lsa_matrix, new_lsa])

    def search(self, query: str, top_n: int = 12, max_duration: Optional[float] = None) -> pd.DataFrame:
        """Search by single word, conceptual prompt, full sentence, or quote using TF-IDF + LSA."""
        if not query or not query.strip() or self.vectorizer is None or self.df_talks is None:
            return pd.DataFrame()

        clean_query = query.strip().lower()
        query_vec = self.vectorizer.transform([clean_query])
        tfidf_scores = (self.tfidf_matrix @ query_vec.T).toarray().ravel().astype(np.float32)

        if self.lsa_svd is not None and self.lsa_matrix is not None and query_vec.nnz > 0:
            q_lsa = normalize(self.lsa_svd.transform(query_vec), norm='l2').astype(np.float32)[0]
            lsa_scores = np.clip(self.lsa_matrix.astype(np.float32) @ q_lsa, 0.0, 1.0)
            sim_scores = (0.72 * tfidf_scores) + (0.28 * lsa_scores)
        else:
            sim_scores = tfidf_scores

        # Vectorized top pre-filter before string quote boosts for speed on 8,000+ talks
        top_pool_k = min(500, len(sim_scores))
        pool_indices = np.argpartition(sim_scores, -top_pool_k)[-top_pool_k:]

        # Also catch exact substring quote/title hits outside top TF-IDF pool
        if not hasattr(self, '_titles_lower_cache') or len(self._titles_lower_cache) != len(self.df_talks):
            self._titles_lower_cache = [str(t or '').lower() for t in self.df_talks['title'].tolist()]
        exact_indices = np.array(
            [i for i, t in enumerate(self._titles_lower_cache) if clean_query in t],
            dtype=np.int64,
        )
        candidate_indices = np.unique(np.concatenate([pool_indices, exact_indices])) if len(exact_indices) else pool_indices

        query_terms = [w for w in clean_query.split() if len(w) > 3]
        raw_hits = []
        for idx in candidate_indices:
            row = self.df_talks.iloc[idx]
            if max_duration is not None and float(row.get('duration_minutes', 0)) > float(max_duration):
                continue

            tid = int(row['talk_id'])
            lex = float(tfidf_scores[idx])
            score = float(sim_scores[idx])
            quote_text = self.quotes_lower.get(tid, "")
            title_text = str(row.get('title', '')).lower()
            desc_text = str(row.get('description', '')).lower()
            tags_text = str(row.get('tags_string', '')).lower()

            exact_hit = False
            if clean_query in quote_text or clean_query in title_text:
                score += 0.50
                exact_hit = True
            elif any(word in quote_text for word in query_terms):
                score += 0.15
                exact_hit = True
            elif clean_query in desc_text or clean_query in tags_text:
                score += 0.25
                exact_hit = True

            # Require real lexical/phrase evidence or strong semantic fit instead of weak noise
            if exact_hit or lex >= 0.08 or score >= 0.22:
                matched_snippet = self.talk_quotes.get(tid, row.get('description', ''))
                raw_hits.append((
                    score,
                    exact_hit,
                    {
                        'talk_id': tid,
                        'title': row['title'],
                        'main_speaker': row['main_speaker'],
                        'speaker_occupation': row.get('speaker_occupation', ''),
                        'tags_string': row.get('tags_string', ''),
                        'duration_minutes': row.get('duration_minutes', 15),
                        'views': row.get('views', 0),
                        'url': row.get('url', ''),
                        'thumbnail_url': row.get('thumbnail_url', ''),
                        'film_year': row.get('film_year', 2020),
                        'dominant_sentiment': row.get('dominant_sentiment', 'Inspiring'),
                        'search_score': round(score, 4),
                        'matched_quote': matched_snippet,
                    },
                ))

        if not raw_hits:
            return pd.DataFrame()

        top_score = max(s for s, _, _ in raw_hits)
        min_keep = min(0.24, max(0.12, top_score * 0.35))
        results = [item for s, ex, item in raw_hits if ex or s >= min_keep]
        if not results:
            return pd.DataFrame()

        return pd.DataFrame(results).sort_values(by='search_score', ascending=False).head(top_n)


def train_and_save_search_model():
    """Train the semantic search engine and persist to models/search_model.pkl."""
    csv_path = os.path.join(PROCESSED_DATA_DIR, 'ted_talks_cleaned.csv')
    df = pd.read_csv(csv_path)
    print(f"Training Dual TF-IDF + LSA Semantic Search Engine on {len(df)} talks...")

    engine = SemanticSearchEngine()
    engine.fit(df)

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(SEARCH_MODEL_PATH, 'wb') as f:
        pickle.dump(engine, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Search model saved to {SEARCH_MODEL_PATH} ({os.path.getsize(SEARCH_MODEL_PATH):,} bytes)")
    return engine


class _SafeSearchUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('__main__', 'search_engine'):
            module = 'src.search_engine'
        return super().find_class(module, name)


def load_search_engine() -> SemanticSearchEngine:
    """Load pre-trained search engine or train on the fly if missing."""
    import sys
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    if os.path.exists(SEARCH_MODEL_PATH):
        try:
            with open(SEARCH_MODEL_PATH, 'rb') as f:
                return _SafeSearchUnpickler(f).load()
        except Exception:
            pass
    return train_and_save_search_model()


if __name__ == "__main__":
    train_and_save_search_model()
