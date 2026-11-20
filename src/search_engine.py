"""
Semantic & Quote Search Engine for TED Talks
Trains vector models to match single words, natural language sentences, and verbatim quotes.
Author: Ayush Gupta
"""
import os
import re
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
SEARCH_MODEL_PATH = os.path.join(MODELS_DIR, 'search_model.pkl')

# Famous curated TED quotes database for high-precision quote matching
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
    
    # Extract first strong thematic sentence from description or transcript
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
    """Vector space search engine trained to resolve words, full sentences, and quotes."""
    def __init__(self, max_features: int = 15000):
        self.max_features = max_features
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.df_talks: Optional[pd.DataFrame] = None
        self.talk_quotes: Dict[int, str] = {}
        self.quotes_lower: Dict[int, str] = {}

    def fit(self, df_talks: pd.DataFrame):
        """Train TF-IDF vectorizer on comprehensive multi-field corpus including transcripts and quotes."""
        # Retain only lightweight essential columns (no huge full transcript strings in memory/pickle)
        essential_cols = ['talk_id', 'title', 'main_speaker', 'speaker_occupation', 'tags_string', 'duration_minutes', 'views', 'url', 'dominant_sentiment', 'description']
        self.df_talks = df_talks[essential_cols].copy()
        
        # Populate extracted quotes
        for _, row in df_talks.iterrows():
            tid = int(row['talk_id'])
            q = extract_representative_quote(
                row.get('title', ''),
                row.get('description', ''),
                row.get('cleaned_transcript', ''),
                tid
            )
            self.talk_quotes[tid] = q
            self.quotes_lower[tid] = q.lower()
            
        self.df_talks['representative_quote'] = self.df_talks['talk_id'].map(self.talk_quotes)

        # Build comprehensive corpus combining Title, Speaker, Tags, Description, Quote, and Transcript
        corpus = []
        for _, row in df_talks.iterrows():
            title = str(row.get('title', ''))
            speaker = str(row.get('main_speaker', ''))
            occ = str(row.get('speaker_occupation', ''))
            tags = str(row.get('tags_string', ''))
            desc = str(row.get('description', ''))
            quote = self.talk_quotes.get(int(row['talk_id']), '')
            trans_snippet = str(row.get('cleaned_transcript', ''))[:2000]
            
            # Repetition gives higher weight to title, quote, and tags
            doc_text = f"{title} {title} {speaker} {occ} {tags} {tags} {quote} {quote} {desc} {trans_snippet}"
            corpus.append(doc_text)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            stop_words='english'
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        return self

    def search(self, query: str, top_n: int = 12) -> pd.DataFrame:
        """Search by single word, full natural language sentence, or quote."""
        if not query or not query.strip() or self.vectorizer is None or self.df_talks is None:
            return pd.DataFrame()

        clean_query = query.strip().lower()
        query_vec = self.vectorizer.transform([clean_query])
        sim_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        results = []
        for idx, row in self.df_talks.iterrows():
            tid = int(row['talk_id'])
            score = float(sim_scores[idx])
            
            # Check for exact or substring quote matches (Bonus Boost)
            quote_text = self.quotes_lower.get(tid, "")
            title_text = str(row.get('title', '')).lower()
            desc_text = str(row.get('description', '')).lower()
            
            if clean_query in quote_text or clean_query in title_text:
                score += 0.50
            elif any(word in quote_text for word in clean_query.split() if len(word) > 4):
                score += 0.15
            elif clean_query in desc_text:
                score += 0.25

            matched_snippet = self.talk_quotes.get(tid, row.get('description', ''))
            
            # Extract sentence from transcript if transcript has matching words
            if len(clean_query.split()) >= 3 and str(row.get('cleaned_transcript', '')):
                trans = str(row['cleaned_transcript'])
                for sent in re.split(r'(?<=[.!?])\s+', trans[:4000]):
                    if any(term in sent.lower() for term in clean_query.split() if len(term) > 4):
                        if 30 <= len(sent) <= 220:
                            matched_snippet = f'"{sent.strip()}"'
                            break

            if score > 0.02:
                results.append({
                    'talk_id': tid,
                    'title': row['title'],
                    'main_speaker': row['main_speaker'],
                    'speaker_occupation': row.get('speaker_occupation', ''),
                    'tags_string': row.get('tags_string', ''),
                    'duration_minutes': row.get('duration_minutes', 15),
                    'views': row.get('views', 0),
                    'url': row.get('url', ''),
                    'dominant_sentiment': row.get('dominant_sentiment', 'Inspiring'),
                    'search_score': round(score, 4),
                    'matched_quote': matched_snippet
                })

        if not results:
            return pd.DataFrame()

        res_df = pd.DataFrame(results).sort_values(by='search_score', ascending=False)
        return res_df.head(top_n)

def train_and_save_search_model():
    """Train the semantic search engine and persist to models/search_model.pkl."""
    csv_path = os.path.join(PROCESSED_DATA_DIR, 'ted_talks_cleaned.csv')
    df = pd.read_csv(csv_path)
    print(f"Training Semantic Search Engine on {len(df)} talks...")
    
    engine = SemanticSearchEngine()
    engine.fit(df)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(SEARCH_MODEL_PATH, 'wb') as f:
        pickle.dump(engine, f)
        
    print(f"Search model successfully saved to {SEARCH_MODEL_PATH}")
    return engine

def load_search_engine() -> SemanticSearchEngine:
    """Load pre-trained search engine or train on the fly if missing."""
    if os.path.exists(SEARCH_MODEL_PATH):
        try:
            with open(SEARCH_MODEL_PATH, 'rb') as f:
                return pickle.load(f)
        except Exception:
            pass
    return train_and_save_search_model()

if __name__ == "__main__":
    train_and_save_search_model()
