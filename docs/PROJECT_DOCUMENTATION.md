# TalkWise — Technical Project Documentation

**Author:** Ayush Gupta  
**Project:** Personalized TED Talks Recommendation System  
**Branch:** `student/Ayush29-svg`

---

## 1. Overview

TalkWise indexes **7,886 TED and TEDx talks** and ranks recommendations using content metadata, spoken transcripts, Watch-Next relationships, and user rating history. Every interactive view—browsing, semantic search, mood discovery, 2D neighborhood exploration, embedded playback, and dark/light appearance settings—runs from one URL (`src/app.py`).

---

## 2. Pipeline Architecture

```text
[ Talk Catalog & Transcripts (7,886 Talks) ]
                    │
                    ▼
[ Data Preprocessing & Cleaning ]
├── Cue stripping ((Laughter), [Applause]), URL cleanup, lowercase normalization
├── Title + description imputation for talks missing raw transcripts
├── Composite content_soup construction (title, speaker, occupation, tags, summary)
└── 500-user rating matrix (22,059 ratings across 7,016 talks)
                    │
                    ▼
[ Feature Engineering & Model Serialization ]
├── Content Soup TF-IDF (8,000 unigram/bigram features)
├── 256-dim L2-normalized LSA semantic embeddings
├── Watch-Next graph lookup (7,038 seed talks)
├── Regularized Bias + TruncatedSVD Collaborative Filter (k = 40)
├── Dual TF-IDF (10,000) + 192-dim LSA Semantic & Quote Search Engine
└── Compact binary UI catalog cache (ui_catalog.pkl)
                    │
                    ▼
[ Single-URL Web Application (src/app.py) ]
├── Instant cached Browse & Semantic Search (Light Editorial / Dark Theater modes)
├── Tailored For You, Similar Talk, Mood & Goal Finder & 2D LSA Scatter Map
├── Embedded TED talk player, community vote charts & 1-5★ feedback
└── Profile Watchlists (CSV/Markdown export), Learning DNA & Live Settings
```

---

## 3. Core Algorithms & Evaluation Metrics

### Recommendation Strategies
1. **Content-Based (`ContentBasedRecommender`)**: Computes cosine similarity over L2-normalized TF-IDF vectors (`55%`) and 256-dim LSA embeddings (`45%`), adds speaker continuity (`+0.06`), and propagates 1-hop (`+0.28`) and 2-hop (`+0.08`) Watch-Next connections.
2. **Collaborative Filtering (`CollaborativeFilteringRecommender`)**: Estimates global mean plus L2-regularized user and item biases (`reg = 5.0`), applies `TruncatedSVD(n_components=40)` on residuals, and supports fast vectorized inference via `predict_batch()`.
3. **Hybrid Engine (`HybridRecommender`)**: Blends normalized content similarity and predicted rating:
   `HybridScore = alpha * Similarity + (1 - alpha) * ((r_hat - 1.0) / 4.0)`

### Measured Offline Benchmarks (`evaluation_reports/evaluation_summary.json`)
- **Evaluated Users**: `467` test users (80/20 interaction split)
- **Collaborative Test RMSE**: `0.5729` | **MAE**: `0.4621`
- **Watch-Next Precision@10**: `0.4710` | **Watch-Next Recall@10**: `0.9394`
- **Hybrid Engine NDCG@10**: `0.0443` (vs `0.0046` Content-Based, `0.0474` Collaborative Filtering)

---

## 4. Running & Deploying

### Local Execution
```bash
pip install -r requirements.txt
python src/run_pipeline.py       # optional: retrain all models & rebuild ui_catalog.pkl
python -B -m pytest tests/ -v   # run all 105 tests
python -m streamlit run src/app.py --server.port 8501
```

### Streamlit Community Cloud Deployment
1. Push branch `student/Ayush29-svg` to GitHub.
2. Open https://share.streamlit.io, select repository `personalized-ted-talks-recommender`, branch `student/Ayush29-svg`, main file `src/app.py`, and deploy.
3. Add `PUBLIC_UI_URL` to Streamlit App Secrets if sharing deep-links (`/?talk=<id>`), and authorize your app domain in Firebase Console if using Google Sign-In.
