# TalkWise — Personalized TED Talks Recommender

TalkWise is a machine learning web application that helps viewers discover TED and TEDx talks matched to their interests, viewing history, and search queries across a catalog of **7,886 talks**.

Developed by **Ayush Gupta** (`student/Ayush29-svg`).

---

## Key Capabilities

1. **Multi-Signal Content Filtering**: Combines sublinear unigram/bigram TF-IDF vectors (8,000 features) with 256-dimensional LSA semantic embeddings, speaker affinity, and Watch-Next graph connections (`ted_related_graph.json`).
2. **Collaborative Filtering & Live Profile Re-Ranking**: Uses user/item bias estimation paired with TruncatedSVD matrix factorization (`k = 40`) on 22,059 user-talk ratings across 500 user profiles (`Test RMSE: 0.5729`, `MAE: 0.4621`). Logged-in users get real-time profile centroid scoring from saved talks, star ratings, and watched/hidden preferences.
3. **Hybrid Recommendation Engine**: Blends content similarity and predicted collaborative affinity (`α = 0.50` default, configurable live from `0.20` to `0.95` in Profile Settings).
4. **Semantic & Quote Search**: Searches across keywords, natural-language goal prompts, and spoken quotes using dual lexical TF-IDF + 192-dim LSA embeddings with duration filtering.
5. **Single-URL Web Application (`src/app.py`)**: Styled around TED's official palette (`#EB0028`, `#FFFFFF`, `#121212`), featuring one-click **Light Editorial** and **Dark Theater** themes, configurable talks per page (`9`, `12`, `15`), embedded video playback, interactive **Plotly** charts, a **2D Semantic Neighborhood Map**, and CSV/Markdown watchlist exports.

---

## Model Benchmarks

Evaluated across **467 held-out test users** and **300 Watch-Next seed talks** on the 7,886-talk catalog ([evaluation_summary.json](evaluation_reports/evaluation_summary.json)):

- **Catalog Size**: `7,886` talks
- **CF Test RMSE / MAE**: `0.5729` / `0.4621`
- **Watch-Next Precision@10 / Recall@10**: `47.1%` (`0.4710`) / `93.9%` (`0.9394`)

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| **Content-Based** | 0.0026 | 0.0058 | 0.0028 | 0.0046 |
| **Collaborative Filtering** | 0.0231 | 0.0324 | 0.0201 | 0.0474 |
| **Hybrid Engine** | 0.0218 | 0.0307 | 0.0185 | 0.0443 |

---

## Project Structure

```text
├── .streamlit/config.toml                   # Streamlit theme configuration (#EB0028 / #FFFFFF)
├── data/
│   ├── raw/                                 # Input catalog metadata and transcripts
│   └── processed/
│       ├── ted_talks_cleaned.csv            # Cleaned 7,886-talk dataset
│       ├── ui_catalog.pkl                   # Pre-parsed compact binary catalog for fast UI loads
│       ├── ted_related_graph.json           # Watch-Next adjacency graph (7,038 seed talks)
│       ├── user_item_interactions.csv       # 22,059 user-talk ratings across 500 users
│       ├── talk_ratings_matrix.csv          # Community vote breakdown per talk
│       └── user_accounts.json               # Local user profiles and saved preferences
├── docs/
│   ├── PROJECT_DOCUMENTATION.md             # Architecture and module guide
│   └── TESTING_REPORT.md                    # 105-test verification report
├── eda_visualizations/                      # Dataset distribution plots
├── evaluation_reports/                      # Model benchmark CSV, JSON, and comparison charts
├── models/
│   ├── feature_artifacts.pkl                # TF-IDF vectorizers, CSR matrices, 256-dim LSA embeddings
│   ├── recommendation_models.pkl            # Content, Collaborative, and Hybrid engines
│   └── search_model.pkl                     # TF-IDF + 192-dim LSA semantic search model
├── notebooks/                               # Exploratory modeling and evaluation notebooks
├── src/
│   ├── app.py                               # Unified single-URL Streamlit web application
│   ├── api.py                               # FastAPI REST backend service
│   ├── auth_manager.py                      # User auth, watchlists, ratings & theme settings store
│   ├── firebase_auth.py                     # Firebase ID token verification & Google OAuth helpers
│   ├── live_updater.py                      # Incremental catalog updater & tag/sentiment inference
│   ├── data_collection.py                   # Catalog ingestion step
│   ├── data_preprocessing.py                # Cleaning, imputation & interaction matrix builder
│   ├── eda_analysis.py                      # EDA chart generator
│   ├── feature_engineering.py               # TF-IDF & LSA vectorization builder
│   ├── recommendation_engine.py             # Content, Bias-SVD CF & Hybrid model training
│   ├── search_engine.py                     # Semantic & quote search model training & inference
│   ├── evaluation_metrics.py                # Offline ranking & Watch-Next benchmark runner
│   ├── run_pipeline.py                      # End-to-end training & UI cache build script
│   └── run_system.py                        # Local launcher for API + UI
├── tests/                                   # 12-file automated pytest suite (105 tests)
├── requirements.txt                         # Python dependencies
├── start_app.bat                            # Windows one-click Streamlit launcher
└── start_all.bat                            # Windows full-stack launcher
```

---

## Local Setup & Execution

### 1. Clone and install dependencies
```bash
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
cd personalized-ted-talks-recommender
git checkout student/Ayush29-svg
pip install -r requirements.txt
```

### 2. Run the automated tests
```bash
python -B -m pytest tests/ -p no:cacheprovider -v
```

### 3. Retrain models & regenerate benchmarks (optional)
```bash
python src/run_pipeline.py
```

### 4. Start the application
Run the single-URL web app directly:
```bash
python -m streamlit run src/app.py --server.port 8501
```
Then open **http://localhost:8501**.

---

## Deployment Guide

### Option 1: Streamlit Community Cloud (Recommended Single-URL Deploy)
1. Ensure your updates are pushed to `student/Ayush29-svg` on GitHub.
2. Open **https://share.streamlit.io** and sign in with GitHub.
3. Click **Create app**, pick repository `springboardmentor620-ai/personalized-ted-talks-recommender`, branch `student/Ayush29-svg`, and set **Main file path** to `src/app.py`.
4. Under **Advanced settings -> Secrets**, optionally add your deployed URL:
   ```toml
   PUBLIC_UI_URL = "https://<your-app-name>.streamlit.app"
   ```
5. Click **Deploy**. Sign-in, search, recommendations, 2D semantic maps, video playback, and Profile Settings all run directly inside `src/app.py` without requiring a separate server process.

### Option 2: Render or Railway (Separate REST API + Frontend)
1. Deploy `src/api.py` as a Python Web Service:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn src.api:app --host 0.0.0.0 --port $PORT`
   - Env Var: `ALLOWED_REDIRECT_ORIGINS=https://<your-frontend-url>`
2. Deploy `src/app.py` on Streamlit Cloud or a second Web Service:
   - Start Command: `streamlit run src/app.py --server.port $PORT --server.address 0.0.0.0`
   - Env Vars / Secrets: `PUBLIC_UI_URL`, `API_BASE_URL`, `PUBLIC_API_URL`.
3. Add the deployed domain(s) under **Firebase Console -> Authentication -> Settings -> Authorized domains** if enabling Google OAuth.
