# TalkWise — Personalized TED Talks Recommender

TalkWise is a machine learning web application that helps viewers discover TED and TEDx talks matched to their topic interests, viewing history, mood prompts, and spoken quotes across a catalog of **7,886 talks**.

- **Author & Branch:** **Ayush Gupta** (`student/Ayush29-svg`)
- **Live App:** **https://talkwise-ted-recommender.streamlit.app/**
- **License:** [MIT License](LICENSE)

---

## Project at a Glance (The W-Framework)

| Question | Answer in TalkWise |
| :--- | :--- |
| **What** | A single-URL personalized discovery platform combining Hybrid recommendations (Content TF-IDF/LSA + Watch-Next graph + Bias-SVD Collaborative Filtering) with Dual Semantic/Quote Search and live profile analytics. |
| **Why** | Keyword filtering misses talks that discuss an idea using different phrasing, while pure collaborative filters fail on newly added talks. Combining dense semantic embeddings, graph continuity, and online taste re-ranking solves both. |
| **Who** | Built for curious learners browsing by goal or mood, educators curating watchlists (with CSV/Markdown exports), and engineers inspecting recommendation metrics or extending the FastAPI service. |
| **Where** | Runs standalone on a single port locally (`http://localhost:8501`), in the cloud via **Streamlit Community Cloud** (`src/app.py`), or inside any container host using the included `Dockerfile`. |
| **When** | Heavy vectorization and SVD factorization run offline via `src/run_pipeline.py`; live user feedback (saves, 1–5★ ratings, watched/hidden flags, hybrid weight `α`) updates rankings immediately at runtime. |
| **Which** | Powered by `scikit-learn` (8,000-term TF-IDF, 256-dim & 192-dim `TruncatedSVD`), `scipy` sparse matrices, `Plotly` interactive visualizations, `Streamlit` (`src/app.py`), `FastAPI` (`src/api.py`), and `pytest` (105 automated tests). |

---

## Key Capabilities

1. **Multi-Signal Content Filtering**: Combines sublinear unigram/bigram TF-IDF vectors (8,000 features) with 256-dimensional LSA semantic embeddings, speaker continuity boosts, and Watch-Next graph connections (`ted_related_graph.json`).
2. **Collaborative Filtering & Live Profile Re-Ranking**: Uses regularized user/item bias estimation (`reg = 5.0`) paired with `TruncatedSVD` (`k = 40`) on 22,059 user-talk ratings across 500 user profiles (`Test RMSE: 0.5729`, `MAE: 0.4621`). Signed-in users receive real-time profile centroid scoring updated by saves, 1–5★ ratings, and watched/hidden preferences.
3. **Hybrid Recommendation Engine**: Blends content similarity and predicted collaborative affinity (`α = 0.50` offline default, adjustable live from `0.20` to `0.95` inside **Profile → Settings**).
4. **Semantic & Quote Search**: Searches across single keywords, natural-language goals, and spoken quotes using dual lexical TF-IDF (10,000 features) + 192-dim LSA embeddings with duration and speaker filters.
5. **Independent Single-URL Application (`src/app.py`)**: Styled around TED's editorial palette (`#EB0028`, `#FFFFFF`, `#121212`), offering one-click **Light Editorial** and **Dark Theater** themes, configurable page density (`9`, `12`, `15` talks), account registration & in-app password reset, guest exploration, embedded video playback, interactive **Plotly** charts, a **2D Semantic Neighborhood Map**, and automatic CSV/model rebuild fallbacks across cloud runtimes.

---

## Model Benchmarks

Evaluated across **467 held-out test users** and **300 Watch-Next seed talks** on the 7,886-talk catalog ([evaluation_summary.json](evaluation_reports/evaluation_summary.json)):

- **Catalog Size**: `7,886` talks
- **Collaborative Test RMSE / MAE**: `0.5729` / `0.4621`
- **Watch-Next Precision@10 / Recall@10**: `47.1%` (`0.4710`) / `93.9%` (`0.9394`)

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| **Content-Based** | 0.0026 | 0.0058 | 0.0028 | 0.0046 |
| **Collaborative Filtering** | 0.0231 | 0.0324 | 0.0201 | 0.0474 |
| **Hybrid Engine** | 0.0218 | 0.0307 | 0.0185 | 0.0443 |

---

## Project Structure

```text
├── .github/workflows/keep_alive.yml         # Scheduled 24/7 health & WebSocket keep-alive ping
├── .streamlit/config.toml                   # Streamlit theme (#EB0028) & static serving config
├── src/static/google_signin.html            # Top-level Google OAuth page for standalone cloud auth
├── data/
│   ├── raw/                                 # Raw talk metadata and transcript inputs
│   └── processed/
│       ├── ted_talks_cleaned.csv            # Cleaned 7,886-talk dataset
│       ├── ui_catalog.pkl                   # Compact binary catalog cache for fast UI startup
│       ├── ted_related_graph.json           # Watch-Next adjacency graph (7,038 seed talks)
│       ├── user_item_interactions.csv       # 22,059 user-talk ratings across 500 users
│       ├── talk_ratings_matrix.csv          # Community reaction counts per talk
│       └── user_accounts.json               # Local account profiles, watchlists & settings
├── docs/
│   ├── PROJECT_DOCUMENTATION.md             # Architecture, W-questions & module design
│   ├── TESTING_REPORT.md                    # W-questions testing theory & 105-test report
│   ├── PRESENTATION_GUIDE_AND_QA.md         # 15-min SME PPT, live demo script & Q&A prep
│   └── SUBMISSION_AND_STUDY_GUIDE.md        # Milestone tracker & file-by-file study guide
├── eda_visualizations/                      # Exploratory dataset plots
├── evaluation_reports/                      # Benchmark CSV, JSON & comparison figures
├── models/
│   ├── feature_artifacts.pkl                # TF-IDF vectorizers, CSR matrices, 256-dim LSA
│   ├── recommendation_models.pkl            # Content, Collaborative & Hybrid engines
│   └── search_model.pkl                     # TF-IDF + 192-dim LSA semantic search model
├── notebooks/                               # Milestones 1–4 exploration, modeling & demo notebooks
├── LICENSE                                  # MIT License
├── src/
│   ├── app.py                               # Independent single-URL Streamlit web app
│   ├── api.py                               # Optional FastAPI REST service
│   ├── auth_manager.py                      # Auth, password reset tokens, ratings & settings
│   ├── firebase_auth.py                     # Firebase token check & Google OAuth helpers
│   ├── live_updater.py                      # Incremental catalog updater & tag/tone inference
│   ├── data_collection.py                   # Catalog ingestion step
│   ├── data_preprocessing.py                # Text cleaning, imputation & rating matrix builder
│   ├── eda_analysis.py                      # Exploratory visualization script
│   ├── feature_engineering.py               # TF-IDF & LSA vectorization builder
│   ├── recommendation_engine.py             # Content, Bias-SVD CF & Hybrid trainer
│   ├── search_engine.py                     # Semantic & quote search trainer/runtime
│   ├── evaluation_metrics.py                # Ranking & Watch-Next benchmark runner
│   ├── run_pipeline.py                      # End-to-end training & UI cache builder
│   └── run_system.py                        # Unified local launcher for API + UI
├── tests/                                   # 12-file pytest suite (105 automated tests)
├── Dockerfile                               # Container build for Render / HF Spaces / Cloud Run
├── requirements.txt                         # Python package dependencies
├── start_app.bat                            # Windows Streamlit launcher
└── start_all.bat                            # Windows API + Streamlit launcher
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

### 3. Retrain models & rebuild caches (optional)
```bash
python src/run_pipeline.py
```

### 4. Start the application
Run the standalone web app on one URL:
```bash
python -m streamlit run src/app.py --server.port 8501
```
Then open **http://localhost:8501**.

---

## Deployment Guide

### Option 1: Streamlit Community Cloud (Single-URL Cloud Deploy)
1. Push your code to branch `student/Ayush29-svg`.
2. Open **https://share.streamlit.io**, sign in with GitHub, and click **Create app** -> **Deploy a public app from GitHub**.
3. Select the repository, branch `student/Ayush29-svg`, and set **Main file path** to `src/app.py`.
4. Click **Deploy**. Sign-in, account registration, Firebase email password reset, serverless Google Sign-In (`?fb_id_token=` callback verified in-process), search, recommendations, 2D semantic maps, video playback, and Profile Settings all run inside `src/app.py` with automatic CSV/model rebuild fallbacks. *(Add your deployed `.streamlit.app` hostname under **Firebase Console -> Authentication -> Settings -> Authorized domains** for Google Sign-In popups.)*

### Option 2: Docker / Render / Cloud Run
Build and run directly with the included `Dockerfile`:
```bash
docker build -t talkwise-app .
docker run -p 8501:8501 talkwise-app
```
If deploying `src/api.py` separately for external Google OAuth redirects, set `PUBLIC_UI_URL`, `API_BASE_URL`, `PUBLIC_API_URL`, and `ALLOWED_REDIRECT_ORIGINS`, and register the deployed domain under **Firebase Console -> Authentication -> Settings -> Authorized domains**.
