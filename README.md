# Personalized TED Talks Recommendation System

A machine learning project designed to recommend relevant TED Talks based on content similarity (transcripts, tags, talk descriptions) and collaborative user engagement signals.

Developed as part of the Springboard Internship Program.

---

## Project Overview

With thousands of TED Talks spanning diverse topics—such as technology, science, design, psychology, and global issues—it can be challenging for viewers to find talks matching their specific interests. 

This project implements an end-to-end recommendation engine combining:
1. **Content-Based + Semantic Filtering**: Combines TF-IDF cosine similarity (8,000 unigram/bigram features) with 256-dimensional TruncatedSVD LSA semantic embeddings and real TED.com Watch-Next graph edges (`ted_related_graph.json`).
2. **Collaborative Filtering & Online Profile Ranking**: Applies TruncatedSVD matrix factorization (`k=25`) on 22,059 user-talk interactions across 500 user profiles, plus real-time taste centroid scoring driven by saved talks, topic interests, and 1–5★ user ratings.
3. **Hybrid Recommendation Engine**: Blends content similarity, LSA semantics, Watch-Next links, and collaborative user affinity (`alpha = 0.65`) with explainable `why_recommended` badges.
4. **Live Catalog Growth (`tedx_2025` + Live TED RSS)**: Merges the 2,628-talk archive with `mauropelucchi/tedx_dataset` (`update_2025`) and official TED RSS (`https://www.ted.com/talks/rss` + oEmbed metadata) into a deduplicated **7,886-talk catalog** (`live_updater.py`, `POST /api/live/sync`).
5. **Interactive Streamlit App + Gradio AI Studio**: Features Plotly analytics (`Learning DNA`, `Community Reactions`, `Catalog Growth`), inline TED video player, Mood & Goal AI prompt discovery, `?talk=<id>` deep-links, Watchlist CSV/Markdown exports, and a mounted **Gradio AI Studio** (`/gradio`) with a 2D LSA Semantic Neighborhood Map.

---

## Milestone Progress Summary

### Milestone 1: Data Collection & Data Preprocessing (Week 1–2)
- **Metadata Ingestion (`ted_main.csv`)**: 2,628 talks containing 17 fields (title, speaker, occupation, tags, views, comments, duration, community ratings).
- **Transcripts Ingestion (`transcripts.csv`)**: 2,542 verbatim spoken transcripts mapped by talk URL.
- **Data Preprocessing & Cleaning**:
  - Imputed missing transcripts (86 talks) using title and descriptions.
  - Filled missing speaker occupations (6 talks) with `'Unknown'`.
  - Normalization pipeline stripped stage cues `(Laughter)`, `(Applause)`, lowercased text, removed punctuation, and filtered English stopwords.
  - Created composite `content_soup` combining title, speaker, occupation, tags, and description.
  - Engineered content metrics: `duration_minutes`, `transcript_word_count`, `words_per_minute`, `views_per_comment`, and `dominant_sentiment`.
  - Built benchmark interaction matrix across 500 user profiles with 17,311 interactions (98.6% sparsity).
- **Exploratory Data Analysis**:
  - Generated 8 publication-grade distribution plots saved in [`eda_visualizations/`](eda_visualizations/).

### Milestone 2: Feature Engineering, Vectorization & Recommendation Engine (Week 3–4)
- **Module 3: Feature Engineering & Vectorization**:
  - **Content Soup TF-IDF**: Fitted unigram + bigram vectorizer (`max_features=5000`, `sublinear_tf=True`) capturing combined semantic metadata.
  - **Transcript TF-IDF**: Fitted deep transcript vectorizer (`max_features=8000`) for text similarity and topic matching.
  - **Tags Vectorizer**: Built token-level vectorizer across 423 unique TED topic tags.
  - **Sparse Matrix Representation**: Constructed compressed sparse row (`scipy.sparse.csr_matrix`) user-item interaction matrix.
  - **Pairwise Cosine Similarity**: Precomputed similarity matrix for real-time recommendation retrieval.
- **Module 4: Recommendation Engine Development**:
  - **Content-Based Model**: Retrieves top-N similar talks given a seed talk ID or title, ranking by cosine distance.
  - **Collaborative Filtering Model**: TruncatedSVD matrix factorization with 25 latent components. Evaluated on an 80/20 train/test split.
  - **Hybrid Model**: Weighted combination formula:
    $$\text{Score}_{\text{hybrid}} = \alpha \cdot \text{Sim}_{\text{content}} + (1 - \alpha) \cdot \text{Rating}_{\text{norm}}$$
    Provides balanced recommendations balancing topic similarity with user tastes while filtering previously watched talks.

### Milestone 3: Evaluation Metrics, Trade-off Analysis & Model Selection (Week 5–6)
- **Module 5: Offline Evaluation & Comparative Analysis (7,886-Talk Catalog)**:
  - **Benchmarked Across 467 Held-Out Test Users & 300 Real TED Watch-Next Seed Talks**:
    - **CF Test RMSE / MAE**: `0.7174` / `0.5929`
    - **Real TED Watch-Next Precision@10 / Recall@10**: `0.3707` / `0.7448`
  - **Comparative Ranking Table (`evaluation_reports/model_comparison_metrics.csv`)**:
    | Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
    | :--- | :---: | :---: | :---: | :---: |
    | **Content-Based** | 0.0015 | 0.0034 | 0.0010 | 0.0026 |
    | **Collaborative Filtering** | 0.0700 | 0.1112 | 0.0721 | 0.1509 |
    | **Hybrid Engine** | 0.0019 | 0.0039 | 0.0011 | 0.0030 |
  - **Trade-off Analysis**:
    - *Content-Based*: Zero cold-start latency and strong Watch-Next topical retrieval (`0.7448` Recall@10 against TED's own related-videos graph), but narrower discovery.
    - *Collaborative Filtering*: Strongest held-out rating prediction and user-cohort ranking, but requires historical interactions for new talks.
    - *Hybrid Engine*: Blends content similarity, LSA semantics, Watch-Next links, and collaborative latent factors to support both cold-start talks and returning users.
  - **Generated Evaluation Artifacts**: Saved comparison metrics and plots in [`evaluation_reports/`](evaluation_reports/) and interactive analysis in [`notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb`](notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb).

### Milestone 4: Streamlit Web App, Gradio AI Studio, Live RSS Sync & Testing (Week 7–8)
- **Module 6: TalkWise Web Application, Gradio Lab & Live RSS Ingestion**:
  - Implemented in [`src/app.py`](src/app.py), [`src/gradio_app.py`](src/gradio_app.py), [`src/live_updater.py`](src/live_updater.py), and [`src/firebase_auth.py`](src/firebase_auth.py).
  - Supports **7,886+ talks** with official TED thumbnails (`pe.tedcdn.com` / `talkstar-assets`), embedded `embed.ted.com` video player, interactive **Plotly** graphs (`Community Reactions`, `Learning DNA`, `Catalog Growth`), 1–5★ rating & watched/hidden controls, `?talk=<id>` deep-links, Watchlist CSV/Markdown export, and **One-Click Live TED RSS Sync**.
  - Mounted interactive **Gradio AI Studio** inside FastAPI at `/gradio` (also runnable standalone on `:7860`) featuring **Mood & Goal AI Finder**, **2D LSA Semantic Neighborhood Map**, and **Live Catalog Timeline**.
- **Comprehensive Testing Stage & Quality Assurance**:
  - Expanded automated test suite to **104 tests across 12 modular test files** using `pytest`.
  - Achieved **100% pass rate (104/104 passed)** covering dataset integrity (`>= 7,500` talks), text preprocessing, TF-IDF + 256-dim LSA vectorization, cosine similarity, hybrid/profile recommendations, live RSS deduplication/sync, Gradio callbacks, edge cases, Firebase authentication, and FastAPI endpoints.
  - Detailed validation report in [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md).
- **Module 7: Presentation & Comprehensive Documentation**:
  - Prepared full technical documentation in [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) covering all algorithms, design decisions, data pipeline stages, and deployment instructions.

---

## Repository Structure

```text
├── data/
│   ├── raw/
│   │   ├── ted_main.csv                     # Original TED talk metadata (2,628 talks)
│   │   ├── transcripts.csv                  # Original verbatim transcripts
│   │   ├── tedx_2025/                       # Extended catalog (7,967 rows, images, tags, related graph)
│   │   └── ted_rss_live.csv                 # Cached live TED.com RSS feed snapshot
│   └── processed/
│       ├── ted_talks_cleaned.csv            # Unified deduplicated catalog (7,886 talks)
│       ├── ted_related_graph.json           # Ground-truth TED Watch-Next links (7,038 seed talks)
│       ├── user_item_interactions.csv       # 22,059 user-talk ratings across 500 users
│       ├── talk_ratings_matrix.csv          # Community ratings per talk across 14 categories
│       └── data_summary_stats.json          # Data quality summary metrics
├── docs/
│   ├── PROJECT_DOCUMENTATION.md             # Comprehensive project documentation
│   └── TESTING_REPORT.md                    # 104-Test automated testing suite report
├── eda_visualizations/                      # EDA charts and distribution plots
├── evaluation_reports/                      # Milestone 3 evaluation metrics and plots
│   ├── model_comparison_metrics.csv         # Precision, Recall, MAP, NDCG table
│   ├── evaluation_summary.json              # RMSE, MAE, Watch-Next Precision/Recall@10 summary
│   ├── precision_recall_comparison.png      # Precision@K and Recall@K curves
│   ├── ndcg_map_comparison.png              # Ranking quality bar plots
│   └── recommendation_tradeoffs_analysis.png # Multi-criteria tradeoff analysis
├── models/
│   ├── feature_artifacts.pkl                # TF-IDF vectorizers, CSR matrices, 256-dim LSA embeddings
│   ├── recommendation_models.pkl            # Content-Based + LSA, SVD CF, and Hybrid models
│   └── search_model.pkl                     # Dual TF-IDF + 192-dim LSA Semantic & Quote Search Engine
├── notebooks/
│   ├── Milestone_1_EDA_and_Preprocessing.ipynb # Milestone 1 notebook
│   ├── Milestone_2_Modeling_and_Evaluation.ipynb # Milestone 2 modeling notebook
│   └── Milestone_3_Evaluation_and_Model_Selection.ipynb # Milestone 3 evaluation notebook
├── src/
│   ├── api.py                               # FastAPI REST API + /api/live/sync + mounted /gradio
│   ├── app.py                               # TalkWise Streamlit UI with Plotly visuals & TED embed
│   ├── gradio_app.py                        # Gradio AI Studio (Mood Finder, 2D LSA Map, Live Sync)
│   ├── live_updater.py                      # tedx_2025 & live TED.com RSS + oEmbed ingestion
│   ├── auth_manager.py                      # User authentication, registration & profile manager
│   ├── firebase_auth.py                     # Firebase Web SDK verification, Google OAuth & password reset
│   ├── search_engine.py                     # Dual TF-IDF + 192-dim LSA Semantic & Quote Search Engine
│   ├── run_system.py                        # Unified launcher for API, Gradio & Streamlit Frontend
│   ├── data_collection.py                   # Dataset ingestion script
│   ├── data_preprocessing.py                # Preprocessing and multi-source merge pipeline
│   ├── eda_analysis.py                      # Exploratory plotting script
│   ├── feature_engineering.py               # TF-IDF vectorizers, 256-dim LSA & sparse matrix builder
│   ├── recommendation_engine.py               # Content+LSA, SVD CF, online profile & Hybrid models
│   ├── evaluation_metrics.py                # Offline + Real Watch-Next evaluation suite
│   ├── run_milestone1.py                    # Milestone 1 runner
│   └── run_pipeline.py                      # Full end-to-end pipeline runner (Milestones 1-3)
├── tests/
│   ├── conftest.py                          # Pytest fixtures and safe model unpicklers
│   ├── test_dataset.py                      # Expanded catalog integrity and schema tests
│   ├── test_preprocessing.py                # Text cleaning, cue stripping, and imputation tests
│   ├── test_vectorization.py                # TF-IDF & LSA matrix dimensions, sparsity, bounds tests
│   ├── test_recommendation.py               # Content, SVD CF, and Hybrid engine tests
│   ├── test_similarity.py                   # Cosine similarity bounds, symmetry, and ranking tests
│   ├── test_edge_cases.py                   # Invalid inputs, cold start, and boundary tests
│   ├── test_evaluation.py                   # Precision@K, Recall@K, MAP@K, NDCG@K metric tests
│   ├── test_firebase_auth.py                # Firebase ID token verification & reset endpoint tests
│   ├── test_live_and_gradio.py              # Live RSS sync, profile scoring, Gradio Studio & mount tests
│   ├── test_api.py                          # FastAPI endpoint integration tests
│   ├── test_streamlit.py                    # Authentication, favorites, and UI search tests
│   └── test_recommendation_system.py        # End-to-end regression test suite
├── .firebaserc                              # Firebase project alias configuration
├── firebase.json                            # Firebase Auth provider & redirect URI configuration
├── firebase_config.json                     # Public Firebase Web SDK client configuration
├── start_all.bat                            # One-click Windows launcher (FastAPI + Streamlit)
├── start_app.bat                            # One-click Windows launcher (Streamlit UI)
├── requirements.txt                         # Python dependencies
├── LICENSE                                  # MIT License
└── README.md                                # Project documentation
```

---

## Getting Started

### 1. Clone the repository & switch to your branch
```bash
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
cd personalized-ted-talks-recommender
git checkout student/Ayush29-svg
```

### 2. Set up virtual environment & install requirements
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Automated Tests & Verify Coverage
To run the complete 104-test automated testing framework:
```bash
# Run all tests with verbose output
python -m pytest tests/ -p no:cacheprovider -v

# Run with test coverage analysis
python -m pytest tests/ --cov=src --cov-report=term-missing
```

### 4. Run the End-to-End Pipeline
To run data collection, cleaning, feature engineering, model training, and evaluation:
```bash
python src/run_pipeline.py
```

### 5. Launch the Integrated Application (API Backend + Gradio Studio + Frontend)

You can launch the **FastAPI REST API Backend + Gradio AI Studio** and the **Streamlit Frontend** with a single command:

```bash
python src/run_system.py
```
This automatically initializes:
* **FastAPI Backend REST API**: `http://127.0.0.1:8000` (Swagger Docs at `http://127.0.0.1:8000/docs`)
* **Gradio AI Studio**: `http://127.0.0.1:8000/gradio`
* **Streamlit Web Application**: `http://127.0.0.1:8501`

#### Running Components Individually:
* **Backend REST API only:**
  ```bash
  python -m uvicorn src.api:app --reload
  ```
* **Frontend Web App only:**
  ```bash
  python -m streamlit run src/app.py
  ```

### 6. Interactive Notebooks
Explore the step-by-step notebooks:
- **Milestone 1**: `notebooks/Milestone_1_EDA_and_Preprocessing.ipynb`
- **Milestone 2**: `notebooks/Milestone_2_Modeling_and_Evaluation.ipynb`
- **Milestone 3**: `notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb`

---

## Deployment Guide

### Option A: Streamlit Community Cloud (Quickest Cloud Deployment)
1. Push your latest code to GitHub (`student/Ayush29-svg`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select repository `personalized-ted-talks-recommender`, branch `student/Ayush29-svg`, and main file path `src/app.py`.
4. Under **Advanced settings -> Secrets** (or Environment Variables), optionally set `PUBLIC_UI_URL`, `PUBLIC_API_URL`, and `ALLOWED_REDIRECT_ORIGINS` to your deployed `https://<your-app>.streamlit.app` URL.
5. In **Firebase Console -> Authentication -> Settings -> Authorized domains**, add `<your-app>.streamlit.app` so Google Sign-In works on your live domain.

### Option B: Split Cloud Deployment (Render / Railway for FastAPI + Streamlit)
1. **Deploy FastAPI Backend (`src/api.py`)** as a Web Service on Render or Railway:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn src.api:app --host 0.0.0.0 --port $PORT`
   - **Environment Variables**: `ALLOWED_REDIRECT_ORIGINS=https://<your-streamlit-url>`
2. **Deploy Streamlit Frontend (`src/app.py`)** on Streamlit Community Cloud or a second Web Service:
   - **Start Command**: `streamlit run src/app.py --server.port $PORT --server.address 0.0.0.0`
   - **Environment Variables**:
     - `API_BASE_URL=https://<your-api-service-url>`
     - `PUBLIC_API_URL=https://<your-api-service-url>`
     - `PUBLIC_UI_URL=https://<your-streamlit-url>`
3. Add both deployed domains in **Firebase Console -> Authentication -> Settings -> Authorized domains**.

---

## Author
**Ayush Gupta**  
GitHub: [@Ayush29-svg](https://github.com/Ayush29-svg)
