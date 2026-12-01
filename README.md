# Personalized TED Talks Recommendation System

A machine learning project designed to recommend relevant TED Talks based on content similarity (transcripts, tags, talk descriptions) and collaborative user engagement signals.

Developed as part of the Springboard Internship Program.

---

## Project Overview

With thousands of TED Talks spanning diverse topics—such as technology, science, design, psychology, and global issues—it can be challenging for viewers to find talks matching their specific interests. 

This project implements an end-to-end recommendation engine combining:
1. **Content-Based Filtering**: Calculates cosine similarities across high-dimensional TF-IDF representations of titles, tags, speaker metadata, and transcripts.
2. **Collaborative Filtering**: Applies low-rank Matrix Factorization via TruncatedSVD on user-talk interaction matrices to predict ratings and latent interest profiles.
3. **Hybrid Recommendation Engine**: Blends content similarity and collaborative user affinity signals with an adjustable tuning parameter.
4. **Offline Evaluation Framework**: Evaluates precision, recall, MAP, NDCG, and RMSE on held-out user cohorts to justify model selection.
5. **Streamlit Web Application**: An interactive web interface allowing users to explore recommendations, search by topic/speaker, adjust hybrid weights, and view model analytics.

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
- **Module 5: Offline Evaluation & Comparative Analysis**:
  - **Metrics Evaluated**: Implemented and benchmarked **Precision@K**, **Recall@K**, **MAP@K**, **NDCG@K** for $K \in \{5, 10, 15, 20\}$, plus **RMSE** (0.7201) and **MAE** (0.5796).
  - **Benchmarked Across 454 Held-Out Test Users**: Evaluated recommendation rankings against ground-truth positive interactions ($\ge 4$ stars).
  - **Comparative Performance Table**:
    | Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
    | :--- | :---: | :---: | :---: | :---: |
    | **Content-Based** | 0.0026 | 0.0070 | 0.0032 | 0.0061 |
    | **Collaborative Filtering** | 0.0868 | 0.1698 | 0.1077 | 0.2073 |
    | **Hybrid Engine** | 0.0057 | 0.0124 | 0.0059 | 0.0120 |
  - **Trade-off Analysis**:
    - *Content-Based*: Zero cold-start latency, high interpretability, but prone to recommendation bubbles (low serendipity).
    - *Collaborative Filtering*: Strongest predictive accuracy for established users, but suffers on new/unseen talks (cold-start).
    - *Hybrid Engine*: Resolves cold-start bottlenecks through content signals while delivering personalized, serendipitous recommendations via latent factors.
  - **Final Model Selection Justification**: The **Hybrid Engine** is selected as the primary production architecture for deployment in the Streamlit application due to its balanced performance, interpretability, and robustness to sparsity.
  - **Generated Evaluation Artifacts**: Saved comparison metrics and plots in [`evaluation_reports/`](evaluation_reports/) and interactive analysis in [`notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb`](notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb).

### Milestone 4: Streamlit Web App Deployment, Full Testing & Documentation (Week 7–8)
- **Module 6: TalkWise Web Application & Firebase Authentication Flow**:
  - Implemented in [`src/app.py`](src/app.py) and [`src/firebase_auth.py`](src/firebase_auth.py) featuring the **TalkWise** design system with a split-screen **TED Sign In / Firebase Google Sign-In / Email & Password / Password Reset** flow and **Interest Categories Onboarding**.
  - Includes horizontal clickable **Interest Category Pills** (`All Topics`, `Technology`, `Science`, `Design`, `Business`, `Culture`, `Global Issues`, `Health`, `Innovation`, `Education`, `Psychology`, `Art`, `Environment`, `Creativity`).
  - Features real-time semantic keyword/quote search, multiple sorting modes (`Most Viewed`, `Most Relevant`, `Duration`, `Newest`), and responsive 3-column video cards with duration badges, category chips, and interactive favorites.
  - Full-stack integration with FastAPI REST backend (`src/api.py`), embedded auth fallback, and unified launcher (`src/run_system.py`).
- **Comprehensive Testing Stage & Quality Assurance**:
  - Engineered a **98-test automated testing framework** across 11 modular test files using `pytest` and `pytest-cov`.
  - Achieved **100% test pass rate (98/98 passed)** covering dataset validation, text preprocessing, TF-IDF vectorization, recommendation ranking, cosine similarity bounds, edge-case robustness, evaluation metrics, Firebase authentication, and API endpoints.
  - Produced detailed documentation and validation report in [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md).
- **Module 7: Presentation & Comprehensive Documentation**:
  - Prepared full technical documentation in [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) covering all algorithms, design decisions, data pipeline stages, and deployment instructions.

---

## Repository Structure

```text
├── data/
│   ├── raw/
│   │   ├── ted_main.csv                     # Original talk metadata
│   │   └── transcripts.csv                  # Original verbatim transcripts
│   └── processed/
│       ├── ted_talks_cleaned.csv            # Cleaned dataset (43 features)
│       ├── user_item_interactions.csv       # User interaction matrix for collaborative filtering
│       ├── talk_ratings_matrix.csv          # Community ratings per talk across 14 categories
│       └── data_summary_stats.json          # Data quality summary metrics
├── docs/
│   ├── PROJECT_DOCUMENTATION.md             # Comprehensive project documentation
│   └── TESTING_REPORT.md                    # 98-Test automated testing suite report
├── eda_visualizations/                      # EDA charts and distribution plots
├── evaluation_reports/                      # Milestone 3 evaluation metrics and plots
│   ├── model_comparison_metrics.csv         # Precision, Recall, MAP, NDCG table
│   ├── evaluation_summary.json              # RMSE, MAE, and selection summary
│   ├── precision_recall_comparison.png      # Precision@K and Recall@K curves
│   ├── ndcg_map_comparison.png              # Ranking quality bar plots
│   └── recommendation_tradeoffs_analysis.png # Multi-criteria tradeoff analysis
├── models/
│   ├── feature_artifacts.pkl                # Saved TF-IDF vectorizers & similarity matrices
│   ├── recommendation_models.pkl            # Trained Content-Based, CF, and Hybrid models
│   └── search_model.pkl                     # Semantic & Quote Vector Search Model (8.8 MB)
├── notebooks/
│   ├── Milestone_1_EDA_and_Preprocessing.ipynb # Milestone 1 notebook
│   ├── Milestone_2_Modeling_and_Evaluation.ipynb # Milestone 2 modeling notebook
│   └── Milestone_3_Evaluation_and_Model_Selection.ipynb # Milestone 3 evaluation notebook
├── src/
│   ├── api.py                               # FastAPI backend REST API service
│   ├── app.py                               # TalkWise Streamlit frontend application
│   ├── auth_manager.py                      # User authentication, registration & profile manager
│   ├── firebase_auth.py                     # Firebase Web SDK verification, Google OAuth & password reset
│   ├── search_engine.py                     # Semantic & Quote Vector Search Engine
│   ├── run_system.py                        # Unified launcher for API & Frontend
│   ├── data_collection.py                   # Dataset ingestion script
│   ├── data_preprocessing.py                # Preprocessing and text cleaning pipeline
│   ├── eda_analysis.py                      # Exploratory plotting script
│   ├── feature_engineering.py               # TF-IDF vectorizers & sparse matrix construction
│   ├── recommendation_engine.py             # Content-Based, SVD CF, and Hybrid models
│   ├── evaluation_metrics.py                # Offline evaluation metrics suite
│   ├── run_milestone1.py                    # Milestone 1 runner
│   └── run_pipeline.py                      # Full end-to-end pipeline runner (Milestones 1-3)
├── tests/
│   ├── conftest.py                          # Pytest fixtures and model unpicklers
│   ├── test_dataset.py                      # Dataset integrity and schema tests
│   ├── test_preprocessing.py                # Text cleaning, cue stripping, and imputation tests
│   ├── test_vectorization.py                # TF-IDF matrix dimensions, sparsity, and bounds tests
│   ├── test_recommendation.py               # Content, SVD CF, and Hybrid engine tests
│   ├── test_similarity.py                   # Cosine similarity bounds, symmetry, and ranking tests
│   ├── test_edge_cases.py                   # Invalid inputs, cold start, and boundary tests
│   ├── test_evaluation.py                   # Precision@K, Recall@K, MAP@K, NDCG@K metric tests
│   ├── test_firebase_auth.py                # Firebase ID token verification & reset endpoint tests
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
To run the complete 98-test automated testing framework:
```bash
# Run all tests with verbose output
python -m pytest tests/ -v

# Run with test coverage analysis
python -m pytest tests/ --cov=src --cov-report=term-missing
```

### 4. Run the End-to-End Pipeline
To run data collection, cleaning, feature engineering, model training, and evaluation:
```bash
python src/run_pipeline.py
```

### 5. Launch the Integrated Application (API Backend + Frontend)

You can launch both the **FastAPI REST API Backend** and the **Streamlit Frontend** with a single command:

```bash
python src/run_system.py
```
This automatically initializes:
* **FastAPI Backend REST API**: `http://127.0.0.1:8000` (Interactive Swagger Docs at `http://127.0.0.1:8000/docs`)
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
