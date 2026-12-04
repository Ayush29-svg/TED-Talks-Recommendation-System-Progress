# TalkWise — Technical Project Documentation

**Project:** Personalized TED Talks Recommendation System (TalkWise)  
**Author:** Ayush Gupta  
**Branch:** `student/Ayush29-svg`  
**Live App:** https://talkwise-ted-recommender.streamlit.app/  
**License:** MIT (`LICENSE`)  
**Companion Guides:** [Testing Report](TESTING_REPORT.md) | [Presentation & Q&A Guide](PRESENTATION_GUIDE_AND_QA.md) | [Submission & Study Guide](SUBMISSION_AND_STUDY_GUIDE.md)

---

## 1. W-Questions Architecture Summary

Understanding the design decisions behind TalkWise starts with six core engineering questions:

- **What problem does TalkWise solve?**  
  Viewers navigating thousands of talks struggle to move beyond popularity lists. TalkWise indexes **7,886 talks** and matches viewers through multi-field text semantics, Watch-Next topic continuity, collaborative user ratings, mood/goal prompts, and quote fragments—delivered inside one unified web interface (`src/app.py`).
- **Why combine Content-Based Filtering, Collaborative Filtering, and Semantic Search?**  
  - *Content-Based alone* finds related themes and handles newly added talks immediately, even before any user has rated them, yet misses cross-topic popularity patterns.  
  - *Collaborative Filtering alone* captures community taste from rating patterns (`22,059` interactions across `500` users) but suffers on unseen cold-start talks.  
  - *Hybrid Blending + Online Taste Re-Ranking* merges both worlds cleanly while adapting immediately as a user saves, rates (1–5★), watches, or hides talks during a session.
- **Who are the intended users and consumers?**  
  1. *Viewers & Learners*: Discover curated talks tailored to selected interests, session duration, tone, and mood.  
  2. *Researchers & Educators*: Inspect speaker topic neighborhoods on the 2D semantic map and export curated watchlists as CSV or Markdown.  
  3. *Backend Consumers*: Query REST endpoints (`src/api.py`) for talk metadata, recommendations, authentication, and metrics.
- **Where do data, models, and runtime state live?**  
  - Cleaned corpus and interaction tables live in `data/processed/` (`ted_talks_cleaned.csv`, `ui_catalog.pkl`, `ted_related_graph.json`, `user_item_interactions.csv`).  
  - Serialized artifacts live in `models/` (`feature_artifacts.pkl`, `recommendation_models.pkl`, `search_model.pkl`).  
  - User accounts, preferences, watchlists, ratings, and password reset tokens are persisted safely via `src/auth_manager.py` in `data/processed/user_accounts.json`.
- **When does each stage execute?**  
  - *Offline Pipeline (`src/run_pipeline.py`)*: Ingestion, NLP cleaning, feature vectorization, model training, `ui_catalog.pkl` export, and benchmark chart generation.  
  - *App Startup (`@st.cache_resource`)*: Loads `ui_catalog.pkl`, pre-sorted DataFrames (`BASE_SORTED_FRAMES`), pickled recommenders, and `search_model.pkl` once per server process (falling back automatically to CSV loading or live model retraining if an external cloud runtime mismatches pickle versions).  
  - *Interactive Runtime*: Filters, single-click theme/page-size callbacks, vectorized collaborative predictions (`predict_batch`), and live user profile centroid updates execute in milliseconds per user interaction.
- **Which design choices keep the system fast and independent?**  
  - Storing `ui_catalog.pkl` (`7.27 MB`) cuts cold UI load time compared to parsing the full `32.86 MB` cleaned CSV.  
  - Pre-sorting `BASE_SORTED_FRAMES` eliminates repeated DataFrame sorting across page changes and topic pills.  
  - Embedding registration and Firebase email Forgot Password verification directly inside `src/app.py` (plus static-served `src/static/google_signin.html`) removes any hard requirement for a publicly exposed secondary API port during cloud deployment.

---

## Milestone 1–4 Implementation Mapping

| Milestone | Scope Completed | Primary Modules & Artifacts |
| :--- | :--- | :--- |
| **Milestone 1** | Dataset Loading, EDA & Preprocessing | `src/data_collection.py`, `src/data_preprocessing.py`, `src/eda_analysis.py`, `notebooks/Milestone_1_EDA_and_Preprocessing.ipynb` |
| **Milestone 2** | Feature Engineering, Vectorization & Models | `src/feature_engineering.py`, `src/recommendation_engine.py`, `src/search_engine.py`, `notebooks/Milestone_2_Modeling_and_Evaluation.ipynb` |
| **Milestone 3** | Evaluation Metrics & Model Selection | `src/evaluation_metrics.py`, `evaluation_reports/`, `notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb` |
| **Milestone 4** | Unified Web App, Testing & Deployment | `src/app.py`, `src/api.py`, `src/auth_manager.py`, `src/firebase_auth.py`, `tests/`, `Dockerfile`, `notebooks/Milestone_4_Application_Testing_and_Deployment.ipynb` |

---

## 2. End-to-End Pipeline Architecture

```text
[ Catalog Metadata & Transcripts (7,886 Talks) ]
                    │
                    ▼
[ Stage 1: Preprocessing (src/data_preprocessing.py) ]
├── Strip spoken stage cues ((Laughter), [Applause]), URLs, and stray encoding artifacts
├── Impute missing transcripts cleanly from talk titles + descriptions
├── Construct weighted content_soup (title, speaker, occupation, tags, description)
└── Structure 500-user rating matrix (22,059 ratings across 7,016 talks) & Watch-Next graph
                    │
                    ▼
[ Stage 2: Feature Engineering & Training (src/feature_engineering.py, recommendation_engine.py, search_engine.py) ]
├── Content Soup TF-IDF (8,000 unigram/bigram sublinear features)
├── 256-dim L2-normalized LSA Semantic Matrix (TruncatedSVD)
├── Watch-Next Graph Lookup (7,038 seed talks; 1-hop & 2-hop continuity signals)
├── Collaborative Filtering: Regularized User/Item Bias (reg=5.0) + TruncatedSVD (k=40)
├── Dual Semantic & Quote Search: 10,000-term TF-IDF + 192-dim LSA + exact quote boosting
└── Export ui_catalog.pkl + models/*.pkl + evaluation_reports/*
                    │
                    ▼
[ Stage 3: Independent Web App & Optional REST API (src/app.py, src/api.py) ]
├── Auth: Email Sign-In, Registration, In-App Password Reset, Guest Explorer & optional Google OAuth
├── Browse: Instant cached filtering (Topic pills, Duration, Sort, Speaker) & Semantic Search
├── For You: Online Profile Vector, Seed Similarity, Mood & Goal AI, 2D LSA Scatter Map
├── Interactive Modal: Embedded TED video, Community Vote breakdown & 1–5★ feedback
└── Profile & Settings: Watchlist exports (CSV/Markdown), Learning DNA & single-click Light/Dark theme
```

---

## 3. Core Algorithms & Mathematical Details

### Content-Based Recommender (`ContentBasedRecommender`)
For a target seed talk $i$ (or weighted user profile centroid vector), similarity to candidate talk $j$ combines sparse lexical specificity and dense topical concepts:

$$\text{Sim}_{\text{base}}(i, j) = 0.55 \cdot \cos(\mathbf{v}^{\text{tfidf}}_i, \mathbf{v}^{\text{tfidf}}_j) + 0.45 \cdot \cos(\mathbf{u}^{\text{lsa}}_i, \mathbf{u}^{\text{lsa}}_j)$$

Additional domain boosts refine final ranking:
- **Speaker continuity**: `+0.06` when `main_speaker` matches.
- **Watch-Next graph proximity**: `+0.28` for direct 1-hop related links and `+0.08` for 2-hop neighbors.

### Collaborative Filtering (`CollaborativeFilteringRecommender`)
Explicit 1–5 ratings are decomposed into a regularized baseline plus low-rank latent factors:
1. Global average $\mu$ over the training split (`80/20` per user/interactions).
2. L2-regularized user bias $b_u$ and item bias $b_i$ (`reg = 5.0`) computed iteratively over observed entries.
3. Mean-centered residuals factorized via `TruncatedSVD(n_components=40)`.
4. Vectorized matrix reconstruction clipped to $[1.0, 5.0]$, exposed at inference time via single-item `predict_rating()` and vectorized `predict_batch()`.

### Hybrid Fusion (`HybridRecommender`)
Predicted ratings are min-max scaled from $[1.0, 5.0]$ to $[0.0, 1.0]$ and fused with content similarity:

$$\text{HybridScore} = \alpha \cdot \text{ContentSimilarity} + (1 - \alpha) \cdot \frac{\hat{r}_{u,i} - 1.0}{4.0}$$

Offline evaluation uses `alpha = 0.50`; logged-in users can tune `alpha` live between `0.20` and `0.95` from **Profile -> Settings**.

---

## 4. Measured Benchmarks

Recorded after final retraining on **7,886 talks**, **467 held-out test users**, and **300 Watch-Next seed talks** ([evaluation_summary.json](../evaluation_reports/evaluation_summary.json), [model_comparison_metrics.csv](../evaluation_reports/model_comparison_metrics.csv)):

- **Collaborative Test RMSE**: `0.5729` | **MAE**: `0.4621`
- **Watch-Next Precision@10**: `0.4710` (`47.1%`) | **Watch-Next Recall@10**: `0.9394` (`93.9%`)

| Model | K=5 Precision / NDCG | K=10 Precision / NDCG | K=15 Precision / NDCG | K=20 Precision / NDCG |
| :--- | :---: | :---: | :---: | :---: |
| **Content-Based** | `0.0039` / `0.0045` | `0.0026` / `0.0046` | `0.0021` / `0.0050` | `0.0020` / `0.0057` |
| **Collaborative Filtering** | `0.0355` / `0.0515` | `0.0231` / `0.0474` | `0.0191` / `0.0503` | `0.0155` / `0.0521` |
| **Hybrid Engine** | `0.0313` / `0.0464` | `0.0218` / `0.0443` | `0.0178` / `0.0469` | `0.0145` / `0.0484` |

---

## 5. UI Reliability, Performance & Deployment

- **Single-Click Settings & Filter Synchronization**: Every control inside **Profile -> Settings** (`Color Theme Mode`, `Talks per Page`, `Show Emotional Tone Badges`, `Auto-hide Watched Talks`, `Hybrid Weight α`) writes immediately via `on_change` handlers to JSON storage (`auth_manager.update_user_settings`) and bumps `settings_widget_ver` across navigation; Browse filters (`browse_search_input`, `browse_dur_select`, `browse_sort_select`, `browse_cat_pills`) sync with saved state on page switches so dropdowns never drift visually.
- **Session Isolation & Non-Closing Modal Feedback**: `reset_session_for_logout()` clears all user lists, settings, and transient filters on logout, while dialog actions (`🤍 Save`, `Mark Watched`, `Rate this talk`) update state without invoking `st.toast()` inside modal callbacks (`show_toast=False`), preventing React fragment delta crashes (`ElementNode`) and keeping the popup smoothly open.
- **Light Editorial & Dark Theater Modes**: Custom CSS overrides `:root` theme variables, modal dialogs (`[role="dialog"]`, `[aria-modal="true"]`, `[data-testid="stDialog"]`), code blocks (`stCode`), dropdown popovers (`min-width: max-content`), tab lists (`[role="tab"]`, `[data-baseweb="tab"]`), captions, tooltip icons, active pills (`#EB0028`), and `Plotly` charts (`theme=None` with explicit text/legend colors).
- **Cloud-Independent Auth & Resilience**: `src/app.py` supports top-level serverless Google OAuth via `src/static/google_signin.html` (`app/static/google_signin.html` -> `?fb_id_token=` verified via `verify_firebase_id_token()`, avoiding sandboxed `about:srcdoc` iframe blocks), Firebase email verification for Forgot Password (`firebase_send_password_reset_email`), dynamic `get_effective_ui_url()`, `ui_catalog.pkl` -> CSV fallback, and model rebuild fallbacks.
- **Container & Cloud Ready**: Deployed live on Streamlit Community Cloud (`src/app.py` on branch `student/Ayush29-svg`) and buildable via [Dockerfile](../Dockerfile) for Render, Hugging Face Spaces, or Cloud Run.
