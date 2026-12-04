# Final Submission Checklist & Codebase Study Guide

**Program:** Infosys Springboard Internship – 7.0 Batch-04  
**Author / Branch:** Ayush Gupta (`student/Ayush29-svg`)  
**Key Dates:** Milestones Complete by **7 Dec 2026** | GitHub Submit by **7 Dec 2026 EOD** | Last Session **8 Dec 2026** | Rehearsals **9 Dec 2026**

---

## 1. Pre-Submission Checklist (Mapped to Mentor Instructions)

### A. Milestones 1–4 Completion
- [x] **Milestone 1 (Data Collection, EDA & Preprocessing):** `src/data_collection.py`, `src/data_preprocessing.py`, `src/eda_analysis.py`, `notebooks/Milestone_1_EDA_and_Preprocessing.ipynb`, `eda_visualizations/*.png`.
- [x] **Milestone 2 (Feature Engineering, Modeling & Search):** `src/feature_engineering.py`, `src/recommendation_engine.py`, `src/search_engine.py`, `notebooks/Milestone_2_Modeling_and_Evaluation.ipynb`.
- [x] **Milestone 3 (Evaluation Metrics & Model Selection):** `src/evaluation_metrics.py`, `notebooks/Milestone_3_Evaluation_and_Model_Selection.ipynb`, `evaluation_reports/`.
- [x] **Milestone 4 (App Integration, Testing & Cloud Deployment):** `src/app.py`, `src/api.py`, `src/auth_manager.py`, `src/firebase_auth.py`, `notebooks/Milestone_4_Application_Testing_and_Deployment.ipynb`, `Dockerfile`, live cloud deployment at **https://talkwise-ted-recommender.streamlit.app/**.

### B. GitHub Submission Check (`Deadline: 7 Dec 2026 EOD`)
- [x] Latest code & all docs pushed to individual branch **`student/Ayush29-svg`** on `origin` (`springboardmentor620-ai/personalized-ted-talks-recommender`).
- [x] Clean project layout (`src/`, `tests/`, `notebooks/`, `docs/`, `data/`, `models/`, `evaluation_reports/`, `eda_visualizations/`).
- [x] **MIT License** present in root [LICENSE](../LICENSE).
- [x] **Core Docs + Demo Guides:**
  - [README.md](../README.md) (Project overview + W-questions + deployment)
  - [docs/PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) (Architecture, math, W-questions design)
  - [docs/TESTING_REPORT.md](TESTING_REPORT.md) (W-questions testing theory, 105-test matrix, bug fixes)
  - [docs/PRESENTATION_GUIDE_AND_QA.md](PRESENTATION_GUIDE_AND_QA.md) (5+5+5 PPT, Live Demo & Q&A script)
  - [docs/SUBMISSION_AND_STUDY_GUIDE.md](SUBMISSION_AND_STUDY_GUIDE.md) (This checklist + file-by-file walkthrough)

### C. Testing & Demo Readiness Checklists
- [x] **Dataset loading & preprocessing:** `tests/test_dataset.py` (8), `tests/test_preprocessing.py` (9)
- [x] **Feature engineering & vectorization:** `tests/test_vectorization.py` (8)
- [x] **TF-IDF & recommendation engine:** `tests/test_recommendation.py` (9)
- [x] **Cosine similarity & recommendation ranking:** `tests/test_similarity.py` (5), `tests/test_evaluation.py` (4)
- [x] **Streamlit application & recommendation output:** `tests/test_streamlit.py` (8), `tests/test_api.py` (10), `tests/test_firebase_auth.py` (9), `tests/test_live_sync.py` (7), `tests/test_edge_cases.py` (7), `tests/test_recommendation_system.py` (21) → **105 passed, 0 failed**.
- [ ] **Manual Action Before Rehearsal (1 min):** Add `talkwise-ted-recommender.streamlit.app` under **Firebase Console (`infosys-tedtalk-project`) → Authentication → Settings → Authorized domains** if demonstrating Google OAuth live on the cloud URL (Email/Password registration, Forgot Password, and Guest Mode already work live).
- [ ] **Attendance & Rehearsal:** Join remaining scheduled sessions (last session **8 Dec 2026**) and demo rehearsals (**9 Dec 2026 onwards**) with PPT + live browser tab + local `start_app.bat` backup ready.

---

## 2. File-by-File Study Guide (For Your Own Understanding)

Read this table once before your rehearsal so you can answer *"Where is X implemented?"* immediately:

| File | Plain-English Role | Key Details to Remember |
| :--- | :--- | :--- |
| `src/data_collection.py` | Gathers raw talk metadata & transcripts | Builds consolidated raw CSV inputs inside `data/raw/`. |
| `src/data_preprocessing.py` | Cleans text & structures datasets | Strips `(Laughter)`/`[Applause]` cues & URLs, fills missing transcripts from title+description, creates `content_soup`, builds `500`-user / `22,059`-rating interaction matrix (`data/processed/ted_talks_cleaned.csv`). |
| `src/feature_engineering.py` | Converts text & links into math matrices | Fits `TfidfVectorizer` (`max_features=8000`, 1–2 n-grams, `sublinear_tf=True`), projects to `256`-dim L2-normalized LSA embeddings via `TruncatedSVD`, builds CSR interaction matrix + Watch-Next graph (`models/feature_artifacts.pkl`). |
| `src/recommendation_engine.py` | Core recommender classes (`Content`, `CF`, `Hybrid`) | Content blends `0.55*tfidf + 0.45*lsa + 0.06(speaker) + 0.28(1-hop) + 0.08(2-hop)`; CF runs Bias (`reg=5.0`) + `TruncatedSVD(40)` with fast `predict_batch()`; Hybrid blends normalized scores with tunable `alpha` (`models/recommendation_models.pkl`). |
| `src/search_engine.py` | Keyword, concept, mood & quote search | Uses `10,000`-term TF-IDF + `192`-dim LSA (`0.72` lexical + `0.28` semantic) + `+0.50` exact quote/title boost, requiring genuine lexical/semantic signal (`exact_hit` or `lex>=0.08` or `score>=0.22`) up to 500 results. |
| `src/evaluation_metrics.py` | Computes benchmarks & saves charts | Computes `RMSE` (`0.5729`), `MAE` (`0.4621`), `Watch-Next Precision@10` (`0.4710`) / `Recall@10` (`0.9394`), and `Precision/Recall/MAP/NDCG @ K` across 467 test users into `evaluation_reports/`. |
| `src/run_pipeline.py` | Single script to rebuild everything | Runs preprocessing → features → recommendation training → search model → evaluation → exports compact `data/processed/ui_catalog.pkl` (`7.27 MB`). |
| `src/auth_manager.py` | Accounts, watchlists, ratings & UI preferences | `SHA-256` salted password hashes, `favorites`, `watched_talks`, `user_ratings` (1–5★), `settings` (`theme`, `cards_per_page`, `hybrid_alpha`), persisted in `data/processed/user_accounts.json`. |
| `src/firebase_auth.py` | Firebase token verification & reset REST calls | Verifies Google ID tokens against Google public certs (`verify_firebase_id_token`), runs `accounts:signUp` / `accounts:sendOobCode` REST calls, and powers local OAuth server fallback. |
| `src/app.py` | Unified single-URL Streamlit web app | Contains Sign In, Create Account, In-App Email Reset, Browse (cached frames + filters), Talk Details Modal (video, chart, rating), Personalized For You (4 modes incl. 2D PCA map), Profile (Learning DNA, exports, 1-click Settings), and About benchmarks. |
| `src/static/google_signin.html` | Cloud Google OAuth helper page | Served by Streamlit static serving (`app/static/google_signin.html`) on the real HTTPS origin so Firebase popups pass `auth` and redirect `?fb_id_token=` cleanly back into `src/app.py`. |
| `src/api.py` | Optional FastAPI REST backend | Exposes `/health`, `/api/talks`, `/api/recommendations/hybrid`, `/api/metrics`, and Firebase auth endpoints. |
