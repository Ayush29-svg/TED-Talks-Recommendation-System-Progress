# Testing & Quality Assurance Report

**Project:** Personalized TED Talks Recommendation System (TalkWise)  
**Author:** Ayush Gupta  
**Branch:** `student/Ayush29-svg`  
**Framework:** `pytest` + Live Browser UI Verification  
**Automated Suite:** **105 tests across 12 test files (`105 passed, 0 failed`)**

---

## 1. W-Questions Testing Theory

Software and machine learning verification in TalkWise follows the **Six W-Questions** quality framework so every test serves a concrete engineering purpose rather than chasing coverage numbers blindly.

### 1.1 What Is Tested?
TalkWise verifies four distinct system layers:
1. **Data & NLP Integrity**: Schema completeness across `7,886` catalog rows, positive durations/views, sequential non-duplicate `talk_id`s, interaction rating ranges `[1.0, 5.0]`, regex stage-cue stripping, and transcript imputation.
2. **Vector Space & Mathematical Invariants**: TF-IDF vocabulary sizing (`8,000` content soup / transcript terms), L2-normalized dense embeddings (`256` dimensions), absence of `NaN` / `Inf`, cosine similarity bounds `[0, 1]`, symmetry, self-exclusion, and strictly non-increasing score ranking.
3. **Model Behavior, Edge Cases & Ranking Metrics**: Cold-start unseen users, invalid/negative `talk_id`s, empty titles, extreme `top_n` limits, Watch-Next `Precision@K` / `Recall@K` / `MAP@K` / `NDCG@K`, collaborative `RMSE` / `MAE`, hybrid blending (`alpha * sim + (1 - alpha) * cf_norm`), and live catalog deduplication.
4. **Application Flows, Auth & Live UI**: Password hashing (`SHA-256`), account registration/login/reset tokens, FastAPI endpoints (`TestClient`), single-click Settings sync (`Theme` and `Talks per Page`), Dark Theater contrast, dialog ratings, and cloud standalone fallbacks.

### 1.2 Why Does Each Test Category Exist?
- **Why test preprocessing and schemas?** Dirty stage cues (`(Laughter)`, `[Applause]`), mojibake characters, or missing transcripts silently degrade cosine similarity and search relevance across thousands of talks.
- **Why test mathematical invariants separately from end-to-end rankings?** Checking bounds (`[0, 1]`), self-exclusion, and sparsity catches subtle `TruncatedSVD` or normalization bugs immediately, even before evaluating held-out users.
- **Why combine automated unit tests with live browser QA?** Python unit tests cannot catch React DOM state resets, hidden widget focus trapping inside modals (`st.dialog`), low-contrast CSS rules in Dark Theater, or truncated top-navigation buttons at `1280x800`.

### 1.3 Who Conducts and Relies on These Tests?
- **Developers / ML Engineers**: Run unit, vectorization, edge-case, and offline benchmark checks whenever cleaning rules, matrix factorization parameters, or search weights change.
- **UI / QA Testers**: Verify interactive browser journeys (authentication, filtering, ratings, Plotly legibility, theme switching) across desktop viewports.
- **End Users & Deployers**: Rely on passing verification as a gate before publishing updates to GitHub, Streamlit Community Cloud, or Docker containers.

### 1.4 When Are Tests Executed?
- **Post-Data / Model Training**: Offline accuracy benchmarks (`src/evaluation_metrics.py`) run immediately after `src/run_pipeline.py` rebuilds embeddings and `ui_catalog.pkl`.
- **On Every Code Edit**: Targeted `py_compile` checks and the full `pytest` suite run after code modifications (without skipping or relaxing assertions).
- **Pre-Release / Pre-Deployment**: Live server browser checks confirm zero HTTP `>= 400` responses, zero UI exceptions, and clean Git working state before committing and pushing.

### 1.5 Where Do Tests Execute?
- **Automated Test Suite (`tests/`)**: Runs headless in any Python environment via `pytest -p no:cacheprovider`. Authentication and live-sync tests isolate disk writes using `pytest`'s `tmp_path` and `monkeypatch` fixtures so real account files (`data/processed/user_accounts.json`) and catalog CSVs stay untouched.
- **API Integration Tests (`tests/test_api.py`, `tests/test_firebase_auth.py`)**: Execute in-process against FastAPI using `TestClient` without binding external network ports.
- **Live End-to-End UI Verification**: Runs in Chromium against both the unified local server (`http://localhost:8501/`) and the live cloud deployment (`https://talkwise-ted-recommender.streamlit.app/`) and verifies console/network cleanliness.

### Pre-Demo Functional Checklist Mapping
1. **Dataset Loading & Preprocessing:** `tests/test_dataset.py`, `tests/test_preprocessing.py` (17 tests)
2. **Feature Engineering & Vectorization:** `tests/test_vectorization.py` (8 tests)
3. **TF-IDF & Recommendation Engine:** `tests/test_recommendation.py` (9 tests)
4. **Cosine Similarity & Recommendation Ranking:** `tests/test_similarity.py`, `tests/test_evaluation.py` (9 tests)
5. **Streamlit Application & Recommendation Output:** `tests/test_streamlit.py`, `tests/test_api.py`, `tests/test_firebase_auth.py`, `tests/test_live_sync.py`, `tests/test_edge_cases.py`, `tests/test_recommendation_system.py` (62 tests) + live cloud QA.

### 1.6 Which Methodologies, Assertions & Metrics Are Applied?
- **Equivalence Partitioning & Boundary Value Analysis**: Invalid IDs (`-1`, `999999`), empty strings, `top_n=0`, `top_n=1000`, short passwords (`< 6` chars), and unmatched search queries.
- **Offline Ranking & Error Metrics**:
  - *Rating Accuracy*: Root Mean Squared Error (`RMSE`) and Mean Absolute Error (`MAE`) on held-out 20% interactions.
  - *Top-K Relevance*: `Precision@K`, `Recall@K`, `MAP@K`, and `NDCG@K` at `K ∈ {5, 10, 15, 20}` plus ground-truth Watch-Next retrieval (`K = 10`).
- **Regression Locking**: Previously resolved production bugs (dialog widget crash, speaker-filter bypass during active search, Settings two-click desync, Dark Theater contrast) are locked in via unit tests and explicit browser replay checks.

---

## 2. Automated Test Coverage Matrix

Latest full-suite verification result: **`105 passed`** across `12` files (`1` upstream scikit-learn `RuntimeWarning` on synthetic dummy data in `test_14_hybrid_recommender_blended_score`), exit code `0`.

| Test File | Scope Verified | Tests | Passed | Status |
| :--- | :--- | :---: | :---: | :---: |
| `tests/test_dataset.py` | 7,886-talk catalog dimensions, schema, unique sequential IDs, interaction bounds | 8 | 8 | PASS |
| `tests/test_preprocessing.py` | Cue removal, URL stripping, stop words, transcript imputation, content soup | 9 | 9 | PASS |
| `tests/test_vectorization.py` | 8,000-feature TF-IDF & 256-dim LSA matrices, sparsity, NaN/Inf absence | 8 | 8 | PASS |
| `tests/test_recommendation.py` | Content, Bias-SVD CF, Hybrid blending formula, self-exclusion, topic coherence | 9 | 9 | PASS |
| `tests/test_similarity.py` | Cosine bounds `[0, 1]`, symmetry, identity, monotonic descending ranking | 5 | 5 | PASS |
| `tests/test_edge_cases.py` | Negative/missing IDs, empty titles, cold-start unseen users, extreme `top_n` | 7 | 7 | PASS |
| `tests/test_evaluation.py` | `Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K` reference calculations | 4 | 4 | PASS |
| `tests/test_firebase_auth.py` | Token checks, OAuth exchange endpoints, local password reset lifecycle | 9 | 9 | PASS |
| `tests/test_live_sync.py` | Live catalog deduplication/append, profile scoring, duration filter, settings persistence | 7 | 7 | PASS |
| `tests/test_api.py` | FastAPI health, pagination, recommendation endpoints, 404 handling, metrics | 10 | 10 | PASS |
| `tests/test_streamlit.py` | Registration, SHA-256 password hashing, favorites, semantic search, sorting | 8 | 8 | PASS |
| `tests/test_recommendation_system.py` | End-to-end regression suite covering corpus, models, quote search & auth | 21 | 21 | PASS |
| **Total** | **Full System Verification** | **105** | **105** | **PASS** |

---

## 3. Offline Model Accuracy & Qualitative Checks

Evaluated across **467 held-out test users** (`22,059` interactions) and **300 Watch-Next seed talks**:

- **Rating Prediction (`CollaborativeFilteringRecommender`)**: `CF_Test_RMSE = 0.5729`, `CF_Test_MAE = 0.4621`
- **Watch-Next Retrieval (`ContentBasedRecommender`)**: `Precision@10 = 0.4710`, `Recall@10 = 0.9394`
- **Hybrid User Ranking (`HybridRecommender`)**: `Precision@10 = 0.0218`, `Recall@10 = 0.0307`, `MAP@10 = 0.0185`, `NDCG@10 = 0.0443`
- **Qualitative Spot Checks**:
  - Talk `1001` (*"Do schools kill creativity?"* — Ken Robinson) retrieves *"Bring on the learning revolution!"*, *"Changing education paradigms"*, and *"How to escape education's death valley"*.
  - Verbatim quote `"If you are not prepared to be wrong you will never come up with anything original"` resolves to Talk `1001` at rank 1.

---

## 4. Production Defects Identified & Resolved

| Defect Observed | Component | Resolution Verified |
| :--- | :--- | :--- |
| Rating widget inside talk dialog raised React `ElementNode` error | `src/app.py` | Replaced `st.feedback("stars")` inside modal with crash-free `st.radio` rating controls persisted via `auth_manager.set_user_rating`. |
| Speaker filter ignored while semantic search text was active | `src/app.py` | Enforced `speaker_filter` in `_cached_browse_catalog` search branch and cleared query state on `"All by <Speaker>"`. |
| Settings (`Theme`, `Talks per Page`) reverted or needed a second click | `src/app.py` | Added instant `on_change` handlers, quick top-nav `🌙`/`☀️` toggle, and `settings_widget_ver` remount synchronization across pages. |
| Dark Theater had low contrast on inactive tabs, captions, `?` help icon & pills | `src/app.py` | Styled `[role="tab"]`, `[data-baseweb="tab"]`, `stCaptionContainer`, `stTooltipIcon`, active pill selectors, and `Plotly` (`theme=None`). |
| Top-navigation buttons truncated at `1280x800` | `src/app.py` | Rebalanced header column weights (`[1.3, 3.0, 2.9]`) and switched nav actions to single-pass `on_click` callbacks (`_nav_browse_cb`, `_nav_foryou_cb`, etc.). |
| Developer demo sign-in shortcut & password reset token exposure | `src/app.py` | Removed `Demo Sign In (Ayush)` & autofill; replaced token pre-fill with email-verified Firebase reset flow (`firebase_send_password_reset_email`). |
| Google OAuth hidden on single-URL Streamlit Cloud deployments | `src/app.py`, `src/static/google_signin.html` | Enabled Streamlit static serving (`enableStaticServing = true`) so `src/static/google_signin.html` (`/app/static/google_signin.html`) runs Firebase Google OAuth on the top-level HTTPS origin and redirects `?fb_id_token=` to `verify_firebase_id_token`. |
| User session state leaked across Logout; Browse `Duration` visually reset | `src/app.py` | Added `reset_session_for_logout()`, cleaned `apply_authenticated_user()`, and synchronized `Browse` widget keys on page return. |
| Dark Mode `Info` dialog white backdrop & React `ElementNode` modal crash | `src/app.py` | Overrode `:root` theme variables plus `[role="dialog"]` / `[aria-modal="true"]` CSS; removed `st.toast()` calls inside dialog button callbacks (`show_toast=False`) and added `stCode` light-mode contrast rules. |
| Search capped at 80 matches with technical status text | `src/search_engine.py`, `src/app.py` | Replaced weak `> 0.04` cap with lexical/semantic relevance filtering (`lex >= 0.08`, phrase hits, or adaptive cutoff up to 500) and plain-language search count text. |

---

## 5. Reproducing Verification Locally

```powershell
cd C:\Drivers\personalized-ted-talks-recommender
python -B -m pytest tests/ -p no:cacheprovider -v
```
