# Testing & Quality Assurance Report

**Project:** Personalized TED Talks Recommendation System (TalkWise)  
**Author:** Ayush Gupta  
**Branch:** `student/Ayush29-svg`  
**Framework:** `pytest`  
**Total Automated Tests:** **105 tests across 12 test files**  
**Status:** **105 Passed, 0 Failed**

---

## 1. Test Coverage Matrix

| Module | Scope Verified | Tests | Passed | Status |
| :--- | :--- | :---: | :---: | :---: |
| `tests/test_dataset.py` | 7,886-talk catalog dimensions, schema, unique sequential IDs, interaction bounds | 8 | 8 | PASS |
| `tests/test_preprocessing.py` | Cue removal, URL stripping, stop words, transcript imputation, content soup | 9 | 9 | PASS |
| `tests/test_vectorization.py` | 8,000-feature TF-IDF & 256-dim LSA matrices, sparsity, NaN/Inf absence | 8 | 8 | PASS |
| `tests/test_recommendation.py` | Content, Bias-SVD CF, Hybrid blending formula, self-exclusion, topic coherence | 9 | 9 | PASS |
| `tests/test_similarity.py` | Cosine bounds `[0, 1]`, symmetry, identity, monotonic descending ranking | 5 | 5 | PASS |
| `tests/test_edge_cases.py` | Negative/missing talk IDs, empty titles, unseen cold-start users, extreme top-N | 7 | 7 | PASS |
| `tests/test_evaluation.py` | Precision@K, Recall@K, MAP@K, NDCG@K ranking metric calculations | 4 | 4 | PASS |
| `tests/test_firebase_auth.py` | Firebase ID token checks, OAuth exchange endpoints, password reset lifecycle | 9 | 9 | PASS |
| `tests/test_live_sync.py` | Live catalog deduplication/append, profile scoring, duration cap, settings persistence | 7 | 7 | PASS |
| `tests/test_api.py` | FastAPI health, talk pagination, recommendation & metrics endpoints | 10 | 10 | PASS |
| `tests/test_streamlit.py` | User registration, SHA-256 salted hashing, favorites, semantic search, sorting | 8 | 8 | PASS |
| `tests/test_recommendation_system.py` | End-to-end pipeline, quote search, auth & recommendation regression suite | 21 | 21 | PASS |
| **Total** | **Full System Verification** | **105** | **105** | **PASS** |

---

## 2. Offline Accuracy & Qualitative Verification

- **Rating Prediction (`CollaborativeFilteringRecommender`)**: Test RMSE `0.5729`, Test MAE `0.4621` on an 80/20 split across 22,059 interactions.
- **Watch-Next Retrieval (`ContentBasedRecommender`)**: Precision@10 `0.4710`, Recall@10 `0.9394` evaluated across 300 ground-truth seed talks.
- **User Personalization (`HybridRecommender`)**: Precision@10 `0.0218`, Recall@10 `0.0307`, MAP@10 `0.0185`, NDCG@10 `0.0443` across 467 held-out test users.
- **Sample Qualitative Queries**:
  - Talk `1001` (*"Do schools kill creativity?"* — Ken Robinson) retrieves *"Bring on the learning revolution!"*, *"Changing education paradigms"*, and *"How to escape education's death valley"*.
  - Verbatim quote `"If you are not prepared to be wrong you will never come up with anything original"` resolves directly to Talk `1001` at rank 1.

---

## 3. Production Bug Fixes Verified

| Issue Found | Location | Resolution |
| :--- | :--- | :--- |
| React `ElementNode` crash inside talk modal rating widget | `src/app.py` | Replaced `st.feedback("stars")` in dialog with `st.radio` rating callback saved cleanly via `auth_manager.set_user_rating`. |
| Speaker filter ignored while search query active | `src/app.py` | Enforced `speaker_filter` in `_cached_browse_catalog` search branch and cleared search text on `"All by <Speaker>"`. |
| Settings (`theme`, `cards_per_page`) required second click | `src/app.py` | Wired instant `on_change` callbacks (`on_setting_theme_change`, `on_setting_pagesize_change`, quick top-bar toggle). |
| Dark Theater contrast issues on tabs, secondary buttons & Plotly charts | `src/app.py` | Scoped markdown colors cleanly, styled `stBaseButton-secondary`, tabs & widget labels, and passed `theme=None` with explicit layout colors to Plotly. |
| Full CSV reload & double-reruns slowing down Browse/Filter | `src/app.py` | Added compact binary cache `ui_catalog.pkl`, pre-sorted DataFrames, vectorized `predict_batch`, and single-pass widget callbacks. |

---

## 4. Reproducing Tests Locally

```powershell
cd C:\Drivers\personalized-ted-talks-recommender
python -B -m pytest tests/ -p no:cacheprovider -v
```
