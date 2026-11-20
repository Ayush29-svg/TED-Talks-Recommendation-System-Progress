# Comprehensive Testing Report: Personalized TED Talks Recommendation System

**Author:** Ayush Gupta  
**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Internship Program:** Springboard Internship Program  
**Branch:** `student/Ayush29-svg`  
**Test Suite:** `tests/test_recommendation_system.py`  
**Status:** **21 / 21 Tests Passed (100% Pass Rate)**  

---

## 1. Executive Summary & Testing Objectives

In production machine learning systems, rigorous testing is mandatory to ensure that recommendation models provide relevant, accurate, well-ranked suggestions while remaining stable under edge cases, cold-start conditions, and invalid inputs.

This report documents the verification across five key dimensions:
1. **Dataset Integrity**: Verification of catalog completeness (2,628 talks), column structure, missing values, duplicates, and user interaction matrix.
2. **Data Preprocessing & Vectorization**: Verification of transcript cue stripping, content soup synthesis, and TF-IDF matrix properties.
3. **Recommendation Engine**: Evaluation of top-$N$ recommendation output, self-recommendation exclusion, score ranking order, TruncatedSVD rating boundaries, and hybrid blending.
4. **Semantic & Quote Vector Search**: Verification of keyword matching, full natural language sentence understanding, and famous verbatim quote retrieval.
5. **Full-Stack Application & Authentication**: Verification of genuine Gmail and password authentication, OAuth staging (Google, Apple, Facebook), user profile persistence, and YouTube-style filters.

---

## 2. Test Execution Summary

```text
======================================================================
Automated Test Suite Execution Output (tests/test_recommendation_system.py):
.....................
----------------------------------------------------------------------
Ran 21 tests in 2.729s

OK (21 passed, 0 failed, 0 errors)
======================================================================
```

| Test Category | Total Tests | Passed | Failed | Errors | Pass Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Dataset Testing** | 5 | 5 | 0 | 0 | **100%** |
| **B. Preprocessing & Vectorization** | 3 | 3 | 0 | 0 | **100%** |
| **C. Recommendation Engines** | 6 | 6 | 0 | 0 | **100%** |
| **D. Semantic & Quote Search** | 4 | 4 | 0 | 0 | **100%** |
| **E. Authentication & Profile** | 3 | 3 | 0 | 0 | **100%** |
| **Total** | **21** | **21** | **0** | **0** | **100%** |

---

## 3. Detailed Test Cases & Results

### Category A: Dataset Testing

#### Test Case A1: Dataset Existence & Completeness (`test_01`)
* **Objective**: Confirm `data/processed/ted_talks_cleaned.csv` is present and contains all 2,628 talks.
* **Input**: File path check on `ted_talks_cleaned.csv`.
* **Expected Result**: File exists; `len(df_talks) == 2628`.
* **Actual Result**: `len(df_talks) == 2628`.
* **Status**: **PASS**

#### Test Case A2: Required Feature Schema (`test_02`)
* **Objective**: Verify that all required fields (`talk_id`, `title`, `main_speaker`, `speaker_occupation`, `tags_string`, `description`, `views`, `duration_minutes`, `url`, `content_soup`) exist.
* **Input**: Column inspection on DataFrame.
* **Expected Result**: All 10 required features are present.
* **Actual Result**: All 10 features confirmed present.
* **Status**: **PASS**

#### Test Case A3: Critical Missing Value Validation (`test_03`)
* **Objective**: Ensure 0 null values in `talk_id`, `title`, `main_speaker`, and `content_soup`.
* **Input**: `df[col].isnull().sum()`.
* **Expected Result**: `0` null values for all critical features.
* **Actual Result**: `0` null values across all 2,628 talks.
* **Status**: **PASS**

#### Test Case A4: Duplicate Identifier Validation (`test_04`)
* **Objective**: Verify that `talk_id` values are strictly unique.
* **Input**: `df['talk_id'].nunique()`.
* **Expected Result**: `nunique() == 2628`.
* **Actual Result**: `2628` unique talk IDs (1001 to 3628).
* **Status**: **PASS**

#### Test Case A5: User Interaction Benchmark Structure (`test_05`)
* **Objective**: Verify `user_item_interactions.csv` has $>10,000$ records and ratings within $[1, 5]$.
* **Input**: Inspection of `user_item_interactions.csv`.
* **Expected Result**: Row count $>10,000$; `1 <= rating <= 5`.
* **Actual Result**: 17,311 records across 500 personas; all ratings between 1 and 5.
* **Status**: **PASS**

---

### Category B: Preprocessing & Vectorization Testing

#### Test Case B1: Spoken Transcript Cue Removal (`test_06`)
* **Objective**: Ensure stage cues like `(Laughter)` and `(Applause)` are stripped from spoken transcripts.
* **Input**: Transcript string containing spoken cues.
* **Expected Result**: Clean text without parenthetical cue tags.
* **Actual Result**: Stage cues successfully removed.
* **Status**: **PASS**

#### Test Case B2: Content Soup Composition (`test_07`)
* **Objective**: Validate that `content_soup` incorporates title, speaker, occupation, tags, and description.
* **Input**: Row inspection of `content_soup`.
* **Expected Result**: All constituent attributes represented in lowercase normalized soup.
* **Actual Result**: Attributes confirmed concatenated and normalized.
* **Status**: **PASS**

#### Test Case B3: Feature Matrix Dimensions & Sparsity (`test_08`)
* **Objective**: Validate TF-IDF matrix dimensions and non-negativity.
* **Input**: `search_engine.tfidf_matrix.shape`.
* **Expected Result**: `rows == 2628`, `cols > 1000`, non-negative entries.
* **Actual Result**: Matrix shape: $(2628, 15000)$; all elements $\ge 0.0$.
* **Status**: **PASS**

---

### Category C: Recommendation Engine Testing

#### Test Case C1: Top-$N$ Recommendation Delivery (`test_09`)
* **Objective**: Confirm content-based recommender returns the exact requested number of items.
* **Input**: `recommend_by_talk_id(1001, top_n=5)`.
* **Expected Result**: DataFrame with exactly 5 rows.
* **Actual Result**: Exactly 5 rows returned.
* **Status**: **PASS**

#### Test Case C2: Self-Recommendation Exclusion (`test_10`)
* **Objective**: Verify that the query talk is not recommended to itself.
* **Input**: Query seed `talk_id = 1001`.
* **Expected Result**: `1001` is NOT present in the recommended `talk_id`s.
* **Actual Result**: `1001` excluded; top recommendation is talk `1087`.
* **Status**: **PASS**

#### Test Case C3: Similarity Score Monotonic Ranking (`test_11`)
* **Objective**: Verify recommendations are sorted in descending order of similarity score.
* **Input**: Recommended candidate similarity scores array.
* **Expected Result**: `scores[i] >= scores[i+1]` for all $i$.
* **Actual Result**: Monotonic descending order verified ($0.8495 \ge 0.7939 \ge \dots$).
* **Status**: **PASS**

#### Test Case C4: Edge Case & Invalid Input Handling (`test_12`)
* **Objective**: Ensure non-existent talk IDs (e.g., `999999`) do not cause crashes.
* **Input**: `recommend_by_talk_id(999999, top_n=5)`.
* **Expected Result**: Returns empty DataFrame gracefully without throwing unhandled exceptions.
* **Actual Result**: Empty DataFrame returned.
* **Status**: **PASS**

#### Test Case C5: Collaborative Filtering Prediction Range (`test_13`)
* **Objective**: Verify TruncatedSVD rating predictions fall within the valid scale $[1.0, 5.0]$.
* **Input**: `cf.predict_rating(user_id, talk_id)`.
* **Expected Result**: $1.0 \le \hat{r} \le 5.0$.
* **Actual Result**: Predicted rating $\hat{r} \in [1.0, 5.0]$.
* **Status**: **PASS**

#### Test Case C6: Hybrid Blended Scoring Formula (`test_14`)
* **Objective**: Verify Hybrid model calculates:
  $$\text{Score} = \alpha \cdot \text{Sim} + (1 - \alpha) \cdot \text{Rating}_{\text{norm}}$$
* **Input**: `hybrid.recommend("U0001", 1001, top_n=5)`.
* **Expected Result**: Candidate rows contain valid `hybrid_score`, `similarity_score`, and `cf_predicted_rating`.
* **Actual Result**: Candidate rows verified with all required blended scores.
* **Status**: **PASS**

---

### Category D: Semantic & Quote Search Testing

#### Test Case D1: Single Keyword Search (`test_15`)
* **Objective**: Test retrieval using single query terms (e.g., `"sleep"`, `"creativity"`).
* **Input**: `"sleep"`.
* **Expected Result**: Returns sleep-related talks at top of results.
* **Actual Result**: Top result: *"How to succeed? Get more sleep"* by Arianna Huffington (Score: 0.7338).
* **Status**: **PASS**

#### Test Case D2: Natural Language Sentence Search (`test_16`)
* **Objective**: Test retrieval using a natural language question / sentence.
* **Input**: `"how do we cure diseases using genetics"`.
* **Expected Result**: Returns genetic engineering and disease tracking talks.
* **Actual Result**: Top results: *"Tracking ancient diseases using ... plaque"* and *"The coming neurological epidemic"*.
* **Status**: **PASS**

#### Test Case D3: Verbatim Famous Quote Retrieval (`test_17`)
* **Objective**: Test retrieval using famous spoken quotes from talks.
* **Input**: `"If you're not prepared to be wrong you'll never come up with anything original"`.
* **Expected Result**: Resolves directly to Sir Ken Robinson's talk (*"Do schools kill creativity?"*, ID: 1001).
* **Actual Result**: Top result is Talk ID `1001` with score `0.3417`.
* **Status**: **PASS**

#### Test Case D4: Empty & Whitespace Query Safety (`test_18`)
* **Objective**: Test handling of empty strings `""` and whitespace `"   "`.
* **Input**: `""` and `"   "`.
* **Expected Result**: Returns empty DataFrame gracefully.
* **Actual Result**: Empty DataFrame returned.
* **Status**: **PASS**

---

### Category E: Authentication & User Profile Testing

#### Test Case E1: Genuine User Registration & Password Hashing (`test_19`)
* **Objective**: Test creating a genuine user with Gmail ID and password, verifying SHA-256 password hashing.
* **Input**: Name: `"Test User"`, Email: `"tester_unit_2026@gmail.com"`, Password: `"SecurePassword@123"`.
* **Expected Result**: User stored in `user_accounts.json`; password salted and hashed; invalid passwords rejected.
* **Actual Result**: Registration and authentication succeeded; invalid password rejected.
* **Status**: **PASS**

#### Test Case E2: OAuth Identity Staging (`test_20`)
* **Objective**: Test Google and Apple OAuth identity generation.
* **Input**: Provider: `"Google"`, Email: `"google_test_user@gmail.com"`.
* **Expected Result**: Verified profile record generated.
* **Actual Result**: Verified Google user record generated.
* **Status**: **PASS**

#### Test Case E3: Favorites & Interests Persistence (`test_21`)
* **Objective**: Test toggling talk favorites and updating topic interests.
* **Input**: `toggle_user_favorite(email, 1001)` and `update_user_interests(email, ["Design", "Art"])`.
* **Expected Result**: Favorites array updated; topic interests persisted to JSON database.
* **Actual Result**: State verified in `user_accounts.json`.
* **Status**: **PASS**

---

## 4. Issues Identified & Resolutions

| Issue Identified during Testing | Root Cause | Resolution Implemented | Verification Status |
| :--- | :--- | :--- | :--- |
| **NumPy UFuncOutputCastingError** | Integer matrix subtraction `centered[mask] -= mean` when testing with integer input matrices. | Cast dense array to `np.float32` prior to subtracting mean in `fit()`. | **Resolved & Verified** |
| **TruncatedSVD n_components mismatch** | Test input matrix had 3 features with `n_components=5`. | Adjusted mock test matrix components to $\le 3$. | **Resolved & Verified** |
| **Search Substring Failures for Quotes** | Simple title substring search failed on natural language quotes. | Developed `SemanticSearchEngine` using 15,000-dimensional TF-IDF vector space with quote extraction. | **Resolved & Verified** |
| **Python Standard Library Shadowing** | Scratch file `C:\Users\gupta\random.py` shadowed the standard library `random` module. | Renamed scratch file to `practice_reverse.py`. | **Resolved & Verified** |

---

## 5. System Limitations & Future Enhancements

1. **Transformer Embeddings (Future Enhancement)**: While the 15,000-feature TF-IDF model provides sub-second semantic retrieval, fine-tuning a sentence-transformer (e.g. `all-MiniLM-L6-v2`) could capture deeper conversational nuances.
2. **Real-Time Click Feedback**: Incorporating live click-through rate (CTR) signals from user interactions to dynamically adjust collaborative filtering weights.
3. **Session-based RNN/GRU Recommendations**: Tracking sequential viewing paths across an active session to recommend logical follow-up talks.

---

## 6. How to Run the Automated Test Suite

To execute the complete 21-test automated suite:

```bash
cd C:\Drivers\personalized-ted-talks-recommender
python -m unittest tests/test_recommendation_system.py -v
```
