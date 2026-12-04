# TalkWise — Final Presentation, Live Demo & SME Q&A Guide

**Program:** Infosys Springboard Internship 7.0 (Batch-04)  
**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Format:** **15 Minutes Strict** (5 min PPT + 5 min Live Demo + 5 min Technical Q&A)

---

## Part 1: 5-Minute PPT Outline (Slide-by-Slide)

Keep the deck to **6–7 visual slides** (about 45 seconds per slide) so there is zero rush before the live demo.

### Suggested 5–6 Member Team Allocation (For Group Presentation)
If your 5–6 selected presenters split ownership by module, every teammate can explain one clear layer cleanly:
1. **Member 1 (Problem, Dataset & Preprocessing):** Slides 1–2 (`data_collection.py`, `data_preprocessing.py`, `ted_talks_cleaned.csv`, `7,886` talks).
2. **Member 2 (Feature Engineering & Vectorization):** Slide 3 (`feature_engineering.py`, 8,000-term TF-IDF, 256-dim LSA, Watch-Next graph).
3. **Member 3 (Recommendation & Search Engines):** Slide 4 (`recommendation_engine.py`, `search_engine.py`, Bias-SVD `k=40`, Hybrid `alpha`).
4. **Member 4 (Evaluation Metrics & Testing):** Slide 5 (`evaluation_metrics.py`, `tests/`, `105/105` passing tests, `RMSE: 0.5729`, `Recall@10: 93.9%`).
5. **Member 5 / Lead (Live App Demo, UI/Auth & Cloud Deployment):** Live Demo + Closing (`src/app.py`, `auth_manager.py`, Light/Dark modes, `https://talkwise-ted-recommender.streamlit.app/`).

### Slide Deck Structure
- **Slide 1 — Title & Team Overview:** TalkWise: Personalized TED Talks Recommendation System; Batch-04 team names & branch (`student/Ayush29-svg`), MIT License.
- **Slide 2 — Problem Statement & Data Pipeline:** Why generic popularity/keyword search falls short; `7,886` cleaned TED/TEDx talks, spoken-cue removal, transcript imputation, weighted `content_soup`, and `22,059` ratings across `500` users.
- **Slide 3 — Architecture & Feature Engineering:** End-to-end flow diagram (`Catalog → NLP Cleaning → Sparse TF-IDF + 256-dim LSA + Watch-Next Graph → Hybrid Engine & Search → Single-URL Streamlit App`).
- **Slide 4 — Algorithms & Hybrid Scoring Formula:** Side-by-side breakdown of Content-Based (`0.55 TF-IDF + 0.45 LSA + speaker/Watch-Next boosts`), Collaborative Filtering (`reg=5.0` Bias + `TruncatedSVD k=40`), and Hybrid blending ($\alpha \cdot \text{Sim} + (1 - \alpha) \cdot \hat{r}_{\text{norm}}$).
- **Slide 5 — Quantitative Evaluation & Testing:** Include charts from `evaluation_reports/` (`precision_recall_comparison.png`, `ndcg_map_comparison.png`) + `CF Test RMSE: 0.5729`, `MAE: 0.4621`, `Watch-Next Recall@10: 93.9%`, `105/105` pytest pass.
- **Slide 6 — Key Engineering Takeaways & Deployment:** Fast startup (`ui_catalog.pkl`), vectorized batch CF (`predict_batch`), live taste updates, standalone cloud deployment (`https://talkwise-ted-recommender.streamlit.app/`), and `Dockerfile`.

---

## Part 2: 5-Minute Live Demo Runbook

Open **https://talkwise-ted-recommender.streamlit.app/** beforehand in a clean browser tab (keep `http://localhost:8501` running locally via `start_app.bat` as an instant offline backup in case of Wi-Fi drops!).

| Time | Action on Screen | What to Say |
| :--- | :--- | :--- |
| **0:00 – 0:45** | Show **Sign In** page -> click **👀 Explore Catalog as Guest** (or sign into an existing account) | *"Users can sign in with Email/Password, create an account tuned via Topic Interests onboarding, or explore immediately as a Guest across 7,886 talks."* |
| **0:45 – 1:45** | On **Browse**: click **`quantum computing`** or type **`"ai"`**, then clear and click quote button **`💬 'Prepared to be wrong'`** | *"Notice `"quantum computing"` retrieves 27 focused talks while `"ai"` finds 500; verbatim quotes match Talk 1001 (*Do schools kill creativity?*) at the top via dual lexical + semantic search."* |
| **1:45 – 2:35** | Filter `Duration = Short (< 10 min)`, pick any card → click **`Info`** → show summary, tabs (`Community Reactions` chart & `Watch Player`), rate **`5 ★`**, click **`Mark Watched`** & close | *"Opening any card shows reaction charts, inline playback, and live 1–5★ rating & watched toggles that immediately retune recommendations."* |
| **2:35 – 3:55** | Switch to **`✨ For You`**: cycle **`Tailored For You`** → **`Similar to a Selected Talk`** → **`Mood & Goal AI`** → **`🕸️ 2D Semantic Map`** | *"Tailored For You computes an online profile vector from your interests, saves, and ratings; Mood AI turns plain-English goals into picks; and the 2D Map projects LSA neighbors via PCA."* |
| **3:55 – 4:40** | Click **`🌙`** top-nav toggle (Dark Theater) → open **Profile** (`Learning DNA` + **`⚙️ Settings`**: show `Talks per Page` & `Hybrid Weight α` slider) → toggle **`☀️`** back | *"Every setting applies in one click and persists cleanly, backed by Light Editorial and Dark Theater themes."* |
| **4:40 – 5:00** | Click **`ℹ️ About`** → **`🧠 ML Pipeline & Benchmarks`** | *"All offline evaluation numbers and live catalog graphs are bundled directly inside the app."* |

---

## Part 3: 5-Minute Infosys SME Technical Q&A Prep

1. **Q: Why did you choose a Hybrid Recommender instead of pure Collaborative Filtering or pure Content-Based?**  
   *A:* Pure Collaborative Filtering cannot score brand-new talks with zero ratings (item cold-start), while pure Content-Based gets stuck recommending only visually similar tags without community validation. Blending content similarity (`TF-IDF + LSA + Watch-Next`) with bias-adjusted `TruncatedSVD` predicted ratings solves cold-start while preserving personalization, and lets users adjust the blend live via $\alpha$.

2. **Q: Why combine TF-IDF with TruncatedSVD (LSA)? Doesn't TF-IDF already represent text?**  
   *A:* TF-IDF matches exact tokens cleanly (important for rare terms, speakers, and quotes), but treats synonyms like *"creativity"* and *"innovation"* as orthogonal. Projecting the 8,000-term sparse matrix into 256 L2-normalized latent semantic dimensions via `TruncatedSVD` captures conceptual overlap (`0.55 * TF-IDF + 0.45 * LSA`).

3. **Q: Explain Cosine Similarity and why vectors are L2-normalized.**  
   *A:* Cosine similarity measures the angle between two document vectors ($\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}$) rather than raw document length, preventing longer transcripts from unfairly dominating shorter talks. When vectors are L2-normalized ($\|\mathbf{a}\|=1$), cosine similarity simplifies to a fast dot product (`matrix @ vector.T`).

4. **Q: How does your Collaborative Filtering model work mathematically?**  
   *A:* Instead of feeding raw 1–5 ratings straight into SVD (which gets skewed by generous users or universally popular talks), it first estimates the global mean $\mu$ and L2-regularized user/item biases ($b_u, b_i$ with `reg = 5.0`), then applies `TruncatedSVD(n_components=40)` only on the residual matrix $\hat{r}_{u,i} = \mu + b_u + b_i + \text{SVD}_{\text{residual}}$, clipped to $[1, 5]$.

5. **Q: How are unseen / cold-start users and newly added talks handled?**  
   *A:* Unseen users start from their chosen `user_interests` centroid in `ContentBasedRecommender.recommend_for_profile()`, dynamically shifting as they save/rate talks; collaborative predictions fall back gracefully to item baseline ($\mu + b_i$). Newly synced talks are encoded on the fly (`add_live_talks` / `add_talks`).

6. **Q: Which ranking metrics did you measure and why so many?**  
   *A:* We used `RMSE` (`0.5729`) & `MAE` (`0.4621`) to check rating prediction error, `Precision@10` (`0.4710`) & `Recall@10` (`0.9394`) against real TED Watch-Next links, and `Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K` ($K \in \{5, 10, 15, 20\}$) across 467 held-out test users so both rank order (`NDCG`) and relevance coverage (`Recall`) are verified.

7. **Q: Why is `Hybrid Precision@10` (`0.0218`) lower than `Watch-Next Precision@10` (`0.4710`)?**  
   *A:* Sparse implicit user test sets hold out only a handful of rated talks per user out of 7,886 items, creating a strict lower bound on Top-10 hit rate, whereas `Watch-Next` directly checks whether curated official related talks appear in the top 10 (`93.9%` Recall@10!).

8. **Q: How did you make the Streamlit UI fast on a 7,886-talk dataset?**  
   *A:* Built a compact binary catalog cache (`ui_catalog.pkl`, `7.27 MB` vs `32.86 MB` CSV), pre-sorted `BASE_SORTED_FRAMES` once at startup under `@st.cache_resource`, cached search/profile lookups (`@st.cache_data`), and replaced per-row loops with vectorized `cf_model.predict_batch()`.

9. **Q: How do you test the whole application cleanly without corrupting user data?**  
   *A:* Our `pytest` suite (`105` tests across `12` files) uses `tmp_path` + `monkeypatch` fixtures in auth and live-sync tests to isolate JSON/CSV mutations, uses FastAPI `TestClient` for API checks, and verifies boundaries, cosine invariants, and live browser journeys.

10. **Q: What happens if cloud package versions differ from local pickle files?**  
    *A:* `load_assets()` in `src/app.py` wraps binary unpickling cleanly and falls back automatically to parsing `ted_talks_cleaned.csv`, `load_search_engine()`, or rebuilding vectorizers/models in-process so the app boots anywhere.
