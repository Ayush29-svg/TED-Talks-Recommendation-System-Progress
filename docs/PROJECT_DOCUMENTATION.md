# Personalized TED Talks Recommendation System
## Comprehensive Project Documentation & Technical Presentation

**Author:** Ayush Gupta  
**Project:** Personalized TED Talks Recommendation System Using Machine Learning  
**Internship Program:** Springboard Internship Program  
**Repository Branch:** `student/Ayush29-svg`

---

## 1. Executive Summary

The **Personalized TED Talks Recommendation System** addresses the challenge of content discovery across an expansive, diverse digital archive comprising over 2,600 TED Talks. Users seeking inspiration, technical insights, or educational material often struggle to identify talks aligned with their nuanced interests. 

This project delivers a multi-stage machine learning system that:
1. **Analyzes and normalizes** talk transcripts, speaker professions, community voting sentiments, and topic tags.
2. **Generates compact vector representations** using multi-field TF-IDF feature pipelines and sparse interaction matrices.
3. **Implements three distinct recommendation strategies**:
   - Content-Based Filtering (Cosine Similarity over 5,000-dimensional Content Soup)
   - Collaborative Filtering (TruncatedSVD Matrix Factorization with 25 latent components)
   - Hybrid Recommendation Engine (Dynamic weighted fusion with cold-start resolution)
4. **Conducts systematic offline evaluation** across 454 test users, achieving a Test RMSE of **0.7201** and measuring Precision@K, Recall@K, MAP@K, and NDCG@K across $K \in \{5, 10, 15, 20\}$.
5. **Deploys an interactive Streamlit application** featuring real-time similarity tuning, persona selection, and topic filtering.

---

## 2. System Architecture & Workflow

```
[ Raw Metadata & Transcripts ] 
              │
              ▼
   [ Data Preprocessing Pipeline ]
   ├── Imputation (Title + Description fallback)
   ├── Normalization (Cues/Stopwords removal)
   └── Content Soup Construction
              │
              ▼
    [ Feature Engineering ]
   ├── Content Soup TF-IDF (5,000 features)
   ├── Transcript TF-IDF (8,000 features)
   └── Sparse CSR Interaction Matrix (500 users × 2,628 talks)
              │
              ▼
   [ Recommendation Engine ]
   ├── Content-Based Filtering (Cosine Distance)
   ├── Collaborative Filtering (TruncatedSVD Low-Rank Factorization)
   └── Hybrid Fusion: Score = α · Sim_content + (1 - α) · Rating_norm
              │
              ▼
  [ Offline Evaluation Suite ]
  ├── Ranking: Precision@K, Recall@K, MAP@K, NDCG@K
  └── Rating: RMSE (0.7201) & MAE (0.5796)
              │
              ▼
[ Interactive Streamlit Web Application ]
```

---

## 3. Module-by-Module Technical Breakdown

### Module 1: Data Collection
* **Metadata (`ted_main.csv`)**: 2,628 talks with 17 metadata fields, including talk titles, duration, views, comments, publication timestamps, speaker occupations, and community rating distributions.
* **Transcripts (`transcripts.csv`)**: 2,542 verbatim spoken transcripts mapped to talks by URL.
* **Catalog Richness**: 2,228 unique speakers, 1,513 professional occupations, and 423 topic tags spanning more than a decade of conferences.

### Module 2: Data Exploration & Preprocessing
* **Missing Value Resolution**: 86 talks without transcripts were imputed using title and description concatenation (`title + ". " + description`), ensuring 100% catalog coverage without cold-start exclusion. 6 missing speaker occupations were filled with `"Unknown"`. Post-cleaning dataset has 0 missing entries across all 43 columns.
* **Text Cleaning Pipeline**: Stripped spoken transcript cues (e.g., `(Laughter)`, `(Applause)`, `[Music]`), removed punctuation and special characters, and filtered English stopwords.
* **Engineered Content Soup**: Concatenated `cleaned_title`, `clean_speaker`, `speaker_occupation`, `tags_string`, and `cleaned_description` for downstream vectorization.
* **User-Item Matrix**: Constructed a benchmark log of 17,311 interactions across 500 viewer personas representing diverse topic affinities (technology, science, culture, global issues, business, psychology) with 98.68% matrix sparsity.

### Module 3: Feature Engineering & Vectorization
* **Content Soup TF-IDF**: Unigram + bigram vectorizer (`max_features=5000`, `sublinear_tf=True`) capturing combined semantic metadata.
* **Transcript TF-IDF**: Deep vocabulary vectorizer (`max_features=8000`) for text similarity and topic matching.
* **Tags Vectorizer**: Built token-level representations across 423 unique TED topic tags.
* **Sparse Matrix Representation**: Encoded user-item interactions into a compressed sparse row (`scipy.sparse.csr_matrix`).
* **Cosine Similarity Matrix**: Precomputed content-soup pairwise similarity matrix for real-time retrieval.

### Module 4: Recommendation Engine Development
* **Content-Based Model**: Retrieves top-$N$ similar talks given a seed talk ID or title, ranking by cosine distance.
* **Collaborative Filtering Model**: TruncatedSVD matrix factorization with 25 latent components. Demeans interactions prior to decomposition to handle unobserved ratings.
* **Hybrid Model**: Weighted combination formula:
  $$\text{Score}_{\text{hybrid}} = \alpha \cdot \text{Sim}_{\text{content}} + (1 - \alpha) \cdot \text{Rating}_{\text{norm}}$$
  Balances topic similarity with predicted user tastes while filtering previously watched talks.

### Module 5: Evaluation Metrics & Comparative Analysis
* **Ranking Metrics Evaluated**: Precision@K, Recall@K, MAP@K, and NDCG@K evaluated on 454 test users across $K \in \{5, 10, 15, 20\}$.
* **Comparative Summary Table**:
  | Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 |
  | :--- | :---: | :---: | :---: | :---: |
  | **Content-Based** | 0.0026 | 0.0070 | 0.0032 | 0.0061 |
  | **Collaborative Filtering** | 0.0868 | 0.1698 | 0.1077 | 0.2073 |
  | **Hybrid Engine** | 0.0057 | 0.0124 | 0.0059 | 0.0120 |
* **Rating Accuracy**: Collaborative Filtering achieved a Test RMSE of **0.7201** and MAE of **0.5796**.
* **Production Model Selection**: The **Hybrid Engine** was selected because it resolves the cold-start bottleneck inherent in pure collaborative filtering while mitigating the filter bubbles of pure content-based recommenders.

### Module 6: Full-Stack Integration (FastAPI Backend & Streamlit Frontend)
* **Backend REST API (`src/api.py`)**: Built with FastAPI and Uvicorn. Exposes REST endpoints (`/health`, `/api/talks`, `/api/talks/{talk_id}`, `/api/users`, `/api/tags`, `/api/recommendations/content`, `/api/recommendations/collaborative`, `/api/recommendations/hybrid`, `/api/metrics`). Includes full CORS support and automated OpenAPI/Swagger documentation (`/docs`).
* **Frontend Web Client (`src/app.py`)**: Built with the modern **TalkWise** visual design system, featuring a split-screen **TED Authentication / Sign In** page, an interactive **Interest Categories Onboarding** flow, horizontal category filter pills, real-time keyword search, sorting controls, and 3-column video cards with duration badges and favorites. Includes live API connection status, interactive similarity tuning ($\alpha$), and automatic fallback to direct in-process engine if the API service is stopped.
* **Unified System Launcher (`src/run_system.py`)**: Orchestrates both the backend Uvicorn server and the Streamlit frontend client with health verification and graceful shutdown.

---

## 4. Key Project Presentation Visuals

The project generates high-resolution figures across two dedicated directories:
1. **Exploratory Data Analysis (`eda_visualizations/`)**:
   - `talk_duration_distribution.png`: Talk length clustering around the 14–18 minute format.
   - `top_25_tags_distribution.png`: Frequency distribution of leading topic tags.
   - `views_and_comments_distribution.png`: Log-normal audience engagement dynamics.
   - `rating_categories_distribution.png`: 14 community rating sentiment dimensions.
   - `transcript_word_count_distribution.png`: Spoken word count and speaking rates.
   - `feature_correlation_matrix.png`: Metadata correlation heatmap.
2. **Evaluation Reports (`evaluation_reports/`)**:
   - `precision_recall_comparison.png`: Precision and Recall curves across cutoffs $K$.
   - `ndcg_map_comparison.png`: NDCG@10 and MAP@10 ranking quality bar charts.
   - `recommendation_tradeoffs_analysis.png`: Multi-criteria capability radar/tradeoff analysis.

---

## 5. Deployment Instructions

### Local Environment Setup
```bash
# 1. Clone the repository and checkout student branch
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
cd personalized-ted-talks-recommender
git checkout student/Ayush29-svg

# 2. Set up virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the End-to-End Machine Learning Pipeline
```bash
# Executes data collection, preprocessing, EDA, feature engineering, modeling, and evaluation:
python src/run_pipeline.py
```

### Launching the Integrated Application (API Backend + Frontend)
```bash
# Launches both FastAPI Backend (port 8000) and Streamlit Frontend (port 8501):
python src/run_system.py
```
* **API Swagger Documentation**: `http://localhost:8000/docs`
* **Streamlit Web Application**: `http://localhost:8501`

#### Running Components Individually:
* Backend REST API only: `python -m uvicorn src.api:app --reload`
* Streamlit Frontend only: `python -m streamlit run src/app.py`
