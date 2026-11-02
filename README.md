# Personalized TED Talks Recommendation System

A machine learning project designed to recommend relevant TED Talks based on content similarity (transcripts, tags, talk descriptions) and collaborative user engagement signals.

Developed as part of the Springboard Internship Program.

---

## Project Overview

With thousands of TED Talks spanning diverse topics—such as technology, science, design, psychology, and global issues—it can be challenging for viewers to find talks matching their specific interests. 

This project implements a multi-model recommendation pipeline:
1. **Content-Based Filtering**: Calculates cosine similarities across high-dimensional TF-IDF representations of titles, tags, speaker metadata, and transcripts.
2. **Collaborative Filtering**: Applies low-rank Matrix Factorization via TruncatedSVD on user-talk interaction matrices to predict ratings and latent interest profiles.
3. **Hybrid Recommendation Engine**: Blends content similarity and user preference latent factors with an adjustable tuning parameter.
4. **Streamlit Web Application** *(Upcoming in Milestone 4)*: An interactive web interface allowing users to explore recommendations, search by topic/speaker, and view personalized feeds.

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
  - **Collaborative Filtering Model**: TruncatedSVD matrix factorization with 25 latent components. Evaluated on an 80/20 train/test split, achieving a **Test RMSE of 0.8122** on a 1–5 star scale.
  - **Hybrid Model**: Weighted combination formula:
    $$\text{Score}_{\text{hybrid}} = \alpha \cdot \text{Sim}_{\text{content}} + (1 - \alpha) \cdot \text{Rating}_{\text{norm}}$$
    Provides balanced recommendations balancing topic similarity with user tastes while filtering previously watched talks.
  - **Interactive Demonstration**: Provided interactive walkthrough in [`notebooks/Milestone_2_Modeling_and_Evaluation.ipynb`](notebooks/Milestone_2_Modeling_and_Evaluation.ipynb).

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
├── eda_visualizations/                      # EDA charts and distribution plots
├── models/
│   ├── feature_artifacts.pkl                # Saved TF-IDF vectorizers & similarity matrices
│   └── recommendation_models.pkl            # Trained Content-Based, CF, and Hybrid models
├── notebooks/
│   ├── Milestone_1_EDA_and_Preprocessing.ipynb # Milestone 1 notebook
│   └── Milestone_2_Modeling_and_Evaluation.ipynb # Milestone 2 modeling notebook
├── src/
│   ├── data_collection.py                   # Dataset ingestion script
│   ├── data_preprocessing.py                # Preprocessing and text cleaning pipeline
│   ├── eda_analysis.py                      # Exploratory plotting script
│   ├── feature_engineering.py               # TF-IDF vectorizers & sparse matrix construction
│   ├── recommendation_engine.py             # Content-Based, SVD CF, and Hybrid models
│   ├── run_milestone1.py                    # Milestone 1 runner
│   └── run_pipeline.py                      # Full end-to-end pipeline runner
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

### 3. Run the End-to-End Pipeline
To run data collection, cleaning, feature engineering, and model training:
```bash
python src/run_pipeline.py
```

### 4. Interactive Notebooks
Explore the step-by-step notebooks:
- **Milestone 1**: `notebooks/Milestone_1_EDA_and_Preprocessing.ipynb`
- **Milestone 2**: `notebooks/Milestone_2_Modeling_and_Evaluation.ipynb`

---

## Author
**Ayush Gupta**  
GitHub: [@Ayush29-svg](https://github.com/Ayush29-svg)
