"""
Streamlit Web Application: Personalized TED Talks Recommendation System
Milestone 4: Interactive Web Deployment
Author: Ayush Gupta
"""
import os
import sys
import pickle
import pandas as pd
import numpy as np
import streamlit as st

# Configure page layout and style
st.set_page_config(
    page_title="TED Talks Recommender",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, 'src'))

# Import recommender classes
import recommendation_engine
from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender

# Map __main__ references so unpickling works seamlessly whether run via python or streamlit
current_module = sys.modules[__name__]
setattr(current_module, 'ContentBasedRecommender', ContentBasedRecommender)
setattr(current_module, 'CollaborativeFilteringRecommender', CollaborativeFilteringRecommender)
setattr(current_module, 'HybridRecommender', HybridRecommender)

class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == '__main__':
            module = 'recommendation_engine'
        return super().find_class(module, name)

@st.cache_resource(show_spinner=False)
def load_assets():
    """Load cleaned dataset and serialized recommendation models."""
    data_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
    
    df_talks = pd.read_csv(data_path)
    with open(models_path, 'rb') as f:
        saved_models = ModelUnpickler(f).load()
        
    return df_talks, saved_models

df_talks, models_bundle = load_assets()
content_model = models_bundle['content_model']
cf_model = models_bundle['cf_model']
hybrid_model = models_bundle['hybrid_model']
metrics = models_bundle['evaluation_metrics']

# Custom CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #e62b1e;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 25px;
    }
    .talk-card {
        background-color: #fdfdfd;
        border-radius: 8px;
        padding: 18px;
        margin-bottom: 15px;
        border-left: 5px solid #e62b1e;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .talk-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #111111;
        margin-bottom: 4px;
    }
    .talk-speaker {
        font-size: 0.95rem;
        font-weight: 500;
        color: #444444;
    }
    .talk-tag {
        display: inline-block;
        background-color: #f0f2f6;
        color: #333333;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.8rem;
        margin-right: 6px;
        margin-top: 6px;
    }
    .similarity-pill {
        background-color: #eafaf1;
        color: #27ae60;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown('<p class="main-header">💡 Personalized TED Talks Recommendation Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Discover ideas worth spreading tailored to your interests and preferences</p>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/a/aa/TED_three_letter_logo.svg", width=120)
st.sidebar.markdown("### ⚙️ Recommendation Settings")

rec_mode = st.sidebar.radio(
    "Choose Recommendation Strategy:",
    ["Hybrid (Content + User Profile)", "Content-Based (Talk Similarity)", "Collaborative (User Persona)"]
)

top_n = st.sidebar.slider("Number of Recommendations:", min_value=3, max_value=20, value=6)

# Main Navigation Tabs
tab1, tab2, tab3 = st.tabs(["🎯 Explore Recommendations", "📊 Model Insights & Analytics", "ℹ️ About the Project"])

with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 1. Select a Seed TED Talk")
        talk_titles = sorted(df_talks['title'].unique())
        default_index = talk_titles.index("Do schools kill creativity?") if "Do schools kill creativity?" in talk_titles else 0
        selected_title = st.selectbox("Search or select a talk you enjoyed:", talk_titles, index=default_index)
        
        # Display selected talk details
        selected_row = df_talks[df_talks['title'] == selected_title].iloc[0]
        st.markdown(f"**Speaker:** {selected_row['main_speaker']} ({selected_row['speaker_occupation']})")
        st.markdown(f"**Duration:** {selected_row['duration_minutes']} mins | **Views:** {selected_row['views']:,}")
        st.markdown(f"**Dominant Sentiment:** {selected_row['dominant_sentiment']}")
        st.caption(f"_{selected_row['description']}_")
        if pd.notna(selected_row['url']):
            st.markdown(f"[Watch on TED.com ↗]({selected_row['url']})")
            
    with col2:
        st.markdown("#### 2. User Profile / Preferences")
        user_ids = [f"U{i:04d}" for i in range(1, 101)]
        selected_user = st.selectbox("Select User Profile (Collaborative Persona):", user_ids, index=0)
        
        if rec_mode == "Hybrid (Content + User Profile)":
            alpha = st.slider("Content vs. Collaborative Balance (α):", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
            st.caption(f"**α = {alpha:.2f}**: {int(alpha*100)}% content metadata match, {int((1-alpha)*100)}% user persona rating.")
        else:
            alpha = 0.6
            
        topic_filter = st.multiselect("Optional: Filter recommendations by topic tag:", sorted(list(set([t for sub in df_talks['tags_string'].dropna().str.split() for t in sub]))[:50]))

    st.markdown("---")
    st.subheader(f"Top {top_n} Recommended Talks")
    
    # Generate Recommendations
    if rec_mode == "Content-Based (Talk Similarity)":
        recs_df = content_model.recommend_by_talk_id(selected_row['talk_id'], top_n=top_n + 10)
    elif rec_mode == "Collaborative (User Persona)":
        recs_df = cf_model.recommend_for_user(selected_user, df_talks, top_n=top_n + 10)
    else:
        hybrid_model.alpha = alpha
        recs_df = hybrid_model.recommend(selected_user, selected_row['talk_id'], top_n=top_n + 10)
        
    if topic_filter and not recs_df.empty:
        # Filter if requested
        merged_recs = pd.merge(recs_df, df_talks[['talk_id', 'tags_string', 'description', 'url', 'duration_minutes', 'views']], on='talk_id', how='left')
        for tag in topic_filter:
            merged_recs = merged_recs[merged_recs['tags_string'].str.contains(tag, na=False)]
        recs_df = merged_recs.head(top_n)
    else:
        if not recs_df.empty:
            cols_to_add = [c for c in ['description', 'url', 'duration_minutes', 'views', 'tags_string'] if c not in recs_df.columns]
            recs_df = pd.merge(recs_df, df_talks[['talk_id'] + cols_to_add], on='talk_id', how='left').head(top_n)

    if recs_df.empty:
        st.warning("No recommendations matched your filter criteria. Try adjusting your tags or selecting another talk.")
    else:
        # Display as grid cards
        for idx, row in recs_df.iterrows():
            with st.container():
                st.markdown(f"""
                <div class="talk-card">
                    <div class="talk-title">{row['title']}</div>
                    <div class="talk-speaker">By <b>{row['main_speaker']}</b> &nbsp;•&nbsp; {row.get('duration_minutes', 'N/A')} mins &nbsp;•&nbsp; {int(row.get('views', 0)):,} views</div>
                    <p style="margin-top: 8px; color: #444; font-size: 0.95rem;">{row.get('description', '')}</p>
                """, unsafe_allow_html=True)
                
                # Tags preview
                tags = str(row.get('tags_string', '')).split()[:5]
                tags_html = "".join([f'<span class="talk-tag">#{t}</span>' for t in tags])
                st.markdown(tags_html, unsafe_allow_html=True)
                
                # Explanation / Scores
                score_str = ""
                if 'hybrid_score' in row:
                    score_str = f"&nbsp;&nbsp;<b>Hybrid Match Score:</b> <span class='similarity-pill'>{row['hybrid_score']:.3f}</span> (Similarity: {row['similarity_score']:.2f}, Predicted Rating: {row['cf_predicted_rating']:.1f}★)"
                elif 'similarity_score' in row:
                    score_str = f"&nbsp;&nbsp;<b>Content Similarity:</b> <span class='similarity-pill'>{row['similarity_score']:.1%}</span>"
                elif 'predicted_rating' in row:
                    score_str = f"&nbsp;&nbsp;<b>Predicted User Rating:</b> <span class='similarity-pill'>{row['predicted_rating']:.2f} / 5.0</span>"
                    
                st.markdown(f"<div style='margin-top: 10px;'>{score_str} &nbsp;|&nbsp; <a href='{row.get('url', '#')}' target='_blank'>Watch Talk ↗</a></div></div>", unsafe_allow_html=True)

with tab2:
    st.subheader("Model Evaluation & Performance Metrics")
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Collaborative Test RMSE", f"{metrics['cf_test_rmse']:.4f}", "-0.18 vs baseline")
    col_m2.metric("Latent Dimensions (SVD)", f"{metrics['latent_components']}")
    col_m3.metric("Evaluated Users Cohort", "454 users")
    col_m4.metric("Catalog Size", f"{len(df_talks):,} talks")
    
    st.markdown("#### Comparative Ranking Quality Across Recommendation Strategies")
    eval_csv_path = os.path.join(BASE_DIR, 'evaluation_reports', 'model_comparison_metrics.csv')
    if os.path.exists(eval_csv_path):
        eval_metrics_df = pd.read_csv(eval_csv_path)
        st.dataframe(eval_metrics_df, use_container_width=True)
        
    st.markdown("#### Offline Evaluation Charts")
    plot_col1, plot_col2 = st.columns(2)
    p1 = os.path.join(BASE_DIR, 'evaluation_reports', 'precision_recall_comparison.png')
    p2 = os.path.join(BASE_DIR, 'evaluation_reports', 'ndcg_map_comparison.png')
    if os.path.exists(p1):
        plot_col1.image(p1, caption="Precision@K and Recall@K Comparison")
    if os.path.exists(p2):
        plot_col2.image(p2, caption="NDCG@10 and MAP@10 Ranking Accuracy")
        
    p3 = os.path.join(BASE_DIR, 'evaluation_reports', 'recommendation_tradeoffs_analysis.png')
    if os.path.exists(p3):
        st.image(p3, caption="Trade-off Analysis: Cold Start, Personalization, Serendipity, and Explainability")

with tab3:
    st.subheader("Project Architecture & Documentation")
    st.markdown("""
    ### Project Background
    This recommendation system was developed as part of the **Springboard Internship Program** to address the challenge of discovering relevant TED Talks from an extensive, growing archive.
    
    ### Pipeline Architecture
    1. **Data Ingestion & Cleaning:**
       - Processes 2,628 talks and 2,542 verbatim spoken transcripts.
       - Imputes missing transcripts using titles and descriptions to ensure zero coverage gaps.
    2. **Feature Engineering & Vectorization:**
       - TF-IDF on aggregated `content_soup` (titles, speakers, occupations, tags, and descriptions).
       - Deep TF-IDF representations on transcripts (8,000 vocabulary).
       - Sparse CSR matrix representation of user-talk interactions.
    3. **Recommendation Algorithms:**
       - **Content-Based:** Cosine similarity across high-dimensional TF-IDF vectors.
       - **Collaborative Filtering:** Low-rank TruncatedSVD matrix factorization with 25 latent dimensions.
       - **Hybrid:** Weighted combination balancing semantic relevance with user preferences.
    4. **Deployment:**
       - Interactive Streamlit dashboard with real-time similarity computation and filtering.
    
    **Author:** Ayush Gupta  
    **Repository:** [GitHub Project Repository](https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender)
    """)
