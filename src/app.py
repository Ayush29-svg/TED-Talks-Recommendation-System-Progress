"""
Streamlit Web Application: Personalized TED Talks Recommendation System
Integrated Frontend Client connecting to FastAPI REST API Backend
Author: Ayush Gupta
"""
import os
import sys
import json
import time
import pickle
import requests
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

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

# Import recommender classes for fallback
import recommendation_engine
from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender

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
def load_local_assets():
    """Load local dataset and models bundle for standalone or fallback mode."""
    data_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
    
    df_talks = pd.read_csv(data_path)
    with open(models_path, 'rb') as f:
        saved_models = ModelUnpickler(f).load()
        
    return df_talks, saved_models

df_talks, models_bundle = load_local_assets()
content_model = models_bundle['content_model']
cf_model = models_bundle['cf_model']
hybrid_model = models_bundle['hybrid_model']
metrics = models_bundle['evaluation_metrics']

def check_backend_api():
    """Check connectivity to the FastAPI backend service."""
    try:
        t0 = time.time()
        resp = requests.get(f"{API_BASE_URL}/health", timeout=1.0)
        elapsed = round((time.time() - t0) * 1000, 1)
        if resp.status_code == 200 and resp.json().get("status") == "online":
            return True, elapsed, resp.json()
        return False, elapsed, None
    except Exception:
        return False, 0.0, None

api_online, api_latency, api_data = check_backend_api()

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
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 20px;
    }
    .api-badge-online {
        background-color: #eafaf1;
        color: #27ae60;
        border: 1px solid #a3e4d7;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 12px;
    }
    .api-badge-offline {
        background-color: #fef9e7;
        color: #b7950b;
        border: 1px solid #f9e79f;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 12px;
    }
    .talk-card {
        background-color: #fdfdfd;
        border-radius: 8px;
        padding: 16px 20px;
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
st.markdown('<p class="sub-header">Full-Stack Recommendation System: FastAPI REST Backend + Streamlit Frontend</p>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/a/aa/TED_three_letter_logo.svg", width=120)

# Sidebar Backend Status Badge
if api_online:
    st.sidebar.markdown(f'<div class="api-badge-online">🟢 Backend REST API: Online ({api_latency}ms)</div>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<div class="api-badge-offline">🟡 Standalone Mode (In-Process Engine)</div>', unsafe_allow_html=True)
    with st.sidebar.expander("ℹ️ Connect Backend API"):
        st.caption("Start the REST API backend in your terminal with:\n```powershell\npython -m uvicorn src.api:app --reload\n```\nor run both together using:\n```powershell\npython src/run_system.py\n```")

st.sidebar.markdown("### ⚙️ Recommendation Settings")

rec_mode = st.sidebar.radio(
    "Choose Recommendation Strategy:",
    ["Hybrid (Content + User Profile)", "Content-Based (Talk Similarity)", "Collaborative (User Persona)"]
)

top_n = st.sidebar.slider("Number of Recommendations:", min_value=3, max_value=20, value=6)

# Main Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Explore Recommendations",
    "📊 Model Analytics & Evaluation",
    "🔌 REST API & Integration",
    "ℹ️ System Architecture"
])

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
        st.markdown(f"**Duration:** {selected_row['duration_minutes']} mins | **Views:** {int(selected_row['views']):,}")
        st.markdown(f"**Dominant Sentiment:** {selected_row['dominant_sentiment']}")
        st.caption(f"_{selected_row['description']}_")
        if pd.notna(selected_row['url']):
            st.markdown(f"[Watch on TED.com ↗]({selected_row['url']})")
            
    with col2:
        st.markdown("#### 2. User Profile / Preferences")
        user_personas = {
            1: "Tech & AI Enthusiast (User #1)",
            42: "Science & Nature Explorer (User #42)",
            88: "Culture & Society Follower (User #88)",
            105: "Global Issues & Policy Advocate (User #105)",
            204: "Business & Innovation Strategist (User #204)",
            310: "Psychology & Wellness Reader (User #310)"
        }
        selected_user_id = st.selectbox(
            "Select User Profile (Collaborative Persona):",
            options=list(user_personas.keys()),
            format_func=lambda uid: user_personas[uid]
        )
        
        if rec_mode == "Hybrid (Content + User Profile)":
            alpha = st.slider("Content vs. Collaborative Balance (α):", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
            st.caption(f"**α = {alpha:.2f}**: {int(alpha*100)}% content metadata match, {int((1-alpha)*100)}% user persona rating.")
        else:
            alpha = 0.6
            
        topic_filter = st.multiselect(
            "Optional: Filter recommendations by topic tag:",
            options=sorted(list(set([t for sub in df_talks['tags_string'].dropna().str.split(', ') for t in sub if t])))[:60]
        )

    st.markdown("---")
    backend_source_str = "FastAPI Backend REST API (`/api/recommendations`)" if api_online else "Local In-Process Recommendation Engine"
    st.caption(f"Engine Dispatch Source: **{backend_source_str}**")
    st.subheader(f"Top {top_n} Recommended Talks")
    
    # -----------------------------------------------------------------
    # Generate Recommendations: Try Backend REST API first, fallback to Local
    # -----------------------------------------------------------------
    recs_list = []
    used_api = False

    if api_online:
        try:
            if rec_mode == "Hybrid (Content + User Profile)":
                payload = {
                    "user_id": selected_user_id,
                    "talk_id": int(selected_row['talk_id']),
                    "alpha": float(alpha),
                    "top_n": top_n + 10,
                    "tag_filter": topic_filter[0] if topic_filter else None
                }
                res = requests.post(f"{API_BASE_URL}/api/recommendations/hybrid", json=payload, timeout=2.5)
                if res.status_code == 200:
                    recs_list = res.json()
                    used_api = True

            elif rec_mode == "Content-Based (Talk Similarity)":
                payload = {
                    "talk_id": int(selected_row['talk_id']),
                    "top_n": top_n + 10
                }
                res = requests.post(f"{API_BASE_URL}/api/recommendations/content", json=payload, timeout=2.5)
                if res.status_code == 200:
                    recs_list = res.json()
                    used_api = True

            elif rec_mode == "Collaborative (User Persona)":
                payload = {
                    "user_id": selected_user_id,
                    "top_n": top_n + 10,
                    "exclude_interacted": True
                }
                res = requests.post(f"{API_BASE_URL}/api/recommendations/collaborative", json=payload, timeout=2.5)
                if res.status_code == 200:
                    recs_list = res.json()
                    used_api = True
        except Exception:
            used_api = False

    # Standalone / Fallback execution
    if not used_api:
        if rec_mode == "Content-Based (Talk Similarity)":
            recs_df = content_model.recommend_by_talk_id(selected_row['talk_id'], top_n=top_n + 10)
        elif rec_mode == "Collaborative (User Persona)":
            user_key = f"U{selected_user_id:04d}" if f"U{selected_user_id:04d}" in cf_model.user_to_idx else selected_user_id
            recs_df = cf_model.recommend_for_user(user_key, df_talks, top_n=top_n + 10)
        else:
            user_key = f"U{selected_user_id:04d}" if f"U{selected_user_id:04d}" in cf_model.user_to_idx else selected_user_id
            hybrid_model.alpha = alpha
            recs_df = hybrid_model.recommend(user_key, selected_row['talk_id'], top_n=top_n + 10)
            
        if not recs_df.empty:
            cols_to_add = [c for c in ['description', 'url', 'duration_minutes', 'views', 'tags_string'] if c not in recs_df.columns]
            merged = pd.merge(recs_df, df_talks[['talk_id'] + cols_to_add], on='talk_id', how='left')
            recs_list = merged.to_dict(orient='records')

    # Apply tag filter if selected
    if topic_filter and recs_list:
        filtered_recs = []
        for r in recs_list:
            tags = str(r.get('tags_string', '')).lower()
            if any(t.lower() in tags for t in topic_filter):
                filtered_recs.append(r)
        recs_list = filtered_recs

    recs_list = recs_list[:top_n]

    if not recs_list:
        st.warning("No recommendations matched your filter criteria. Try adjusting your tags or selecting another talk.")
    else:
        for row in recs_list:
            with st.container():
                st.markdown(f"""
                <div class="talk-card">
                    <div class="talk-title">{row['title']}</div>
                    <div class="talk-speaker">By <b>{row['main_speaker']}</b> &nbsp;•&nbsp; {row.get('duration_minutes', 'N/A')} mins &nbsp;•&nbsp; {int(row.get('views', 0)):,} views</div>
                    <p style="margin-top: 8px; color: #444; font-size: 0.95rem;">{row.get('description', '')}</p>
                """, unsafe_allow_html=True)
                
                tags = str(row.get('tags_string', '')).replace(',', ' ').split()[:5]
                tags_html = "".join([f'<span class="talk-tag">#{t}</span>' for t in tags if t])
                st.markdown(tags_html, unsafe_allow_html=True)
                
                score_str = ""
                if row.get('hybrid_score') is not None:
                    score_str = f"&nbsp;&nbsp;<b>Hybrid Match Score:</b> <span class='similarity-pill'>{row['hybrid_score']:.3f}</span> (Similarity: {row.get('similarity_score', 0):.2f}, Predicted Rating: {row.get('cf_predicted_rating', 0):.1f}★)"
                elif row.get('similarity_score') is not None:
                    score_str = f"&nbsp;&nbsp;<b>Content Similarity:</b> <span class='similarity-pill'>{row['similarity_score']:.1%}</span>"
                elif row.get('predicted_rating') is not None or row.get('cf_predicted_rating') is not None:
                    rating_val = row.get('predicted_rating') or row.get('cf_predicted_rating')
                    score_str = f"&nbsp;&nbsp;<b>Predicted User Rating:</b> <span class='similarity-pill'>{rating_val:.2f} / 5.0</span>"
                    
                st.markdown(f"<div style='margin-top: 10px;'>{score_str} &nbsp;|&nbsp; <a href='{row.get('url', '#')}' target='_blank'>Watch Talk on TED.com ↗</a></div></div>", unsafe_allow_html=True)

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
    st.subheader("🔌 REST API & Full-Stack Integration")
    st.markdown("""
    The application architecture is decoupled into a high-performance **FastAPI Backend REST API** and an interactive **Streamlit Frontend Client**.
    """)

    col_api_info, col_api_status = st.columns([2, 1])
    with col_api_info:
        st.markdown(f"""
        * **API Base URL:** `{API_BASE_URL}`
        * **Interactive Swagger UI:** [{API_BASE_URL}/docs]({API_BASE_URL}/docs)
        * **OpenAPI Schema:** [{API_BASE_URL}/openapi.json]({API_BASE_URL}/openapi.json)
        """)
    with col_api_status:
        if api_online:
            st.success(f"Backend Server Online\nLatency: {api_latency}ms")
        else:
            st.warning("Backend Server Not Detected\nRun `python src/run_system.py`")

    st.markdown("---")
    st.markdown("#### Interactive REST API Endpoint Explorer")
    
    sample_endpoint = st.selectbox(
        "Choose an API Endpoint to Test:",
        [
            "GET /health",
            "GET /api/talks?limit=5",
            "GET /api/users",
            "GET /api/tags?limit=10",
            "POST /api/recommendations/hybrid",
            "GET /api/metrics"
        ]
    )

    if st.button("🚀 Send Request to API Backend"):
        try:
            t_start = time.time()
            if sample_endpoint.startswith("GET"):
                path = sample_endpoint.split()[1]
                r = requests.get(f"{API_BASE_URL}{path}", timeout=3.0)
            elif sample_endpoint == "POST /api/recommendations/hybrid":
                payload = {
                    "user_id": 1,
                    "talk_id": 1001,
                    "alpha": 0.6,
                    "top_n": 3
                }
                r = requests.post(f"{API_BASE_URL}/api/recommendations/hybrid", json=payload, timeout=3.0)
            
            elapsed = round((time.time() - t_start) * 1000, 1)
            st.markdown(f"**HTTP Status:** `{r.status_code} {r.reason}` &nbsp;|&nbsp; **Response Time:** `{elapsed} ms`")
            st.json(r.json())
        except Exception as e:
            st.error(f"Failed to communicate with API server at `{API_BASE_URL}`: {e}")

    st.markdown("---")
    st.markdown("#### Integration Code Snippets")
    st.code("""# Example: Querying the Recommendation API with Python
import requests

payload = {
    "user_id": 1,
    "talk_id": 1001,
    "alpha": 0.65,
    "top_n": 5
}

response = requests.post("http://127.0.0.1:8000/api/recommendations/hybrid", json=payload)
recommendations = response.json()

for talk in recommendations:
    print(f"{talk['title']} by {talk['main_speaker']} (Hybrid Score: {talk['hybrid_score']})")
""", language="python")

with tab4:
    st.subheader("System Architecture & Implementation Summary")
    st.markdown("""
    ### Three-Tier Architecture
    
    ```
    ┌────────────────────────────────────────────────────────┐
    │          Streamlit Web Application (Frontend)          │
    │  - Interactive Filtering, Tuning Sliders, Card UI      │
    └───────────────────────────┬────────────────────────────┘
                                │ HTTP Requests (REST / JSON)
                                ▼
    ┌────────────────────────────────────────────────────────┐
    │            FastAPI Service (Backend API)               │
    │  - CORS Middleware, Pydantic Schemas, Catalog Search   │
    │  - Endpoints: /health, /api/talks, /api/recommendations│
    └───────────────────────────┬────────────────────────────┘
                                │ Vector Operations & Matrix Math
                                ▼
    ┌────────────────────────────────────────────────────────┐
    │             Machine Learning Engine                    │
    │  - TF-IDF Multi-field Vectorization (5,000 features)   │
    │  - TruncatedSVD Matrix Factorization (25 Latent Dims)  │
    │  - Hybrid Fusion: Score = α · Sim + (1 - α) · Rating   │
    └────────────────────────────────────────────────────────┘
    ```

    **Author:** Ayush Gupta  
    **Program:** Springboard Internship Program  
    **Repository:** [GitHub Project Repository](https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender)
    """)
