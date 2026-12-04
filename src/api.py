"""
FastAPI Backend Service: Personalized TED Talks Recommendation System
Provides REST API endpoints for content-based, collaborative, and hybrid recommendations.
Author: Ayush Gupta
"""
import os
import sys
import json
import pickle
from typing import Optional, List, Dict, Any, Union
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Setup project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)
if os.path.join(BASE_DIR, 'src') not in sys.path:
    sys.path.append(os.path.join(BASE_DIR, 'src'))

try:
    from src import auth_manager, firebase_auth, live_updater, recommendation_engine
    from src.recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
except ImportError:
    import auth_manager
    import firebase_auth
    import live_updater
    import recommendation_engine
    from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender

# Map __main__ references so unpickler handles serialized models smoothly
current_module = sys.modules[__name__]
setattr(current_module, 'ContentBasedRecommender', ContentBasedRecommender)
setattr(current_module, 'CollaborativeFilteringRecommender', CollaborativeFilteringRecommender)
setattr(current_module, 'HybridRecommender', HybridRecommender)

class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('__main__', 'recommendation_engine'):
            module = 'src.recommendation_engine'
        return super().find_class(module, name)

# Global in-memory storage for datasets and models
data_store: Dict[str, Any] = {}
auth_code_store = firebase_auth.OneTimeAuthCodeStore(ttl_seconds=120)

def format_user_id(uid: Union[int, str]) -> str:
    """Standardize user IDs to Uxxxx format matching the interaction matrix."""
    if isinstance(uid, int):
        return f"U{uid:04d}"
    if isinstance(uid, str):
        if uid.startswith("U"):
            return uid
        try:
            return f"U{int(uid):04d}"
        except ValueError:
            return uid
    return str(uid)

def resolve_talk_id(content_model: ContentBasedRecommender, tid: Optional[int] = None, title: Optional[str] = None) -> Optional[int]:
    """Resolve talk ID either from numeric ID or fuzzy title match."""
    if tid is not None:
        if tid in content_model.talk_id_to_idx:
            return tid
        if 0 <= tid < len(content_model.talk_ids):
            return int(content_model.talk_ids[tid])
    if title:
        clean = title.strip().lower()
        if clean in content_model.title_to_talk_id:
            return content_model.title_to_talk_id[clean]
        matches = [t for t in content_model.title_to_talk_id if clean in t]
        if matches:
            return content_model.title_to_talk_id[matches[0]]
    return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models, datasets, and metadata into memory during application startup."""
    data_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
    interactions_path = os.path.join(BASE_DIR, 'data', 'processed', 'user_item_interactions.csv')
    metrics_path = os.path.join(BASE_DIR, 'evaluation_reports', 'evaluation_summary.json')

    # Load talks data
    if os.path.exists(data_path):
        df_talks = pd.read_csv(data_path)
        data_store['df_talks'] = df_talks
        data_store['talk_dict'] = df_talks.set_index('talk_id').to_dict(orient='index')
    else:
        raise FileNotFoundError(f"Missing processed data file: {data_path}")

    # Load trained models
    if os.path.exists(models_path):
        with open(models_path, 'rb') as f:
            models_bundle = ModelUnpickler(f).load()
        data_store['content_model'] = models_bundle['content_model']
        data_store['cf_model'] = models_bundle['cf_model']
        data_store['hybrid_model'] = models_bundle['hybrid_model']
        data_store['evaluation_metrics'] = models_bundle.get('evaluation_metrics', {})
    else:
        raise FileNotFoundError(f"Missing trained models bundle: {models_path}")

    # Build user interaction history lookup
    if os.path.exists(interactions_path):
        df_int = pd.read_csv(interactions_path)
        user_history = df_int.groupby('user_id')['talk_id'].apply(set).to_dict()
        data_store['user_history'] = user_history
    else:
        data_store['user_history'] = {}

    # Load evaluation summary metrics
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            data_store['evaluation_summary'] = json.load(f)
    else:
        data_store['evaluation_summary'] = {}

    yield
    # Clean up on shutdown
    data_store.clear()

# Initialize FastAPI application
app = FastAPI(
    title="TED Talks Recommendation API",
    description="High-performance REST API serving content-based, collaborative filtering, and hybrid recommendation models for TED Talks.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for local Streamlit, web clients, and external dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------

class TalkItem(BaseModel):
    talk_id: int
    title: str
    main_speaker: str
    speaker_occupation: Optional[str] = None
    description: Optional[str] = None
    tags_string: Optional[str] = None
    duration_minutes: Optional[float] = None
    views: Optional[int] = None
    url: Optional[str] = None

class RecommendationResult(BaseModel):
    talk_id: int
    title: str
    main_speaker: str
    speaker_occupation: Optional[str] = None
    tags_string: Optional[str] = None
    similarity_score: Optional[float] = None
    cf_predicted_rating: Optional[float] = None
    hybrid_score: Optional[float] = None
    url: Optional[str] = None
    duration_minutes: Optional[float] = None
    views: Optional[int] = None

class ContentRequest(BaseModel):
    talk_id: Optional[int] = Field(None, description="Talk ID to find similar talks for (1001 to 3628)")
    title: Optional[str] = Field(None, description="Talk title or substring search")
    top_n: int = Field(5, ge=1, le=50, description="Number of recommendations to return")

class CollaborativeRequest(BaseModel):
    user_id: Union[int, str] = Field(..., description="User ID (e.g. 1 or 'U0001')")
    top_n: int = Field(5, ge=1, le=50, description="Number of recommendations to return")
    exclude_interacted: bool = Field(True, description="Filter out talks previously watched by this user")

class HybridRequest(BaseModel):
    user_id: Union[int, str] = Field(..., description="User ID to personalize recommendations for")
    talk_id: Optional[int] = Field(None, description="Reference talk ID for content similarity")
    title: Optional[str] = Field(None, description="Reference talk title if talk_id is not provided")
    alpha: float = Field(0.6, ge=0.0, le=1.0, description="Weight: alpha=content similarity, (1-alpha)=collaborative affinity")
    top_n: int = Field(5, ge=1, le=50, description="Number of recommendations to return")
    tag_filter: Optional[str] = Field(None, description="Optional topic tag filter")

app.include_router(firebase_auth.create_auth_router(auth_code_store, auth_manager.sync_firebase_user))

# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------

@app.get("/", tags=["System"])
def root():
    """Root endpoint providing service status and API catalog overview."""
    return {
        "service": "TED Talks Recommendation System API",
        "status": "healthy",
        "version": "1.0.0",
        "author": "Ayush Gupta",
        "documentation": "/docs",
        "available_endpoints": [
            "GET /health",
            "GET /auth/{provider} (google)",
            "GET /auth/reset-password",
            "GET /api/auth/firebase/config",
            "POST /api/auth/firebase/verify",
            "POST /api/auth/firebase/exchange",
            "POST /api/auth/email/signup",
            "POST /api/auth/email/login",
            "POST /api/auth/password/forgot",
            "GET /api/auth/password/verify",
            "POST /api/auth/password/reset",
            "GET /api/talks",
            "GET /api/talks/{talk_id}",
            "GET /api/users",
            "GET /api/tags",
            "POST /api/recommendations/content",
            "POST /api/recommendations/collaborative",
            "POST /api/recommendations/hybrid",
            "GET /api/metrics"
        ]
    }

@app.get("/health", tags=["System"])
def health_check():
    """Health status check confirming models and data are loaded."""
    is_ready = bool(data_store.get('df_talks') is not None and data_store.get('hybrid_model') is not None)
    return {
        "status": "online" if is_ready else "initializing",
        "talks_loaded": len(data_store['df_talks']) if 'df_talks' in data_store else 0,
        "models_ready": is_ready
    }

@app.get("/api/talks", response_model=Dict[str, Any], tags=["Catalog"])
def search_talks(
    query: Optional[str] = Query(None, description="Search term for title, speaker, or occupation"),
    tag: Optional[str] = Query(None, description="Topic tag to filter by"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Search and paginate the catalog of 2,628 TED Talks."""
    df_talks = data_store['df_talks']
    filtered = df_talks

    if query:
        q_lower = query.strip().lower()
        mask = (
            filtered['title'].str.lower().str.contains(q_lower, na=False) |
            filtered['main_speaker'].str.lower().str.contains(q_lower, na=False) |
            filtered['speaker_occupation'].str.lower().str.contains(q_lower, na=False)
        )
        filtered = filtered[mask]

    if tag:
        t_lower = tag.strip().lower()
        filtered = filtered[filtered['tags_string'].str.lower().str.contains(t_lower, na=False)]

    total_count = len(filtered)
    paged = filtered.iloc[offset:offset + limit]

    talks_list = []
    for _, row in paged.iterrows():
        talks_list.append({
            "talk_id": int(row['talk_id']),
            "title": str(row['title']),
            "main_speaker": str(row['main_speaker']),
            "speaker_occupation": str(row['speaker_occupation']) if pd.notna(row['speaker_occupation']) else "",
            "description": str(row['description']) if pd.notna(row['description']) else "",
            "tags_string": str(row['tags_string']) if pd.notna(row['tags_string']) else "",
            "duration_minutes": round(float(row['duration_minutes']), 1) if 'duration_minutes' in row else None,
            "views": int(row['views']) if 'views' in row and pd.notna(row['views']) else None,
            "url": str(row['url']) if 'url' in row else None
        })

    return {
        "total": total_count,
        "limit": limit,
        "offset": offset,
        "talks": talks_list
    }

@app.get("/api/talks/{talk_id}", response_model=TalkItem, tags=["Catalog"])
def get_talk_by_id(talk_id: int):
    """Retrieve full metadata for a specific talk ID."""
    talk_dict = data_store.get('talk_dict', {})
    if talk_id not in talk_dict:
        raise HTTPException(status_code=404, detail=f"Talk ID {talk_id} not found in catalog.")
    
    t = talk_dict[talk_id]
    return {
        "talk_id": talk_id,
        "title": str(t['title']),
        "main_speaker": str(t['main_speaker']),
        "speaker_occupation": str(t['speaker_occupation']) if pd.notna(t.get('speaker_occupation')) else "",
        "description": str(t['description']) if pd.notna(t.get('description')) else "",
        "tags_string": str(t['tags_string']) if pd.notna(t.get('tags_string')) else "",
        "duration_minutes": round(float(t['duration_minutes']), 1) if pd.notna(t.get('duration_minutes')) else None,
        "views": int(t['views']) if pd.notna(t.get('views')) else None,
        "url": str(t['url']) if pd.notna(t.get('url')) else None
    }

@app.get("/api/users", tags=["Personas"])
def get_user_personas():
    """Retrieve predefined user personas representing diverse taste profiles."""
    personas = [
        {"user_id": 1, "persona_code": "U0001", "persona": "Tech & AI Enthusiast", "top_interests": "Artificial Intelligence, Algorithms, Neuroscience, Future"},
        {"user_id": 42, "persona_code": "U0042", "persona": "Science & Nature Explorer", "top_interests": "Biology, Ecology, Space, Physics, Oceans"},
        {"user_id": 88, "persona_code": "U0088", "persona": "Culture & Society Follower", "top_interests": "Art, Storytelling, Identity, Philosophy, Design"},
        {"user_id": 105, "persona_code": "U0105", "persona": "Global Issues & Policy Advocate", "top_interests": "Climate Change, Economics, Human Rights, Policy"},
        {"user_id": 204, "persona_code": "U0204", "persona": "Business & Innovation Strategist", "top_interests": "Leadership, Finance, Entrepreneurship, Work"},
        {"user_id": 310, "persona_code": "U0310", "persona": "Psychology & Wellness Reader", "top_interests": "Mental Health, Happiness, Motivation, Relationships"}
    ]
    return {"personas": personas}

@app.get("/api/tags", tags=["Catalog"])
def get_top_tags(limit: int = Query(30, ge=5, le=100)):
    """Retrieve the most popular topic tags across the TED catalog."""
    df_talks = data_store['df_talks']
    tags_series = df_talks['tags_string'].dropna().str.split(', ')
    all_tags = [t.strip() for sublist in tags_series for t in sublist if t.strip()]
    counts = pd.Series(all_tags).value_counts().head(limit).to_dict()
    return {"tags": counts}

@app.post("/api/recommendations/content", response_model=List[RecommendationResult], tags=["Recommendations"])
def get_content_recommendations(req: ContentRequest):
    """Generate recommendations using Content-Based Cosine Similarity."""
    content_model = data_store['content_model']
    talk_dict = data_store['talk_dict']

    target_id = resolve_talk_id(content_model, req.talk_id, req.title)
    if target_id is None:
        raise HTTPException(
            status_code=404,
            detail=f"Could not find talk corresponding to id={req.talk_id} or title={req.title}."
        )

    recs = content_model.recommend_by_talk_id(target_id, top_n=req.top_n)
    if recs.empty:
        raise HTTPException(status_code=404, detail="No matching recommendations found for this talk.")

    results = []
    for _, row in recs.iterrows():
        tid = int(row['talk_id'])
        meta = talk_dict.get(tid, {})
        results.append({
            "talk_id": tid,
            "title": str(row['title']),
            "main_speaker": str(row['main_speaker']),
            "speaker_occupation": str(row.get('speaker_occupation', meta.get('speaker_occupation', ''))),
            "tags_string": str(row.get('tags_string', meta.get('tags_string', ''))),
            "similarity_score": round(float(row['similarity_score']), 4),
            "url": str(meta.get('url', '')),
            "duration_minutes": round(float(meta['duration_minutes']), 1) if 'duration_minutes' in meta else None,
            "views": int(meta['views']) if 'views' in meta and pd.notna(meta['views']) else None
        })
    return results

@app.post("/api/recommendations/collaborative", response_model=List[RecommendationResult], tags=["Recommendations"])
def get_collaborative_recommendations(req: CollaborativeRequest):
    """Generate recommendations using TruncatedSVD Collaborative Filtering."""
    cf_model = data_store['cf_model']
    df_talks = data_store['df_talks']
    user_history = data_store.get('user_history', {})
    talk_dict = data_store['talk_dict']

    uid_str = format_user_id(req.user_id)
    recs = cf_model.recommend_for_user(
        user_id=uid_str,
        df_talks=df_talks,
        top_n=req.top_n,
        exclude_interacted=req.exclude_interacted,
        user_history=user_history
    )

    if recs.empty:
        raise HTTPException(status_code=404, detail=f"No collaborative recommendations found for user '{uid_str}'.")

    results = []
    for _, row in recs.iterrows():
        tid = int(row['talk_id'])
        meta = talk_dict.get(tid, {})
        results.append({
            "talk_id": tid,
            "title": str(row['title']),
            "main_speaker": str(row['main_speaker']),
            "speaker_occupation": str(meta.get('speaker_occupation', '')),
            "tags_string": str(meta.get('tags_string', '')),
            "cf_predicted_rating": round(float(row['predicted_rating']), 2),
            "url": str(meta.get('url', '')),
            "duration_minutes": round(float(meta['duration_minutes']), 1) if 'duration_minutes' in meta else None,
            "views": int(meta['views']) if 'views' in meta and pd.notna(meta['views']) else None
        })
    return results

@app.post("/api/recommendations/hybrid", response_model=List[RecommendationResult], tags=["Recommendations"])
def get_hybrid_recommendations(req: HybridRequest):
    """Generate recommendations using the blended Hybrid Recommender."""
    content_model = data_store['content_model']
    hybrid_model = data_store['hybrid_model']
    user_history = data_store.get('user_history', {})
    talk_dict = data_store['talk_dict']

    target_talk_id = resolve_talk_id(content_model, req.talk_id, req.title)
    if target_talk_id is None:
        raise HTTPException(status_code=400, detail="A valid talk_id (1001-3628) or recognizable title must be provided.")

    uid_str = format_user_id(req.user_id)

    # Temporarily set requested alpha
    original_alpha = hybrid_model.alpha
    hybrid_model.alpha = req.alpha

    watched = user_history.get(uid_str, set())
    candidates = hybrid_model.recommend(
        user_id=uid_str,
        query_talk_id=target_talk_id,
        top_n=35,
        watched_talks=watched
    )
    hybrid_model.alpha = original_alpha

    if candidates.empty:
        raise HTTPException(status_code=404, detail="No hybrid candidates could be generated for the query.")

    results = []
    for _, row in candidates.iterrows():
        tid = int(row['talk_id'])
        meta = talk_dict.get(tid, {})
        tags = str(meta.get('tags_string', ''))

        # Apply optional tag filter
        if req.tag_filter and req.tag_filter.lower() not in tags.lower():
            continue

        results.append({
            "talk_id": tid,
            "title": str(row['title']),
            "main_speaker": str(row['main_speaker']),
            "speaker_occupation": str(meta.get('speaker_occupation', '')),
            "tags_string": tags,
            "similarity_score": round(float(row['similarity_score']), 4),
            "cf_predicted_rating": round(float(row['cf_predicted_rating']), 2),
            "hybrid_score": round(float(row['hybrid_score']), 4),
            "url": str(meta.get('url', '')),
            "duration_minutes": round(float(meta['duration_minutes']), 1) if 'duration_minutes' in meta else None,
            "views": int(meta['views']) if 'views' in meta and pd.notna(meta['views']) else None
        })

        if len(results) >= req.top_n:
            break

    return results

@app.get("/api/metrics", tags=["Evaluation"])
def get_evaluation_metrics():
    """Return offline evaluation results comparing Content-Based, Collaborative, and Hybrid models."""
    csv_path = os.path.join(BASE_DIR, 'evaluation_reports', 'model_comparison_metrics.csv')
    if os.path.exists(csv_path):
        df_comp = pd.read_csv(csv_path)
        metrics_table = df_comp.to_dict(orient='records')
    else:
        metrics_table = []

    summary = data_store.get('evaluation_summary', {})
    return {
        "metrics_table": metrics_table,
        "summary": summary
    }


@app.post("/api/live/sync", tags=["Live Catalog"])
def sync_live_catalog():
    """Fetch brand-new talks from the live TED RSS feed and incrementally index them."""
    df_talks = data_store.get('df_talks')
    content_model = data_store.get('content_model')
    if df_talks is None or content_model is None:
        raise HTTPException(status_code=503, detail="Models are not initialized yet.")

    updated_df, new_df = live_updater.sync_live_ted_talks(df_talks, max_new_oembed=15)
    added_count = int(len(new_df))
    if added_count > 0:
        data_store['df_talks'] = updated_df
        data_store['talk_dict'] = updated_df.set_index('talk_id').to_dict(orient='index')
        content_model.add_live_talks(new_df)
        csv_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
        updated_df.to_csv(csv_path, index=False)

    return {
        "status": "synced",
        "newly_added": added_count,
        "total_talks": int(len(updated_df)),
        "new_titles": new_df['title'].tolist()[:10] if added_count > 0 else [],
    }


# Mount interactive Gradio AI Studio at /gradio when Gradio is available
try:
    import gradio as gr
    try:
        from src.gradio_app import build_gradio_demo, GRADIO_CSS
    except ImportError:
        from gradio_app import build_gradio_demo, GRADIO_CSS
    _gradio_demo = build_gradio_demo()
    app = gr.mount_gradio_app(app, _gradio_demo, path="/gradio", theme=gr.themes.Soft(), css=GRADIO_CSS)
except Exception:
    pass

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("API_PORT", "8000"))
    sockets = firebase_auth.create_dual_stack_sockets(port)
    config = uvicorn.Config(app, log_level="info")
    server = uvicorn.Server(config)
    server.run(sockets=sockets or None)
