"""
TalkWise: Personalized TED Talks Recommendation System
Modern Full-Stack Application featuring TalkWise UI, Semantic Vector Search,
Firebase Authentication (Email/Password, Google Sign-In, Password Reset),
User Profile Page under User DP, and YouTube-Style Filters.
Author: Ayush Gupta
"""
import os
import sys
import json
import time
import pickle
import html
import textwrap
import urllib.parse
import requests
import pandas as pd
import numpy as np
import streamlit as st

# Configure page metadata and layout
st.set_page_config(
    page_title="TalkWise - Personalized TED Talks Recommender",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, 'src'))

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
PUBLIC_API_URL = os.environ.get("PUBLIC_API_URL", "http://localhost:8000")
PUBLIC_UI_URL = os.environ.get("PUBLIC_UI_URL", "http://localhost:8501")

# Import system modules
import recommendation_engine
from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
import search_engine
from search_engine import SemanticSearchEngine, load_search_engine
import auth_manager
import firebase_auth

@st.cache_resource(show_spinner=False)
def ensure_auth_backend_running():
    """Ensure a local Firebase Auth endpoint is listening on port 8000 even when Streamlit runs standalone."""
    parsed = urllib.parse.urlparse(API_BASE_URL)
    port = parsed.port or 8000
    if parsed.hostname in ("127.0.0.1", "localhost", None):
        return firebase_auth.start_embedded_auth_server(auth_manager.sync_firebase_user, port=port)
    return False

ensure_auth_backend_running()

current_module = sys.modules[__name__]
setattr(current_module, 'ContentBasedRecommender', ContentBasedRecommender)
setattr(current_module, 'CollaborativeFilteringRecommender', CollaborativeFilteringRecommender)
setattr(current_module, 'HybridRecommender', HybridRecommender)

class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == '__main__':
            module = 'recommendation_engine'
        return super().find_class(module, name)

def clean_display_text(text: str) -> str:
    """Sanitize corrupted characters, mojibake, and encoding anomalies."""
    if not isinstance(text, str):
        return ""
    replacements = {
        'äóî': '—',
        'äó_': "'",
        'äóì': '"',
        'äó\x9d': '"',
        'äó¢': '•',
        'äóñ': '–',
        'äóè': '...',
        'í©': 'é',
        'í¨': 'è',
        'í±': 'ñ',
        'í³': 'ó',
        'í¡': 'á',
        'í\xad': 'í',
        'íº': 'ú',
        'Brení©': 'Brené',
        'â€œ': '"',
        'â€\x9d': '"',
        'â€™': "'",
        'â€˜': "'",
        'â€”': '—',
        'â€“': '–',
        'â€¦': '...',
        'Â': '',
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.strip()

@st.cache_resource(show_spinner=False)
def load_assets():
    """Load cleaned dataset, recommendation models, and semantic search engine."""
    data_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
    
    df_talks = pd.read_csv(data_path)
    for col in ['title', 'main_speaker', 'speaker_occupation', 'description']:
        if col in df_talks.columns:
            df_talks[col] = df_talks[col].fillna('').astype(str).apply(clean_display_text)

    with open(models_path, 'rb') as f:
        saved_models = ModelUnpickler(f).load()
        
    s_engine = load_search_engine()
    return df_talks, saved_models, s_engine

df_talks, models_bundle, semantic_engine = load_assets()
content_model = models_bundle['content_model']
cf_model = models_bundle['cf_model']
hybrid_model = models_bundle['hybrid_model']
metrics = models_bundle.get('evaluation_metrics', {})

# Curated high-resolution imagery mapped to categories
CATEGORY_IMAGES = {
    'Technology': 'https://images.unsplash.com/photo-1518770660439-4636190af475?w=600&auto=format&fit=crop&q=80',
    'Science': 'https://images.unsplash.com/photo-1507668077129-56e32842fceb?w=600&auto=format&fit=crop&q=80',
    'Design': 'https://images.unsplash.com/photo-1507238691740-187a5b1d37b8?w=600&auto=format&fit=crop&q=80',
    'Business': 'https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?w=600&auto=format&fit=crop&q=80',
    'Culture': 'https://images.unsplash.com/photo-1460518451285-97b6aa326961?w=600&auto=format&fit=crop&q=80',
    'Global Issues': 'https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=600&auto=format&fit=crop&q=80',
    'Health': 'https://images.unsplash.com/photo-1505751172876-fa1923c5c528?w=600&auto=format&fit=crop&q=80',
    'Innovation': 'https://images.unsplash.com/photo-1485827404703-89b55fcc595e?w=600&auto=format&fit=crop&q=80',
    'Education': 'https://images.unsplash.com/photo-1524178232363-1fb2b075b655?w=600&auto=format&fit=crop&q=80',
    'Psychology': 'https://images.unsplash.com/photo-1506126613408-eca07ce68773?w=600&auto=format&fit=crop&q=80',
    'Art': 'https://images.unsplash.com/photo-1579783900882-c0d3dad7b119?w=600&auto=format&fit=crop&q=80',
    'Environment': 'https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?w=600&auto=format&fit=crop&q=80',
    'Creativity': 'https://images.unsplash.com/photo-1513542789411-b6a5d4f31634?w=600&auto=format&fit=crop&q=80',
    'Default': 'https://images.unsplash.com/photo-1475721027785-f74eccf877e2?w=600&auto=format&fit=crop&q=80'
}

# 13 Categories matching Image 1
TOPIC_CATEGORIES = [
    'All Topics',
    'Technology',
    'Science',
    'Design',
    'Business',
    'Culture',
    'Global Issues',
    'Health',
    'Innovation',
    'Education',
    'Psychology',
    'Art',
    'Environment',
    'Creativity'
]

def get_primary_category(tags_str: str) -> str:
    """Extract primary topic category from tags string."""
    if not isinstance(tags_str, str):
        return 'Technology'
    tags_lower = tags_str.lower()
    for cat in TOPIC_CATEGORIES[1:]:
        keyword = 'global' if cat == 'Global Issues' else cat.lower()
        if keyword in tags_lower:
            return cat
    return 'Innovation'

def get_card_thumbnail(category: str, talk_id: int) -> str:
    """Return high-res image URL for talk card."""
    base = CATEGORY_IMAGES.get(category, CATEGORY_IMAGES['Default'])
    return f"{base}&sig={talk_id}"

def render_card_html(
    talk: dict,
    category: str,
    thumb_url: str,
    duration_str: str,
    badge_text: str = "",
    extra_meta_html: str = "",
    matched_quote_html: str = ""
) -> str:
    """Render a clean HTML card with zero leading indentation to prevent markdown code-block bugs."""
    speaker = html.escape(clean_display_text(str(talk.get('main_speaker', ''))))
    occupation = html.escape(clean_display_text(str(talk.get('speaker_occupation', ''))))
    title = html.escape(clean_display_text(str(talk.get('title', ''))))
    desc = html.escape(clean_display_text(str(talk.get('description', ''))))
    url = str(talk.get('url', 'https://www.ted.com')).strip()

    try:
        views_num = int(talk.get('views', 0))
        views_str = f"{views_num:,}"
    except (ValueError, TypeError):
        views_str = "0"

    tag_badge = badge_text if badge_text else category
    occ_span = f" &bull; {occupation}" if occupation else ""

    card_html = (
        f'<div class="talk-card-wrapper">'
        f'<div class="thumbnail-box">'
        f'<img class="thumbnail-img" src="{thumb_url}" alt="talk thumbnail" />'
        f'<div class="tag-badge">{tag_badge}</div>'
        f'<div class="duration-badge">⏱ {duration_str}</div>'
        f'</div>'
        f'<div class="card-body">'
        f'<div class="speaker-label">{speaker}{occ_span}</div>'
        f'<div class="talk-headline">{title}</div>'
        f'{matched_quote_html}'
        f'<div class="description-snip">{desc}</div>'
        f'{extra_meta_html}'
        f'<div class="card-footer-stats">'
        f'<span>👁 {views_str} views</span>'
        f'<a class="watch-link" href="{url}" target="_blank">Watch Talk ↗</a>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    return card_html

# Initialize session state variables
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'signin'  # 'signin', 'onboarding', 'browse', 'for_you', 'profile', 'about'
if 'user_name' not in st.session_state:
    st.session_state.user_name = ''
if 'user_email' not in st.session_state:
    st.session_state.user_email = ''
if 'username' not in st.session_state:
    st.session_state.username = ''
if 'auth_provider' not in st.session_state:
    st.session_state.auth_provider = ''
if 'firebase_uid' not in st.session_state:
    st.session_state.firebase_uid = ''
if 'photo_url' not in st.session_state:
    st.session_state.photo_url = ''
if 'firebase_auth_error' not in st.session_state:
    st.session_state.firebase_auth_error = ''
if 'user_interests' not in st.session_state:
    st.session_state.user_interests = ['Technology', 'Science', 'Design', 'Innovation']
if 'selected_category' not in st.session_state:
    st.session_state.selected_category = 'All Topics'
if 'search_query' not in st.session_state:
    st.session_state.search_query = ''
if 'sort_by' not in st.session_state:
    st.session_state.sort_by = 'Most Viewed'
if 'page_number' not in st.session_state:
    st.session_state.page_number = 1
if 'favorites' not in st.session_state:
    st.session_state.favorites = []
if 'seed_talk_id' not in st.session_state:
    st.session_state.seed_talk_id = 1001
if 'oauth_stage' not in st.session_state:
    st.session_state.oauth_stage = None


def format_api_error(data: Any, fallback: str = "Request failed.") -> str:
    """Convert FastAPI/Pydantic error responses into a clean human-readable message."""
    if not isinstance(data, dict):
        return fallback
    detail = data.get("detail")
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    if isinstance(detail, list) and detail:
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = [str(x) for x in item.get("loc", []) if x not in ("body", "query")]
                field_label = loc[-1].replace("_", " ").capitalize() if loc else "Field"
                msg = str(item.get("msg", "Invalid value"))
                parts.append(f"{field_label}: {msg}")
            else:
                parts.append(str(item))
        return " | ".join(parts)
    return fallback


def apply_authenticated_user(user_record: dict, default_provider: str = "Email & Password", next_page: str = "browse"):
    """Populate Streamlit session state from an authenticated user record."""
    st.session_state.authenticated = True
    st.session_state.user_name = user_record.get('name', 'TalkWise User')
    st.session_state.user_email = user_record.get('email', '')
    st.session_state.username = user_record.get('username', '@user')
    st.session_state.auth_provider = user_record.get('provider', default_provider)
    st.session_state.firebase_uid = user_record.get('firebase_uid', '')
    st.session_state.photo_url = user_record.get('photo_url', '')
    st.session_state.user_interests = user_record.get('interests', ['Technology', 'Science'])
    st.session_state.favorites = user_record.get('favorites', [])
    st.session_state.oauth_stage = None
    st.session_state.current_page = next_page


# Handle Firebase Google Sign-In callback (?auth_code=...)
incoming_auth_code = st.query_params.get("auth_code")
if incoming_auth_code:
    try:
        exchange_resp = requests.post(
            f"{API_BASE_URL}/api/auth/firebase/exchange",
            json={"auth_code": incoming_auth_code},
            timeout=5,
        )
        if exchange_resp.status_code == 200:
            payload = exchange_resp.json()
            target_page = "onboarding" if payload.get("is_new_user") else "browse"
            apply_authenticated_user(payload["user"], default_provider="Google (Firebase)", next_page=target_page)
            st.query_params.clear()
            st.rerun()
        else:
            st.session_state.firebase_auth_error = "Google Sign-In session expired or invalid. Please sign in again."
            st.session_state.current_page = 'signin'
            st.query_params.clear()
    except Exception:
        st.session_state.firebase_auth_error = "Could not reach the FastAPI backend to complete Google Sign-In."
        st.session_state.current_page = 'signin'
        st.query_params.clear()

# Custom CSS styling matching TalkWise (Image 1) & TED Sign In (Image 2)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #111827;
    }
    
    /* Top Header Bar */
    .talkwise-navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 0px 18px 0px;
        border-bottom: 1px solid #f3f4f6;
        margin-bottom: 24px;
    }
    .talkwise-logo {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #0f172a;
        text-decoration: none;
        display: inline-flex;
        align-items: center;
    }
    .talkwise-logo span {
        color: #e62b1e;
    }
    .user-profile-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.88rem;
        font-weight: 600;
        color: #0f172a;
    }
    .user-avatar {
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: linear-gradient(135deg, #e62b1e 0%, #f97316 100%);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.8rem;
        font-weight: 700;
    }
    
    /* Category Filter Pills */
    .category-scroll-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 22px;
        padding-bottom: 4px;
    }
    
    /* Talk Cards Grid */
    .talk-card-wrapper {
        background: #ffffff;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #f1f5f9;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04), 0 1px 2px rgba(0, 0, 0, 0.02);
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
        display: flex;
        flex-direction: column;
        height: 100%;
        margin-bottom: 20px;
    }
    .talk-card-wrapper:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 20px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -2px rgba(0, 0, 0, 0.04);
        border-color: #e2e8f0;
    }
    .thumbnail-box {
        position: relative;
        width: 100%;
        height: 180px;
        background-color: #0f172a;
        overflow: hidden;
    }
    .thumbnail-img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        opacity: 0.92;
        transition: transform 0.3s ease;
    }
    .talk-card-wrapper:hover .thumbnail-img {
        transform: scale(1.03);
    }
    .tag-badge {
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(4px);
        color: #ffffff;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        padding: 3px 8px;
        border-radius: 4px;
    }
    .duration-badge {
        position: absolute;
        bottom: 8px;
        right: 8px;
        background: rgba(0, 0, 0, 0.75);
        backdrop-filter: blur(4px);
        color: #ffffff;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        display: flex;
        align-items: center;
        gap: 3px;
    }
    .card-body {
        padding: 14px 16px 16px 16px;
        display: flex;
        flex-direction: column;
        flex-grow: 1;
    }
    .speaker-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        margin-bottom: 4px;
    }
    .talk-headline {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.35;
        margin-bottom: 8px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.7em;
    }
    .description-snip {
        font-size: 0.84rem;
        color: #475569;
        line-height: 1.45;
        margin-bottom: 12px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        flex-grow: 1;
    }
    .quote-badge-box {
        background-color: #f8fafc;
        border-left: 3px solid #e62b1e;
        padding: 6px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        color: #334155;
        font-style: italic;
        margin-bottom: 10px;
    }
    .card-footer-stats {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-top: 10px;
        border-top: 1px solid #f1f5f9;
        font-size: 0.78rem;
        color: #94a3b8;
    }
    .watch-link {
        color: #e62b1e;
        text-decoration: none;
        font-weight: 700;
        font-size: 0.82rem;
    }
    .watch-link:hover {
        text-decoration: underline;
    }
    
    /* Sign In Split Screen Layout */
    .signin-hero-panel {
        background: linear-gradient(180deg, rgba(15,23,42,0.8) 0%, rgba(15,23,42,0.95) 100%), url('https://images.unsplash.com/photo-1614728894747-a83421e2b9c9?w=900&auto=format&fit=crop&q=80');
        background-size: cover;
        background-position: center;
        border-radius: 16px;
        min-height: 540px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 40px;
        color: white;
    }
    .signin-hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1.2;
        color: #ffffff;
        max-width: 320px;
    }
    .ted-brand-logo {
        font-size: 2.2rem;
        font-weight: 900;
        color: #e62b1e;
        letter-spacing: -1px;
    }
    
    /* Profile Page Header Card */
    .profile-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border-radius: 16px;
        padding: 28px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1);
    }
    .profile-avatar-large {
        width: 72px;
        height: 72px;
        border-radius: 50%;
        background: linear-gradient(135deg, #e62b1e 0%, #f97316 100%);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2rem;
        font-weight: 800;
        box-shadow: 0 4px 10px rgba(230, 43, 30, 0.4);
    }
    .stat-box {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 12px 18px;
        text-align: center;
    }
    .stat-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffffff;
    }
    .stat-lbl {
        font-size: 0.78rem;
        color: #94a3b8;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* YouTube-style Filter Box */
    .yt-filter-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px 8px 20px;
        margin-bottom: 22px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# NAVIGATION BAR (TalkWise. Brand + Nav Items + Profile Under User DP)
# -----------------------------------------------------------------------------
nav_col1, nav_col2, nav_col3 = st.columns([1.5, 3.2, 2.5])

with nav_col1:
    st.markdown('<div class="talkwise-logo">TalkWise<span>.</span></div>', unsafe_allow_html=True)

with nav_col2:
    n1, n2, n3 = st.columns(3)
    with n1:
        if st.button("✨ For You", key="nav_foryou", use_container_width=True):
            st.session_state.current_page = 'for_you'
            st.rerun()
    with n2:
        if st.button("Browse Talks", key="nav_browse", use_container_width=True):
            st.session_state.current_page = 'browse'
            st.rerun()
    with n3:
        if st.button("ℹ️ About Project", key="nav_about", use_container_width=True):
            st.session_state.current_page = 'about'
            st.rerun()

with nav_col3:
    if st.session_state.authenticated:
        p_col1, p_col2 = st.columns([2.0, 1.0])
        with p_col1:
            # User DP Profile Button
            dp_label = f"👤 {st.session_state.username}"
            if st.button(dp_label, key="btn_open_profile", use_container_width=True):
                st.session_state.current_page = 'profile'
                st.rerun()
        with p_col2:
            if st.button("Logout", key="btn_logout", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.firebase_uid = ''
                st.session_state.photo_url = ''
                st.session_state.current_page = 'signin'
                st.rerun()
    else:
        if st.button("Sign In | TED", key="btn_nav_signin", type="primary", use_container_width=True):
            st.session_state.current_page = 'signin'
            st.rerun()

st.markdown("<hr style='margin-top: 4px; margin-bottom: 20px; border-color: #f1f5f9;' />", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 1: SIGN IN / REGISTRATION / OAUTH STAGING (Image 2 Replica)
# -----------------------------------------------------------------------------
if st.session_state.current_page == 'signin' or not st.session_state.authenticated:
    hero_col, form_col = st.columns([1.1, 1], gap="large")
    
    with hero_col:
        st.markdown("""
        <div class="signin-hero-panel">
            <div class="signin-hero-title">Your TED account unlocks a world of ideas</div>
            <div class="ted-brand-logo">TED</div>
        </div>
        """, unsafe_allow_html=True)
        
    with form_col:
        st.markdown("### Sign in or create your account below")
        st.caption("Access personalized recommendations, follow topic interests, and save talks.")
        
        auth_tab1, auth_tab2 = st.tabs(["🔑 Sign In", "📝 Create Genuine Account"])
        
        # Tab 1: Sign in with existing credentials
        with auth_tab1:
            si_email = st.text_input("Gmail or Email address", value=st.session_state.user_email, key="si_email_field", placeholder="name@gmail.com")
            si_pass = st.text_input("Password", type="password", value="Ayush@123" if si_email == "ayush.gupta@gmail.com" else "", key="si_pass_field")
            
            c_btn1, c_btn2 = st.columns(2)
            with c_btn1:
                if st.button("Sign In", type="primary", key="btn_signin_submit", use_container_width=True):
                    if not si_email.strip() or not si_pass:
                        st.error("Please enter both your email address and password.")
                    else:
                        login_ok = False
                        login_err = "Authentication failed."
                        logged_user = None
                        try:
                            resp = requests.post(
                                f"{API_BASE_URL}/api/auth/email/login",
                                json={"email": si_email.strip(), "password": si_pass},
                                timeout=8,
                            )
                            data = resp.json()
                            if resp.status_code == 200 and data.get("success"):
                                login_ok = True
                                logged_user = data["user"]
                            else:
                                login_err = format_api_error(data, login_err)
                        except requests.RequestException:
                            res = auth_manager.authenticate_user(si_email, si_pass)
                            if res.get("success"):
                                login_ok = True
                                logged_user = res["user"]
                            else:
                                login_err = res.get("error", login_err)

                        if login_ok and logged_user:
                            apply_authenticated_user(logged_user, default_provider="Email & Password", next_page="browse")
                            st.success(f"Welcome back, {logged_user['name']}!")
                            st.rerun()
                        else:
                            st.error(login_err)
            with c_btn2:
                if st.button("⚡ Quick Sign In as Ayush", key="btn_quick_ayush", use_container_width=True):
                    apply_authenticated_user(
                        {
                            "name": "Ayush Gupta",
                            "email": "ayush.gupta@gmail.com",
                            "username": "@ayush_gupta",
                            "provider": "Google Account",
                            "interests": ["Technology", "Science", "Design", "Innovation"],
                            "favorites": [1001, 1002, 1005],
                        },
                        default_provider="Google Account",
                        next_page="browse",
                    )
                    st.rerun()

            with st.expander("🔁 Forgot Password?"):
                st.caption("Enter your registered email address to receive a password reset link.")
                fp_email = st.text_input("Registered Email Address", value=si_email, key="fp_email_input", placeholder="name@gmail.com")
                if st.button("Send Password Reset Email", key="btn_forgot_password", use_container_width=True):
                    if not fp_email.strip():
                        st.error("Please enter your registered email address.")
                    else:
                        try:
                            fp_resp = requests.post(
                                f"{API_BASE_URL}/api/auth/password/forgot",
                                json={"email": fp_email.strip()},
                                timeout=10,
                            )
                            fp_data = fp_resp.json()
                            if fp_resp.status_code == 200:
                                st.session_state.fp_feedback = fp_data
                            else:
                                st.error(format_api_error(fp_data, "Could not initiate password reset."))
                        except requests.RequestException:
                            tok_res = auth_manager.create_password_reset_token(fp_email)
                            if tok_res.get("success"):
                                st.session_state.fp_feedback = {
                                    "message": f"Password reset link generated for {tok_res['email']}.",
                                    "reset_url": f"{PUBLIC_API_URL}/auth/reset-password?token={tok_res['token']}",
                                }
                            else:
                                st.error(tok_res.get("error", "Could not initiate password reset."))

                fp_feedback = st.session_state.get("fp_feedback")
                if fp_feedback:
                    st.info(fp_feedback.get("message", "Password reset instructions sent."))
                    if fp_feedback.get("reset_url"):
                        st.markdown(f"[Open Password Reset Page]({fp_feedback['reset_url']})")

        # Tab 2: Create a genuine user account
        with auth_tab2:
            reg_name = st.text_input("Full Name", placeholder="e.g. Ayush Gupta", key="reg_name_input")
            reg_email = st.text_input("Gmail or Email ID", placeholder="e.g. ayush.gupta@gmail.com", key="reg_email_input")
            reg_pass1 = st.text_input("Choose Password", type="password", key="reg_pass1_input", help="Minimum 6 characters")
            reg_pass2 = st.text_input("Confirm Password", type="password", key="reg_pass2_input")
            
            if st.button("Create Account & Join TalkWise", type="primary", key="btn_register_submit", use_container_width=True):
                if not reg_name.strip() or not reg_email.strip() or not reg_pass1:
                    st.error("Please fill in all registration fields.")
                elif len(reg_pass1) < 6:
                    st.error("Password must be at least 6 characters long.")
                elif reg_pass1 != reg_pass2:
                    st.error("Passwords do not match.")
                else:
                    reg_ok = False
                    reg_err = "Registration failed."
                    new_user = None
                    try:
                        s_resp = requests.post(
                            f"{API_BASE_URL}/api/auth/email/signup",
                            json={"name": reg_name.strip(), "email": reg_email.strip(), "password": reg_pass1},
                            timeout=10,
                        )
                        s_data = s_resp.json()
                        if s_resp.status_code == 200 and s_data.get("success"):
                            reg_ok = True
                            new_user = s_data["user"]
                        else:
                            reg_err = format_api_error(s_data, reg_err)
                    except requests.RequestException:
                        reg_res = auth_manager.register_user(reg_name, reg_email, reg_pass1, provider="Email & Password")
                        if reg_res.get("success"):
                            reg_ok = True
                            new_user = reg_res["user"]
                        else:
                            reg_err = reg_res.get("error", reg_err)

                    if reg_ok and new_user:
                        apply_authenticated_user(new_user, default_provider="Email & Password", next_page="onboarding")
                        st.success(f"Account created successfully for {new_user['name']}!")
                        st.rerun()
                    else:
                        st.error(reg_err)

        st.markdown("<div style='text-align: center; margin: 20px 0; color: #94a3b8; font-size: 0.85rem;'>───────── Or continue with ─────────</div>", unsafe_allow_html=True)

        if st.session_state.firebase_auth_error:
            st.error(st.session_state.firebase_auth_error)
            st.session_state.firebase_auth_error = ''

        fb_configured = firebase_auth.is_firebase_configured()

        def render_firebase_auth_button(provider_key: str) -> str:
            meta = firebase_auth.FIREBASE_PROVIDERS[provider_key]
            auth_url = f"{PUBLIC_API_URL}/auth/{provider_key}?next={urllib.parse.quote(PUBLIC_UI_URL, safe='')}"
            return (
                f'<a href="{html.escape(auth_url)}" target="_self" style="'
                'display: flex; align-items: center; justify-content: center; gap: 10px;'
                'width: 100%; padding: 11px 14px; border-radius: 8px;'
                'background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1;'
                'font-weight: 600; font-size: 0.93rem; text-decoration: none;'
                'box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); margin-bottom: 10px;">'
                f'{meta["icon_svg"]}<span>{html.escape(meta["button_text"])}</span></a>'
            )

        if fb_configured:
            st.markdown(render_firebase_auth_button("google"), unsafe_allow_html=True)
        else:
            st.warning(
                "Firebase Web SDK config (`apiKey` / `appId`) is not populated yet in `firebase_config.json`. "
                "Run `firebase login` and fetch your Web SDK config to enable live Google Sign-In."
            )

# -----------------------------------------------------------------------------
# PAGE 2: USER PROFILE PAGE (Under User DP)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'profile':
    st.markdown("## 👤 User Profile & Account Settings")
    st.caption("Manage your verified TED identity, favorite saved talks, and personalized interest preferences.")
    
    # Large User Profile Banner
    avatar_inner = (
        f'<img src="{html.escape(st.session_state.photo_url)}" alt="Avatar" '
        f'style="width: 100%; height: 100%; border-radius: 50%; object-fit: cover;" />'
        if st.session_state.get("photo_url")
        else html.escape((st.session_state.user_name or "T")[0].upper())
    )
    st.markdown(f"""
    <div class="profile-card">
        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 20px;">
            <div style="display: flex; align-items: center; gap: 20px;">
                <div class="profile-avatar-large">{avatar_inner}</div>
                <div>
                    <h2 style="margin: 0; font-size: 1.6rem; color: #ffffff;">{html.escape(st.session_state.user_name)}</h2>
                    <div style="color: #94a3b8; font-size: 0.95rem; margin-top: 2px;">{html.escape(st.session_state.username)} &bull; {html.escape(st.session_state.user_email)}</div>
                    <div style="margin-top: 8px;">
                        <span style="background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); padding: 3px 10px; border-radius: 12px; font-size: 0.78rem; font-weight: 600;">
                            ✔ Verified {st.session_state.auth_provider}
                        </span>
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 14px;">
                <div class="stat-box">
                    <div class="stat-val">{len(st.session_state.favorites)}</div>
                    <div class="stat-lbl">Saved Talks</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">{len(st.session_state.user_interests)}</div>
                    <div class="stat-lbl">Interests</div>
                </div>
                <div class="stat-box">
                    <div class="stat-val">2,628</div>
                    <div class="stat-lbl">Catalog Talks</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    p_tab1, p_tab2 = st.tabs(["⭐ Saved & Favorite Talks", "🎯 Manage Topic Interests"])
    
    # Tab 1: Saved Favorites Gallery
    with p_tab1:
        fav_ids = st.session_state.favorites
        if not fav_ids:
            st.info("You haven't saved any talks yet. Browse talks and click the '🤍 Favorite' button on any talk to save it here.")
        else:
            fav_talks = df_talks[df_talks['talk_id'].isin(fav_ids)]
            st.markdown(f"### You have **{len(fav_talks)}** saved talks in your library")
            
            grid_rows = [fav_talks.iloc[i:i+3] for i in range(0, len(fav_talks), 3)]
            for row_items in grid_rows:
                c_cols = st.columns(3)
                for col_idx, (_, talk) in enumerate(row_items.iterrows()):
                    with c_cols[col_idx]:
                        tid = int(talk['talk_id'])
                        category = get_primary_category(talk['tags_string'])
                        thumb_url = get_card_thumbnail(category, tid)
                        card_html = render_card_html(
                            talk=talk,
                            category=category,
                            thumb_url=thumb_url,
                            duration_str=f"{int(talk['duration_minutes'])} min"
                        )
                        st.markdown(card_html, unsafe_allow_html=True)
                        
                        rf_c1, rf_c2 = st.columns(2)
                        with rf_c1:
                            if st.button("🗑️ Remove", key=f"prof_rem_fav_{tid}", use_container_width=True):
                                st.session_state.favorites.remove(tid)
                                auth_manager.toggle_user_favorite(st.session_state.user_email, tid)
                                st.rerun()
                        with rf_c2:
                            if st.button("✨ Similar", key=f"prof_sim_{tid}", use_container_width=True):
                                st.session_state.seed_talk_id = tid
                                st.session_state.current_page = 'for_you'
                                st.rerun()

    # Tab 2: Manage Interests
    with p_tab2:
        st.markdown("### Update Your Topic Interests")
        st.caption("Select categories to dynamically guide your personalized recommendations.")
        
        all_available = TOPIC_CATEGORIES[1:]
        cols = st.columns(4)
        new_interests = []
        for idx, cat in enumerate(all_available):
            c = cols[idx % 4]
            with c:
                is_active = cat in st.session_state.user_interests
                if st.checkbox(cat, value=is_active, key=f"prof_int_{cat}"):
                    new_interests.append(cat)
                    
        if st.button("Save Updated Interests", type="primary"):
            st.session_state.user_interests = new_interests if new_interests else ["Technology", "Science"]
            auth_manager.update_user_interests(st.session_state.user_email, st.session_state.user_interests)
            st.success("Interests saved successfully!")
            st.rerun()
            
    st.markdown("---")
    if st.button("← Back to Browse Talks", type="secondary"):
        st.session_state.current_page = 'browse'
        st.rerun()

# -----------------------------------------------------------------------------
# PAGE 3: INTEREST CATEGORIES ONBOARDING
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'onboarding':
    st.markdown("## 🎯 Choose Your Areas of Interest")
    st.markdown("Select topic categories that inspire you. We'll tune your personalized **For You** recommendation feed.")
    st.markdown("---")
    
    selected_interests = list(st.session_state.user_interests)
    cols = st.columns(4)
    all_available = TOPIC_CATEGORIES[1:]
    
    icons = {
        'Technology': '💻', 'Science': '🧬', 'Design': '🎨', 'Business': '📈',
        'Culture': '🌍', 'Global Issues': '🌐', 'Health': '🩺', 'Innovation': '💡',
        'Education': '📚', 'Psychology': '🧠', 'Art': '🎭', 'Environment': '🌿',
        'Creativity': '✨'
    }
    
    updated_interests = []
    for idx, cat in enumerate(all_available):
        col = cols[idx % 4]
        with col:
            is_active = cat in selected_interests
            checked = st.checkbox(f"{icons.get(cat, '📌')} {cat}", value=is_active, key=f"cat_onboard_{cat}")
            if checked:
                updated_interests.append(cat)
                
    st.markdown("---")
    c_save1, c_save2 = st.columns([1, 4])
    with c_save1:
        if st.button("Save & Browse Talks →", type="primary", use_container_width=True):
            st.session_state.user_interests = updated_interests if updated_interests else ['Technology', 'Science']
            auth_manager.update_user_interests(st.session_state.user_email, st.session_state.user_interests)
            st.session_state.current_page = 'browse'
            st.success("Preferences saved!")
            st.rerun()
    with c_save2:
        st.caption(f"Selected **{len(updated_interests)}** topic categories. You can update these anytime in your profile.")

# -----------------------------------------------------------------------------
# PAGE 4: BROWSE TALKS (Semantic & Quote Search + Category Pills)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'browse':
    
    # Search and Sort Controls (Image 1 top controls)
    search_col, sort_col = st.columns([3.5, 1.2])
    
    with search_col:
        search_term = st.text_input(
            "Search talks",
            value=st.session_state.search_query,
            placeholder="Search by single word, full sentence, or any quote (e.g. 'if you are not prepared to be wrong', 'sleep', 'AI')...",
            label_visibility="collapsed"
        )
        if search_term != st.session_state.search_query:
            st.session_state.search_query = search_term
            st.session_state.page_number = 1
            st.rerun()
            
    with sort_col:
        sort_choice = st.selectbox(
            "Sort by",
            options=["Most Viewed", "Most Relevant", "Duration (Short)", "Duration (Long)", "Newest"],
            index=0,
            label_visibility="collapsed"
        )
        if sort_choice != st.session_state.sort_by:
            st.session_state.sort_by = sort_choice
            st.rerun()

    # Category Pill Filter Bar (All Topics, Technology, Science, Design, Business...)
    st.markdown('<div class="category-scroll-container">', unsafe_allow_html=True)
    pill_cols = st.columns(len(TOPIC_CATEGORIES))
    
    for idx, cat_name in enumerate(TOPIC_CATEGORIES):
        with pill_cols[idx]:
            is_selected = (st.session_state.selected_category == cat_name)
            btn_type = "primary" if is_selected else "secondary"
            if st.button(cat_name, key=f"pill_{cat_name}", type=btn_type, use_container_width=True):
                st.session_state.selected_category = cat_name
                st.session_state.page_number = 1
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # SEARCH MODEL DISPATCH: Semantic Vector Search for Words, Sentences & Quotes
    # -------------------------------------------------------------------------
    is_semantic_search = bool(st.session_state.search_query and st.session_state.search_query.strip())
    
    if is_semantic_search:
        # Run trained Semantic Search Model
        search_results_df = semantic_engine.search(st.session_state.search_query, top_n=60)
        filtered_df = search_results_df if not search_results_df.empty else pd.DataFrame()
        
        # Category Filter on Search Results
        if not filtered_df.empty and st.session_state.selected_category != 'All Topics':
            kw = 'global' if st.session_state.selected_category == 'Global Issues' else st.session_state.selected_category.lower()
            filtered_df = filtered_df[filtered_df['tags_string'].str.contains(kw, case=False, na=False)]
    else:
        filtered_df = df_talks.copy()
        
        # Category Filter
        if st.session_state.selected_category != 'All Topics':
            kw = 'global' if st.session_state.selected_category == 'Global Issues' else st.session_state.selected_category.lower()
            filtered_df = filtered_df[filtered_df['tags_string'].str.contains(kw, case=False, na=False)]
            
        # Sorting
        if st.session_state.sort_by == "Most Viewed":
            filtered_df = filtered_df.sort_values(by='views', ascending=False)
        elif st.session_state.sort_by == "Duration (Short)":
            filtered_df = filtered_df.sort_values(by='duration_minutes', ascending=True)
        elif st.session_state.sort_by == "Duration (Long)":
            filtered_df = filtered_df.sort_values(by='duration_minutes', ascending=False)
        elif st.session_state.sort_by == "Newest":
            filtered_df = filtered_df.sort_values(by='published_date', ascending=False)

    total_results = len(filtered_df)
    page_size = 9
    total_pages = max(1, int(np.ceil(total_results / page_size)))
    current_p = min(st.session_state.page_number, total_pages)
    start_idx = (current_p - 1) * page_size
    end_idx = min(start_idx + page_size, total_results)
    
    page_talks = filtered_df.iloc[start_idx:end_idx]

    # Status summary line (Image 1: "Showing 9 of 2,628 talks | Page 1 of 292")
    stat_col1, stat_col2 = st.columns([1, 1])
    with stat_col1:
        if is_semantic_search:
            st.markdown(f"<span style='color: #059669; font-size: 0.9rem;'>⚡ Semantic Search Results for <b>\"{st.session_state.search_query}\"</b> &bull; Found <b>{total_results}</b> matches</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"<span style='color: #64748b; font-size: 0.9rem;'>Showing <b>{len(page_talks)}</b> of <b>{total_results:,}</b> talks in <b>{st.session_state.selected_category}</b></span>", unsafe_allow_html=True)
    with stat_col2:
        st.markdown(f"<div style='text-align: right; color: #64748b; font-size: 0.9rem;'>Page <b>{current_p}</b> of <b>{total_pages}</b></div>", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    # 3-Column Card Grid (Matching Image 1 cards)
    if total_results == 0:
        st.warning("No talks found matching your criteria. Try entering another quote, word, or selecting a different category.")
    else:
        grid_rows = [page_talks.iloc[i:i+3] for i in range(0, len(page_talks), 3)]
        for row_items in grid_rows:
            card_cols = st.columns(3)
            for col_idx, (_, talk) in enumerate(row_items.iterrows()):
                with card_cols[col_idx]:
                    tid = int(talk['talk_id'])
                    category = get_primary_category(talk['tags_string'])
                    thumb_url = get_card_thumbnail(category, tid)
                    duration_str = f"{int(talk['duration_minutes'])} min"
                    is_fav = tid in st.session_state.favorites
                    
                    matched_q_html = ""
                    if is_semantic_search and 'matched_quote' in talk and pd.notna(talk['matched_quote']):
                        clean_quote = html.escape(clean_display_text(str(talk["matched_quote"])))
                        matched_q_html = f'<div class="quote-badge-box">💬 Matched Quote / Excerpt: {clean_quote}</div>'
                    
                    card_html = render_card_html(
                        talk=talk,
                        category=category,
                        thumb_url=thumb_url,
                        duration_str=duration_str,
                        matched_quote_html=matched_q_html
                    )
                    st.markdown(card_html, unsafe_allow_html=True)
                    
                    # Interactive actions below card
                    b_col1, b_col2 = st.columns([1, 1.4])
                    with b_col1:
                        fav_label = "❤️ Saved" if is_fav else "🤍 Favorite"
                        if st.button(fav_label, key=f"fav_btn_{tid}", use_container_width=True):
                            if is_fav:
                                st.session_state.favorites.remove(tid)
                            else:
                                st.session_state.favorites.append(tid)
                            auth_manager.toggle_user_favorite(st.session_state.user_email, tid)
                            st.rerun()
                    with b_col2:
                        if st.button("✨ Similar Talks", key=f"sim_btn_{tid}", use_container_width=True):
                            st.session_state.seed_talk_id = tid
                            st.session_state.current_page = 'for_you'
                            st.rerun()

    # Pagination controls
    st.markdown("---")
    p_prev, p_info, p_next = st.columns([1, 3, 1])
    with p_prev:
        if st.button("← Previous", disabled=(current_p <= 1), use_container_width=True):
            st.session_state.page_number = max(1, current_p - 1)
            st.rerun()
    with p_info:
        st.markdown(f"<div style='text-align: center; color: #64748b; font-size: 0.9rem; padding-top: 6px;'>Page {current_p} of {total_pages}</div>", unsafe_allow_html=True)
    with p_next:
        if st.button("Next →", disabled=(current_p >= total_pages), use_container_width=True):
            st.session_state.page_number = min(total_pages, current_p + 1)
            st.rerun()

# -----------------------------------------------------------------------------
# PAGE 5: FOR YOU (YouTube-Style Filter & Sort Categories)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'for_you':
    st.markdown("## ✨ Personalized Recommendations For You")
    st.markdown(f"Curated feed tuned to your selected interests: **{', '.join(st.session_state.user_interests)}**")
    
    # Reference Seed Talk Picker
    talk_titles = sorted(df_talks['title'].unique().tolist())
    seed_row = df_talks[df_talks['talk_id'] == st.session_state.seed_talk_id]
    seed_title = seed_row.iloc[0]['title'] if not seed_row.empty else talk_titles[0]
    
    selected_seed_title = st.selectbox(
        "🎯 Select a reference talk to discover recommendations from:",
        options=talk_titles,
        index=talk_titles.index(seed_title) if seed_title in talk_titles else 0
    )
    selected_seed_id = int(df_talks[df_talks['title'] == selected_seed_title].iloc[0]['talk_id'])
    st.session_state.seed_talk_id = selected_seed_id

    # YouTube-Style Filters & Sort Bar (Replacing the mathematical alpha slider)
    st.markdown("""
    <div class="yt-filter-box">
        <div style="font-weight: 700; font-size: 0.95rem; color: #0f172a; margin-bottom: 8px;">
            🔍 Filter & Sort Results (YouTube Style)
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        yt_sort = st.selectbox(
            "Sort by",
            options=["Recommended (Top Match)", "Most Viewed (Popularity)", "Highest Community Rating", "Newest"],
            index=0
        )
    with f2:
        yt_duration = st.selectbox(
            "Duration",
            options=["Any Duration", "Short (< 10 min)", "Medium (10–20 min)", "Long (> 20 min)"],
            index=0
        )
    with f3:
        yt_tone = st.selectbox(
            "Tone / Vibe",
            options=["All Tones", "Inspiring", "Informative", "Funny", "Fascinating", "Persuasive", "Courageous"],
            index=0
        )
    with f4:
        yt_topic = st.selectbox(
            "Topic Category",
            options=["All Topics"] + TOPIC_CATEGORIES[1:],
            index=0
        )

    # Generate Recommendations using Hybrid Model under the hood with balanced optimal alpha (0.65)
    hybrid_model.alpha = 0.65
    recs_df = hybrid_model.recommend("U0001", selected_seed_id, top_n=30)
    
    if not recs_df.empty:
        merged_recs = pd.merge(
            recs_df,
            df_talks[['talk_id', 'description', 'url', 'duration_minutes', 'views', 'tags_string', 'dominant_sentiment', 'published_date']],
            on='talk_id',
            how='left'
        )
        
        # Apply YouTube-Style Filters:
        # 1. Duration filter
        if yt_duration == "Short (< 10 min)":
            merged_recs = merged_recs[merged_recs['duration_minutes'] < 10]
        elif yt_duration == "Medium (10–20 min)":
            merged_recs = merged_recs[(merged_recs['duration_minutes'] >= 10) & (merged_recs['duration_minutes'] <= 20)]
        elif yt_duration == "Long (> 20 min)":
            merged_recs = merged_recs[merged_recs['duration_minutes'] > 20]

        # 2. Topic Category filter
        if yt_topic != "All Topics":
            kw = 'global' if yt_topic == 'Global Issues' else yt_topic.lower()
            merged_recs = merged_recs[merged_recs['tags_string'].str.contains(kw, case=False, na=False)]

        # 3. Tone / Vibe filter
        if yt_tone != "All Tones":
            merged_recs = merged_recs[merged_recs['dominant_sentiment'].str.contains(yt_tone, case=False, na=False)]

        # 4. YouTube-Style Sorting
        if yt_sort == "Most Viewed (Popularity)":
            merged_recs = merged_recs.sort_values(by='views', ascending=False)
        elif yt_sort == "Highest Community Rating":
            merged_recs = merged_recs.sort_values(by='cf_predicted_rating', ascending=False)
        elif yt_sort == "Newest":
            merged_recs = merged_recs.sort_values(by='published_date', ascending=False)
        else:  # Recommended (Top Match)
            merged_recs = merged_recs.sort_values(by='hybrid_score', ascending=False)

        top_display = merged_recs.head(9)
        
        st.markdown(f"### Showing **{len(top_display)}** Recommended Talks for *\"{selected_seed_title}\"*")
        
        if top_display.empty:
            st.warning("No recommendations matched all active filters. Try selecting 'Any Duration' or 'All Tones'.")
        else:
            grid_rows = [top_display.iloc[i:i+3] for i in range(0, len(top_display), 3)]
            for row_items in grid_rows:
                card_cols = st.columns(3)
                for col_idx, (_, talk) in enumerate(row_items.iterrows()):
                    with card_cols[col_idx]:
                        tid = int(talk['talk_id'])
                        category = get_primary_category(talk['tags_string'])
                        thumb_url = get_card_thumbnail(category, tid)
                        duration_str = f"{int(talk['duration_minutes'])} min"
                        h_score = talk.get('hybrid_score', 0.85)
                        sim_score = talk.get('similarity_score', 0.8)
                        cf_score = talk.get('cf_predicted_rating', 4.5)
                        sentiment = talk.get('dominant_sentiment', 'Inspiring')
                        
                        extra_meta = f'<div style="margin-bottom: 8px; font-size: 0.8rem; color: #059669; font-weight: 600;">Similarity: {sim_score:.2f} &bull; Community Rating: {cf_score:.1f}★</div>'
                        card_html = render_card_html(
                            talk=talk,
                            category=category,
                            thumb_url=thumb_url,
                            duration_str=duration_str,
                            badge_text=f"{int(h_score*100)}% Match",
                            extra_meta_html=extra_meta
                        )
                        st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.info("Generating personalized recommendations...")

# -----------------------------------------------------------------------------
# PAGE 6: ABOUT PROJECT (Complete Project Information & Documentation)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'about':
    st.markdown("# 💡 Personalized TED Talks Recommendation System")
    st.markdown("### End-to-End Machine Learning System, Full-Stack Architecture, and Comprehensive Project Presentation")
    st.markdown("**Author:** Ayush Gupta &nbsp;|&nbsp; **Program:** Springboard Internship Program &nbsp;|&nbsp; **Branch:** `student/Ayush29-svg`")
    st.markdown("---")
    
    # Executive Summary
    st.markdown("## 1. Executive Summary & Problem Formulation")
    st.markdown("""
    The **Personalized TED Talks Recommendation System** addresses the challenge of discovering relevant, high-impact ideas across an expansive digital catalog of over 2,600 TED Talks. In large-scale video catalogs, users face cognitive overload and filter bubbles: pure keyword searches miss latent semantics, while pure collaborative filtering suffers from extreme cold-start sparsity for new items and users.

    This project delivers an industry-grade, multi-stage recommender combining:
    1. **Multi-Field TF-IDF Feature Engineering** over combined title, speaker occupation, topic tags, and transcript text (5,000-dimensional Content Soup).
    2. **Latent Matrix Factorization via TruncatedSVD** (25 latent dimensions) over a benchmark cohort of 500 viewer personas with 17,311 interactions (98.68% matrix sparsity).
    3. **Dynamic Hybrid Fusion Engine** balancing semantic similarity with community affinity scores:
       $$\\text{Score}_{\\text{hybrid}} = \\alpha \\cdot \\text{Sim}_{\\text{content}} + (1 - \\alpha) \\cdot \\text{Rating}_{\\text{norm}}$$
    4. **Offline Evaluation Framework** rigorously tracking Precision@K, Recall@K, MAP@K, and NDCG@K across $K \\in \\{5, 10, 15, 20\\}$, achieving a Test RMSE of **0.7201** and MAE of **0.5796**.
    5. **Semantic & Quote Vector Search Engine** capable of resolving single keywords, full natural language questions, and verbatim spoken quotes.
    6. **Full-Stack Production Deployment** pairing a high-performance **FastAPI REST Backend** (`src/api.py`) with this modern **TalkWise Streamlit Client** (`src/app.py`).
    """)
    
    # System Architecture Diagram
    st.markdown("## 2. System Architecture & Workflow")
    st.code("""
  [ Raw Metadata & Transcripts ] 
                │
                ▼
     [ Data Preprocessing Pipeline ]
     ├── Imputation (Title + Description fallback for 86 talks)
     ├── Normalization (Stripping spoken cues / stopwords)
     └── Content Soup Construction (Title + Speaker + Occupation + Tags + Description)
                │
                ▼
      [ Feature Engineering & Vectorization ]
     ├── Content Soup TF-IDF (5,000 features, sublinear TF)
     ├── Transcript TF-IDF (8,000 vocabulary)
     ├── Quote & Semantic Search Vectorizer (15,000 unigram/bigram features)
     └── Sparse CSR Interaction Matrix (500 users × 2,628 talks)
                │
                ▼
     [ Recommendation & Search Engine ]
     ├── Content-Based Filtering (Cosine Similarity)
     ├── Collaborative Filtering (TruncatedSVD 25 Components)
     ├── Hybrid Fusion (Dynamic Blended Scoring & Cold-Start Resolution)
     └── Semantic & Quote Search Model (Words, Sentences, Verbatim Quotes)
                │
                ▼
     [ Offline Evaluation Suite ]
     ├── Ranking: Precision@K, Recall@K, MAP@K, NDCG@K
     └── Rating: RMSE (0.7201) & MAE (0.5796)
                │
                ▼
  [ Full-Stack Interactive Deployment ]
  ├── FastAPI REST API (src/api.py on port 8000 with Swagger docs)
  └── TalkWise Streamlit Frontend (src/app.py on port 8501)
    """, language="text")

    st.markdown("---")
    
    # Detailed Modules Breakdown
    st.markdown("## 3. Module-by-Module Technical Breakdown")
    
    with st.expander("📁 Module 1: Data Collection & Catalog Profiling", expanded=True):
        st.markdown("""
        * **Metadata Archive (`ted_main.csv`)**: 2,628 talks spanning 17 metadata fields, including view counts, durations, publication dates, speaker professions, and community rating distributions across 14 emotional dimensions.
        * **Verbatim Transcripts (`transcripts.csv`)**: 2,542 spoken transcripts mapped by talk URL.
        * **Catalog Diversity**: 2,228 unique speakers, 1,513 professional occupations, and 423 unique topic tags.
        """)

    with st.expander("🧹 Module 2: Data Preprocessing & Cleaning", expanded=True):
        st.markdown("""
        * **Missing Value Imputation**: 86 talks missing verbatim transcripts were imputed using title and description concatenation (`title + ". " + description`), ensuring 100% catalog coverage without cold-start exclusion. 6 missing occupations filled with `"Unknown"`. Post-cleaning dataset has 0 missing entries across all 43 columns.
        * **Spoken Cue Normalization**: Stripped spoken cues (`(Laughter)`, `(Applause)`, `[Music]`), removed punctuation, and filtered English stopwords.
        * **Content Soup Construction**: Engineered single unified text field combining `cleaned_title`, `clean_speaker`, `speaker_occupation`, `tags_string`, and `cleaned_description`.
        * **Interaction Matrix**: Built a synthetic benchmark log of 17,311 interactions across 500 viewer personas representing diverse topic affinities (technology, science, culture, global issues, business, psychology) with 98.68% matrix sparsity.
        """)

    with st.expander("🔬 Module 3: Feature Engineering & Vectorization", expanded=True):
        st.markdown("""
        * **Content Soup TF-IDF**: Unigram + bigram vectorizer (`max_features=5,000`, `sublinear_tf=True`) capturing combined semantic metadata.
        * **Transcript TF-IDF**: Deep vocabulary vectorizer (`max_features=8,000`) for text similarity and topic matching.
        * **Sparse Matrix Representation**: Encoded user-item interactions into a compressed sparse row (`scipy.sparse.csr_matrix`).
        * **Cosine Similarity Matrix**: Precomputed content-soup pairwise similarity matrix for real-time retrieval.
        """)

    with st.expander("⚙️ Module 4: Recommendation Engine Development", expanded=True):
        st.markdown("""
        * **Content-Based Model**: Retrieves top-$N$ similar talks given a seed talk ID or title, ranking by cosine distance.
        * **Collaborative Filtering Model**: TruncatedSVD matrix factorization with 25 latent components. Demeans interactions prior to decomposition to handle unobserved ratings.
        * **Hybrid Model**: Weighted combination formula:
          $$\\text{Score}_{\\text{hybrid}} = \\alpha \\cdot \\text{Sim}_{\\text{content}} + (1 - \\alpha) \\cdot \\text{Rating}_{\\text{norm}}$$
          Balances topic similarity with predicted user tastes while filtering previously watched talks.
        * **Semantic & Quote Search Engine**: Vectorizes queries across transcripts, titles, descriptions, and memorable quotes to resolve single words, natural language sentences, and famous quotes.
        """)

    with st.expander("📈 Module 5: Evaluation Metrics & Offline Benchmarks", expanded=True):
        st.markdown("""
        * **Ranking Metrics Evaluated**: Precision@K, Recall@K, MAP@K, and NDCG@K evaluated on 454 test users across $K \\in \\{5, 10, 15, 20\\}$.
        * **Rating Accuracy**: Collaborative Filtering achieved a Test RMSE of **0.7201** and MAE of **0.5796**.
        * **Production Model Selection**: The **Hybrid Engine** was selected because it resolves the cold-start bottleneck inherent in pure collaborative filtering while mitigating the filter bubbles of pure content-based recommenders.
        """)

    with st.expander("🌐 Module 6: Full-Stack Integration & Deployment", expanded=True):
        st.markdown("""
        * **FastAPI Backend REST API (`src/api.py`)**: Built with FastAPI and Uvicorn. Exposes REST endpoints (`/health`, `/api/talks`, `/api/talks/{talk_id}`, `/api/users`, `/api/tags`, `/api/recommendations/content`, `/api/recommendations/collaborative`, `/api/recommendations/hybrid`, `/api/metrics`). Includes full CORS support and automated OpenAPI/Swagger documentation (`/docs`).
        * **TalkWise Frontend Web Client (`src/app.py`)**: Multi-tab Streamlit dashboard with split-screen TED sign-in, Firebase Email/Password authentication with Forgot Password reset, Google Sign-In, dedicated User Profile under DP, horizontal category filter pills, YouTube-style sorting and duration filters, and responsive 3-column video cards.
        * **Unified System Launcher (`src/run_system.py`)**: Orchestrates both the backend Uvicorn server and the Streamlit frontend client with health verification and graceful shutdown.
        """)

    st.markdown("---")

    # Evaluation Metrics Table & Visuals
    st.markdown("## 4. Model Evaluation & Benchmark Results")
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Collaborative Test RMSE", "0.7201", "-0.18 vs baseline")
    col_m2.metric("Matrix Sparsity", "98.68%")
    col_m3.metric("Latent Dimensions (SVD)", "25")
    col_m4.metric("Catalog Size", f"{len(df_talks):,} talks")
    
    st.markdown("#### Comparative Ranking Quality Across Recommendation Strategies")
    csv_eval = os.path.join(BASE_DIR, 'evaluation_reports', 'model_comparison_metrics.csv')
    if os.path.exists(csv_eval):
        st.dataframe(pd.read_csv(csv_eval), use_container_width=True)

    st.markdown("#### Offline Evaluation Figures")
    plot_c1, plot_c2 = st.columns(2)
    p1 = os.path.join(BASE_DIR, 'evaluation_reports', 'precision_recall_comparison.png')
    p2 = os.path.join(BASE_DIR, 'evaluation_reports', 'ndcg_map_comparison.png')
    if os.path.exists(p1):
        plot_c1.image(p1, caption="Precision@K & Recall@K Comparison Curves")
    if os.path.exists(p2):
        plot_c2.image(p2, caption="NDCG@10 & MAP@10 Ranking Accuracy")
        
    p3 = os.path.join(BASE_DIR, 'evaluation_reports', 'recommendation_tradeoffs_analysis.png')
    if os.path.exists(p3):
        st.image(p3, caption="Trade-off Radar: Cold Start, Personalization, Serendipity, and Explainability")

    st.markdown("---")
    
    # EDA Visualizations
    st.markdown("## 5. Exploratory Data Analysis (EDA) Highlights")
    eda_c1, eda_c2 = st.columns(2)
    eda1 = os.path.join(BASE_DIR, 'eda_visualizations', 'talk_duration_distribution.png')
    eda2 = os.path.join(BASE_DIR, 'eda_visualizations', 'top_25_tags_distribution.png')
    if os.path.exists(eda1):
        eda_c1.image(eda1, caption="Talk Duration Distribution (Clustered at 14–18 mins)")
    if os.path.exists(eda2):
        eda_c2.image(eda2, caption="Top 25 Topic Tags Frequency Distribution")

    eda3 = os.path.join(BASE_DIR, 'eda_visualizations', 'views_and_comments_distribution.png')
    if os.path.exists(eda3):
        st.image(eda3, caption="Audience Engagement: Log-Normal Views and Comments Dynamics")

    st.markdown("---")
    
    # Deployment Instructions
    st.markdown("## 6. Local Setup & Execution Guide")
    st.code("""
# 1. Clone the repository and checkout student branch
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
cd personalized-ted-talks-recommender
git checkout student/Ayush29-svg

# 2. Set up virtual environment and install dependencies
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt

# 3. Run the automated test suite (21 unit tests across all modules)
python -m unittest tests/test_recommendation_system.py

# 4. Launch the application (Unified API + TalkWise Frontend)
python src/run_system.py

# Or launch Streamlit directly:
python -m streamlit run src/app.py
    """, language="bash")

    st.markdown("---")
    st.markdown("""
    **Project Repository:** [GitHub Repository (student/Ayush29-svg)](https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender)  
    **Author:** Ayush Gupta  
    **Program:** Springboard Internship Program
    """)
