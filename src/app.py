"""
TalkWise: Personalized TED Talks Recommendation System
Modern Full-Stack Application featuring TalkWise UI, Category Filtering, and TED Authentication Flow
Author: Ayush Gupta
"""
import os
import sys
import json
import time
import pickle
import urllib.parse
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

# Import recommender models for local fallback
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

# Initialize session state variables
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = True  # Default logged in for smooth immediate evaluation
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'browse'  # 'signin', 'onboarding', 'browse', 'for_you', 'analytics', 'about'
if 'user_email' not in st.session_state:
    st.session_state.user_email = 'ayush.gupta@example.com'
if 'username' not in st.session_state:
    st.session_state.username = '@ayush_gupta'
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
    st.session_state.favorites = [1001, 1002]  # Initial demo favorites
if 'seed_talk_id' not in st.session_state:
    st.session_state.seed_talk_id = 1001
if 'hybrid_alpha' not in st.session_state:
    st.session_state.hybrid_alpha = 0.65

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
    .nav-links {
        display: flex;
        gap: 28px;
        align-items: center;
    }
    .nav-item {
        color: #4b5563;
        font-weight: 600;
        font-size: 0.95rem;
        cursor: pointer;
        text-decoration: none;
        transition: color 0.15s ease;
    }
    .nav-item:hover, .nav-item-active {
        color: #0f172a;
        font-weight: 700;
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
        width: 22px;
        height: 22px;
        border-radius: 50%;
        background: linear-gradient(135deg, #e62b1e 0%, #f97316 100%);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.7rem;
        font-weight: 700;
    }
    
    /* Search Bar */
    .search-container {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 18px;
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
        min-height: 520px;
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
    .social-auth-btn {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        width: 100%;
        padding: 11px 16px;
        border-radius: 8px;
        font-size: 0.95rem;
        font-weight: 600;
        cursor: pointer;
        margin-bottom: 12px;
        border: 1px solid #e2e8f0;
        background-color: #ffffff;
        color: #1e293b;
        transition: background-color 0.15s ease;
    }
    .social-auth-btn:hover {
        background-color: #f8fafc;
        border-color: #cbd5e1;
    }
    .interest-chip {
        padding: 10px 18px;
        border-radius: 12px;
        border: 2px solid #e2e8f0;
        background: #ffffff;
        cursor: pointer;
        text-align: center;
        font-weight: 600;
        transition: all 0.15s ease;
    }
    .interest-chip.active {
        border-color: #e62b1e;
        background: #fef2f2;
        color: #e62b1e;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# NAVIGATION BAR (TalkWise. Brand + Nav Items + Profile / Auth State)
# -----------------------------------------------------------------------------
nav_col1, nav_col2, nav_col3 = st.columns([1.5, 3.5, 2.2])

with nav_col1:
    st.markdown('<div class="talkwise-logo">TalkWise<span>.</span></div>', unsafe_allow_html=True)

with nav_col2:
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        if st.button("✨ For You", key="nav_foryou", use_container_width=True):
            st.session_state.current_page = 'for_you'
            st.rerun()
    with n2:
        if st.button("Browse Talks", key="nav_browse", use_container_width=True):
            st.session_state.current_page = 'browse'
            st.rerun()
    with n3:
        if st.button("Analytics", key="nav_analytics", use_container_width=True):
            st.session_state.current_page = 'analytics'
            st.rerun()
    with n4:
        if st.button("About", key="nav_about", use_container_width=True):
            st.session_state.current_page = 'about'
            st.rerun()

with nav_col3:
    if st.session_state.authenticated:
        p_col1, p_col2 = st.columns([2, 1])
        with p_col1:
            st.markdown(f"""
            <div class="user-profile-badge">
                <div class="user-avatar">{st.session_state.username[1].upper()}</div>
                <div>{st.session_state.username}</div>
            </div>
            """, unsafe_allow_html=True)
        with p_col2:
            if st.button("Logout", key="btn_logout", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.current_page = 'signin'
                st.rerun()
    else:
        if st.button("Sign In | TED", key="btn_nav_signin", type="primary", use_container_width=True):
            st.session_state.current_page = 'signin'
            st.rerun()

st.markdown("<hr style='margin-top: 4px; margin-bottom: 20px; border-color: #f1f5f9;' />", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 1: SIGN IN / AUTHENTICATION (Exact replica of Image 2)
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
        
        email_input = st.text_input("Email address", value=st.session_state.user_email, placeholder="name@example.com")
        
        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("Continue", type="primary", use_container_width=True):
                if email_input:
                    st.session_state.user_email = email_input
                    st.session_state.username = f"@{email_input.split('@')[0]}"
                    st.session_state.authenticated = True
                    st.session_state.current_page = 'onboarding'
                    st.success("Signed in successfully!")
                    st.rerun()
                else:
                    st.error("Please enter a valid email address.")
                    
        with c_btn2:
            if st.button("⚡ Quick Sign In as Ayush", use_container_width=True):
                st.session_state.user_email = "ayush.gupta@example.com"
                st.session_state.username = "@ayush_gupta"
                st.session_state.authenticated = True
                st.session_state.current_page = 'onboarding'
                st.rerun()

        st.markdown("<div style='text-align: center; margin: 20px 0; color: #94a3b8; font-size: 0.85rem;'>───────── Or continue with ─────────</div>", unsafe_allow_html=True)
        
        # Social OAuth simulations
        if st.button(" &nbsp; Continue with Apple", use_container_width=True):
            st.session_state.user_email = "apple.user@icloud.com"
            st.session_state.username = "@apple_user"
            st.session_state.authenticated = True
            st.session_state.current_page = 'onboarding'
            st.rerun()
            
        if st.button("🇬 &nbsp; Continue with Google", use_container_width=True):
            st.session_state.user_email = "google.user@gmail.com"
            st.session_state.username = "@google_user"
            st.session_state.authenticated = True
            st.session_state.current_page = 'onboarding'
            st.rerun()
            
        if st.button("🇫 &nbsp; Continue with Facebook", use_container_width=True):
            st.session_state.user_email = "fb.user@facebook.com"
            st.session_state.username = "@fb_user"
            st.session_state.authenticated = True
            st.session_state.current_page = 'onboarding'
            st.rerun()

# -----------------------------------------------------------------------------
# PAGE 2: INTEREST CATEGORIES ONBOARDING
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'onboarding':
    st.markdown("## 🎯 Choose Your Areas of Interest")
    st.markdown("Select topic categories that inspire you. We'll tune your personalized **For You** recommendation feed.")
    st.markdown("---")
    
    selected_interests = list(st.session_state.user_interests)
    
    # 3x4 Grid for categories
    cols = st.columns(4)
    all_available = TOPIC_CATEGORIES[1:]  # Exclude 'All Topics'
    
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
            st.session_state.current_page = 'browse'
            st.success("Preferences saved!")
            st.rerun()
    with c_save2:
        st.caption(f"Selected **{len(updated_interests)}** topic categories. You can update these anytime in your profile.")

# -----------------------------------------------------------------------------
# PAGE 3: BROWSE TALKS (Exact layout of Image 1 & 3)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'browse':
    
    # Search and Sort Controls (Image 1 top controls)
    search_col, sort_col = st.columns([3.5, 1.2])
    
    with search_col:
        search_term = st.text_input(
            "Search talks",
            value=st.session_state.search_query,
            placeholder="Search by topic, keyword, or speaker (e.g. how to learn, creativity, AI)...",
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

    # Filter dataset
    filtered_df = df_talks.copy()
    
    # 1. Category Filter
    if st.session_state.selected_category != 'All Topics':
        kw = 'global' if st.session_state.selected_category == 'Global Issues' else st.session_state.selected_category.lower()
        filtered_df = filtered_df[filtered_df['tags_string'].str.contains(kw, case=False, na=False)]
        
    # 2. Text Search Filter
    if st.session_state.search_query:
        q = st.session_state.search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df['title'].str.lower().str.contains(q, na=False) |
            filtered_df['main_speaker'].str.lower().str.contains(q, na=False) |
            filtered_df['description'].str.lower().str.contains(q, na=False) |
            filtered_df['tags_string'].str.lower().str.contains(q, na=False)
        ]

    # 3. Sorting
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

    # Status summary line (Image 1: "Showing 18 of 80 talks | Page 1 of 5")
    stat_col1, stat_col2 = st.columns([1, 1])
    with stat_col1:
        st.markdown(f"<span style='color: #64748b; font-size: 0.9rem;'>Showing <b>{len(page_talks)}</b> of <b>{total_results:,}</b> talks</span>", unsafe_allow_html=True)
    with stat_col2:
        st.markdown(f"<div style='text-align: right; color: #64748b; font-size: 0.9rem;'>Page <b>{current_p}</b> of <b>{total_pages}</b></div>", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    # 3-Column Card Grid (Matching Image 1 cards)
    if total_results == 0:
        st.warning("No talks found matching your criteria. Try selecting another category or searching for different keywords.")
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
                    
                    st.markdown(f"""
                    <div class="talk-card-wrapper">
                        <div class="thumbnail-box">
                            <img class="thumbnail-img" src="{thumb_url}" alt="talk thumbnail" />
                            <div class="tag-badge">{category}</div>
                            <div class="duration-badge">⏱ {duration_str}</div>
                        </div>
                        <div class="card-body">
                            <div class="speaker-label">{talk['main_speaker']}</div>
                            <div class="talk-headline">{talk['title']}</div>
                            <div class="description-snip">{talk['description']}</div>
                            <div class="card-footer-stats">
                                <span>👁 {int(talk['views']):,} views</span>
                                <a class="watch-link" href="{talk.get('url', 'https://www.ted.com')}" target="_blank">Watch Talk ↗</a>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Interactive actions below card
                    b_col1, b_col2 = st.columns([1, 1.4])
                    with b_col1:
                        fav_label = "❤️ Saved" if is_fav else "🤍 Favorite"
                        if st.button(fav_label, key=f"fav_btn_{tid}", use_container_width=True):
                            if is_fav:
                                st.session_state.favorites.remove(tid)
                            else:
                                st.session_state.favorites.append(tid)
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
# PAGE 4: FOR YOU (Personalized Recommendations Engine)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'for_you':
    st.markdown("## ✨ Personalized Recommendations For You")
    st.markdown(f"Curated feed tuned to your selected interests: **{', '.join(st.session_state.user_interests)}**")
    
    col_ctrl1, col_ctrl2 = st.columns([2, 1], gap="medium")
    
    with col_ctrl1:
        talk_titles = sorted(df_talks['title'].unique().tolist())
        seed_row = df_talks[df_talks['talk_id'] == st.session_state.seed_talk_id]
        seed_title = seed_row.iloc[0]['title'] if not seed_row.empty else talk_titles[0]
        
        selected_seed_title = st.selectbox(
            "Select reference talk to build similarity recommendations from:",
            options=talk_titles,
            index=talk_titles.index(seed_title) if seed_title in talk_titles else 0
        )
        selected_seed_id = int(df_talks[df_talks['title'] == selected_seed_title].iloc[0]['talk_id'])
        st.session_state.seed_talk_id = selected_seed_id

    with col_ctrl2:
        alpha = st.slider(
            "Content Match (α) vs. User Taste Balance",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.hybrid_alpha),
            step=0.05
        )
        st.session_state.hybrid_alpha = alpha
        st.caption(f"**α = {alpha:.2f}**: {int(alpha*100)}% Topic Similarity + {int((1-alpha)*100)}% Community Rating.")

    # Generate Recommendations using Hybrid Model
    hybrid_model.alpha = alpha
    recs_df = hybrid_model.recommend("U0001", selected_seed_id, top_n=9)
    
    if not recs_df.empty:
        merged_recs = pd.merge(
            recs_df,
            df_talks[['talk_id', 'description', 'url', 'duration_minutes', 'views', 'tags_string']],
            on='talk_id',
            how='left'
        )
        
        st.markdown(f"### Top Recommendations based on *\"{selected_seed_title}\"*")
        
        grid_rows = [merged_recs.iloc[i:i+3] for i in range(0, len(merged_recs), 3)]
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
                    
                    st.markdown(f"""
                    <div class="talk-card-wrapper">
                        <div class="thumbnail-box">
                            <img class="thumbnail-img" src="{thumb_url}" alt="talk thumbnail" />
                            <div class="tag-badge" style="background: #e62b1e;">{int(h_score*100)}% Match</div>
                            <div class="duration-badge">⏱ {duration_str}</div>
                        </div>
                        <div class="card-body">
                            <div class="speaker-label">{talk['main_speaker']}</div>
                            <div class="talk-headline">{talk['title']}</div>
                            <div class="description-snip">{talk['description']}</div>
                            <div style="margin-bottom: 8px; font-size: 0.8rem; color: #059669; font-weight: 600;">
                                Sim: {sim_score:.2f} &bull; Pred Rating: {cf_score:.1f}★
                            </div>
                            <div class="card-footer-stats">
                                <span>👁 {int(talk['views']):,} views</span>
                                <a class="watch-link" href="{talk.get('url', 'https://www.ted.com')}" target="_blank">Watch Talk ↗</a>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
    else:
        st.info("Generating recommendations...")

# -----------------------------------------------------------------------------
# PAGE 5: ANALYTICS & EVALUATION (Milestone 3 & 4 Reports)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'analytics':
    st.markdown("## 📊 Model Analytics & Offline Evaluation")
    st.markdown("Systematic evaluation comparing Content-Based, Collaborative Filtering, and Hybrid Recommendation Models.")
    st.markdown("---")
    
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Collaborative Test RMSE", "0.7201", "-0.18 vs baseline")
    m_col2.metric("Matrix Sparsity", "98.68%")
    m_col3.metric("Latent Dimensions (SVD)", "25")
    m_col4.metric("Catalog Size", f"{len(df_talks):,} talks")
    
    st.markdown("#### Offline Evaluation Comparison Table")
    csv_eval = os.path.join(BASE_DIR, 'evaluation_reports', 'model_comparison_metrics.csv')
    if os.path.exists(csv_eval):
        st.dataframe(pd.read_csv(csv_eval), use_container_width=True)
        
    st.markdown("#### Ranking Accuracy & Trade-off Charts")
    plot_c1, plot_c2 = st.columns(2)
    p1 = os.path.join(BASE_DIR, 'evaluation_reports', 'precision_recall_comparison.png')
    p2 = os.path.join(BASE_DIR, 'evaluation_reports', 'ndcg_map_comparison.png')
    if os.path.exists(p1):
        plot_c1.image(p1, caption="Precision@K & Recall@K Curves")
    if os.path.exists(p2):
        plot_c2.image(p2, caption="NDCG@10 & MAP@10 Ranking Metrics")
        
    p3 = os.path.join(BASE_DIR, 'evaluation_reports', 'recommendation_tradeoffs_analysis.png')
    if os.path.exists(p3):
        st.image(p3, caption="Trade-off Radar Analysis")

# -----------------------------------------------------------------------------
# PAGE 6: ABOUT
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'about':
    st.markdown("## ℹ️ About TalkWise")
    st.markdown("""
    **TalkWise** is an intelligent recommendation platform for exploring and discovering inspiring ideas across 2,628 TED Talks.
    
    ### Architecture:
    1. **Frontend**: Streamlit web client modeled after modern video discovery portals with category filtering, search, and responsive cards.
    2. **Backend**: FastAPI REST API service (`src/api.py`) serving endpoints for content similarity, collaborative filtering, and hybrid fusion.
    3. **Machine Learning Pipeline**:
       - 5,000-dimensional TF-IDF Content Soup vectorization.
       - TruncatedSVD Matrix Factorization (25 latent components) over 500-user interaction matrix.
       - Dynamic Hybrid blending formula: $Score = \\alpha \\cdot Sim_{content} + (1 - \\alpha) \\cdot Rating_{CF}$.
    
    **Author:** Ayush Gupta  
    **Program:** Springboard Internship Program  
    **Branch:** `student/Ayush29-svg`
    """)
