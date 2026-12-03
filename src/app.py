"""
TalkWise: Personalized TED Talks Recommendation System
Modern Full-Stack Application featuring TalkWise UI, Semantic Vector Search,
Firebase Authentication (Email/Password, Google Sign-In, Password Reset),
Interactive Talk Preview Dialogs, User Profile Page, and YouTube-Style Filters.
Author: Ayush Gupta
"""
import os
import sys
import ast
import html
import pickle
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
    for col in ['title', 'main_speaker', 'speaker_occupation', 'description', 'event']:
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

TALK_LOOKUP = df_talks.set_index('talk_id').to_dict(orient='index')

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

TOPIC_ICONS = {
    'Technology': '💻', 'Science': '🧬', 'Design': '🎨', 'Business': '📈',
    'Culture': '🌍', 'Global Issues': '🌐', 'Health': '🩺', 'Innovation': '💡',
    'Education': '📚', 'Psychology': '🧠', 'Art': '🎭', 'Environment': '🌿',
    'Creativity': '✨'
}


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


CATEGORY_GRADIENTS = {
    'Technology': 'linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%)',
    'Science': 'linear-gradient(135deg, #064e3b 0%, #0284c7 100%)',
    'Design': 'linear-gradient(135deg, #4c1d95 0%, #db2777 100%)',
    'Business': 'linear-gradient(135deg, #1e293b 0%, #0f766e 100%)',
    'Culture': 'linear-gradient(135deg, #7c2d12 0%, #dc2626 100%)',
    'Global Issues': 'linear-gradient(135deg, #1e3a8a 0%, #0d9488 100%)',
    'Health': 'linear-gradient(135deg, #065f46 0%, #10b981 100%)',
    'Innovation': 'linear-gradient(135deg, #312e81 0%, #e11d48 100%)',
    'Education': 'linear-gradient(135deg, #78350f 0%, #d97706 100%)',
    'Psychology': 'linear-gradient(135deg, #581c87 0%, #7c3aed 100%)',
    'Art': 'linear-gradient(135deg, #831843 0%, #f43f5e 100%)',
    'Environment': 'linear-gradient(135deg, #14532d 0%, #16a34a 100%)',
    'Creativity': 'linear-gradient(135deg, #701a75 0%, #ea580c 100%)',
    'Default': 'linear-gradient(135deg, #0f172a 0%, #e62b1e 100%)',
}


def get_card_thumbnail(category: str, talk_id: int) -> str:
    """Return high-res cached image URL for talk card category."""
    return CATEGORY_IMAGES.get(category, CATEGORY_IMAGES['Default'])


def format_compact_views(views_val: Any) -> str:
    """Format large view counts cleanly for cards while retaining exact counts in dialogs."""
    try:
        n = int(views_val)
    except (ValueError, TypeError):
        return "0"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def parse_tags_list(talk: dict) -> list:
    """Extract clean readable tag names for a talk record."""
    raw = talk.get('tags_list')
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str) and raw.startswith('['):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed if str(t).strip()]
        except Exception:
            pass
    tags_str = str(talk.get('tags_string', ''))
    return [t.strip() for t in tags_str.split() if t.strip()]


def render_card_html(
    talk: dict,
    category: str,
    thumb_url: str,
    duration_str: str,
    badge_text: str = "",
    badge_color: str = "",
    extra_meta_html: str = "",
    matched_quote_html: str = "",
    sentiment_pill: str = ""
) -> str:
    """Render a clean HTML card with zero leading indentation to prevent markdown code-block bugs."""
    speaker = html.escape(clean_display_text(str(talk.get('main_speaker', ''))))
    occupation = html.escape(clean_display_text(str(talk.get('speaker_occupation', ''))))
    title = html.escape(clean_display_text(str(talk.get('title', ''))))
    desc = html.escape(clean_display_text(str(talk.get('description', ''))))
    url = html.escape(str(talk.get('url', 'https://www.ted.com')).strip())

    views_compact = format_compact_views(talk.get('views', 0))
    year_val = talk.get('film_year')
    year_span = f" &bull; {int(year_val)}" if pd.notna(year_val) and str(year_val).strip() else ""

    tag_badge = html.escape(badge_text if badge_text else category)
    badge_style = f' style="background: {badge_color};"' if badge_color else ''
    occ_span = f" &bull; {occupation}" if occupation else ""
    sentiment_html = f'<span class="sentiment-chip">{html.escape(sentiment_pill)}</span>' if sentiment_pill else ''

    bg_grad = CATEGORY_GRADIENTS.get(category, CATEGORY_GRADIENTS['Default'])

    card_html = (
        f'<div class="talk-card-wrapper">'
        f'<div class="thumbnail-box" style="background: {bg_grad};">'
        f'<img class="thumbnail-img" src="{thumb_url}" alt="" onerror="this.style.display=\'none\'" />'
        f'<div class="tag-badge"{badge_style}>{tag_badge}</div>'
        f'<div class="duration-badge">⏱ {duration_str}</div>'
        f'</div>'
        f'<div class="card-body">'
        f'<div class="speaker-row">'
        f'<span class="speaker-label">{speaker}{occ_span}</span>'
        f'{sentiment_html}'
        f'</div>'
        f'<div class="talk-headline" title="{title}">{title}</div>'
        f'{matched_quote_html}'
        f'<div class="description-snip">{desc}</div>'
        f'{extra_meta_html}'
        f'<div class="card-footer-stats">'
        f'<span>👁 {views_compact} views{year_span}</span>'
        f'<a class="watch-link" href="{url}" target="_blank" rel="noopener noreferrer">Watch Talk ↗</a>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    return card_html


# Initialize session state variables
defaults = {
    'authenticated': False,
    'is_guest': False,
    'current_page': 'signin',
    'user_name': '',
    'user_email': '',
    'username': '',
    'auth_provider': '',
    'firebase_uid': '',
    'photo_url': '',
    'firebase_auth_error': '',
    'user_interests': ['Technology', 'Science', 'Design', 'Innovation'],
    'selected_category': 'All Topics',
    'browse_cat_pills': 'All Topics',
    'search_query': '',
    'browse_search_input': '',
    'sort_by': 'Most Viewed',
    'browse_sort_select': 'Most Viewed',
    'browse_duration': 'Any Duration',
    'browse_dur_select': 'Any Duration',
    'page_number': 1,
    'favorites': [],
    'watch_history': [],
    'seed_talk_id': 1001,
    'for_you_mode': '🎯 Tailored to Your Interests',
    'oauth_stage': None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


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


def apply_authenticated_user(user_record: dict, default_provider: str = "Email & Password", next_page: str = "browse", is_guest: bool = False):
    """Populate Streamlit session state from an authenticated user record."""
    st.session_state.authenticated = True
    st.session_state.is_guest = is_guest
    st.session_state.user_name = user_record.get('name', 'TalkWise User')
    st.session_state.user_email = user_record.get('email', '')
    st.session_state.username = user_record.get('username', '@user')
    st.session_state.auth_provider = user_record.get('provider', default_provider)
    st.session_state.firebase_uid = user_record.get('firebase_uid', '')
    st.session_state.photo_url = user_record.get('photo_url', '')
    st.session_state.user_interests = user_record.get('interests', ['Technology', 'Science'])
    st.session_state.favorites = list(user_record.get('favorites', []))
    st.session_state.watch_history = list(user_record.get('watch_history', []))
    st.session_state.oauth_stage = None
    st.session_state.current_page = next_page


def toggle_favorite_state(tid: int):
    """Toggle a talk ID in session state favorites and persist to auth store if signed in."""
    if tid in st.session_state.favorites:
        st.session_state.favorites = [x for x in st.session_state.favorites if x != tid]
        msg = "Removed from Saved Talks"
    else:
        st.session_state.favorites = st.session_state.favorites + [tid]
        msg = "Saved to your Favorites!"
    if st.session_state.user_email:
        auth_manager.toggle_user_favorite(st.session_state.user_email, tid)
    st.toast(msg)


def record_viewed_talk(tid: int):
    """Track talk previewed in Details modal inside session and persisted history."""
    hist = [x for x in st.session_state.watch_history if x != tid]
    hist.insert(0, tid)
    st.session_state.watch_history = hist[:30]
    if st.session_state.user_email:
        auth_manager.record_watch_history(st.session_state.user_email, tid)


def reset_browse_filters():
    """Reset search query, topic pills, duration, sort order, and page number."""
    st.session_state.search_query = ''
    st.session_state.browse_search_input = ''
    st.session_state.selected_category = 'All Topics'
    st.session_state.browse_cat_pills = 'All Topics'
    st.session_state.browse_duration = 'Any Duration'
    st.session_state.browse_dur_select = 'Any Duration'
    st.session_state.sort_by = 'Most Viewed'
    st.session_state.browse_sort_select = 'Most Viewed'
    st.session_state.page_number = 1


def apply_quick_search_cb(query_text: str):
    """Callback to populate search box and sort by relevance cleanly before widgets render."""
    st.session_state.search_query = query_text
    st.session_state.browse_search_input = query_text
    st.session_state.sort_by = 'Most Relevant'
    st.session_state.browse_sort_select = 'Most Relevant'
    st.session_state.page_number = 1


def apply_duration_filter(df: pd.DataFrame, duration_choice: str) -> pd.DataFrame:
    """Filter talks DataFrame by duration bucket."""
    if df.empty or 'duration_minutes' not in df.columns:
        return df
    if duration_choice == "Short (< 10 min)":
        return df[df['duration_minutes'] < 10]
    if duration_choice == "Medium (10–20 min)":
        return df[(df['duration_minutes'] >= 10) & (df['duration_minutes'] <= 20)]
    if duration_choice == "Long (> 20 min)":
        return df[df['duration_minutes'] > 20]
    return df


def apply_sort_order(df: pd.DataFrame, sort_choice: str, default_score_col: str = "views") -> pd.DataFrame:
    """Sort talks DataFrame consistently across Browse and Semantic Search."""
    if df.empty:
        return df
    if sort_choice == "Most Viewed" and 'views' in df.columns:
        return df.sort_values(by='views', ascending=False)
    if sort_choice == "Duration (Short)" and 'duration_minutes' in df.columns:
        return df.sort_values(by='duration_minutes', ascending=True)
    if sort_choice == "Duration (Long)" and 'duration_minutes' in df.columns:
        return df.sort_values(by='duration_minutes', ascending=False)
    if sort_choice == "Newest":
        if 'published_date' in df.columns:
            return df.sort_values(by='published_date', ascending=False)
        if 'film_year' in df.columns:
            return df.sort_values(by='film_year', ascending=False)
    if sort_choice == "Most Relevant" and default_score_col in df.columns:
        return df.sort_values(by=default_score_col, ascending=False)
    return df


def get_interest_based_recommendations(interests: list, favorites: list, top_n: int = 36) -> pd.DataFrame:
    """Build a personalized feed from user's selected interests and favorite talks."""
    df_pool = df_talks.copy()
    interest_terms = [
        'global' if cat == 'Global Issues' else cat.lower()
        for cat in (interests or ['Technology', 'Science'])
    ]

    # Score by how many user interests match the talk tags
    def count_interest_hits(tags: str) -> int:
        if not isinstance(tags, str):
            return 0
        t_low = tags.lower()
        return sum(1 for term in interest_terms if term in t_low)

    df_pool['interest_hits'] = df_pool['tags_string'].apply(count_interest_hits)

    # Boost talks content-similar to the user's favorited talks
    sim_boost = pd.Series(0.0, index=df_pool['talk_id'].values, dtype=float)
    valid_favs = [int(fid) for fid in favorites if int(fid) in content_model.talk_id_to_idx]
    for fid in valid_favs[:5]:
        recs = content_model.recommend_by_talk_id(fid, top_n=25)
        for _, r in recs.iterrows():
            tid = int(r['talk_id'])
            sim_boost[tid] = max(sim_boost.get(tid, 0.0), float(r['similarity_score']))

    df_pool['similarity_score'] = df_pool['talk_id'].map(sim_boost).fillna(0.0)
    max_views = max(1, int(df_pool['views'].max()))
    df_pool['pop_norm'] = np.log1p(df_pool['views']) / np.log1p(max_views)
    df_pool['cf_predicted_rating'] = df_pool['talk_id'].apply(lambda tid: cf_model.predict_rating("U0001", int(tid)))

    # Blend interest match + similarity to saved talks + popularity
    max_hits = max(1, len(interest_terms))
    df_pool['hybrid_score'] = (
        0.50 * (df_pool['interest_hits'] / max_hits)
        + 0.30 * df_pool['similarity_score']
        + 0.20 * df_pool['pop_norm']
    ).clip(0.0, 0.99)

    # Exclude already-favorited talks so discovery stays fresh
    if valid_favs:
        df_pool = df_pool[~df_pool['talk_id'].isin(valid_favs)]

    matched = df_pool[df_pool['interest_hits'] > 0]
    if len(matched) < top_n:
        matched = df_pool
    return matched.sort_values(by=['hybrid_score', 'views'], ascending=[False, False]).head(top_n)


@st.dialog("Talk Details", width="large")
def show_talk_details_dialog(talk_id: int):
    """Display full talk metadata, quote, tags, and quick actions in a modal dialog."""
    talk = TALK_LOOKUP.get(int(talk_id))
    if not talk:
        st.error("Talk details could not be found.")
        return

    record_viewed_talk(int(talk_id))
    category = get_primary_category(talk.get('tags_string', ''))
    thumb_url = get_card_thumbnail(category, int(talk_id))
    title = clean_display_text(str(talk.get('title', '')))
    speaker = clean_display_text(str(talk.get('main_speaker', '')))
    occ = clean_display_text(str(talk.get('speaker_occupation', '')))
    desc = clean_display_text(str(talk.get('description', '')))
    event = clean_display_text(str(talk.get('event', 'TED')))
    sentiment = str(talk.get('dominant_sentiment', 'Inspiring'))
    url = str(talk.get('url', 'https://www.ted.com')).strip()

    top_img_col, top_info_col = st.columns([1.0, 1.55], gap="medium")
    with top_img_col:
        st.markdown(
            f'<div style="border-radius: 12px; overflow: hidden; box-shadow: 0 4px 14px rgba(15,23,42,0.12);">'
            f'<img src="{thumb_url}" style="width: 100%; height: 180px; object-fit: cover; display: block;" alt="Talk preview" />'
            f'</div>',
            unsafe_allow_html=True,
        )
    with top_info_col:
        st.markdown(
            f'<div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:8px;">'
            f'<span style="background:#0f172a; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;">{html.escape(category.upper())}</span>'
            f'<span style="background:#fef2f2; color:#dc2626; border:1px solid #fecaca; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;">✨ {html.escape(sentiment)}</span>'
            f'<span style="background:#f1f5f9; color:#334155; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:600;">{html.escape(event)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"### {title}")
        speaker_line = f"**{speaker}**" + (f" · *{occ}*" if occ else "")
        st.markdown(speaker_line)

        year_val = talk.get('film_year')
        year_str = str(int(year_val)) if pd.notna(year_val) else "—"
        langs_val = talk.get('languages')
        langs_str = str(int(langs_val)) if pd.notna(langs_val) else "—"
        dur_str = f"{int(talk.get('duration_minutes', 0))} min"
        views_str = format_compact_views(talk.get('views', 0))
        st.markdown(
            f'<div style="display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:8px; margin-top:10px;">'
            f'<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px 10px;">'
            f'<div style="font-size:0.7rem; color:#64748b; font-weight:600; text-transform:uppercase;">Duration</div>'
            f'<div style="font-size:0.98rem; font-weight:700; color:#0f172a; margin-top:2px;">{dur_str}</div></div>'
            f'<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px 10px;">'
            f'<div style="font-size:0.7rem; color:#64748b; font-weight:600; text-transform:uppercase;">Views</div>'
            f'<div style="font-size:0.98rem; font-weight:700; color:#0f172a; margin-top:2px;">{views_str}</div></div>'
            f'<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px 10px;">'
            f'<div style="font-size:0.7rem; color:#64748b; font-weight:600; text-transform:uppercase;">Year</div>'
            f'<div style="font-size:0.98rem; font-weight:700; color:#0f172a; margin-top:2px;">{year_str}</div></div>'
            f'<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px 10px;">'
            f'<div style="font-size:0.7rem; color:#64748b; font-weight:600; text-transform:uppercase;">Languages</div>'
            f'<div style="font-size:0.98rem; font-weight:700; color:#0f172a; margin-top:2px;">{langs_str}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Show representative quote if indexed
    rep_quote = semantic_engine.talk_quotes.get(int(talk_id))
    if rep_quote:
        clean_q = clean_display_text(str(rep_quote))
        st.markdown(
            f'<div style="background:#f8fafc; border-left:4px solid #e62b1e; padding:10px 14px; border-radius:6px; margin:12px 0; color:#1e293b; font-style:italic;">'
            f'💬 {html.escape(clean_q)}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("**About This Talk**")
    st.write(desc)

    tags = parse_tags_list(talk)
    if tags:
        tags_html = "".join(
            f'<span style="display:inline-block; background:#f1f5f9; color:#475569; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; margin:0 6px 6px 0;">#{html.escape(t)}</span>'
            for t in tags[:10]
        )
        st.markdown(f'<div style="margin-top:6px; margin-bottom:12px;">{tags_html}</div>', unsafe_allow_html=True)

    st.markdown("---")
    d_col1, d_col2, d_col3 = st.columns([1.2, 1, 1.1])
    with d_col1:
        st.link_button("▶ Watch on TED.com ↗", url, type="primary", use_container_width=True)
    with d_col2:
        is_fav = int(talk_id) in st.session_state.favorites
        fav_txt = "❤️ Remove Saved" if is_fav else "🤍 Save Talk"
        if st.button(fav_txt, key=f"dialog_fav_{talk_id}", use_container_width=True):
            toggle_favorite_state(int(talk_id))
            st.rerun()
    with d_col3:
        if st.button("✨ Similar Talks", key=f"dialog_sim_{talk_id}", use_container_width=True):
            st.session_state.seed_talk_id = int(talk_id)
            st.session_state.for_you_mode = '🔍 Similar to a Selected Talk'
            st.session_state.current_page = 'for_you'
            st.rerun()


def render_talk_grid(
    talks_df: pd.DataFrame,
    key_prefix: str,
    is_semantic_search: bool = False,
    show_match_badge: bool = False,
    allow_remove_fav: bool = False
):
    """Render a responsive 3-column grid of talk cards with unified action bars."""
    grid_rows = [talks_df.iloc[i:i + 3] for i in range(0, len(talks_df), 3)]
    for row_items in grid_rows:
        card_cols = st.columns(3, gap="medium")
        for col_idx, (_, talk) in enumerate(row_items.iterrows()):
            with card_cols[col_idx]:
                tid = int(talk['talk_id'])
                category = get_primary_category(talk.get('tags_string', ''))
                thumb_url = get_card_thumbnail(category, tid)
                duration_str = f"{int(talk.get('duration_minutes', 0))} min"
                is_fav = tid in st.session_state.favorites
                sentiment = str(talk.get('dominant_sentiment', '')).strip()

                matched_q_html = ""
                if is_semantic_search and 'matched_quote' in talk and pd.notna(talk['matched_quote']):
                    raw_quote = clean_display_text(str(talk["matched_quote"]))
                    if len(raw_quote) > 115:
                        raw_quote = raw_quote[:112].rstrip() + "..."
                    clean_quote = html.escape(raw_quote)
                    matched_q_html = f'<div class="quote-badge-box">💬 {clean_quote}</div>'

                badge_text = ""
                badge_color = ""
                extra_meta = ""
                if show_match_badge:
                    h_score = float(talk.get('hybrid_score', 0.85))
                    sim_score = float(talk.get('similarity_score', 0.0))
                    cf_score = float(talk.get('cf_predicted_rating', 4.2))
                    badge_text = f"{int(round(h_score * 100))}% Match"
                    badge_color = "#e62b1e"
                    if sim_score > 0:
                        extra_meta = f'<div class="match-meta-row">Similarity: {sim_score:.2f} &bull; Est. Rating: {cf_score:.1f}★</div>'
                    else:
                        extra_meta = f'<div class="match-meta-row">Interest Match &bull; Est. Rating: {cf_score:.1f}★</div>'

                card_html = render_card_html(
                    talk=talk,
                    category=category,
                    thumb_url=thumb_url,
                    duration_str=duration_str,
                    badge_text=badge_text,
                    badge_color=badge_color,
                    extra_meta_html=extra_meta,
                    matched_quote_html=matched_q_html,
                    sentiment_pill=sentiment,
                )
                st.markdown(card_html, unsafe_allow_html=True)

                b_col1, b_col2, b_col3 = st.columns([1.02, 0.88, 1.1], gap="small")
                with b_col1:
                    if allow_remove_fav:
                        if st.button("Drop", key=f"{key_prefix}_rem_{tid}", use_container_width=True, help="Remove from Saved Talks"):
                            toggle_favorite_state(tid)
                            st.rerun()
                    else:
                        fav_label = "❤️ Saved" if is_fav else "🤍 Save"
                        if st.button(fav_label, key=f"{key_prefix}_fav_{tid}", use_container_width=True):
                            toggle_favorite_state(tid)
                            st.rerun()
                with b_col2:
                    if st.button("Info", key=f"{key_prefix}_det_{tid}", use_container_width=True, help="Open full talk details"):
                        show_talk_details_dialog(tid)
                with b_col3:
                    if st.button("✦ Similar", key=f"{key_prefix}_sim_{tid}", use_container_width=True):
                        st.session_state.seed_talk_id = tid
                        st.session_state.for_you_mode = '🔍 Similar to a Selected Talk'
                        st.session_state.current_page = 'for_you'
                        st.rerun()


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


# Custom CSS styling for TalkWise UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #111827;
    }

    /* Tighten Streamlit workspace chrome and prevent top header occlusion */
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px !important;
    }
    #MainMenu, footer, header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }

    /* Ensure dialog overlay is 100% opaque with clean surface and zero scroll mask */
    div[data-testid="stDialog"], div[data-baseweb="modal"] {
        z-index: 999999 !important;
    }
    div[data-testid="stDialog"] div[role="dialog"],
    div[data-baseweb="modal"] div[role="dialog"] {
        background-color: #ffffff !important;
        background: #ffffff !important;
        opacity: 1 !important;
        mask-image: none !important;
        -webkit-mask-image: none !important;
        border-radius: 16px !important;
        box-shadow: 0 24px 60px rgba(15, 23, 42, 0.30) !important;
    }
    div[data-testid="stDialog"] div[role="dialog"] > div,
    div[data-testid="stDialog"] div[role="dialog"] > div > div {
        background-color: #ffffff !important;
        mask-image: none !important;
        -webkit-mask-image: none !important;
    }

    /* Global rounded buttons with crisp spacing */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.77rem !important;
        transition: all 0.16s ease !important;
        padding: 0.36rem 0.25rem !important;
        white-space: nowrap !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #e62b1e !important;
        border-color: #e62b1e !important;
        color: #ffffff !important;
        box-shadow: 0 2px 6px rgba(230, 43, 30, 0.22) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #cc2216 !important;
        border-color: #cc2216 !important;
        transform: translateY(-1px);
    }
    .stButton > button[kind="secondary"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        color: #1e293b !important;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #cbd5e1 !important;
        background-color: #f8fafc !important;
    }

    /* Input & select polish */
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
        border-radius: 10px !important;
    }

    /* Brand Header */
    .talkwise-brand-wrap {
        display: flex;
        flex-direction: column;
        justify-content: center;
        line-height: 1.1;
    }
    .talkwise-logo {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.7px;
        color: #0f172a;
        display: inline-flex;
        align-items: center;
    }
    .talkwise-logo span {
        color: #e62b1e;
    }
    .talkwise-tagline {
        font-size: 0.72rem;
        color: #64748b;
        font-weight: 600;
        letter-spacing: 0.2px;
        margin-top: 2px;
    }

    /* Hero Banner on Browse */
    .browse-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 70%, #311014 100%);
        border-radius: 16px;
        padding: 20px 26px;
        color: #ffffff;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 14px;
        box-shadow: 0 8px 22px -6px rgba(15, 23, 42, 0.25);
    }
    .browse-hero-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 4px 0;
    }
    .browse-hero-sub {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin: 0;
    }
    .hero-pill-stat {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.16);
        padding: 8px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #f8fafc;
    }

    /* Talk Cards Grid */
    .talk-card-wrapper {
        background: #ffffff;
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
        display: flex;
        flex-direction: column;
        margin-bottom: 10px;
        position: relative;
        z-index: 1;
        isolation: isolate;
    }
    .talk-card-wrapper:hover {
        transform: translateY(-4px);
        box-shadow: 0 14px 26px -6px rgba(15, 23, 42, 0.12);
        border-color: #cbd5e1;
    }
    .thumbnail-box {
        position: relative;
        width: 100%;
        height: 175px !important;
        min-height: 175px !important;
        max-height: 175px !important;
        background-color: #0f172a;
        overflow: hidden;
    }
    .thumbnail-img {
        width: 100% !important;
        height: 175px !important;
        object-fit: cover !important;
        display: block !important;
        opacity: 0.94;
        transition: transform 0.35s ease;
    }
    .talk-card-wrapper:hover .thumbnail-img {
        transform: scale(1.04);
    }
    .tag-badge {
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(15, 23, 42, 0.86);
        backdrop-filter: blur(6px);
        color: #ffffff;
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        padding: 4px 9px;
        border-radius: 6px;
    }
    .duration-badge {
        position: absolute;
        bottom: 8px;
        right: 8px;
        background: rgba(15, 23, 42, 0.82);
        backdrop-filter: blur(4px);
        color: #ffffff;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .card-body {
        padding: 14px 16px 14px 16px;
        display: flex;
        flex-direction: column;
        flex-grow: 1;
    }
    .speaker-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 6px;
    }
    .speaker-label {
        font-size: 0.79rem;
        font-weight: 600;
        color: #64748b;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .sentiment-chip {
        flex-shrink: 0;
        background: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 1px 7px;
        border-radius: 999px;
    }
    .talk-headline {
        font-size: 1.03rem;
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
        font-size: 0.83rem;
        color: #475569;
        line-height: 1.48;
        margin-bottom: 12px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.45em;
    }
    .quote-badge-box {
        background-color: #f8fafc;
        border-left: 3px solid #e62b1e;
        padding: 7px 10px;
        border-radius: 5px;
        font-size: 0.77rem;
        line-height: 1.42;
        color: #334155;
        font-style: italic;
        margin-bottom: 10px;
    }
    .match-meta-row {
        margin-bottom: 8px;
        font-size: 0.78rem;
        color: #059669;
        font-weight: 700;
    }
    .card-footer-stats {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-top: 10px;
        border-top: 1px solid #f1f5f9;
        font-size: 0.78rem;
        color: #64748b;
        font-weight: 500;
    }
    .watch-link {
        color: #e62b1e !important;
        text-decoration: none;
        font-weight: 700;
        font-size: 0.82rem;
    }
    .watch-link:hover {
        text-decoration: underline;
    }

    /* Sign In Split Screen Layout */
    .signin-hero-panel {
        background: linear-gradient(180deg, rgba(15,23,42,0.72) 0%, rgba(15,23,42,0.95) 100%), url('https://images.unsplash.com/photo-1614728894747-a83421e2b9c9?w=900&auto=format&fit=crop&q=80');
        background-size: cover;
        background-position: center;
        border-radius: 18px;
        min-height: 560px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 42px;
        color: white;
        box-shadow: 0 20px 40px -12px rgba(15, 23, 42, 0.3);
    }
    .signin-hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        line-height: 1.18;
        color: #ffffff;
        max-width: 350px;
    }
    .signin-hero-sub {
        color: #cbd5e1;
        font-size: 0.96rem;
        max-width: 340px;
        margin-top: 14px;
        line-height: 1.5;
    }
    .ted-brand-logo {
        font-size: 2.3rem;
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
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.12);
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
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px;
        padding: 12px 18px;
        text-align: center;
    }
    .stat-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffffff;
    }
    .stat-lbl {
        font-size: 0.76rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Seed Talk Highlight Banner on For You */
    .seed-banner {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #e62b1e;
        border-radius: 12px;
        padding: 14px 18px;
        margin: 12px 0 18px 0;
    }
    .interest-chip {
        display: inline-block;
        background: #fef2f2;
        color: #b91c1c;
        border: 1px solid #fecaca;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0 6px 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# NAVIGATION BAR (TalkWise Brand + Active Highlighting + User Account Controls)
# -----------------------------------------------------------------------------
nav_col1, nav_col2, nav_col3 = st.columns([1.4, 3.6, 2.2], vertical_alignment="center")

with nav_col1:
    st.markdown(
        '<div class="talkwise-brand-wrap">'
        '<div class="talkwise-logo">TalkWise<span>.</span></div>'
        '<div class="talkwise-tagline">Ideas Worth Recommending</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with nav_col2:
    n1, n2, n3 = st.columns(3, gap="small")
    with n1:
        if st.button(
            "🔎 Browse",
            key="nav_browse",
            type="primary" if st.session_state.current_page == 'browse' else "secondary",
            use_container_width=True,
        ):
            if not st.session_state.authenticated:
                apply_authenticated_user(
                    {
                        "name": "Guest Explorer",
                        "email": "",
                        "username": "@guest",
                        "provider": "Guest Session",
                        "interests": st.session_state.user_interests,
                        "favorites": st.session_state.favorites,
                    },
                    default_provider="Guest Session",
                    next_page="browse",
                    is_guest=True,
                )
            else:
                st.session_state.current_page = 'browse'
            st.rerun()
    with n2:
        if st.button(
            "✨ For You",
            key="nav_foryou",
            type="primary" if st.session_state.current_page == 'for_you' else "secondary",
            use_container_width=True,
        ):
            if not st.session_state.authenticated:
                apply_authenticated_user(
                    {
                        "name": "Guest Explorer",
                        "email": "",
                        "username": "@guest",
                        "provider": "Guest Session",
                        "interests": st.session_state.user_interests,
                        "favorites": st.session_state.favorites,
                    },
                    default_provider="Guest Session",
                    next_page="for_you",
                    is_guest=True,
                )
            else:
                st.session_state.current_page = 'for_you'
            st.rerun()
    with n3:
        if st.button(
            "ℹ️ About",
            key="nav_about",
            type="primary" if st.session_state.current_page == 'about' else "secondary",
            use_container_width=True,
        ):
            st.session_state.current_page = 'about'
            st.rerun()

with nav_col3:
    if st.session_state.authenticated and not st.session_state.is_guest:
        p_col1, p_col2 = st.columns([2.0, 1.0])
        with p_col1:
            fav_cnt = len(st.session_state.favorites)
            dp_label = f"👤 {st.session_state.username}" + (f" ({fav_cnt})" if fav_cnt else "")
            if st.button(
                dp_label,
                key="btn_open_profile",
                type="primary" if st.session_state.current_page == 'profile' else "secondary",
                use_container_width=True,
            ):
                st.session_state.current_page = 'profile'
                st.rerun()
        with p_col2:
            if st.button("Logout", key="btn_logout", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.is_guest = False
                st.session_state.firebase_uid = ''
                st.session_state.photo_url = ''
                st.session_state.current_page = 'signin'
                st.rerun()
    elif st.session_state.authenticated and st.session_state.is_guest:
        g_col1, g_col2 = st.columns([1.4, 1.4])
        with g_col1:
            if st.button(
                "🎯 Interests",
                key="btn_guest_interests",
                type="primary" if st.session_state.current_page == 'onboarding' else "secondary",
                use_container_width=True,
            ):
                st.session_state.current_page = 'onboarding'
                st.rerun()
        with g_col2:
            if st.button("Sign In | TED", key="btn_guest_signin", type="primary", use_container_width=True):
                st.session_state.current_page = 'signin'
                st.rerun()
    else:
        if st.button(
            "Sign In | TED",
            key="btn_nav_signin",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.current_page = 'signin'
            st.rerun()

st.markdown("<hr style='margin-top: 8px; margin-bottom: 20px; border-color: #f1f5f9;' />", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 1: SIGN IN / REGISTRATION / FIREBASE OAUTH (Allowing About & Guest Preview)
# -----------------------------------------------------------------------------
if st.session_state.current_page == 'signin' or (not st.session_state.authenticated and st.session_state.current_page != 'about'):
    hero_col, form_col = st.columns([1.08, 1], gap="large")

    with hero_col:
        st.markdown("""
        <div class="signin-hero-panel">
            <div>
                <div class="signin-hero-title">Your TED account unlocks a world of ideas</div>
                <div class="signin-hero-sub">
                    Explore 2,628+ talks with hybrid ML recommendations, natural-language quote search, and saved playlists.
                </div>
            </div>
            <div class="ted-brand-logo">TED</div>
        </div>
        """, unsafe_allow_html=True)

    with form_col:
        st.markdown("### Sign in or create your account")
        st.caption("Access personalized recommendations, follow topic interests, and save favorite talks.")

        auth_tab1, auth_tab2 = st.tabs(["🔑 Sign In", "📝 Create Account"])

        # Tab 1: Sign in with existing credentials
        with auth_tab1:
            si_email = st.text_input("Gmail or Email address", value=st.session_state.user_email, key="si_email_field", placeholder="name@gmail.com")
            si_pass = st.text_input("Password", type="password", value="Ayush@123" if si_email == "ayush.gupta@gmail.com" else "", key="si_pass_field", placeholder="Enter your password")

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
                if st.button("⚡ Demo Sign In (Ayush)", key="btn_quick_ayush", use_container_width=True):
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

        st.markdown("<div style='text-align: center; margin: 16px 0; color: #94a3b8; font-size: 0.85rem;'>───────── Or continue with ─────────</div>", unsafe_allow_html=True)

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
                'width: 100%; padding: 11px 14px; border-radius: 10px;'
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

        if st.button("👀 Explore Catalog as Guest", key="btn_guest_explore", use_container_width=True):
            apply_authenticated_user(
                {
                    "name": "Guest Explorer",
                    "email": "",
                    "username": "@guest",
                    "provider": "Guest Session",
                    "interests": ["Technology", "Science", "Innovation"],
                    "favorites": [],
                },
                default_provider="Guest Session",
                next_page="browse",
                is_guest=True,
            )
            st.rerun()

# -----------------------------------------------------------------------------
# PAGE 2: USER PROFILE PAGE (Under User DP)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'profile':
    st.markdown("## 👤 User Profile & Account Settings")
    st.caption("Manage your verified TED identity, saved talks library, watch history, and topic preferences.")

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
                            ✔ Verified {html.escape(st.session_state.auth_provider)}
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
                    <div class="stat-val">{len(st.session_state.watch_history)}</div>
                    <div class="stat-lbl">Viewed</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    p_tab1, p_tab2, p_tab3 = st.tabs(["⭐ Saved Talks", "🕒 Recently Viewed", "🎯 Topic Interests"])

    # Tab 1: Saved Favorites Gallery
    with p_tab1:
        fav_ids = st.session_state.favorites
        if not fav_ids:
            st.info("You haven't saved any talks yet. Browse talks and click **🤍 Save** on any talk to add it here.")
            if st.button("🔎 Discover Talks Now", type="primary", key="prof_go_browse"):
                st.session_state.current_page = 'browse'
                st.rerun()
        else:
            fav_talks = df_talks[df_talks['talk_id'].isin(fav_ids)]
            st.markdown(f"### You have **{len(fav_talks)}** saved talks in your library")
            render_talk_grid(fav_talks, key_prefix="prof_fav", allow_remove_fav=True)

    # Tab 2: Watch / Preview History
    with p_tab2:
        hist_ids = st.session_state.watch_history
        if not hist_ids:
            st.info("No viewed talks yet. Click **Info** on any talk card to inspect its summary and track it here.")
        else:
            hist_talks = df_talks[df_talks['talk_id'].isin(hist_ids)].copy()
            order_map = {tid: i for i, tid in enumerate(hist_ids)}
            hist_talks['_ord'] = hist_talks['talk_id'].map(order_map)
            hist_talks = hist_talks.sort_values('_ord')
            st.markdown(f"### Last **{len(hist_talks)}** talks you inspected")
            render_talk_grid(hist_talks, key_prefix="prof_hist")

    # Tab 3: Manage Interests
    with p_tab3:
        st.markdown("### Update Your Topic Interests")
        st.caption("Select categories to dynamically guide your personalized **✨ For You** feed.")

        all_available = TOPIC_CATEGORIES[1:]
        cols = st.columns(4)
        new_interests = []
        for idx, cat in enumerate(all_available):
            with cols[idx % 4]:
                is_active = cat in st.session_state.user_interests
                if st.checkbox(f"{TOPIC_ICONS.get(cat, '📌')} {cat}", value=is_active, key=f"prof_int_{cat}"):
                    new_interests.append(cat)

        if st.button("Save Updated Interests", type="primary", key="btn_save_prof_interests"):
            st.session_state.user_interests = new_interests if new_interests else ["Technology", "Science"]
            if st.session_state.user_email:
                auth_manager.update_user_interests(st.session_state.user_email, st.session_state.user_interests)
            st.toast("Topic interests updated!")
            st.success("Interests saved successfully!")
            st.rerun()

    st.markdown("---")
    if st.button("← Back to Browse Talks", type="secondary", key="prof_back_browse"):
        st.session_state.current_page = 'browse'
        st.rerun()

# -----------------------------------------------------------------------------
# PAGE 3: INTEREST CATEGORIES ONBOARDING
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'onboarding':
    st.markdown("## 🎯 Choose Your Areas of Interest")
    st.markdown("Select topic categories that inspire you. We'll tune your personalized **✨ For You** recommendation feed.")
    st.markdown("---")

    all_available = TOPIC_CATEGORIES[1:]

    qc1, qc2, qc3 = st.columns([1, 1, 4])
    with qc1:
        if st.button("Select All", key="onb_sel_all", use_container_width=True):
            for cat in all_available:
                st.session_state[f"cat_onboard_{cat}"] = True
            st.rerun()
    with qc2:
        if st.button("Clear All", key="onb_clr_all", use_container_width=True):
            for cat in all_available:
                st.session_state[f"cat_onboard_{cat}"] = False
            st.rerun()

    cols = st.columns(4)
    updated_interests = []
    for idx, cat in enumerate(all_available):
        with cols[idx % 4]:
            key_cb = f"cat_onboard_{cat}"
            if key_cb not in st.session_state:
                st.session_state[key_cb] = cat in st.session_state.user_interests
            kw = 'global' if cat == 'Global Issues' else cat.lower()
            cat_count = int(df_talks['tags_string'].str.contains(kw, case=False, na=False).sum())
            checked = st.checkbox(f"{TOPIC_ICONS.get(cat, '📌')} {cat} ({cat_count})", key=key_cb)
            if checked:
                updated_interests.append(cat)

    st.markdown("---")
    c_save1, c_save2 = st.columns([1.4, 4])
    with c_save1:
        if st.button("Save & Explore Talks →", type="primary", use_container_width=True):
            st.session_state.user_interests = updated_interests if updated_interests else ['Technology', 'Science']
            if st.session_state.user_email:
                auth_manager.update_user_interests(st.session_state.user_email, st.session_state.user_interests)
            st.session_state.current_page = 'for_you'
            st.toast("Preferences saved!")
            st.rerun()
    with c_save2:
        st.caption(f"Selected **{len(updated_interests)}** topic categories. You can update these anytime.")

# -----------------------------------------------------------------------------
# PAGE 4: BROWSE TALKS (Semantic & Quote Search + Responsive Category Pills)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'browse':
    # Friendly Personalized Greeting Banner
    first_name = (st.session_state.user_name or "Explorer").split()[0]
    greeting = f"Welcome back, {html.escape(first_name)} 👋" if not st.session_state.is_guest else "Explore 2,628+ TED Talks 💡"
    st.markdown(
        f'<div class="browse-hero">'
        f'<div>'
        f'<div class="browse-hero-title">{greeting}</div>'
        f'<p class="browse-hero-sub">Search by single topic, full question, or verbatim TED quote — or browse by category below.</p>'
        f'</div>'
        f'<div style="display:flex; gap:10px; flex-wrap:wrap;">'
        f'<span class="hero-pill-stat">📚 {len(df_talks):,} Talks</span>'
        f'<span class="hero-pill-stat">❤️ {len(st.session_state.favorites)} Saved</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Search, Duration & Sort Controls
    search_col, dur_col, sort_col, clr_col = st.columns([3.2, 1.15, 1.25, 0.7])

    with search_col:
        st.text_input(
            "Search talks",
            key="browse_search_input",
            placeholder="🔍 Search words, questions, or quotes (e.g. 'creativity in schools', 'AI', 'sleep')...",
            label_visibility="collapsed",
        )
        if st.session_state.browse_search_input != st.session_state.search_query:
            st.session_state.search_query = st.session_state.browse_search_input
            st.session_state.page_number = 1
            if st.session_state.search_query.strip():
                st.session_state.sort_by = "Most Relevant"
                st.session_state.browse_sort_select = "Most Relevant"
            st.rerun()

    with dur_col:
        st.selectbox(
            "Duration",
            options=["Any Duration", "Short (< 10 min)", "Medium (10–20 min)", "Long (> 20 min)"],
            key="browse_dur_select",
            label_visibility="collapsed",
        )
        if st.session_state.browse_dur_select != st.session_state.browse_duration:
            st.session_state.browse_duration = st.session_state.browse_dur_select
            st.session_state.page_number = 1
            st.rerun()

    with sort_col:
        st.selectbox(
            "Sort by",
            options=["Most Viewed", "Most Relevant", "Duration (Short)", "Duration (Long)", "Newest"],
            key="browse_sort_select",
            label_visibility="collapsed",
        )
        if st.session_state.browse_sort_select != st.session_state.sort_by:
            st.session_state.sort_by = st.session_state.browse_sort_select
            st.session_state.page_number = 1
            st.rerun()

    with clr_col:
        has_active_filters = bool(
            st.session_state.search_query.strip()
            or st.session_state.selected_category != 'All Topics'
            or st.session_state.browse_duration != 'Any Duration'
        )
        st.button(
            "↺ Reset",
            key="btn_reset_top",
            disabled=not has_active_filters,
            on_click=reset_browse_filters,
            use_container_width=True,
            help="Reset search and filters",
        )

    # Quick-try semantic search suggestions when search bar is empty
    if not st.session_state.search_query.strip():
        st.caption("Quick try semantic & quote search:")
        sample_queries = [
            ("💡 Creativity in schools", "creativity in schools"),
            ("🤖 Artificial intelligence", "artificial intelligence"),
            ("🧠 Break bad habits", "how to break a bad habit"),
            ("💬 'Prepared to be wrong'", "if you are not prepared to be wrong"),
        ]
        s_cols = st.columns(4, gap="small")
        for idx, (label, q_val) in enumerate(sample_queries):
            with s_cols[idx]:
                st.button(
                    label,
                    key=f"quick_q_{idx}",
                    on_click=apply_quick_search_cb,
                    args=(q_val,),
                    use_container_width=True,
                )

    # Responsive auto-wrapping Topic Pills (replaces cramped 14-column layout)
    chosen_cat = st.pills(
        "Filter by Topic",
        options=TOPIC_CATEGORIES,
        selection_mode="single",
        key="browse_cat_pills",
        label_visibility="collapsed",
    )
    resolved_cat = chosen_cat if chosen_cat else 'All Topics'
    if resolved_cat != st.session_state.selected_category:
        st.session_state.selected_category = resolved_cat
        st.session_state.page_number = 1
        st.rerun()

    # -------------------------------------------------------------------------
    # SEARCH & FILTER DISPATCH
    # -------------------------------------------------------------------------
    is_semantic_search = bool(st.session_state.search_query and st.session_state.search_query.strip())

    if is_semantic_search:
        search_results_df = semantic_engine.search(st.session_state.search_query, top_n=80)
        filtered_df = search_results_df if not search_results_df.empty else pd.DataFrame()

        if not filtered_df.empty and 'film_year' not in filtered_df.columns:
            filtered_df = pd.merge(
                filtered_df,
                df_talks[['talk_id', 'film_year', 'published_date', 'speaker_occupation', 'description']],
                on='talk_id',
                how='left',
                suffixes=('', '_full'),
            )
            if 'description_full' in filtered_df.columns:
                filtered_df['description'] = filtered_df['description'].fillna(filtered_df['description_full'])

        if not filtered_df.empty and st.session_state.selected_category != 'All Topics':
            kw = 'global' if st.session_state.selected_category == 'Global Issues' else st.session_state.selected_category.lower()
            filtered_df = filtered_df[filtered_df['tags_string'].str.contains(kw, case=False, na=False)]

        filtered_df = apply_duration_filter(filtered_df, st.session_state.browse_duration)
        filtered_df = apply_sort_order(filtered_df, st.session_state.sort_by, default_score_col="search_score")
    else:
        filtered_df = df_talks.copy()
        if st.session_state.selected_category != 'All Topics':
            kw = 'global' if st.session_state.selected_category == 'Global Issues' else st.session_state.selected_category.lower()
            filtered_df = filtered_df[filtered_df['tags_string'].str.contains(kw, case=False, na=False)]

        filtered_df = apply_duration_filter(filtered_df, st.session_state.browse_duration)
        filtered_df = apply_sort_order(filtered_df, st.session_state.sort_by, default_score_col="views")

    total_results = len(filtered_df)
    page_size = 9
    total_pages = max(1, int(np.ceil(total_results / page_size)))
    current_p = min(st.session_state.page_number, total_pages)
    start_idx = (current_p - 1) * page_size
    end_idx = min(start_idx + page_size, total_results)

    page_talks = filtered_df.iloc[start_idx:end_idx]

    # Status summary line
    stat_col1, stat_col2 = st.columns([1.4, 1])
    with stat_col1:
        dur_note = f" &bull; {st.session_state.browse_duration}" if st.session_state.browse_duration != "Any Duration" else ""
        if is_semantic_search:
            safe_q = html.escape(st.session_state.search_query)
            st.markdown(
                f"<span style='color: #059669; font-size: 0.9rem;'>⚡ Semantic Search for <b>\"{safe_q}\"</b> &bull; Found <b>{total_results}</b> matches{dur_note}</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span style='color: #64748b; font-size: 0.9rem;'>Showing <b>{len(page_talks)}</b> of <b>{total_results:,}</b> talks in <b>{html.escape(st.session_state.selected_category)}</b>{dur_note}</span>",
                unsafe_allow_html=True,
            )
    with stat_col2:
        st.markdown(f"<div style='text-align: right; color: #64748b; font-size: 0.9rem;'>Page <b>{current_p}</b> of <b>{total_pages}</b></div>", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)

    # 3-Column Card Grid
    if total_results == 0:
        st.warning("No talks found matching your current search or filters.")
        st.button(
            "↺ Clear Search & Reset Filters",
            type="primary",
            key="btn_reset_empty",
            on_click=reset_browse_filters,
        )
    else:
        render_talk_grid(page_talks, key_prefix="browse", is_semantic_search=is_semantic_search)

        # Clean Pagination Controls
        st.markdown("---")
        p_first, p_prev, p_info, p_next, p_last = st.columns([0.9, 1.1, 2.2, 1.1, 0.9])
        with p_first:
            if st.button("⏮ First", disabled=(current_p <= 1), use_container_width=True):
                st.session_state.page_number = 1
                st.rerun()
        with p_prev:
            if st.button("← Previous", disabled=(current_p <= 1), use_container_width=True):
                st.session_state.page_number = max(1, current_p - 1)
                st.rerun()
        with p_info:
            st.markdown(f"<div style='text-align: center; color: #64748b; font-size: 0.9rem; padding-top: 7px;'>Page <b>{current_p}</b> of <b>{total_pages}</b></div>", unsafe_allow_html=True)
        with p_next:
            if st.button("Next →", disabled=(current_p >= total_pages), use_container_width=True):
                st.session_state.page_number = min(total_pages, current_p + 1)
                st.rerun()
        with p_last:
            if st.button("Last ⏭", disabled=(current_p >= total_pages), use_container_width=True):
                st.session_state.page_number = total_pages
                st.rerun()

# -----------------------------------------------------------------------------
# PAGE 5: FOR YOU (Interest-Driven Feed + Similar-Talk Hybrid Explorer)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'for_you':
    fy_head1, fy_head2 = st.columns([3.5, 1.1], vertical_alignment="center")
    with fy_head1:
        st.markdown("## ✨ Personalized Recommendations For You")
        chips_html = "".join(
            f'<span class="interest-chip">{TOPIC_ICONS.get(cat, "📌")} {html.escape(cat)}</span>'
            for cat in st.session_state.user_interests
        )
        st.markdown(chips_html, unsafe_allow_html=True)
    with fy_head2:
        if st.button("🎯 Edit Interests", key="fy_edit_interests", use_container_width=True):
            st.session_state.current_page = 'onboarding'
            st.rerun()

    # Mode switcher between Interest-Based Personalized Feed & Reference Talk Similarity
    fy_mode = st.segmented_control(
        "Recommendation Mode",
        options=['🎯 Tailored to Your Interests', '🔍 Similar to a Selected Talk'],
        key="for_you_mode",
        label_visibility="collapsed",
    )
    if not fy_mode:
        fy_mode = '🎯 Tailored to Your Interests'

    # Filters & Sort Bar
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        yt_sort = st.selectbox(
            "Sort by",
            options=["Top Match", "Most Viewed", "Top Rated", "Newest"],
            index=0,
            key="fy_sort",
        )
    with f2:
        yt_duration = st.selectbox(
            "Duration",
            options=["Any Duration", "Short (< 10 min)", "Medium (10–20 min)", "Long (> 20 min)"],
            index=0,
            key="fy_dur",
        )
    with f3:
        yt_tone = st.selectbox(
            "Tone / Vibe",
            options=["All Tones", "Inspiring", "Informative", "Funny", "Fascinating", "Persuasive", "Courageous"],
            index=0,
            key="fy_tone",
        )
    with f4:
        yt_topic = st.selectbox(
            "Topic Category",
            options=["All Topics"] + TOPIC_CATEGORIES[1:],
            index=0,
            key="fy_topic",
        )

    if fy_mode == '🔍 Similar to a Selected Talk':
        talk_titles = sorted(df_talks['title'].unique().tolist())
        seed_row = df_talks[df_talks['talk_id'] == st.session_state.seed_talk_id]
        seed_title = seed_row.iloc[0]['title'] if not seed_row.empty else talk_titles[0]

        selected_seed_title = st.selectbox(
            "🎯 Select a reference talk to discover similar recommendations:",
            options=talk_titles,
            index=talk_titles.index(seed_title) if seed_title in talk_titles else 0,
        )
        seed_match = df_talks[df_talks['title'] == selected_seed_title].iloc[0]
        selected_seed_id = int(seed_match['talk_id'])
        st.session_state.seed_talk_id = selected_seed_id

        st.markdown(
            f'<div class="seed-banner">'
            f'<div style="font-size:0.76rem; text-transform:uppercase; letter-spacing:0.5px; color:#e62b1e; font-weight:700;">Seed Talk Reference</div>'
            f'<div style="font-size:1.05rem; font-weight:700; color:#0f172a; margin-top:2px;">{html.escape(str(seed_match["title"]))}</div>'
            f'<div style="font-size:0.84rem; color:#475569; margin-top:2px;">'
            f'{html.escape(str(seed_match["main_speaker"]))} &bull; {int(seed_match["duration_minutes"])} min &bull; 👁 {format_compact_views(seed_match["views"])} views'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        hybrid_model.alpha = 0.65
        recs_df = hybrid_model.recommend("U0001", selected_seed_id, top_n=40)
        if not recs_df.empty:
            merged_recs = pd.merge(
                recs_df,
                df_talks[['talk_id', 'description', 'speaker_occupation', 'url', 'duration_minutes', 'views', 'tags_string', 'dominant_sentiment', 'published_date', 'film_year']],
                on='talk_id',
                how='left',
            )
        else:
            merged_recs = pd.DataFrame()
        feed_heading = f'Recommended Similar Talks for *"{selected_seed_title}"*'
    else:
        merged_recs = get_interest_based_recommendations(
            st.session_state.user_interests,
            st.session_state.favorites,
            top_n=45,
        )
        feed_heading = "Top Talks Curated Around Your Topic Interests & Saved Favorites"

    if not merged_recs.empty:
        merged_recs = apply_duration_filter(merged_recs, yt_duration)

        if yt_topic != "All Topics":
            kw = 'global' if yt_topic == 'Global Issues' else yt_topic.lower()
            merged_recs = merged_recs[merged_recs['tags_string'].str.contains(kw, case=False, na=False)]

        if yt_tone != "All Tones":
            merged_recs = merged_recs[merged_recs['dominant_sentiment'].str.contains(yt_tone, case=False, na=False)]

        if yt_sort == "Most Viewed":
            merged_recs = merged_recs.sort_values(by='views', ascending=False)
        elif yt_sort == "Top Rated":
            merged_recs = merged_recs.sort_values(by='cf_predicted_rating', ascending=False)
        elif yt_sort == "Newest":
            merged_recs = merged_recs.sort_values(by='published_date', ascending=False)
        else:
            merged_recs = merged_recs.sort_values(by='hybrid_score', ascending=False)

        top_display = merged_recs.head(9)
        st.markdown(f"### Showing **{len(top_display)}** {feed_heading}")

        if top_display.empty:
            st.warning("No recommendations matched all active filters. Try widening Duration, Tone, or Topic filters.")
        else:
            render_talk_grid(top_display, key_prefix="fy", show_match_badge=True)
    else:
        st.info("Generating personalized recommendations...")

# -----------------------------------------------------------------------------
# PAGE 6: ABOUT PROJECT (Tabbed Technical Documentation)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'about':
    st.markdown("# 💡 Personalized TED Talks Recommendation System")
    st.markdown("### End-to-End Machine Learning System, Full-Stack Architecture & QA Verification")
    st.markdown("**Author:** Ayush Gupta &nbsp;|&nbsp; **Program:** Springboard Internship Program &nbsp;|&nbsp; **Branch:** `student/Ayush29-svg`")
    st.markdown("---")

    about_t1, about_t2, about_t3, about_t4 = st.tabs([
        "🚀 Overview & Architecture",
        "🧠 ML Pipeline & Modules",
        "📊 Benchmarks & EDA",
        "⚙️ Setup & Deployment",
    ])

    with about_t1:
        st.markdown("## 1. Executive Summary & Problem Formulation")
        st.markdown("""
        The **Personalized TED Talks Recommendation System** addresses the challenge of discovering relevant, high-impact ideas across an expansive catalog of **2,628 TED Talks**. In large-scale video platforms, users face choice overload and filter bubbles: pure keyword searches miss semantic concepts, while pure collaborative filtering suffers from cold-start sparsity.

        This project delivers an end-to-end recommender system combining:
        1. **Multi-Field TF-IDF Feature Engineering** over combined title, speaker occupation, topic tags, and descriptions (5,000-dimensional Content Soup) plus 8,000-dimensional transcripts.
        2. **Latent Matrix Factorization via TruncatedSVD** (25 latent components) over 500 viewer personas and 17,311 interactions (98.68% matrix sparsity).
        3. **Dynamic Hybrid Fusion Engine** blending content similarity and predicted collaborative user affinity:
           $$\\text{Score}_{\\text{hybrid}} = \\alpha \\cdot \\text{Sim}_{\\text{content}} + (1 - \\alpha) \\cdot \\text{Rating}_{\\text{norm}}$$
        4. **Semantic & Quote Vector Search Engine** resolving single keywords, natural language questions, and verbatim quotes.
        5. **Firebase Authentication & Full-Stack Deployment** pairing **FastAPI** (`src/api.py`) with **TalkWise Streamlit UI** (`src/app.py`).
        """)

        st.markdown("## 2. System Architecture & Workflow")
        st.code("""
  [ Raw Metadata (2,628) & Transcripts (2,542) ]
                        │
                        ▼
        [ Data Preprocessing Pipeline ]
        ├── Imputation (Title + Description fallback for 86 talks)
        ├── Normalization (Spoken cue stripping & stopwords)
        └── Content Soup (Title + Speaker + Occupation + Tags + Description)
                        │
                        ▼
       [ Feature Engineering & Vectorization ]
        ├── Content Soup TF-IDF (5,000 features, n-grams 1–2)
        ├── Transcript TF-IDF (8,000 features)
        ├── Semantic Search Vectorizer (8,000 features + quote boosting)
        └── Sparse CSR Interaction Matrix (500 users × 2,628 talks)
                        │
                        ▼
      [ Recommendation & Search Engines ]
        ├── Content-Based Filtering (Cosine Similarity)
        ├── Collaborative Filtering (TruncatedSVD, k=25)
        ├── Hybrid Fusion (Dynamic Weighted Blending)
        └── Semantic & Quote Vector Search
                        │
                        ▼
    [ Full-Stack Deployment & QA Verification ]
    ├── FastAPI Backend (src/api.py on port 8000, Swagger /docs)
    ├── TalkWise Streamlit Client (src/app.py on port 8501)
    └── Automated Pytest Suite (98 / 98 Passed across 11 modules)
        """, language="text")

    with about_t2:
        st.markdown("## Module-by-Module Technical Breakdown")
        with st.expander("📁 Module 1: Data Collection & Catalog Profiling", expanded=True):
            st.markdown("""
            * **Metadata Archive (`ted_main.csv`)**: 2,628 talks spanning 17 fields (views, durations, publication dates, speaker professions, community ratings across 14 sentiments).
            * **Verbatim Transcripts (`transcripts.csv`)**: 2,542 transcripts mapped by talk URL.
            * **Catalog Diversity**: 2,228 unique speakers, 1,513 occupations, and 423 topic tags.
            """)
        with st.expander("🧹 Module 2: Data Preprocessing & Cleaning", expanded=True):
            st.markdown("""
            * **Missing Value Imputation**: 86 talks missing transcripts were imputed using title + description, preserving 100% catalog coverage.
            * **Spoken Cue Normalization**: Stripped `(Laughter)`, `(Applause)`, `[Music]`, URLs, punctuation, and English stopwords.
            * **Interaction Matrix**: 17,311 ratings across 500 viewer personas (`U0001`–`U0500`) with 98.68% sparsity.
            """)
        with st.expander("🔬 Module 3: Feature Engineering & Vectorization", expanded=True):
            st.markdown("""
            * **Content Soup TF-IDF**: Unigram + bigram vectorizer (`max_features=5,000`, `sublinear_tf=True`).
            * **Transcript TF-IDF**: Deep vocabulary vectorizer (`max_features=8,000`).
            * **Sparse CSR & Similarity Matrices**: Precomputed pairwise content cosine similarity for instant look-ups.
            """)
        with st.expander("⚙️ Module 4: Recommendation & Semantic Search", expanded=True):
            st.markdown("""
            * **Content-Based + TruncatedSVD + Hybrid Blending**: Excludes query item and watched talks, ranks monotonically.
            * **Semantic & Quote Search**: Matches words, natural language questions, and famous quotes across talks.
            """)
        with st.expander("🔐 Module 5 & 6: Firebase Auth, FastAPI & Automated QA", expanded=True):
            st.markdown("""
            * **Authentication (`src/firebase_auth.py`, `src/auth_manager.py`)**: Supports Firebase Google Sign-In, Email/Password signup/login, and Password Reset links.
            * **Automated Test Suite (`tests/`)**: **98 / 98 pytest tests passing** across 11 modular test files (`docs/TESTING_REPORT.md`).
            """)

    with about_t3:
        st.markdown("## Model Evaluation & Benchmark Results")
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Collaborative RMSE", "0.7201")
        col_m2.metric("Matrix Sparsity", "98.68%")
        col_m3.metric("QA Test Suite", "98 / 98", "100% Pass")
        col_m4.metric("Catalog Size", f"{len(df_talks):,} talks")

        csv_eval = os.path.join(BASE_DIR, 'evaluation_reports', 'model_comparison_metrics.csv')
        if os.path.exists(csv_eval):
            st.markdown("#### Comparative Ranking Quality Across Recommendation Strategies")
            st.dataframe(pd.read_csv(csv_eval), use_container_width=True)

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

        st.markdown("#### Exploratory Data Analysis Highlights")
        eda_c1, eda_c2 = st.columns(2)
        eda1 = os.path.join(BASE_DIR, 'eda_visualizations', 'talk_duration_distribution.png')
        eda2 = os.path.join(BASE_DIR, 'eda_visualizations', 'top_25_tags_distribution.png')
        if os.path.exists(eda1):
            eda_c1.image(eda1, caption="Talk Duration Distribution (Clustered at 14–18 mins)")
        if os.path.exists(eda2):
            eda_c2.image(eda2, caption="Top 25 Topic Tags Frequency Distribution")

    with about_t4:
        st.markdown("## Local Execution & Cloud Deployment")
        st.code("""
# 1. Clone the repository and switch to student branch
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
cd personalized-ted-talks-recommender
git checkout student/Ayush29-svg

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the 98-test automated pytest suite
python -m pytest tests/ -v

# 4. Launch Unified FastAPI Backend + TalkWise Streamlit Frontend
python src/run_system.py
        """, language="bash")
        st.info("Cloud Deployment: Push to GitHub and deploy `src/app.py` directly on Streamlit Community Cloud (share.streamlit.io), or pair `src/api.py` on Render/Railway with authorized domains configured in Firebase Console.")
