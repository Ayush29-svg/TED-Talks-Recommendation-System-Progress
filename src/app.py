"""
TalkWise: Personalized TED Talks Recommendation System
Web Application featuring:
- 7,886+ Curated TED & TEDx Talks with Automatic Live Updates
- TF-IDF + 256-dim LSA Semantic Search & Mood/Goal Recommendations
- Hybrid Recommendations + Live Online Taste Re-Ranking
- Firebase Authentication & Local Profile Settings (Light/Dark Themes, Feed Tuning)
- Interactive Plotly Analytics & Embedded Talk Playback
Author: Ayush Gupta
"""
import os
import re
import sys
import ast
import copy
import html
import pickle
import urllib.parse
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

# Configure page metadata and layout
st.set_page_config(
    page_title="TalkWise - Personalized TED Talks Recommender",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
SRC_DIR = os.path.join(BASE_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

def _read_config(key: str, default: str) -> str:
    """Read config from environment variable or Streamlit secrets for cloud deployment."""
    env_val = os.environ.get(key)
    if env_val:
        return str(env_val).strip()
    try:
        if key in st.secrets and st.secrets[key]:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


API_BASE_URL = _read_config("API_BASE_URL", "http://127.0.0.1:8000")
PUBLIC_API_URL = _read_config("PUBLIC_API_URL", "http://localhost:8000")
PUBLIC_UI_URL = _read_config("PUBLIC_UI_URL", "http://localhost:8501")


def get_effective_ui_url() -> str:
    """Return the active public URL, inferring HTTPS host cleanly in cloud deployments."""
    if PUBLIC_UI_URL not in ("http://localhost:8501", "http://127.0.0.1:8501", ""):
        return PUBLIC_UI_URL.rstrip("/")
    try:
        headers = getattr(getattr(st, "context", None), "headers", None) or {}
        host = str(headers.get("host") or "").strip()
        if host and not host.startswith("localhost") and not host.startswith("127.0.0.1"):
            return f"https://{host}"
    except Exception:
        pass
    return PUBLIC_UI_URL.rstrip("/")


def is_oauth_redirect_reachable() -> bool:
    """True when Google OAuth redirect URL is reachable from the visitor's browser."""
    if PUBLIC_API_URL.startswith("https://") or (
        not PUBLIC_API_URL.startswith("http://localhost")
        and not PUBLIC_API_URL.startswith("http://127.0.0.1")
    ):
        return True
    try:
        headers = getattr(getattr(st, "context", None), "headers", None) or {}
        host = str(headers.get("host") or "").strip().lower()
        return (not host) or host.startswith("localhost") or host.startswith("127.0.0.1")
    except Exception:
        return True

# Import system modules
try:
    from src import auth_manager, firebase_auth, live_updater, recommendation_engine, search_engine
    from src.recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
    from src.search_engine import SemanticSearchEngine, load_search_engine
except ImportError:
    import auth_manager
    import firebase_auth
    import live_updater
    import recommendation_engine
    import search_engine
    from recommendation_engine import ContentBasedRecommender, CollaborativeFilteringRecommender, HybridRecommender
    from search_engine import SemanticSearchEngine, load_search_engine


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
        if module in ('__main__', 'recommendation_engine'):
            module = 'src.recommendation_engine'
        elif module == 'search_engine':
            module = 'src.search_engine'
        return super().find_class(module, name)


def clean_display_text(text: str) -> str:
    """Sanitize corrupted characters, mojibake, and encoding anomalies."""
    if not isinstance(text, str):
        return ""
    replacements = {
        'äóî': '—', 'äó_': "'", 'äóì': '"', 'äó\x9d': '"', 'äó¢': '•',
        'äóñ': '–', 'äóè': '...', 'í©': 'é', 'í¨': 'è', 'í±': 'ñ',
        'í³': 'ó', 'í¡': 'á', 'í\xad': 'í', 'íº': 'ú', 'Brení©': 'Brené',
        'â€œ': '"', 'â€\x9d': '"', 'â€™': "'", 'â€˜': "'", 'â€”': '—',
        'â€“': '–', 'â€¦': '...', 'Â': '',
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.strip()


_UI_CATALOG_COLS = {
    'talk_id', 'title', 'main_speaker', 'speaker_occupation', 'description',
    'duration_minutes', 'views', 'comments', 'tags_string', 'tags_list',
    'dominant_sentiment', 'url', 'thumbnail_url', 'film_year', 'published_date',
    'languages', 'event', 'source',
}


@st.cache_resource(show_spinner=False)
def load_assets():
    """Load compact binary catalog (or CSV fallback), pre-sorted indices, ratings, models, and search engine."""
    ui_pkl_path = os.path.join(BASE_DIR, 'data', 'processed', 'ui_catalog.pkl')
    data_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    ratings_path = os.path.join(BASE_DIR, 'data', 'processed', 'talk_ratings_matrix.csv')
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')

    df_talks = None
    if os.path.exists(ui_pkl_path):
        try:
            df_talks = pd.read_pickle(ui_pkl_path)
        except Exception:
            df_talks = None
    if df_talks is None:
        df_talks = pd.read_csv(
            data_path,
            usecols=lambda c: c in _UI_CATALOG_COLS,
            low_memory=False,
        )
    for col in ['title', 'main_speaker', 'speaker_occupation', 'description', 'event']:
        if col in df_talks.columns:
            df_talks[col] = df_talks[col].fillna('').astype(str).apply(clean_display_text)
    if 'tags_string' in df_talks.columns:
        df_talks['tags_string'] = df_talks['tags_string'].fillna('').astype(str).str.lower()

    if os.path.exists(ratings_path):
        df_ratings = pd.read_csv(ratings_path)
    else:
        df_ratings = pd.DataFrame()

    saved_models = None
    if os.path.exists(models_path):
        try:
            with open(models_path, 'rb') as f:
                saved_models = ModelUnpickler(f).load()
        except Exception:
            saved_models = None
    if saved_models is None:
        try:
            from src import feature_engineering as _fe
        except ImportError:
            import feature_engineering as _fe
        _fe.build_vectorizers()
        saved_models = recommendation_engine.train_and_evaluate_models()

    search_path = os.path.join(BASE_DIR, 'models', 'search_model.pkl')
    s_engine = None
    if os.path.exists(search_path):
        try:
            with open(search_path, 'rb') as sf:
                s_engine = ModelUnpickler(sf).load()
        except Exception:
            s_engine = None
    if s_engine is None:
        s_engine = load_search_engine()

    base_talk_lookup = df_talks.set_index('talk_id').to_dict(orient='index')
    ratings_lookup = (
        df_ratings.set_index('talk_id').to_dict(orient='index')
        if not df_ratings.empty and 'talk_id' in df_ratings.columns
        else {}
    )
    sorted_titles = sorted(df_talks['title'].dropna().astype(str).unique().tolist())

    sorted_frames = {
        'Most Viewed': df_talks.sort_values(by='views', ascending=False),
        'Duration (Short)': df_talks.sort_values(by='duration_minutes', ascending=True),
        'Duration (Long)': df_talks.sort_values(by='duration_minutes', ascending=False),
        'Newest': df_talks.sort_values(
            by='published_date' if 'published_date' in df_talks.columns else 'film_year',
            ascending=False,
        ),
    }

    return df_talks, df_ratings, saved_models, s_engine, base_talk_lookup, ratings_lookup, sorted_titles, sorted_frames


(
    df_talks,
    df_ratings_matrix,
    models_bundle,
    semantic_engine,
    BASE_TALK_LOOKUP,
    RATINGS_LOOKUP,
    ALL_SORTED_TITLES,
    BASE_SORTED_FRAMES,
) = load_assets()

content_model = models_bundle['content_model']
cf_model = models_bundle['cf_model']
hybrid_model = models_bundle['hybrid_model']
metrics = models_bundle.get('evaluation_metrics', {})

if st.session_state.get('live_df_override') is not None:
    df_talks = st.session_state.live_df_override
    TALK_LOOKUP = st.session_state.get('live_lookup_override') or BASE_TALK_LOOKUP
    SORTED_FRAMES = st.session_state.get('live_sorted_override') or BASE_SORTED_FRAMES
else:
    TALK_LOOKUP = BASE_TALK_LOOKUP
    SORTED_FRAMES = BASE_SORTED_FRAMES

# Multi-photo curated pools per category for visual variety when no official TED thumbnail is indexed
CATEGORY_IMAGE_POOLS = {
    'Technology': [
        'https://images.unsplash.com/photo-1518770660439-4636190af475?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1550751827-4bd374c3f58b?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1526374965328-7f61d4dc18c5?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1531297484001-80022131f5a1?w=600&auto=format&fit=crop&q=80',
    ],
    'Science': [
        'https://images.unsplash.com/photo-1507668077129-56e32842fceb?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1532187863486-abf9dbad1b69?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1462331940025-496dfbfc7564?w=600&auto=format&fit=crop&q=80',
    ],
    'Design': [
        'https://images.unsplash.com/photo-1507238691740-187a5b1d37b8?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1558655146-9f40138edfeb?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1503387762-592deb58ef4e?w=600&auto=format&fit=crop&q=80',
    ],
    'Business': [
        'https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1556761175-5973dc0f32e7?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?w=600&auto=format&fit=crop&q=80',
    ],
    'Culture': [
        'https://images.unsplash.com/photo-1460518451285-97b6aa326961?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1511632765486-a01980e01a18?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1529156069898-49953e39b3ac?w=600&auto=format&fit=crop&q=80',
    ],
    'Global Issues': [
        'https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1526778548025-fa2f459cd5c1?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1469571486292-0ba58a3f068b?w=600&auto=format&fit=crop&q=80',
    ],
    'Health': [
        'https://images.unsplash.com/photo-1505751172876-fa1923c5c528?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=600&auto=format&fit=crop&q=80',
    ],
    'Innovation': [
        'https://images.unsplash.com/photo-1485827404703-89b55fcc595e?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1519389950473-47ba0277781c?w=600&auto=format&fit=crop&q=80',
    ],
    'Education': [
        'https://images.unsplash.com/photo-1524178232363-1fb2b075b655?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1456513080510-7bf3a84b82f8?w=600&auto=format&fit=crop&q=80',
    ],
    'Psychology': [
        'https://images.unsplash.com/photo-1506126613408-eca07ce68773?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1499209974431-9dddcece7f88?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1516589178581-6cd7833ae3b2?w=600&auto=format&fit=crop&q=80',
    ],
    'Art': [
        'https://images.unsplash.com/photo-1579783900882-c0d3dad7b119?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1513364776144-60967b0f800f?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1460661419201-fd4cecdf8a8b?w=600&auto=format&fit=crop&q=80',
    ],
    'Environment': [
        'https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1501854140801-50d01698950b?w=600&auto=format&fit=crop&q=80',
    ],
    'Creativity': [
        'https://images.unsplash.com/photo-1513542789411-b6a5d4f31634?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1499750310107-5fef28a66643?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1501504905252-473c47e087f8?w=600&auto=format&fit=crop&q=80',
    ],
    'Default': [
        'https://images.unsplash.com/photo-1475721027785-f74eccf877e2?w=600&auto=format&fit=crop&q=80',
        'https://images.unsplash.com/photo-1540575467063-178a50c2df87?w=600&auto=format&fit=crop&q=80',
    ],
}

CATEGORY_GRADIENTS = {
    'Technology': 'linear-gradient(135deg, #0a0a0a 0%, #262626 100%)',
    'Science': 'linear-gradient(135deg, #121212 0%, #2d2d2d 100%)',
    'Design': 'linear-gradient(135deg, #171717 0%, #3a0d12 100%)',
    'Business': 'linear-gradient(135deg, #0d0d0d 0%, #262626 100%)',
    'Culture': 'linear-gradient(135deg, #141414 0%, #450a0a 100%)',
    'Global Issues': 'linear-gradient(135deg, #0a0a0a 0%, #2b2b2b 100%)',
    'Health': 'linear-gradient(135deg, #121212 0%, #331015 100%)',
    'Innovation': 'linear-gradient(135deg, #0a0a0a 0%, #3f0812 100%)',
    'Education': 'linear-gradient(135deg, #171717 0%, #2e2e2e 100%)',
    'Psychology': 'linear-gradient(135deg, #121212 0%, #380e14 100%)',
    'Art': 'linear-gradient(135deg, #141414 0%, #4a0815 100%)',
    'Environment': 'linear-gradient(135deg, #121212 0%, #282828 100%)',
    'Creativity': 'linear-gradient(135deg, #0d0d0d 0%, #4d0a16 100%)',
    'Default': 'linear-gradient(135deg, #000000 0%, #262626 100%)',
}

TOPIC_CATEGORIES = [
    'All Topics', 'Technology', 'Science', 'Design', 'Business', 'Culture',
    'Global Issues', 'Health', 'Innovation', 'Education', 'Psychology',
    'Art', 'Environment', 'Creativity'
]

TOPIC_ICONS = {
    'Technology': '💻', 'Science': '🧬', 'Design': '🎨', 'Business': '📈',
    'Culture': '🌍', 'Global Issues': '🌐', 'Health': '🩺', 'Innovation': '💡',
    'Education': '📚', 'Psychology': '🧠', 'Art': '🎭', 'Environment': '🌿',
    'Creativity': '✨'
}


def get_primary_category(tags_str: str) -> str:
    if not isinstance(tags_str, str):
        return 'Technology'
    tags_lower = tags_str.lower()
    for cat in TOPIC_CATEGORIES[1:]:
        keyword = 'global' if cat == 'Global Issues' else cat.lower()
        if keyword in tags_lower:
            return cat
    return 'Innovation'


def get_card_thumbnail(category: str, talk_id: int, explicit_url: str = "") -> str:
    """Prefer real official TED thumbnail URL if indexed, else rotate cleanly across category photo pool."""
    if isinstance(explicit_url, str) and explicit_url.startswith("http"):
        return explicit_url.strip()
    row_meta = TALK_LOOKUP.get(int(talk_id), {})
    row_thumb = str(row_meta.get('thumbnail_url') or '').strip()
    if row_thumb.startswith("http"):
        return row_thumb
    pool = CATEGORY_IMAGE_POOLS.get(category, CATEGORY_IMAGE_POOLS['Default'])
    return pool[int(talk_id) % len(pool)]


def get_embed_url(talk_url: str) -> Optional[str]:
    """Derive official TED embed player URL when a canonical ted.com/talks/<slug> URL exists."""
    if not isinstance(talk_url, str) or "ted.com/talks/" not in talk_url:
        return None
    clean = talk_url.split("?")[0].rstrip("/")
    slug = clean.split("/talks/")[-1].strip()
    if not slug:
        return None
    return f"https://embed.ted.com/talks/{slug}"


def format_compact_views(views_val: Any) -> str:
    try:
        n = int(float(views_val))
    except (ValueError, TypeError):
        return "0"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def parse_tags_list(talk: dict) -> list:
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
    sentiment_pill: str = "",
    why_html: str = "",
    match_pct: Optional[int] = None,
    anim_delay_ms: int = 0,
    is_watched: bool = False,
) -> str:
    """Render a compact animated HTML talk card with zero leading whitespace."""
    speaker = html.escape(clean_display_text(str(talk.get('main_speaker', ''))))
    occupation = html.escape(clean_display_text(str(talk.get('speaker_occupation', ''))))
    title = html.escape(clean_display_text(str(talk.get('title', ''))))
    desc = html.escape(clean_display_text(str(talk.get('description', ''))))
    url = html.escape(str(talk.get('url', 'https://www.ted.com')).strip())

    views_compact = format_compact_views(talk.get('views', 0))
    year_val = talk.get('film_year')
    year_span = f" &bull; {int(float(year_val))}" if pd.notna(year_val) and str(year_val).strip() else ""

    tag_badge = html.escape(badge_text if badge_text else category)
    badge_style = f' style="background: {badge_color};"' if badge_color else ''
    occ_span = f" &bull; {occupation}" if occupation and occupation != "TED Speaker" else ""
    sentiment_html = f'<span class="sentiment-chip">{html.escape(sentiment_pill)}</span>' if sentiment_pill else ''
    watched_badge = '<span class="watched-badge">✓ Watched</span>' if is_watched else ''
    live_badge = '<span class="live-badge">LIVE</span>' if str(talk.get('source', '')).startswith('live') else ''

    progress_html = ""
    if match_pct is not None:
        clamped = max(10, min(99, int(match_pct)))
        progress_html = f'<div class="match-progress-track"><div class="match-progress-fill" style="width:{clamped}%;"></div></div>'

    bg_grad = CATEGORY_GRADIENTS.get(category, CATEGORY_GRADIENTS['Default'])

    return (
        f'<div class="talk-card-wrapper" style="animation-delay: {anim_delay_ms}ms;">'
        f'<div class="thumbnail-box" style="background: {bg_grad};">'
        f'<img class="thumbnail-img" src="{html.escape(thumb_url)}" alt="" onerror="this.style.display=\'none\'" />'
        f'<div class="tag-badge"{badge_style}>{tag_badge}</div>'
        f'{live_badge}{watched_badge}'
        f'<div class="duration-badge">⏱ {duration_str}</div>'
        f'</div>'
        f'{progress_html}'
        f'<div class="card-body">'
        f'<div class="speaker-row">'
        f'<span class="speaker-label">{speaker}{occ_span}</span>'
        f'{sentiment_html}'
        f'</div>'
        f'<div class="talk-headline" title="{title}">{title}</div>'
        f'{why_html}'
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


# Session state defaults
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
    'speaker_filter': '',
    'sort_by': 'Most Viewed',
    'browse_sort_select': 'Most Viewed',
    'browse_duration': 'Any Duration',
    'browse_dur_select': 'Any Duration',
    'page_number': 1,
    'favorites': [],
    'watched_talks': [],
    'dismissed_talks': [],
    'user_ratings': {},
    'user_settings': {
        'theme': 'light',
        'cards_per_page': 9,
        'auto_hide_watched': False,
        'show_sentiment': True,
        'hybrid_alpha': 0.65,
    },
    'watch_history': [],
    'seed_talk_id': 1001,
    'for_you_mode': '🎯 Tailored For You',
    'mood_prompt': 'Give me an inspiring talk about creativity and overcoming fear',
    'live_sync_status': '',
    'live_catalog_version': 0,
    'live_df_override': None,
    'live_lookup_override': None,
    'live_titles_override': None,
    'live_sorted_override': None,
    'oauth_stage': None,
    'settings_widget_ver': 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = copy.deepcopy(v)


def reset_session_for_logout():
    """Clear all authenticated user data and transient filters cleanly on logout."""
    for k, v in defaults.items():
        st.session_state[k] = copy.deepcopy(v)
    for k in list(st.session_state.keys()):
        if k.startswith(("browse_", "cat_onboard_", "star_radio_", "fy_", "prof_int_", "settings_")):
            del st.session_state[k]
    st.session_state.pop("fp_feedback", None)
    st.session_state['settings_widget_ver'] = int(st.session_state.get('settings_widget_ver', 0)) + 1


def _enter_guest_mode(next_page: str = "browse"):
    apply_authenticated_user(
        {
            "name": "Guest Explorer",
            "email": "",
            "username": "@guest",
            "provider": "Guest Session",
            "interests": ["Technology", "Science", "Innovation"],
            "favorites": [],
            "watched_talks": [],
            "user_ratings": {},
            "watch_history": [],
        },
        default_provider="Guest Session",
        next_page=next_page,
        is_guest=True,
    )


def _nav_browse_cb():
    if not st.session_state.authenticated:
        _enter_guest_mode("browse")
    else:
        st.session_state.current_page = 'browse'


def _nav_foryou_cb():
    if not st.session_state.authenticated:
        _enter_guest_mode("for_you")
    else:
        st.session_state.current_page = 'for_you'


def _nav_about_cb():
    st.session_state.current_page = 'about'


def _nav_profile_cb():
    st.session_state['settings_widget_ver'] = int(st.session_state.get('settings_widget_ver', 0)) + 1
    st.session_state.current_page = 'profile'


def _go_onboarding_cb():
    st.session_state.current_page = 'onboarding'


def _go_signin_cb():
    st.session_state.current_page = 'signin'


def format_api_error(data: Any, fallback: str = "Request failed.") -> str:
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
                parts.append(f"{field_label}: {item.get('msg', 'Invalid value')}")
            else:
                parts.append(str(item))
        return " | ".join(parts)
    return fallback


def apply_authenticated_user(user_record: dict, default_provider: str = "Email & Password", next_page: str = "browse", is_guest: bool = False):
    st.session_state.authenticated = True
    st.session_state.is_guest = is_guest
    st.session_state.user_name = user_record.get('name', 'TalkWise User')
    st.session_state.user_email = user_record.get('email', '')
    st.session_state.username = user_record.get('username', '@user')
    st.session_state.auth_provider = user_record.get('provider', default_provider)
    st.session_state.firebase_uid = user_record.get('firebase_uid', '')
    st.session_state.photo_url = user_record.get('photo_url', '')
    st.session_state.user_interests = list(user_record.get('interests', ['Technology', 'Science']))
    st.session_state.favorites = list(user_record.get('favorites', []))
    st.session_state.watch_history = list(user_record.get('watch_history', []))
    st.session_state.watched_talks = list(user_record.get('watched_talks', []))
    st.session_state.dismissed_talks = []
    stored_ratings = user_record.get('user_ratings', {})
    if isinstance(stored_ratings, dict):
        st.session_state.user_ratings = {int(k): int(v) for k, v in stored_ratings.items() if str(k).isdigit()}
    else:
        st.session_state.user_ratings = {}
    default_settings = {
        'theme': 'light', 'cards_per_page': 9, 'auto_hide_watched': False,
        'show_sentiment': True, 'hybrid_alpha': 0.65,
    }
    if isinstance(user_record.get('settings'), dict):
        default_settings.update(user_record['settings'])
    st.session_state.user_settings = default_settings
    st.session_state['settings_widget_ver'] = int(st.session_state.get('settings_widget_ver', 0)) + 1
    st.session_state.oauth_stage = None
    st.session_state.current_page = next_page


def toggle_favorite_state(tid: int, show_toast: bool = True):
    if tid in st.session_state.favorites:
        st.session_state.favorites = [x for x in st.session_state.favorites if x != tid]
        msg = "Removed from Saved Talks"
    else:
        st.session_state.favorites = st.session_state.favorites + [tid]
        msg = "Saved to your Favorites!"
    if st.session_state.user_email:
        auth_manager.toggle_user_favorite(st.session_state.user_email, tid)
    st.session_state['_dialog_status_msg'] = msg
    if show_toast:
        st.toast(msg)


def toggle_watched_state(tid: int, show_toast: bool = True):
    if tid in st.session_state.watched_talks:
        st.session_state.watched_talks = [x for x in st.session_state.watched_talks if x != tid]
        msg = "Unmarked as watched"
    else:
        st.session_state.watched_talks = st.session_state.watched_talks + [tid]
        msg = "Marked as Watched ✓ (recommendations tuned!)"
    if st.session_state.user_email:
        auth_manager.toggle_user_watched(st.session_state.user_email, tid)
    st.session_state['_dialog_status_msg'] = msg
    if show_toast:
        st.toast(msg)


def on_star_radio_change(tid: int, radio_key: str):
    """Save 1-5 star rating cleanly from dialog radio without mutating toast/DOM during callback."""
    val = st.session_state.get(radio_key, "Unrated")
    if isinstance(val, str) and val[0].isdigit():
        stars = int(val[0])
        st.session_state.user_ratings[int(tid)] = stars
        if st.session_state.user_email:
            auth_manager.set_user_rating(st.session_state.user_email, int(tid), stars)
    else:
        st.session_state.user_ratings.pop(int(tid), None)


def dismiss_talk_state(tid: int):
    if tid not in st.session_state.dismissed_talks:
        st.session_state.dismissed_talks = st.session_state.dismissed_talks + [tid]
    st.toast("Hidden from your feed")


def record_viewed_talk(tid: int):
    hist = [x for x in st.session_state.watch_history if x != tid]
    hist.insert(0, tid)
    st.session_state.watch_history = hist[:30]
    if st.session_state.user_email:
        auth_manager.record_watch_history(st.session_state.user_email, tid)


def reset_browse_filters():
    st.session_state.search_query = ''
    st.session_state.browse_search_input = ''
    st.session_state.speaker_filter = ''
    st.session_state.selected_category = 'All Topics'
    st.session_state.browse_cat_pills = 'All Topics'
    st.session_state.browse_duration = 'Any Duration'
    st.session_state.browse_dur_select = 'Any Duration'
    st.session_state.sort_by = 'Most Viewed'
    st.session_state.browse_sort_select = 'Most Viewed'
    st.session_state.page_number = 1


def apply_quick_search_cb(query_text: str):
    st.session_state.search_query = query_text
    st.session_state.browse_search_input = query_text
    st.session_state.speaker_filter = ''
    st.session_state.sort_by = 'Most Relevant'
    st.session_state.browse_sort_select = 'Most Relevant'
    st.session_state.page_number = 1


def on_browse_search_change():
    q = st.session_state.browse_search_input
    st.session_state.search_query = q
    st.session_state.page_number = 1
    if q.strip():
        st.session_state.sort_by = "Most Relevant"
        st.session_state.browse_sort_select = "Most Relevant"


def on_browse_dur_change():
    st.session_state.browse_duration = st.session_state.browse_dur_select
    st.session_state.page_number = 1


def on_browse_sort_change():
    st.session_state.sort_by = st.session_state.browse_sort_select
    st.session_state.page_number = 1


def on_browse_pill_change():
    chosen = st.session_state.get("browse_cat_pills")
    st.session_state.selected_category = chosen if chosen else 'All Topics'
    st.session_state.page_number = 1


def clear_speaker_filter_cb():
    st.session_state.speaker_filter = ''
    st.session_state.page_number = 1


def _persist_user_settings():
    if st.session_state.user_email:
        auth_manager.update_user_settings(st.session_state.user_email, st.session_state.user_settings)


def toggle_theme_quick_cb():
    curr = st.session_state.user_settings.get('theme', 'light')
    nxt = 'dark' if curr == 'light' else 'light'
    st.session_state.user_settings['theme'] = nxt
    st.session_state['settings_widget_ver'] = int(st.session_state.get('settings_widget_ver', 0)) + 1
    _persist_user_settings()


def on_setting_theme_change(widget_key: str):
    st.session_state.user_settings['theme'] = st.session_state.get(widget_key, 'light')
    _persist_user_settings()


def on_setting_pagesize_change(widget_key: str):
    val = int(st.session_state.get(widget_key, 9))
    st.session_state.user_settings['cards_per_page'] = val
    st.session_state.page_number = 1
    _persist_user_settings()


def on_setting_sentiment_change(widget_key: str):
    st.session_state.user_settings['show_sentiment'] = bool(st.session_state.get(widget_key, True))
    _persist_user_settings()


def on_setting_autohide_change(widget_key: str):
    st.session_state.user_settings['auto_hide_watched'] = bool(st.session_state.get(widget_key, False))
    st.session_state.page_number = 1
    _persist_user_settings()


def on_setting_alpha_change(widget_key: str):
    st.session_state.user_settings['hybrid_alpha'] = round(float(st.session_state.get(widget_key, 0.65)), 2)
    _persist_user_settings()


def apply_duration_filter(df: pd.DataFrame, duration_choice: str) -> pd.DataFrame:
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


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_browse_catalog(
    search_query: str,
    speaker_filter: str,
    selected_category: str,
    browse_duration: str,
    sort_by: str,
    live_version: int,
) -> pd.DataFrame:
    """Fast cached search, filtering, and sorting across the full TED catalog."""
    q_clean = (search_query or "").strip()
    if q_clean:
        res_df = semantic_engine.search(q_clean, top_n=500)
        if res_df.empty:
            return pd.DataFrame()
        extra_cols = [c for c in ['film_year', 'published_date', 'speaker_occupation', 'description', 'thumbnail_url', 'source'] if c in df_talks.columns]
        out = pd.merge(res_df, df_talks[['talk_id'] + extra_cols], on='talk_id', how='left', suffixes=('', '_full'))
        for c in extra_cols:
            if f'{c}_full' in out.columns:
                out[c] = out[c].fillna(out[f'{c}_full'])
        if speaker_filter:
            out = out[out['main_speaker'].str.contains(speaker_filter, case=False, regex=False, na=False)]
        if selected_category != 'All Topics':
            kw = 'global' if selected_category == 'Global Issues' else selected_category.lower()
            out = out[out['tags_string'].fillna('').astype(str).str.lower().str.contains(kw, regex=False, na=False)]
        out = apply_duration_filter(out, browse_duration)
        return apply_sort_order(out, sort_by, default_score_col="search_score")

    out = SORTED_FRAMES.get(sort_by, df_talks)
    if speaker_filter:
        out = out[out['main_speaker'].str.contains(speaker_filter, case=False, regex=False, na=False)]
    if selected_category != 'All Topics':
        kw = 'global' if selected_category == 'Global Issues' else selected_category.lower()
        out = out[out['tags_string'].str.contains(kw, case=True, regex=False, na=False)]
    out = apply_duration_filter(out, browse_duration)
    return out if sort_by in SORTED_FRAMES else apply_sort_order(out, sort_by, default_score_col="views")


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_personalized_feed(
    interests_t: tuple,
    favorites_t: tuple,
    watched_t: tuple,
    dismissed_t: tuple,
    ratings_t: tuple,
    live_version: int,
    top_n: int = 45,
) -> pd.DataFrame:
    """Cached real-time online personalization from interests, saved, watched, and rated talks."""
    highly_rated = [int(tid) for tid, stars in ratings_t if int(stars) >= 4]
    liked_ids = list(dict.fromkeys([int(x) for x in favorites_t] + highly_rated))
    disliked_ids = list(dict.fromkeys([int(x) for x in dismissed_t] + [int(x) for x in watched_t]))
    interests = list(interests_t)

    profile_recs = content_model.recommend_for_profile(
        liked_ids=liked_ids,
        disliked_ids=disliked_ids,
        interest_terms=interests or ['Technology', 'Science'],
        top_n=top_n,
    )
    if profile_recs.empty:
        return pd.DataFrame()

    merged = pd.merge(
        profile_recs,
        df_talks[['talk_id', 'description', 'url', 'thumbnail_url', 'duration_minutes', 'views', 'tags_string', 'dominant_sentiment', 'published_date', 'film_year', 'source']],
        on='talk_id',
        how='left',
        suffixes=('', '_full'),
    )
    if 'tags_string_full' in merged.columns:
        merged['tags_string'] = merged['tags_string'].fillna(merged['tags_string_full'])

    merged['cf_predicted_rating'] = (
        cf_model.predict_batch("U0001", merged['talk_id'].values)
        if hasattr(cf_model, 'predict_batch')
        else merged['talk_id'].apply(lambda tid: cf_model.predict_rating("U0001", int(tid)))
    )
    max_views = max(1, int(df_talks['views'].max()))
    pop_norm = np.log1p(merged['views'].fillna(10000).astype(float)) / np.log1p(max_views)
    merged['hybrid_score'] = (0.72 * merged['similarity_score'] + 0.18 * ((merged['cf_predicted_rating'] - 1.0) / 4.0) + 0.10 * pop_norm).clip(0.05, 0.99)

    def build_why(row):
        tags_l = str(row.get('tags_string', '')).lower()
        hits = [c for c in interests if ('global' if c == 'Global Issues' else c.lower()) in tags_l]
        if liked_ids and float(row.get('similarity_score', 0)) > 0.20:
            if hits:
                return f"Matches saved tastes & {', '.join(hits[:2])}"
            return "Similar to your saved & top-rated talks"
        if hits:
            return f"Matches your interest in {', '.join(hits[:2])}"
        return "High semantic & popularity fit"

    merged['why_recommended'] = merged.apply(build_why, axis=1)
    return merged.sort_values(by='hybrid_score', ascending=False)


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_similar_talks(seed_id: int, excluded_t: tuple, alpha: float, live_version: int) -> pd.DataFrame:
    """Cached hybrid similarity recommendations for a selected talk."""
    hybrid_model.alpha = float(alpha)
    recs_df = hybrid_model.recommend("U0001", int(seed_id), top_n=40, watched_talks=list(excluded_t))
    if recs_df.empty:
        return pd.DataFrame()
    return pd.merge(
        recs_df,
        df_talks[['talk_id', 'description', 'speaker_occupation', 'url', 'thumbnail_url', 'duration_minutes', 'views', 'tags_string', 'dominant_sentiment', 'published_date', 'film_year', 'source']],
        on='talk_id',
        how='left',
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_mood_search(prompt_text: str, live_version: int) -> pd.DataFrame:
    """Cached semantic mood & goal search merged with talk metadata."""
    q = (prompt_text or "").strip()
    if not q:
        return pd.DataFrame()
    res_mood = semantic_engine.search(q, top_n=45)
    if res_mood.empty:
        return pd.DataFrame()
    extra_cols = [c for c in ['description', 'speaker_occupation', 'published_date', 'film_year', 'source'] if c in df_talks.columns]
    merged_recs = pd.merge(res_mood, df_talks[['talk_id'] + extra_cols], on='talk_id', how='left', suffixes=('', '_full'))
    if 'description_full' in merged_recs.columns:
        merged_recs['description'] = merged_recs['description'].fillna(merged_recs['description_full'])
    merged_recs['similarity_score'] = merged_recs['search_score'].clip(0, 0.99)
    merged_recs['hybrid_score'] = merged_recs['search_score'].clip(0, 0.99)
    merged_recs['cf_predicted_rating'] = (
        cf_model.predict_batch("U0001", merged_recs['talk_id'].values)
        if hasattr(cf_model, 'predict_batch')
        else merged_recs['talk_id'].apply(lambda tid: cf_model.predict_rating("U0001", int(tid)))
    )
    merged_recs['why_recommended'] = merged_recs['matched_quote'].fillna('').astype(str).apply(
        lambda qt: f"Quote: {_truncate_words(qt, 46)}" if qt else "Conceptual mood match"
    )
    return merged_recs


def _truncate_words(text: str, max_len: int = 56) -> str:
    """Truncate text cleanly on a word boundary without leaving dangling quotes."""
    clean = str(text or "").strip().strip('"').strip("'")
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len].rsplit(" ", 1)[0].rstrip(",.;:")
    return (cut or clean[:max_len]) + "..."


def sync_live_ted_catalog_action():
    """Fetch newly published TED talks and update the active catalog & models."""
    global df_talks, TALK_LOOKUP, ALL_SORTED_TITLES, SORTED_FRAMES
    with st.spinner("Checking for new TED talks..."):
        csv_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
        full_disk_df = pd.read_csv(csv_path, low_memory=False) if os.path.exists(csv_path) else df_talks.copy()
        updated_full_df, new_df = live_updater.sync_live_ted_talks(full_disk_df, max_new_oembed=15)
        if not new_df.empty:
            updated_full_df.to_csv(csv_path, index=False)
            content_model.add_live_talks(new_df)
            semantic_engine.add_live_talks(new_df)
            ui_cols = [c for c in updated_full_df.columns if c in _UI_CATALOG_COLS]
            compact_updated = updated_full_df[ui_cols].copy()
            for col in ['title', 'main_speaker', 'speaker_occupation', 'description', 'event']:
                if col in compact_updated.columns:
                    compact_updated[col] = compact_updated[col].fillna('').astype(str).apply(clean_display_text)
            compact_updated['tags_string'] = compact_updated['tags_string'].fillna('').astype(str).str.lower()
            ui_pkl_path = os.path.join(BASE_DIR, 'data', 'processed', 'ui_catalog.pkl')
            compact_updated.to_pickle(ui_pkl_path)
            st.session_state.live_df_override = compact_updated
            st.session_state.live_lookup_override = compact_updated.set_index('talk_id').to_dict(orient='index')
            st.session_state.live_titles_override = sorted(compact_updated['title'].dropna().astype(str).unique().tolist())
            st.session_state.live_sorted_override = {
                'Most Viewed': compact_updated.sort_values(by='views', ascending=False),
                'Duration (Short)': compact_updated.sort_values(by='duration_minutes', ascending=True),
                'Duration (Long)': compact_updated.sort_values(by='duration_minutes', ascending=False),
                'Newest': compact_updated.sort_values(
                    by='published_date' if 'published_date' in compact_updated.columns else 'film_year',
                    ascending=False,
                ),
            }
            st.session_state.live_catalog_version += 1
            st.session_state.live_sync_status = f"Added {len(new_df)} newly published TED talks! Catalog now has {len(compact_updated):,} talks."
            st.toast(f"Added {len(new_df)} new TED talks!")
        else:
            st.session_state.live_sync_status = f"Catalog is completely up to date ({len(df_talks):,} talks indexed)."
            st.toast("Catalog is already up to date!")


@st.dialog("Talk Details", width="large")
def show_talk_details_dialog(talk_id: int):
    """Display full talk details, inline TED video player, live Plotly sentiment chart, and quick actions."""
    talk = TALK_LOOKUP.get(int(talk_id))
    if not talk:
        st.error("Talk details could not be found.")
        return

    record_viewed_talk(int(talk_id))
    category = get_primary_category(talk.get('tags_string', ''))
    thumb_url = get_card_thumbnail(category, int(talk_id), str(talk.get('thumbnail_url', '')))
    title = clean_display_text(str(talk.get('title', '')))
    speaker = clean_display_text(str(talk.get('main_speaker', '')))
    occ = clean_display_text(str(talk.get('speaker_occupation', '')))
    desc = clean_display_text(str(talk.get('description', '')))
    event = clean_display_text(str(talk.get('event', 'TED')))
    sentiment = str(talk.get('dominant_sentiment', 'Inspiring'))
    url = str(talk.get('url', 'https://www.ted.com')).strip()
    embed_url = get_embed_url(url)

    top_img_col, top_info_col = st.columns([1.0, 1.55], gap="medium")
    with top_img_col:
        st.markdown(
            f'<div style="border-radius: 12px; overflow: hidden; box-shadow: 0 4px 14px rgba(15,23,42,0.12); background:{CATEGORY_GRADIENTS.get(category, CATEGORY_GRADIENTS["Default"])};">'
            f'<img src="{html.escape(thumb_url)}" style="width: 100%; height: 180px; object-fit: cover; display: block;" alt="" onerror="this.style.display=\'none\'" />'
            f'</div>',
            unsafe_allow_html=True,
        )
    is_dark_dlg = st.session_state.get('user_settings', {}).get('theme', 'light') == 'dark'
    dlg_t = {
        "cat_bg": "#eb0028" if is_dark_dlg else "#121212",
        "sent_bg": "rgba(235, 0, 40, 0.22)" if is_dark_dlg else "#fff0f2",
        "sent_fg": "#fca5a5" if is_dark_dlg else "#eb0028",
        "sent_bd": "rgba(235, 0, 40, 0.45)" if is_dark_dlg else "#fecdd3",
        "box_bg": "#161618" if is_dark_dlg else "#f6f6f6",
        "box_bd": "#2a2a2e" if is_dark_dlg else "#e5e5e5",
        "lbl_fg": "#b8b8c2" if is_dark_dlg else "#595959",
        "val_fg": "#f5f5f5" if is_dark_dlg else "#121212",
    }

    with top_info_col:
        st.markdown(
            f'<div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:8px;">'
            f'<span style="background:{dlg_t["cat_bg"]}; color:#ffffff; padding:3px 10px; border-radius:4px; font-size:0.74rem; font-weight:700; letter-spacing:0.4px;">{html.escape(category.upper())}</span>'
            f'<span style="background:{dlg_t["sent_bg"]}; color:{dlg_t["sent_fg"]}; border:1px solid {dlg_t["sent_bd"]}; padding:3px 10px; border-radius:4px; font-size:0.74rem; font-weight:700;">{html.escape(sentiment)}</span>'
            f'<span style="background:{dlg_t["box_bg"]}; color:{dlg_t["lbl_fg"]}; border:1px solid {dlg_t["box_bd"]}; padding:3px 10px; border-radius:4px; font-size:0.74rem; font-weight:600;">{html.escape(event)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"### {title}")
        speaker_line = f"**{speaker}**" + (f" · *{occ}*" if occ and occ != "TED Speaker" else "")
        st.markdown(speaker_line)

        year_val = talk.get('film_year')
        year_str = str(int(float(year_val))) if pd.notna(year_val) else "—"
        langs_val = talk.get('languages')
        langs_str = str(int(float(langs_val))) if pd.notna(langs_val) else "1"
        dur_str = f"{int(float(talk.get('duration_minutes', 0)))} min"
        views_str = format_compact_views(talk.get('views', 0))
        st.markdown(
            f'<div style="display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:8px; margin-top:10px;">'
            f'<div style="background:{dlg_t["box_bg"]}; border:1px solid {dlg_t["box_bd"]}; border-radius:8px; padding:8px 10px;">'
            f'<div style="font-size:0.68rem; color:{dlg_t["lbl_fg"]}; font-weight:600; text-transform:uppercase;">Duration</div>'
            f'<div style="font-size:0.95rem; font-weight:700; color:{dlg_t["val_fg"]}; margin-top:2px;">{dur_str}</div></div>'
            f'<div style="background:{dlg_t["box_bg"]}; border:1px solid {dlg_t["box_bd"]}; border-radius:8px; padding:8px 10px;">'
            f'<div style="font-size:0.68rem; color:{dlg_t["lbl_fg"]}; font-weight:600; text-transform:uppercase;">Views</div>'
            f'<div style="font-size:0.95rem; font-weight:700; color:{dlg_t["val_fg"]}; margin-top:2px;">{views_str}</div></div>'
            f'<div style="background:{dlg_t["box_bg"]}; border:1px solid {dlg_t["box_bd"]}; border-radius:8px; padding:8px 10px;">'
            f'<div style="font-size:0.68rem; color:{dlg_t["lbl_fg"]}; font-weight:600; text-transform:uppercase;">Year</div>'
            f'<div style="font-size:0.95rem; font-weight:700; color:{dlg_t["val_fg"]}; margin-top:2px;">{year_str}</div></div>'
            f'<div style="background:{dlg_t["box_bg"]}; border:1px solid {dlg_t["box_bd"]}; border-radius:8px; padding:8px 10px;">'
            f'<div style="font-size:0.68rem; color:{dlg_t["lbl_fg"]}; font-weight:600; text-transform:uppercase;">Languages</div>'
            f'<div style="font-size:0.95rem; font-weight:700; color:{dlg_t["val_fg"]}; margin-top:2px;">{langs_str}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    rep_quote = semantic_engine.talk_quotes.get(int(talk_id))
    if rep_quote:
        clean_q = clean_display_text(str(rep_quote))
        st.markdown(
            f'<div class="quote-badge-box" style="padding:10px 14px; margin:12px 0; font-size:0.88rem;">'
            f'💬 {html.escape(clean_q)}'
            f'</div>',
            unsafe_allow_html=True,
        )

    dlg_plotly_tpl = "plotly_dark" if is_dark_dlg else "plotly_white"
    d_tab1, d_tab2, d_tab3 = st.tabs(["📝 Summary & Tags", "📊 Community Reactions", "▶ Watch Player"])

    with d_tab1:
        st.write(desc)
        tags = parse_tags_list(talk)
        if tags:
            tags_html = "".join(
                f'<span class="dialog-tag-chip">#{html.escape(t)}</span>'
                for t in tags[:12]
            )
            st.markdown(f'<div style="margin-top:6px;">{tags_html}</div>', unsafe_allow_html=True)

        # Shareable deep-link & user feedback controls
        st.caption(f"Shareable link: `{get_effective_ui_url()}/?talk={int(talk_id)}`")
        rc1, rc2 = st.columns([2, 1.3], vertical_alignment="center")
        with rc1:
            star_opts = ["Unrated", "1 ★", "2 ★", "3 ★", "4 ★", "5 ★"]
            curr_rate = st.session_state.user_ratings.get(int(talk_id), 0)
            r_key = f"star_radio_{talk_id}"
            st.radio(
                "Rate this talk",
                options=star_opts,
                index=curr_rate if 0 <= curr_rate <= 5 else 0,
                horizontal=True,
                key=r_key,
                on_change=on_star_radio_change,
                args=(int(talk_id), r_key),
            )
            if curr_rate > 0:
                st.caption(f"Saved rating: {curr_rate}/5★ — feed tuned!")
        with rc2:
            if st.button(f"🎤 All by {speaker[:16]}", key=f"spk_filter_{talk_id}", use_container_width=True):
                st.session_state.speaker_filter = speaker
                st.session_state.search_query = ''
                st.session_state.browse_search_input = ''
                st.session_state.selected_category = 'All Topics'
                st.session_state.browse_cat_pills = 'All Topics'
                st.session_state.current_page = 'browse'
                st.session_state.page_number = 1
                st.rerun()

    with d_tab2:
        row_ratings = RATINGS_LOOKUP.get(int(talk_id))
        if row_ratings:
            vote_pairs = [
                (k, float(v))
                for k, v in row_ratings.items()
                if k not in ('talk_id', 'title') and pd.notna(v) and float(v) > 0
            ]
            vote_pairs.sort(key=lambda x: x[1], reverse=True)
            if vote_pairs:
                top_votes = pd.DataFrame(vote_pairs[:8], columns=['Reaction', 'Votes'])
                fig_sent = px.bar(
                    top_votes.iloc[::-1],
                    x='Votes',
                    y='Reaction',
                    orientation='h',
                    color='Votes',
                    color_continuous_scale=['#fca5a5', '#eb0028'],
                    title="Audience Community Reactions Breakdown",
                    template=dlg_plotly_tpl,
                )
                fig_sent.update_layout(
                    height=270, margin=dict(l=10, r=10, t=38, b=10), coloraxis_showscale=False,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T['text']), title_font=dict(color=T['text']),
                )
                st.plotly_chart(fig_sent, use_container_width=True, theme=None)
            else:
                st.info(f"Dominant inferred tone for this talk: **{sentiment}**.")
        else:
            st.info(f"Dominant inferred tone for this talk: **{sentiment}**.")

    with d_tab3:
        if embed_url:
            st.markdown(
                f'<iframe src="{html.escape(embed_url)}" width="100%" height="340" frameborder="0" scrolling="no" allowfullscreen style="border-radius:12px;"></iframe>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Inline player unavailable for this short URL. Use the TED.com link below to watch.")

    st.markdown("---")
    _dlg_status = st.session_state.get('_dialog_status_msg', '')
    if _dlg_status:
        st.caption(f"✓ {_dlg_status}")
    d_col1, d_col2, d_col3, d_col4 = st.columns([1.1, 0.9, 0.9, 1.0])
    with d_col1:
        st.link_button("▶ TED.com ↗", url, type="primary", use_container_width=True)
    with d_col2:
        is_fav = int(talk_id) in st.session_state.favorites
        st.button(
            "❤️ Saved" if is_fav else "🤍 Save",
            key=f"dialog_fav_{talk_id}",
            on_click=toggle_favorite_state,
            args=(int(talk_id), False),
            use_container_width=True,
        )
    with d_col3:
        is_w = int(talk_id) in st.session_state.watched_talks
        st.button(
            "✓ Watched" if is_w else "Mark Watched",
            key=f"dialog_watch_{talk_id}",
            on_click=toggle_watched_state,
            args=(int(talk_id), False),
            use_container_width=True,
        )
    with d_col4:
        if st.button("✦ Similar", key=f"dialog_sim_{talk_id}", use_container_width=True):
            st.session_state.seed_talk_id = int(talk_id)
            st.session_state.for_you_mode = '🔍 Similar to a Selected Talk'
            st.session_state.current_page = 'for_you'
            st.rerun()


def render_talk_grid(
    talks_df: pd.DataFrame,
    key_prefix: str,
    is_semantic_search: bool = False,
    show_match_badge: bool = False,
    allow_remove_fav: bool = False,
    allow_dismiss: bool = False,
):
    """Render a responsive 3-column animated grid of talk cards with unified action bars."""
    grid_rows = [talks_df.iloc[i:i + 3] for i in range(0, len(talks_df), 3)]
    card_idx_global = 0
    for row_items in grid_rows:
        card_cols = st.columns(3, gap="medium")
        for col_idx, (_, talk) in enumerate(row_items.iterrows()):
            with card_cols[col_idx]:
                tid = int(talk['talk_id'])
                category = get_primary_category(talk.get('tags_string', ''))
                thumb_url = get_card_thumbnail(category, tid, str(talk.get('thumbnail_url', '')))
                duration_str = f"{int(float(talk.get('duration_minutes', 0)))} min"
                is_fav = tid in st.session_state.favorites
                is_watched = tid in st.session_state.watched_talks
                show_sent = st.session_state.get('user_settings', {}).get('show_sentiment', True)
                sentiment = str(talk.get('dominant_sentiment', '')).strip() if show_sent else ""

                matched_q_html = ""
                if is_semantic_search and 'matched_quote' in talk and pd.notna(talk['matched_quote']):
                    raw_quote = clean_display_text(str(talk["matched_quote"]))
                    if len(raw_quote) > 110:
                        raw_quote = raw_quote[:107].rstrip() + "..."
                    matched_q_html = f'<div class="quote-badge-box">💬 {html.escape(raw_quote)}</div>'

                badge_text = ""
                badge_color = ""
                extra_meta = ""
                why_html = ""
                match_pct = None
                if show_match_badge:
                    h_score = float(talk.get('hybrid_score', 0.85))
                    sim_score = float(talk.get('similarity_score', 0.0))
                    cf_score = float(talk.get('cf_predicted_rating', 4.2))
                    match_pct = int(round(h_score * 100))
                    badge_text = f"{match_pct}% Match"
                    badge_color = "#eb0028"
                    why_txt = str(talk.get('why_recommended') or '').strip()
                    if why_txt:
                        why_html = f'<div class="why-chip">💡 {html.escape(_truncate_words(why_txt, 58))}</div>'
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
                    why_html=why_html,
                    match_pct=match_pct,
                    anim_delay_ms=min(card_idx_global * 45, 360),
                    is_watched=is_watched,
                )
                card_idx_global += 1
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
                    if st.button("Info", key=f"{key_prefix}_det_{tid}", use_container_width=True, help="Open talk details & player"):
                        show_talk_details_dialog(tid)
                with b_col3:
                    if allow_dismiss:
                        if st.button("🚫 Hide", key=f"{key_prefix}_hide_{tid}", use_container_width=True, help="Not interested"):
                            dismiss_talk_state(tid)
                            st.rerun()
                    else:
                        if st.button("✦ Similar", key=f"{key_prefix}_sim_{tid}", use_container_width=True):
                            st.session_state.seed_talk_id = tid
                            st.session_state.for_you_mode = '🔍 Similar to a Selected Talk'
                            st.session_state.current_page = 'for_you'
                            st.rerun()


# Handle direct serverless Firebase ID token callback (?fb_id_token=...)
incoming_fb_token = st.query_params.get("fb_id_token")
if incoming_fb_token:
    try:
        claims = firebase_auth.verify_firebase_id_token(str(incoming_fb_token))
        sync_res = auth_manager.sync_firebase_user(
            uid=claims["uid"],
            email=claims["email"],
            name=claims["name"],
            provider=claims.get("provider", "Google (Firebase)"),
            photo_url=claims.get("picture", ""),
            email_verified=claims.get("email_verified", True),
        )
        if sync_res.get("success"):
            target_page = "onboarding" if sync_res.get("is_new_user") else "browse"
            apply_authenticated_user(sync_res["user"], default_provider="Google (Firebase)", next_page=target_page)
            st.query_params.clear()
            st.rerun()
        else:
            st.session_state.firebase_auth_error = sync_res.get("error", "Could not sync Google profile.")
            st.session_state.current_page = 'signin'
            st.query_params.clear()
    except Exception as exc:
        st.session_state.firebase_auth_error = f"Google Sign-In verification failed: {exc}"
        st.session_state.current_page = 'signin'
        st.query_params.clear()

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

# Handle shareable ?talk=<talk_id> deep link
incoming_talk_param = st.query_params.get("talk")
if incoming_talk_param and str(incoming_talk_param).isdigit():
    deep_tid = int(incoming_talk_param)
    st.query_params.clear()
    if deep_tid in TALK_LOOKUP:
        if not st.session_state.authenticated:
            apply_authenticated_user(
                {"name": "Guest Explorer", "email": "", "username": "@guest", "provider": "Guest Session", "interests": st.session_state.user_interests, "favorites": []},
                default_provider="Guest Session",
                next_page="browse",
                is_guest=True,
            )
        show_talk_details_dialog(deep_tid)


# Dynamic Official TED.com Brand Theme (Light Editorial & Dark Theater Modes)
is_dark_mode = st.session_state.get('user_settings', {}).get('theme', 'light') == 'dark'
PLOTLY_TEMPLATE = "plotly_dark" if is_dark_mode else "plotly_white"

if is_dark_mode:
    T = {
        "bg": "#0b0b0c",
        "surface": "#161618",
        "card": "#1c1c1e",
        "text": "#f5f5f5",
        "muted": "#b8b8c2",
        "tab_muted": "#d4d4d8",
        "border": "#2a2a2e",
        "btn_sec_bg": "#1c1c1e",
        "btn_sec_hover": "#27272a",
        "why_bg": "rgba(235, 0, 40, 0.16)",
        "why_fg": "#fca5a5",
        "why_border": "rgba(235, 0, 40, 0.42)",
        "chip_bg": "#262629",
        "chip_fg": "#e5e5e5",
        "hr": "#27272a",
    }
else:
    T = {
        "bg": "#ffffff",
        "surface": "#f6f6f6",
        "card": "#ffffff",
        "text": "#121212",
        "muted": "#595959",
        "tab_muted": "#52525b",
        "border": "#e5e5e5",
        "btn_sec_bg": "#ffffff",
        "btn_sec_hover": "#f6f6f6",
        "why_bg": "#fff0f2",
        "why_fg": "#9f001b",
        "why_border": "#fecdd3",
        "chip_bg": "#f6f6f6",
        "chip_fg": "#262626",
        "hr": "#e5e5e5",
    }

st.markdown(f"""
<style>
    :root {{
        --background-color: {T['bg']} !important;
        --secondary-background-color: {T['surface']} !important;
        --text-color: {T['text']} !important;
    }}
    html, body, .stApp, [data-testid="stAppViewContainer"], [class*="css"] {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
        color: {T['text']};
        background-color: {T['bg']} !important;
    }}

    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
    label, [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * {{
        color: {T['text']} !important;
    }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
    .stCaption, .stCaption * {{
        color: {T['tab_muted']} !important;
        opacity: 1 !important;
    }}
    [data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] button,
    [data-testid="stTooltipIcon"] svg, [data-baseweb="select"] svg,
    [data-testid="stWidgetLabel"] svg {{
        color: {T['tab_muted']} !important;
        fill: {T['tab_muted']} !important;
    }}
    .stMarkdown p {{
        color: {T['text']};
    }}

    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    .block-container {{
        padding-top: 1.05rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px !important;
    }}
    #MainMenu, footer, header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"] {{
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }}

    div[data-testid="stDialog"], div[data-baseweb="modal"] {{
        z-index: 999999 !important;
    }}
    div[data-testid="stDialog"],
    div[role="dialog"],
    div[aria-modal="true"],
    div[data-testid="stDialog"] div[role="dialog"],
    div[data-baseweb="modal"] div[role="dialog"] {{
        background-color: {T['card']} !important;
        background: {T['card']} !important;
        color: {T['text']} !important;
        --background-color: {T['card']};
        --secondary-background-color: {T['surface']};
        --text-color: {T['text']};
        opacity: 1 !important;
        mask-image: none !important;
        -webkit-mask-image: none !important;
        border-radius: 12px !important;
        border: 1px solid {T['border']} !important;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.38) !important;
    }}
    div[data-testid="stDialog"] > div,
    div[role="dialog"] > div,
    div[role="dialog"] > div > div,
    div[role="dialog"] > div > div > div,
    div[role="dialog"] section,
    div[role="dialog"] header,
    div[role="dialog"] [data-testid="stDialogHeader"],
    div[role="dialog"] [data-testid="stVerticalBlock"],
    div[role="dialog"] [data-testid="stLayoutWrapper"],
    div[aria-modal="true"] > div,
    div[data-baseweb="modal"] div[role="dialog"] > div,
    div[data-baseweb="modal"] div[role="dialog"] > div > div {{
        background-color: {T['card']} !important;
        color: {T['text']} !important;
        mask-image: none !important;
        -webkit-mask-image: none !important;
    }}
    div[role="dialog"] p,
    div[role="dialog"] label,
    div[role="dialog"] h1,
    div[role="dialog"] h2,
    div[role="dialog"] h3,
    div[role="dialog"] small,
    div[role="dialog"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stDialog"] p,
    div[data-testid="stDialog"] label,
    div[data-testid="stDialog"] h1,
    div[data-testid="stDialog"] h2,
    div[data-testid="stDialog"] h3,
    div[data-testid="stDialog"] [data-testid="stMarkdownContainer"] p {{
        color: {T['text']} !important;
    }}
    div[role="dialog"] code,
    div[data-testid="stDialog"] code,
    .stCaption code {{
        background-color: {T['surface']} !important;
        color: {T['text']} !important;
        border: 1px solid {T['border']} !important;
        border-radius: 4px !important;
        padding: 2px 6px !important;
    }}
    div[role="dialog"] button[kind="primary"] *,
    div[data-testid="stDialog"] button[kind="primary"] * {{
        color: #ffffff !important;
    }}
    div[role="dialog"] [aria-label="Close"],
    div[role="dialog"] [aria-label="Close"] svg,
    div[data-testid="stDialog"] [aria-label="Close"],
    div[data-testid="stDialog"] [aria-label="Close"] svg {{
        color: {T['text']} !important;
        fill: {T['text']} !important;
    }}
    [data-testid="stCode"],
    [data-testid="stCode"] > div,
    [data-testid="stCode"] pre,
    [data-testid="stCode"] code,
    [data-testid="stCode"] span {{
        background-color: {T['surface']} !important;
        color: {T['text']} !important;
        -webkit-text-fill-color: {T['text']} !important;
    }}
    [data-testid="stCode"] > div {{
        border: 1px solid {T['border']} !important;
        border-radius: 8px !important;
    }}

    .stButton > button, div[data-testid="stDownloadButton"] > button, a[data-testid="stLinkButton"] {{
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.78rem !important;
        transition: all 0.14s ease !important;
        padding: 0.38rem 0.45rem !important;
        white-space: nowrap !important;
    }}
    button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="baseButton-primary"], a[data-testid="stLinkButton"][kind="primary"] {{
        background-color: #eb0028 !important;
        border: 1px solid #eb0028 !important;
        color: #ffffff !important;
        box-shadow: 0 2px 6px rgba(235, 0, 40, 0.25) !important;
    }}
    button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover, button[data-testid="baseButton-primary"]:hover {{
        background-color: #c40022 !important;
        border-color: #c40022 !important;
        transform: translateY(-1px);
    }}
    button[kind="secondary"], button[data-testid="stBaseButton-secondary"], button[data-testid="baseButton-secondary"], div[data-testid="stDownloadButton"] > button {{
        background-color: {T['btn_sec_bg']} !important;
        border: 1px solid {T['border']} !important;
        color: {T['text']} !important;
    }}
    button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover, button[data-testid="baseButton-secondary"]:hover, div[data-testid="stDownloadButton"] > button:hover {{
        border-color: #eb0028 !important;
        background-color: {T['btn_sec_hover']} !important;
    }}
    [data-testid="stPills"] button,
    [data-testid="stButtonGroup"] button,
    [data-testid="stSegmentedControl"] button {{
        background-color: {T['surface']} !important;
        color: {T['text']} !important;
        border-color: {T['border']} !important;
    }}
    [data-testid="stPills"] button *,
    [data-testid="stButtonGroup"] button *,
    [data-testid="stSegmentedControl"] button * {{
        background-color: transparent !important;
        color: {T['text']} !important;
    }}
    button[kind="pillsActive"], button[kind="pillsActive"] *,
    button[kind="segmented_controlActive"], button[kind="segmented_controlActive"] *,
    [data-testid="stPills"] button[kind="pillsActive"],
    [data-testid="stPills"] button[data-testid*="Active"],
    [data-testid="stPills"] button[aria-selected="true"],
    [data-testid="stPills"] button[aria-pressed="true"],
    [data-testid="stPills"] button[aria-checked="true"],
    [data-testid="stButtonGroup"] button[kind*="Active"],
    [data-testid="stButtonGroup"] button[data-testid*="Active"],
    [data-testid="stButtonGroup"] button[aria-selected="true"],
    [data-testid="stButtonGroup"] button[aria-pressed="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-testid="stSegmentedControl"] button[kind*="Active"],
    [data-testid="stSegmentedControl"] button[data-testid*="Active"],
    [data-testid="stSegmentedControl"] button[aria-selected="true"],
    [data-testid="stSegmentedControl"] button[aria-checked="true"],
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
        background-color: #eb0028 !important;
        color: #ffffff !important;
        border-color: #eb0028 !important;
    }}
    [data-testid="stPills"] button[kind="pillsActive"] *,
    [data-testid="stPills"] button[data-testid*="Active"] *,
    [data-testid="stPills"] button[aria-selected="true"] *,
    [data-testid="stPills"] button[aria-pressed="true"] *,
    [data-testid="stPills"] button[aria-checked="true"] *,
    [data-testid="stButtonGroup"] button[kind*="Active"] *,
    [data-testid="stButtonGroup"] button[data-testid*="Active"] *,
    [data-testid="stButtonGroup"] button[aria-selected="true"] *,
    [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
    [data-testid="stButtonGroup"] button[aria-checked="true"] *,
    [data-testid="stSegmentedControl"] button[kind*="Active"] *,
    [data-testid="stSegmentedControl"] button[data-testid*="Active"] *,
    [data-testid="stSegmentedControl"] button[aria-selected="true"] *,
    [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] * {{
        background-color: transparent !important;
        color: #ffffff !important;
    }}
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {{
        border-radius: 6px !important;
        background-color: {T['surface']} !important;
        border-color: {T['border']} !important;
        color: {T['text']} !important;
    }}
    div[data-baseweb="input"] input, div[data-baseweb="select"] span {{
        color: {T['text']} !important;
    }}
    [data-testid="stTabs"] [role="tab"],
    [data-testid="stTabs"] [role="tab"] *,
    [data-baseweb="tab-list"] [role="tab"],
    [data-baseweb="tab-list"] [role="tab"] *,
    [role="tablist"] [role="tab"],
    [role="tablist"] [role="tab"] *,
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] * {{
        color: {T['tab_muted']} !important;
        -webkit-text-fill-color: {T['tab_muted']} !important;
        background-color: transparent !important;
        opacity: 1 !important;
    }}
    [data-testid="stTabs"] [role="tab"]:hover,
    [data-testid="stTabs"] [role="tab"]:hover *,
    button[data-baseweb="tab"]:hover,
    button[data-baseweb="tab"]:hover *,
    [role="tablist"] [role="tab"]:hover,
    [role="tablist"] [role="tab"]:hover * {{
        color: {T['text']} !important;
        -webkit-text-fill-color: {T['text']} !important;
    }}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
    [data-baseweb="tab-list"] [role="tab"][aria-selected="true"],
    [data-baseweb="tab-list"] [role="tab"][aria-selected="true"] *,
    [role="tablist"] [role="tab"][aria-selected="true"],
    [role="tablist"] [role="tab"][aria-selected="true"] *,
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] * {{
        color: {T['text']} !important;
        -webkit-text-fill-color: {T['text']} !important;
        font-weight: 700 !important;
    }}
    [data-testid="stRadio"] label, [data-testid="stRadio"] label *,
    [data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label * {{
        color: {T['text']} !important;
    }}
    [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"], ul[role="listbox"] li {{
        background-color: {T['card']} !important;
        color: {T['text']} !important;
    }}
    [data-baseweb="popover"], ul[role="listbox"] {{
        min-width: max-content !important;
        max-width: 92vw !important;
    }}
    ul[role="listbox"] li:hover {{
        background-color: {T['surface']} !important;
    }}
    [data-testid="stExpander"] {{
        background-color: {T['surface']} !important;
        border: 1px solid {T['border']} !important;
        border-radius: 8px !important;
    }}
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
        color: {T['text']} !important;
    }}

    .talkwise-brand-wrap {{
        display: flex;
        flex-direction: column;
        justify-content: center;
        line-height: 1.1;
    }}
    .talkwise-logo {{
        font-size: 1.55rem;
        font-weight: 900;
        letter-spacing: -0.7px;
        color: {T['text']};
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }}
    .ted-wordmark-badge {{
        background: #eb0028;
        color: #ffffff;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 900;
        font-size: 1.18rem;
        letter-spacing: -0.8px;
    }}
    .talkwise-tagline {{
        font-size: 0.72rem;
        color: {T['muted']};
        font-weight: 600;
        letter-spacing: 0.2px;
        margin-top: 3px;
    }}

    .browse-hero {{
        background: linear-gradient(135deg, #000000 0%, #141414 75%, #2e0008 100%);
        border-left: 5px solid #eb0028;
        border-radius: 10px;
        padding: 20px 26px;
        color: #ffffff;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 14px;
        box-shadow: 0 8px 22px -6px rgba(0, 0, 0, 0.30);
    }}
    .browse-hero-title {{
        font-size: 1.38rem;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0 0 4px 0;
        letter-spacing: -0.3px;
    }}
    .browse-hero-sub {{
        font-size: 0.88rem;
        color: #d4d4d4 !important;
        margin: 0;
    }}
    .profile-card h2 {{
        color: #ffffff !important;
    }}
    .hero-pill-stat {{
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.79rem;
        font-weight: 600;
        color: #ffffff;
    }}

    .talk-card-wrapper {{
        background: {T['card']};
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid {T['border']};
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.06);
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        display: flex;
        flex-direction: column;
        margin-bottom: 10px;
        position: relative;
        z-index: 1;
        isolation: isolate;
    }}
    .talk-card-wrapper:hover {{
        transform: translateY(-3px);
        box-shadow: 0 12px 24px -6px rgba(0, 0, 0, 0.22);
        border-color: #eb0028;
    }}
    .thumbnail-box {{
        position: relative;
        width: 100%;
        height: 175px !important;
        min-height: 175px !important;
        max-height: 175px !important;
        background-color: #121212;
        overflow: hidden;
    }}
    .thumbnail-img {{
        width: 100% !important;
        height: 175px !important;
        object-fit: cover !important;
        display: block !important;
        opacity: 0.96;
        transition: transform 0.3s ease;
    }}
    .talk-card-wrapper:hover .thumbnail-img {{
        transform: scale(1.03);
    }}
    .tag-badge {{
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(0, 0, 0, 0.88);
        backdrop-filter: blur(4px);
        color: #ffffff;
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        padding: 4px 8px;
        border-radius: 4px;
    }}
    .live-badge {{
        position: absolute;
        top: 10px;
        right: 10px;
        background: #eb0028;
        color: #ffffff;
        font-size: 0.64rem;
        font-weight: 800;
        padding: 3px 7px;
        border-radius: 4px;
        letter-spacing: 0.6px;
    }}
    .watched-badge {{
        position: absolute;
        bottom: 8px;
        left: 10px;
        background: rgba(0, 0, 0, 0.88);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.25);
        font-size: 0.68rem;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 4px;
    }}
    .duration-badge {{
        position: absolute;
        bottom: 8px;
        right: 8px;
        background: rgba(0, 0, 0, 0.86);
        backdrop-filter: blur(4px);
        color: #ffffff;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 4px;
        display: flex;
        align-items: center;
        gap: 4px;
    }}
    .match-progress-track {{
        width: 100%;
        height: 3px;
        background: {T['border']};
        overflow: hidden;
    }}
    .match-progress-fill {{
        height: 100%;
        background: #eb0028;
    }}
    .card-body {{
        padding: 14px 16px 14px 16px;
        display: flex;
        flex-direction: column;
        flex-grow: 1;
    }}
    .speaker-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 6px;
    }}
    .speaker-label {{
        font-size: 0.79rem;
        font-weight: 600;
        color: {T['muted']};
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .sentiment-chip {{
        flex-shrink: 0;
        background: {T['chip_bg']};
        color: {T['chip_fg']};
        border: 1px solid {T['border']};
        font-size: 0.68rem;
        font-weight: 700;
        padding: 1px 7px;
        border-radius: 4px;
    }}
    .talk-headline {{
        font-size: 1.02rem;
        font-weight: 700;
        color: {T['text']};
        line-height: 1.35;
        margin-bottom: 6px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.7em;
    }}
    .why-chip {{
        background: {T['why_bg']};
        color: {T['why_fg']};
        border: 1px solid {T['why_border']};
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 4px;
        margin-bottom: 7px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .description-snip {{
        font-size: 0.83rem;
        color: {T['muted']};
        line-height: 1.48;
        margin-bottom: 10px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.45em;
    }}
    .quote-badge-box {{
        background-color: {T['surface']};
        border-left: 3px solid #eb0028;
        padding: 7px 10px;
        border-radius: 4px;
        font-size: 0.77rem;
        line-height: 1.42;
        color: {T['text']};
        font-style: italic;
        margin-bottom: 10px;
    }}
    .dialog-tag-chip {{
        display: inline-block;
        background: {T['chip_bg']};
        color: {T['chip_fg']};
        border: 1px solid {T['border']};
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0 6px 6px 0;
    }}
    .match-meta-row {{
        margin-bottom: 8px;
        font-size: 0.78rem;
        color: {T['text']};
        font-weight: 700;
    }}
    .card-footer-stats {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-top: 10px;
        border-top: 1px solid {T['border']};
        font-size: 0.78rem;
        color: {T['muted']};
        font-weight: 500;
    }}
    .watch-link {{
        color: #eb0028 !important;
        text-decoration: none;
        font-weight: 700;
        font-size: 0.82rem;
    }}
    .watch-link:hover {{ text-decoration: underline; }}

    .signin-hero-panel {{
        background: linear-gradient(180deg, rgba(0,0,0,0.68) 0%, rgba(0,0,0,0.96) 100%), url('https://images.unsplash.com/photo-1614728894747-a83421e2b9c9?w=900&auto=format&fit=crop&q=80');
        background-size: cover;
        background-position: center;
        border-bottom: 5px solid #eb0028;
        border-radius: 10px;
        min-height: 560px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 42px;
        color: #ffffff;
        box-shadow: 0 20px 40px -12px rgba(0, 0, 0, 0.35);
    }}
    .signin-hero-title {{ font-size: 2.3rem; font-weight: 900; line-height: 1.15; color: #ffffff; max-width: 360px; letter-spacing: -0.6px; }}
    .signin-hero-sub {{ color: #d4d4d4; font-size: 0.96rem; max-width: 340px; margin-top: 14px; line-height: 1.5; }}
    .ted-brand-logo {{ font-size: 2.4rem; font-weight: 900; color: #eb0028; letter-spacing: -1.2px; }}

    .profile-card {{
        background: linear-gradient(135deg, #000000 0%, #171717 100%);
        border-left: 5px solid #eb0028;
        border-radius: 10px;
        padding: 28px;
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.22);
    }}
    .profile-avatar-large {{
        width: 72px; height: 72px; border-radius: 50%;
        background: #eb0028;
        color: #ffffff; display: flex; align-items: center; justify-content: center;
        font-size: 2rem; font-weight: 800; box-shadow: 0 4px 12px rgba(235, 0, 40, 0.45);
    }}
    .stat-box {{
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 8px;
        padding: 12px 18px;
        text-align: center;
    }}
    .stat-val {{ font-size: 1.4rem; font-weight: 700; color: #ffffff; }}
    .stat-lbl {{ font-size: 0.76rem; color: #d4d4d4; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}

    .seed-banner {{
        background: {T['surface']};
        border: 1px solid {T['border']};
        border-left: 4px solid #eb0028;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0 18px 0;
        color: {T['text']};
    }}
    .interest-chip {{
        display: inline-block;
        background: {T['why_bg']};
        color: {T['why_fg']};
        border: 1px solid {T['why_border']};
        padding: 4px 12px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0 6px 6px 0;
    }}

    @media (max-width: 768px) {{
        .signin-hero-panel {{ min-height: 260px; padding: 24px; }}
        .signin-hero-title {{ font-size: 1.55rem; }}
        .browse-hero {{ padding: 16px; }}
    }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TOP NAVIGATION BAR
# -----------------------------------------------------------------------------
nav_col1, nav_col2, nav_col3 = st.columns([1.3, 3.0, 2.9], vertical_alignment="center")

with nav_col1:
    st.markdown(
        '<div class="talkwise-brand-wrap">'
        '<div class="talkwise-logo"><span class="ted-wordmark-badge">TED</span>TalkWise</div>'
        '<div class="talkwise-tagline">Ideas Worth Recommending</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with nav_col2:
    n1, n2, n3 = st.columns(3, gap="small")
    with n1:
        st.button(
            "🔎 Browse",
            key="nav_browse",
            type="primary" if st.session_state.current_page == 'browse' else "secondary",
            on_click=_nav_browse_cb,
            use_container_width=True,
        )
    with n2:
        st.button(
            "✨ For You",
            key="nav_foryou",
            type="primary" if st.session_state.current_page == 'for_you' else "secondary",
            on_click=_nav_foryou_cb,
            use_container_width=True,
        )
    with n3:
        st.button(
            "ℹ️ About",
            key="nav_about",
            type="primary" if st.session_state.current_page == 'about' else "secondary",
            on_click=_nav_about_cb,
            use_container_width=True,
        )

with nav_col3:
    theme_icon = "☀️" if is_dark_mode else "🌙"
    theme_help = "Switch to Light Editorial theme" if is_dark_mode else "Switch to Dark Theater theme"
    if st.session_state.authenticated and not st.session_state.is_guest:
        p_col0, p_col1, p_col2 = st.columns([0.75, 1.85, 1.0], gap="small")
        with p_col0:
            st.button(theme_icon, key="btn_quick_theme", on_click=toggle_theme_quick_cb, help=theme_help, use_container_width=True)
        with p_col1:
            fav_cnt = len(st.session_state.favorites)
            dp_label = f"👤 {st.session_state.username}" + (f" ({fav_cnt})" if fav_cnt else "")
            st.button(
                dp_label,
                key="btn_open_profile",
                type="primary" if st.session_state.current_page == 'profile' else "secondary",
                on_click=_nav_profile_cb,
                use_container_width=True,
            )
        with p_col2:
            st.button("Logout", key="btn_logout", on_click=reset_session_for_logout, use_container_width=True)
    elif st.session_state.authenticated and st.session_state.is_guest:
        g_col0, g_col1, g_col2 = st.columns([0.75, 1.3, 1.35], gap="small")
        with g_col0:
            st.button(theme_icon, key="btn_quick_theme_g", on_click=toggle_theme_quick_cb, help=theme_help, use_container_width=True)
        with g_col1:
            st.button(
                "🎯 Interests",
                key="btn_guest_interests",
                type="primary" if st.session_state.current_page == 'onboarding' else "secondary",
                on_click=_go_onboarding_cb,
                use_container_width=True,
            )
        with g_col2:
            st.button("Sign In | TED", key="btn_guest_signin", type="primary", on_click=_go_signin_cb, use_container_width=True)
    else:
        s_col0, s_col1 = st.columns([0.75, 2.25], gap="small")
        with s_col0:
            st.button(theme_icon, key="btn_quick_theme_s", on_click=toggle_theme_quick_cb, help=theme_help, use_container_width=True)
        with s_col1:
            st.button("Sign In | TED", key="btn_nav_signin", type="primary", on_click=_go_signin_cb, use_container_width=True)

st.markdown(f"<hr style='margin-top: 8px; margin-bottom: 18px; border-color: {T['hr']};' />", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PAGE 1: SIGN IN / REGISTRATION / FIREBASE OAUTH
# -----------------------------------------------------------------------------
if st.session_state.current_page == 'signin' or (not st.session_state.authenticated and st.session_state.current_page != 'about'):
    hero_col, form_col = st.columns([1.08, 1], gap="large")

    with hero_col:
        st.markdown(f"""
        <div class="signin-hero-panel">
            <div>
                <div class="signin-hero-title">Your TED account unlocks a world of ideas</div>
                <div class="signin-hero-sub">
                    Explore {len(df_talks):,}+ talks with semantic search, personalized recommendations, and personal watchlists.
                </div>
            </div>
            <div class="ted-brand-logo">TED</div>
        </div>
        """, unsafe_allow_html=True)

    with form_col:
        st.markdown("### Sign in or create your account")
        st.caption("Access personalized recommendations, follow topic interests, and save favorite talks.")

        auth_tab1, auth_tab2 = st.tabs(["🔑 Sign In", "📝 Create Account"])

        with auth_tab1:
            si_email = st.text_input("Gmail or Email address", value=st.session_state.user_email, key="si_email_field", placeholder="name@gmail.com")
            si_pass = st.text_input("Password", type="password", value="", key="si_pass_field", placeholder="Enter your password")

            if st.button("Sign In", type="primary", key="btn_signin_submit", use_container_width=True):
                if not si_email.strip() or not si_pass:
                    st.error("Please enter both your email address and password.")
                else:
                    res = auth_manager.authenticate_user(si_email, si_pass)
                    if res.get("success"):
                        apply_authenticated_user(res["user"], default_provider="Email & Password", next_page="browse")
                        st.success(f"Welcome back, {res['user']['name']}!")
                        st.rerun()
                    else:
                        st.error(res.get("error", "Authentication failed."))

            with st.expander("🔁 Forgot Password?"):
                st.caption("Enter your registered email address to receive a verification reset link in your inbox.")
                fp_email = st.text_input("Registered Email Address", value=si_email, key="fp_email_input", placeholder="name@gmail.com")
                if st.button("Send Password Reset Email", key="btn_forgot_password", use_container_width=True):
                    if not fp_email.strip() or not auth_manager.is_valid_email(fp_email):
                        st.error("Please enter a valid email address.")
                    else:
                        sent_via_fb = False
                        fb_err = ""
                        if firebase_auth.is_firebase_configured():
                            try:
                                firebase_auth.firebase_send_password_reset_email(fp_email.strip())
                                sent_via_fb = True
                            except Exception as exc:
                                fb_err = str(exc)
                        if sent_via_fb:
                            st.session_state.fp_feedback = {
                                "message": f"If an account exists for {fp_email.strip().lower()}, a password reset email has been sent. Paste the reset link or oobCode from your email below.",
                            }
                        elif auth_manager.user_exists(fp_email):
                            st.session_state.fp_feedback = {
                                "message": "This account uses local credentials and does not have an email transport linked. Sign in with your current password (and update it in Profile → Settings) or continue with Google.",
                            }
                        else:
                            st.session_state.fp_feedback = {
                                "message": "If an account is registered for that email, reset instructions have been sent." if not fb_err else f"Could not send reset email ({fb_err}).",
                            }

                fp_feedback = st.session_state.get("fp_feedback")
                if fp_feedback:
                    st.info(fp_feedback.get("message", "Check your inbox for a password reset link."))
                    fp_tok = st.text_input("Email Reset Link or Code (oobCode)", value="", key="fp_token_input", placeholder="Paste link or code from email")
                    fp_pw1 = st.text_input("New Password", type="password", key="fp_new_pw1", help="Minimum 6 characters")
                    fp_pw2 = st.text_input("Confirm New Password", type="password", key="fp_new_pw2")
                    if st.button("Update Password", type="primary", key="btn_confirm_reset", use_container_width=True):
                        if not fp_tok.strip() or not fp_pw1:
                            st.error("Please paste the reset code/link from your email and enter a new password.")
                        elif len(fp_pw1) < 6:
                            st.error("Password must be at least 6 characters long.")
                        elif fp_pw1 != fp_pw2:
                            st.error("Passwords do not match.")
                        else:
                            code_clean = firebase_auth._extract_reset_code(fp_tok.strip())
                            updated_ok = False
                            err_msg = "Invalid or expired reset code."
                            if firebase_auth.is_firebase_configured():
                                try:
                                    reset_email = firebase_auth.firebase_confirm_password_reset(code_clean, fp_pw1)
                                    if reset_email:
                                        auth_manager.update_user_password(reset_email, fp_pw1)
                                    updated_ok = True
                                except Exception as exc:
                                    err_msg = str(exc)
                            if not updated_ok:
                                res_reset = auth_manager.consume_password_reset_token(code_clean, fp_pw1)
                                if res_reset.get("success"):
                                    updated_ok = True
                                elif err_msg == "Invalid or expired reset code.":
                                    err_msg = res_reset.get("error", err_msg)
                            if updated_ok:
                                st.session_state.fp_feedback = None
                                st.success("Password updated! Sign in above with your new password.")
                            else:
                                st.error(err_msg)

        with auth_tab2:
            reg_name = st.text_input("Full Name", placeholder="e.g. Alex Morgan", key="reg_name_input")
            reg_email = st.text_input("Gmail or Email ID", placeholder="e.g. alex@example.com", key="reg_email_input")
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
                    reg_res = auth_manager.register_user(reg_name, reg_email, reg_pass1, provider="Email & Password")
                    if reg_res.get("success"):
                        if firebase_auth.is_firebase_configured():
                            try:
                                firebase_auth.firebase_email_signup(reg_email.strip(), reg_pass1, reg_name.strip())
                            except Exception:
                                pass
                        apply_authenticated_user(reg_res["user"], default_provider="Email & Password", next_page="onboarding")
                        st.success(f"Account created successfully for {reg_res['user']['name']}!")
                        st.rerun()
                    else:
                        st.error(reg_res.get("error", "Registration failed."))

        st.markdown("<div style='text-align: center; margin: 14px 0; color: #737373; font-size: 0.85rem;'>───────── Or continue with ─────────</div>", unsafe_allow_html=True)

        if st.session_state.firebase_auth_error:
            st.error(st.session_state.firebase_auth_error)
            st.session_state.firebase_auth_error = ''

        if firebase_auth.is_firebase_configured():
            meta = firebase_auth.FIREBASE_PROVIDERS["google"]
            if is_oauth_redirect_reachable():
                auth_url = f"{PUBLIC_API_URL}/auth/google?next={urllib.parse.quote(get_effective_ui_url(), safe='')}"
                link_target = "_self"
            else:
                fb_cfg = firebase_auth.get_firebase_web_config()
                qs = urllib.parse.urlencode({
                    "next": get_effective_ui_url(),
                    "apiKey": fb_cfg.get("apiKey", ""),
                    "authDomain": fb_cfg.get("authDomain", ""),
                    "projectId": fb_cfg.get("projectId", ""),
                    "appId": fb_cfg.get("appId", ""),
                })
                auth_url = f"app/static/google_signin.html?{qs}"
                link_target = "_self"
            st.markdown(
                f'<a href="{html.escape(auth_url)}" target="{link_target}" style="'
                'display: flex; align-items: center; justify-content: center; gap: 10px;'
                'width: 100%; padding: 11px 14px; border-radius: 6px;'
                'background: #ffffff; color: #121212; border: 1px solid #d4d4d4;'
                'font-weight: 600; font-size: 0.93rem; text-decoration: none;'
                'box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08); margin-bottom: 10px;">'
                f'{meta["icon_svg"]}<span>{html.escape(meta["button_text"])}</span></a>',
                unsafe_allow_html=True,
            )

        if st.button("👀 Explore Catalog as Guest", key="btn_guest_explore", use_container_width=True):
            _enter_guest_mode("browse")
            st.rerun()

# -----------------------------------------------------------------------------
# PAGE 2: USER PROFILE & LEARNING DNA ANALYTICS
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'profile':
    st.markdown("## 👤 User Profile & Learning DNA")
    st.caption("Manage your TED identity, saved library, personal learning analytics, and preferences.")

    avatar_inner = (
        f'<img src="{html.escape(st.session_state.photo_url)}" alt="Avatar" style="width: 100%; height: 100%; border-radius: 50%; object-fit: cover;" />'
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
                    <div style="color: #d4d4d4; font-size: 0.95rem; margin-top: 2px;">{html.escape(st.session_state.username)} &bull; {html.escape(st.session_state.user_email)}</div>
                    <div style="margin-top: 8px;">
                        <span style="background: rgba(235, 0, 40, 0.18); color: #ffffff; border: 1px solid rgba(235, 0, 40, 0.55); padding: 3px 10px; border-radius: 4px; font-size: 0.78rem; font-weight: 600;">
                            ✔ Verified {html.escape(st.session_state.auth_provider)}
                        </span>
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 14px;">
                <div class="stat-box"><div class="stat-val">{len(st.session_state.favorites)}</div><div class="stat-lbl">Saved</div></div>
                <div class="stat-box"><div class="stat-val">{len(st.session_state.watched_talks)}</div><div class="stat-lbl">Watched</div></div>
                <div class="stat-box"><div class="stat-val">{len(st.session_state.user_interests)}</div><div class="stat-lbl">Interests</div></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    p_tab1, p_tab2, p_tab3, p_tab4, p_tab5 = st.tabs([
        "⭐ Saved Talks", "🧬 Learning DNA", "🕒 Recently Viewed", "🎯 Topic Interests", "⚙️ Settings"
    ])

    with p_tab1:
        fav_ids = st.session_state.favorites
        if not fav_ids:
            st.info("You haven't saved any talks yet. Browse talks and click **🤍 Save** on any card.")
        else:
            fav_talks = df_talks[df_talks['talk_id'].isin(fav_ids)]
            st.markdown(f"### You have **{len(fav_talks)}** saved talks in your library")
            ex1, ex2, _ = st.columns([1.2, 1.3, 3])
            with ex1:
                csv_bytes = fav_talks[['talk_id', 'title', 'main_speaker', 'duration_minutes', 'views', 'url']].to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Export CSV", data=csv_bytes, file_name="talkwise_watchlist.csv", mime="text/csv", use_container_width=True)
            with ex2:
                md_lines = ["# My TalkWise Watchlist\n"] + [
                    f"- **[{r['title']}]({r['url']})** — *{r['main_speaker']}* ({int(r['duration_minutes'])} min)"
                    for _, r in fav_talks.iterrows()
                ]
                st.download_button("📝 Export Markdown", data="\n".join(md_lines).encode('utf-8'), file_name="talkwise_watchlist.md", mime="text/markdown", use_container_width=True)
            render_talk_grid(fav_talks, key_prefix="prof_fav", allow_remove_fav=True)

    with p_tab2:
        combined_ids = list(dict.fromkeys(st.session_state.favorites + st.session_state.watched_talks + st.session_state.watch_history))
        if not combined_ids:
            st.info("Save or inspect a few talks to unlock your live interactive Learning DNA charts!")
        else:
            user_talks = df_talks[df_talks['talk_id'].isin(combined_ids)].copy()
            total_mins = int(user_talks['duration_minutes'].sum())
            k1, k2, k3 = st.columns(3)
            k1.metric("Talks Explored", f"{len(user_talks)}")
            k2.metric("Total Watch Time", f"{total_mins} min")
            k3.metric("Top Speaker", str(user_talks['main_speaker'].mode().iloc[0]) if not user_talks.empty else "—")

            c_dna1, c_dna2 = st.columns(2)
            dna_palette = ['#eb0028', '#e5e5e5', '#a3a3a3', '#ef4444', '#737373', '#d4d4d4'] if is_dark_mode else ['#eb0028', '#121212', '#595959', '#b91c1c', '#a3a3a3', '#262626']
            with c_dna1:
                user_talks['primary_topic'] = user_talks['tags_string'].apply(get_primary_category)
                topic_counts = user_talks['primary_topic'].value_counts().reset_index()
                topic_counts.columns = ['Topic', 'Talks']
                fig_t = px.pie(
                    topic_counts, names='Topic', values='Talks', hole=0.45,
                    title="Your Topic Exploration Mix", template=PLOTLY_TEMPLATE,
                    color_discrete_sequence=dna_palette,
                )
                fig_t.update_layout(
                    height=320, margin=dict(l=10, r=10, t=42, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T['text']), title_font=dict(color=T['text']), legend=dict(font=dict(color=T['text'])),
                )
                st.plotly_chart(fig_t, use_container_width=True, theme=None)
            with c_dna2:
                sent_counts = user_talks['dominant_sentiment'].value_counts().reset_index()
                sent_counts.columns = ['Tone', 'Count']
                fig_s = px.bar(
                    sent_counts, x='Tone', y='Count', color='Tone',
                    title="Your Preferred Talk Vibe", template=PLOTLY_TEMPLATE,
                    color_discrete_sequence=dna_palette,
                )
                fig_s.update_layout(
                    height=320, margin=dict(l=10, r=10, t=42, b=10), showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T['text']), title_font=dict(color=T['text']),
                )
                st.plotly_chart(fig_s, use_container_width=True, theme=None)

    with p_tab3:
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

    with p_tab4:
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

    with p_tab5:
        st.markdown("### Appearance, Feed & Account Settings")
        st.caption("Customize your theme mode, card density, recommendation balance, and account details.")
        curr_set = st.session_state.user_settings
        _sv = int(st.session_state.get('settings_widget_ver', 0))
        _k_theme = f"settings_theme_radio_{_sv}"
        _k_size = f"settings_page_size_{_sv}"
        _k_sent = f"settings_show_sentiment_{_sv}"
        _k_hide = f"settings_auto_hide_watched_{_sv}"
        _k_alpha = f"settings_hybrid_alpha_{_sv}"

        set_c1, set_c2 = st.columns(2, gap="large")
        with set_c1:
            st.markdown("#### 🎨 Appearance & Layout")
            st.radio(
                "Color Theme Mode",
                options=["light", "dark"],
                format_func=lambda x: "☀️ Light Editorial (TED Classic White)" if x == "light" else "🌙 Dark Theater (TED Stage Dark)",
                index=0 if curr_set.get("theme", "light") == "light" else 1,
                key=_k_theme,
                on_change=on_setting_theme_change,
                args=(_k_theme,),
            )
            st.selectbox(
                "Talks per Page",
                options=[9, 12, 15],
                index=[9, 12, 15].index(int(curr_set.get("cards_per_page", 9))) if int(curr_set.get("cards_per_page", 9)) in [9, 12, 15] else 0,
                key=_k_size,
                on_change=on_setting_pagesize_change,
                args=(_k_size,),
            )
            st.toggle(
                "Show Emotional Tone Badges on Cards",
                value=bool(curr_set.get("show_sentiment", True)),
                key=_k_sent,
                on_change=on_setting_sentiment_change,
                args=(_k_sent,),
            )

        with set_c2:
            st.markdown("#### 🧠 Recommendation & Feed Behavior")
            st.toggle(
                "Auto-hide Watched Talks in Browse",
                value=bool(curr_set.get("auto_hide_watched", False)),
                key=_k_hide,
                on_change=on_setting_autohide_change,
                args=(_k_hide,),
            )
            st.slider(
                "Hybrid Topic Similarity Weight (α)",
                min_value=0.20,
                max_value=0.95,
                value=float(curr_set.get("hybrid_alpha", 0.65)),
                step=0.05,
                help="Higher α emphasizes talk topics/semantics; lower α emphasizes collaborative user ratings.",
                key=_k_alpha,
                on_change=on_setting_alpha_change,
                args=(_k_alpha,),
            )
            st.caption("✓ Preferences save and apply automatically on every click.")

        st.markdown("---")
        hy_c1, hy_c2 = st.columns(2, gap="large")
        with hy_c1:
            st.markdown("#### 🧹 Feed Hygiene")
            hidden_cnt = len(st.session_state.dismissed_talks)
            if st.button(f"↺ Restore Hidden Talks ({hidden_cnt})", key="btn_restore_hidden", disabled=(hidden_cnt == 0), use_container_width=True):
                st.session_state.dismissed_talks = []
                st.toast("Restored all hidden talks!")
                st.rerun()
            hist_cnt = len(st.session_state.watch_history)
            if st.button(f"🗑️ Clear Recently Viewed History ({hist_cnt})", key="btn_clear_history", disabled=(hist_cnt == 0), use_container_width=True):
                st.session_state.watch_history = []
                if st.session_state.user_email:
                    auth_manager.clear_user_history(st.session_state.user_email)
                st.toast("Watch history cleared!")
                st.rerun()

        with hy_c2:
            st.markdown("#### 🔐 Account & Password")
            new_disp_name = st.text_input("Display Name", value=st.session_state.user_name, key="settings_disp_name")
            if st.button("Update Display Name", key="btn_update_name", use_container_width=True):
                res_nm = auth_manager.update_user_profile(st.session_state.user_email, new_disp_name)
                if res_nm.get("success"):
                    st.session_state.user_name = res_nm["user"]["name"]
                    st.toast("Display name updated!")
                    st.rerun()
                else:
                    st.error(res_nm.get("error", "Could not update name."))

            with st.expander("🔑 Change Password"):
                curr_pw = st.text_input("Current Password", type="password", key="set_curr_pw")
                new_pw1 = st.text_input("New Password (min 6 chars)", type="password", key="set_new_pw1")
                new_pw2 = st.text_input("Confirm New Password", type="password", key="set_new_pw2")
                if st.button("Update Password", key="btn_update_pw", use_container_width=True):
                    if new_pw1 != new_pw2:
                        st.error("New passwords do not match.")
                    else:
                        pw_res = auth_manager.change_user_password(st.session_state.user_email, curr_pw, new_pw1)
                        if pw_res.get("success"):
                            st.success("Password updated successfully!")
                        else:
                            st.error(pw_res.get("error", "Could not update password."))

# -----------------------------------------------------------------------------
# PAGE 3: INTEREST CATEGORIES ONBOARDING
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'onboarding':
    st.markdown("## 🎯 Choose Your Areas of Interest")
    st.markdown("Select topic categories that inspire you. We'll tune your personalized **✨ For You** recommendation feed.")
    st.markdown("---")

    all_available = TOPIC_CATEGORIES[1:]
    qc1, qc2, _ = st.columns([1, 1, 4])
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
            if st.checkbox(f"{TOPIC_ICONS.get(cat, '📌')} {cat} ({cat_count})", key=key_cb):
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
        st.caption(f"Selected **{len(updated_interests)}** topic categories.")

# -----------------------------------------------------------------------------
# PAGE 4: BROWSE TALKS (Semantic Search + Live Sync + Responsive Pills)
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'browse':
    first_name = (st.session_state.user_name or "Explorer").split()[0]
    greeting = f"Welcome back, {html.escape(first_name)} 👋" if not st.session_state.is_guest else f"Explore {len(df_talks):,}+ TED & TEDx Talks 💡"

    hero_l, hero_r = st.columns([4.2, 1.3], vertical_alignment="center")
    with hero_l:
        st.markdown(
            f'<div class="browse-hero">'
            f'<div>'
            f'<div class="browse-hero-title">{greeting}</div>'
            f'<p class="browse-hero-sub">Explore curated TED talks by topic, speaker, mood, and idea.</p>'
            f'</div>'
            f'<div style="display:flex; gap:10px; flex-wrap:wrap;">'
            f'<span class="hero-pill-stat">📚 {len(df_talks):,} Talks</span>'
            f'<span class="hero-pill-stat">❤️ {len(st.session_state.favorites)} Saved</span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with hero_r:
        if st.button("🔄 Refresh Talks", key="btn_sync_live_ted", type="primary", use_container_width=True, help="Check for newly published TED talks"):
            sync_live_ted_catalog_action()
            st.rerun()
        if st.button("🕸️ 2D AI Map", key="btn_open_ai_map", use_container_width=True, help="Explore interactive 2D LSA semantic neighborhood map"):
            st.session_state.for_you_mode = '🕸️ 2D Semantic Map'
            st.session_state.current_page = 'for_you'
            st.rerun()

    if st.session_state.live_sync_status:
        st.success(st.session_state.live_sync_status)
        st.session_state.live_sync_status = ''

    # Keep Browse filter widgets synchronized across page transitions
    dur_options = ["Any Duration", "Short (< 10 min)", "Medium (10–20 min)", "Long (> 20 min)"]
    sort_options = ["Most Viewed", "Most Relevant", "Duration (Short)", "Duration (Long)", "Newest"]
    if st.session_state.get("browse_search_input") != st.session_state.search_query:
        st.session_state["browse_search_input"] = st.session_state.search_query
    if st.session_state.get("browse_dur_select") != st.session_state.browse_duration:
        st.session_state["browse_dur_select"] = st.session_state.browse_duration if st.session_state.browse_duration in dur_options else dur_options[0]
    if st.session_state.get("browse_sort_select") != st.session_state.sort_by:
        st.session_state["browse_sort_select"] = st.session_state.sort_by if st.session_state.sort_by in sort_options else sort_options[0]
    if st.session_state.get("browse_cat_pills") != st.session_state.selected_category:
        st.session_state["browse_cat_pills"] = st.session_state.selected_category if st.session_state.selected_category in TOPIC_CATEGORIES else "All Topics"

    # Search, Duration & Sort Controls (single-pass callbacks eliminate double reruns)
    search_col, dur_col, sort_col, clr_col = st.columns([3.2, 1.15, 1.25, 0.7])

    with search_col:
        st.text_input(
            "Search talks",
            key="browse_search_input",
            placeholder="🔍 Search concepts, questions, or quotes (e.g. 'stage fright anxiety', 'AI', 'creativity')...",
            label_visibility="collapsed",
            on_change=on_browse_search_change,
        )

    with dur_col:
        st.selectbox(
            "Duration",
            options=dur_options,
            index=dur_options.index(st.session_state.browse_duration) if st.session_state.browse_duration in dur_options else 0,
            key="browse_dur_select",
            label_visibility="collapsed",
            on_change=on_browse_dur_change,
        )

    with sort_col:
        st.selectbox(
            "Sort by",
            options=sort_options,
            index=sort_options.index(st.session_state.sort_by) if st.session_state.sort_by in sort_options else 0,
            key="browse_sort_select",
            label_visibility="collapsed",
            on_change=on_browse_sort_change,
        )

    with clr_col:
        has_active_filters = bool(
            st.session_state.search_query.strip()
            or st.session_state.speaker_filter
            or st.session_state.selected_category != 'All Topics'
            or st.session_state.browse_duration != 'Any Duration'
        )
        st.button("↺ Reset", key="btn_reset_top", disabled=not has_active_filters, on_click=reset_browse_filters, use_container_width=True)

    if not st.session_state.search_query.strip() and not st.session_state.speaker_filter:
        st.caption("Try searching:")
        sample_queries = [
            ("💡 Creativity in schools", "creativity in schools"),
            ("🤖 Artificial intelligence", "artificial intelligence"),
            ("🧠 Break bad habits", "how to break a bad habit"),
            ("💬 'Prepared to be wrong'", "if you are not prepared to be wrong"),
        ]
        s_cols = st.columns(4, gap="small")
        for idx, (label, q_val) in enumerate(sample_queries):
            with s_cols[idx]:
                st.button(label, key=f"quick_q_{idx}", on_click=apply_quick_search_cb, args=(q_val,), use_container_width=True)

    if st.session_state.speaker_filter:
        st.button(f"✕ Clear speaker filter: {st.session_state.speaker_filter}", key="btn_clear_spk", on_click=clear_speaker_filter_cb)

    st.pills(
        "Filter by Topic",
        options=TOPIC_CATEGORIES,
        selection_mode="single",
        key="browse_cat_pills",
        label_visibility="collapsed",
        on_change=on_browse_pill_change,
    )

    is_semantic_search = bool(st.session_state.search_query and st.session_state.search_query.strip())
    filtered_df = _cached_browse_catalog(
        st.session_state.search_query,
        st.session_state.speaker_filter,
        st.session_state.selected_category,
        st.session_state.browse_duration,
        st.session_state.sort_by,
        st.session_state.live_catalog_version,
    )
    if not filtered_df.empty and st.session_state.user_settings.get('auto_hide_watched') and st.session_state.watched_talks:
        filtered_df = filtered_df[~filtered_df['talk_id'].isin(st.session_state.watched_talks)]

    total_results = len(filtered_df)
    page_size = int(st.session_state.user_settings.get('cards_per_page', 9))
    total_pages = max(1, int(np.ceil(total_results / page_size)))
    current_p = min(st.session_state.page_number, total_pages)
    start_idx = (current_p - 1) * page_size
    page_talks = filtered_df.iloc[start_idx:min(start_idx + page_size, total_results)]

    stat_col1, stat_col2 = st.columns([1.4, 1])
    with stat_col1:
        dur_note = f" &bull; {st.session_state.browse_duration}" if st.session_state.browse_duration != "Any Duration" else ""
        spk_note = f" &bull; Speaker: <b>{html.escape(st.session_state.speaker_filter)}</b>" if st.session_state.speaker_filter else ""
        if is_semantic_search:
            st.markdown(f"<span style='color: #eb0028; font-size: 0.9rem; font-weight: 600;'>Search results for <b>\"{html.escape(st.session_state.search_query)}\"</b> &bull; Showing <b>{len(page_talks)}</b> of <b>{total_results:,}</b> talks{dur_note}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"<span style='color: {T['muted']}; font-size: 0.9rem;'>Showing <b>{len(page_talks)}</b> of <b>{total_results:,}</b> talks in <b>{html.escape(st.session_state.selected_category)}</b>{dur_note}{spk_note}</span>", unsafe_allow_html=True)
    with stat_col2:
        st.markdown(f"<div style='text-align: right; color: {T['muted']}; font-size: 0.9rem;'>Page <b>{current_p}</b> of <b>{total_pages}</b></div>", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)

    if total_results == 0:
        st.warning("No talks found matching your current search or filters.")
        st.button("↺ Clear Search & Reset Filters", type="primary", key="btn_reset_empty", on_click=reset_browse_filters)
    else:
        render_talk_grid(page_talks, key_prefix="browse", is_semantic_search=is_semantic_search)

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
            st.markdown(f"<div style='text-align: center; color: #595959; font-size: 0.9rem; padding-top: 7px;'>Page <b>{current_p}</b> of <b>{total_pages}</b></div>", unsafe_allow_html=True)
        with p_next:
            if st.button("Next →", disabled=(current_p >= total_pages), use_container_width=True):
                st.session_state.page_number = min(total_pages, current_p + 1)
                st.rerun()
        with p_last:
            if st.button("Last ⏭", disabled=(current_p >= total_pages), use_container_width=True):
                st.session_state.page_number = total_pages
                st.rerun()

# -----------------------------------------------------------------------------
# PAGE 5: FOR YOU (Live Profile Vector + Similar Talk Graph + Mood Prompt AI)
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

    fy_mode = st.segmented_control(
        "Recommendation Mode",
        options=['🎯 Tailored For You', '🔍 Similar to a Selected Talk', '🧠 Mood & Goal AI', '🕸️ 2D Semantic Map'],
        key="for_you_mode",
        label_visibility="collapsed",
    )
    if not fy_mode:
        fy_mode = '🎯 Tailored For You'

    if fy_mode != '🕸️ 2D Semantic Map':
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            yt_sort = st.selectbox("Sort by", options=["Top Match", "Most Viewed", "Top Rated", "Newest"], index=0, key="fy_sort")
        with f2:
            yt_duration = st.selectbox("Duration", options=["Any Duration", "Short (< 10 min)", "Medium (10–20 min)", "Long (> 20 min)"], index=0, key="fy_dur")
        with f3:
            yt_tone = st.selectbox("Tone / Vibe", options=["All Tones", "Inspiring", "Informative", "Funny", "Fascinating", "Persuasive", "Courageous"], index=0, key="fy_tone")
        with f4:
            yt_topic = st.selectbox("Topic Category", options=["All Topics"] + TOPIC_CATEGORIES[1:], index=0, key="fy_topic")
    else:
        yt_sort, yt_duration, yt_tone, yt_topic = "Top Match", "Any Duration", "All Tones", "All Topics"

    if fy_mode == '🔍 Similar to a Selected Talk':
        talk_titles = st.session_state.get('live_titles_override') or ALL_SORTED_TITLES
        seed_row = TALK_LOOKUP.get(int(st.session_state.seed_talk_id), {})
        seed_title = seed_row.get('title') or talk_titles[0]

        selected_seed_title = st.selectbox("🎯 Select a reference talk:", options=talk_titles, index=talk_titles.index(seed_title) if seed_title in talk_titles else 0)
        seed_matches = df_talks[df_talks['title'] == selected_seed_title]
        seed_match = seed_matches.iloc[0] if not seed_matches.empty else df_talks.iloc[0]
        selected_seed_id = int(seed_match['talk_id'])
        st.session_state.seed_talk_id = selected_seed_id

        st.markdown(
            f'<div class="seed-banner">'
            f'<div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.5px; color:#eb0028; font-weight:700;">Seed Talk Reference</div>'
            f'<div style="font-size:1.05rem; font-weight:700; color:{T["text"]}; margin-top:2px;">{html.escape(str(seed_match["title"]))}</div>'
            f'<div style="font-size:0.84rem; color:{T["muted"]}; margin-top:2px;">'
            f'{html.escape(str(seed_match["main_speaker"]))} &bull; {int(float(seed_match["duration_minutes"]))} min &bull; 👁 {format_compact_views(seed_match["views"])} views'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        alpha_pref = float(st.session_state.user_settings.get('hybrid_alpha', 0.65))
        excluded_t = tuple(sorted(set(st.session_state.watched_talks + st.session_state.dismissed_talks)))
        merged_recs = _cached_similar_talks(selected_seed_id, excluded_t, alpha_pref, st.session_state.live_catalog_version)
        feed_heading = f'Recommended Talks for *"{selected_seed_title}"*'

    elif fy_mode == '🧠 Mood & Goal AI':
        prompt_text = st.text_input(
            "Describe your current mood, challenge, or goal:",
            value=st.session_state.mood_prompt,
            key="fy_mood_input",
            placeholder="e.g. Give me a motivating 10-min talk on overcoming stage fright...",
        )
        st.session_state.mood_prompt = prompt_text
        merged_recs = _cached_mood_search(prompt_text, st.session_state.live_catalog_version)
        feed_heading = "AI Picks Matching Your Goal & Mood"

    elif fy_mode == '🕸️ 2D Semantic Map':
        talk_titles_map = st.session_state.get('live_titles_override') or ALL_SORTED_TITLES
        seed_row_m = TALK_LOOKUP.get(int(st.session_state.seed_talk_id), {})
        seed_title_m = seed_row_m.get('title') or talk_titles_map[0]
        m_c1, m_c2 = st.columns([3.2, 1.0])
        with m_c1:
            selected_map_title = st.selectbox("🔭 Select Seed Talk to Map in 2D LSA Space:", options=talk_titles_map, index=talk_titles_map.index(seed_title_m) if seed_title_m in talk_titles_map else 0, key="map_seed_select")
        with m_c2:
            nbr_count = st.slider("Neighbors", 6, 24, 12, key="map_nbr_slider")
        map_matches = df_talks[df_talks['title'] == selected_map_title]
        seed_map_tid = int((map_matches.iloc[0] if not map_matches.empty else df_talks.iloc[0])['talk_id'])
        st.session_state.seed_talk_id = seed_map_tid

        recs_map = content_model.recommend_by_talk_id(seed_map_tid, top_n=nbr_count)
        if not recs_map.empty and getattr(content_model, 'lsa_embeddings', None) is not None:
            seed_idx_m = content_model.talk_id_to_idx[seed_map_tid]
            rng = np.random.default_rng(42)
            bg_idx = rng.choice(len(content_model.talk_ids), size=min(80, len(content_model.talk_ids)), replace=False)
            rec_idx_m = [content_model.talk_id_to_idx[int(x)] for x in recs_map['talk_id'].values]
            all_idx_m = [seed_idx_m] + rec_idx_m + [int(i) for i in bg_idx if i != seed_idx_m and i not in rec_idx_m]
            coords = PCA(n_components=2, random_state=42).fit_transform(content_model.lsa_embeddings[all_idx_m].astype(np.float32))

            sim_map = dict(zip(recs_map['talk_id'].astype(int), recs_map['similarity_score']))
            why_map = dict(zip(recs_map['talk_id'].astype(int), recs_map['why_recommended']))
            plot_rows = []
            for pos, idx in enumerate(all_idx_m):
                tid_m = int(content_model.talk_ids[idx])
                if pos == 0:
                    role, sim_v = "Seed Talk", 1.0
                elif idx in rec_idx_m:
                    role, sim_v = "Recommended Neighbor", float(sim_map.get(tid_m, 0.5))
                else:
                    role, sim_v = "Catalog Context", 0.22
                plot_rows.append({
                    "x": float(coords[pos, 0]), "y": float(coords[pos, 1]),
                    "Title": str(content_model.titles[idx]), "Speaker": str(content_model.speakers[idx]),
                    "Role": role, "Similarity": sim_v, "Reason": why_map.get(tid_m, "Catalog context"),
                })
            fig_lsa = px.scatter(
                pd.DataFrame(plot_rows), x="x", y="y", color="Role", size="Similarity",
                hover_name="Title", hover_data={"Speaker": True, "Similarity": ":.3f", "Reason": True, "x": False, "y": False},
                color_discrete_map={"Seed Talk": "#eb0028", "Recommended Neighbor": "#e5e5e5" if is_dark_mode else "#121212", "Catalog Context": "#52525b" if is_dark_mode else "#d4d4d4"},
                title=f"2D LSA Semantic Neighborhood: {selected_map_title}", template=PLOTLY_TEMPLATE,
            )
            fig_lsa.update_layout(
                height=420, margin=dict(l=15, r=15, t=42, b=15),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T['text']), title_font=dict(color=T['text']), legend=dict(font=dict(color=T['text'])),
            )
            st.plotly_chart(fig_lsa, use_container_width=True, theme=None)

            merged_recs = pd.merge(
                recs_map,
                df_talks[['talk_id', 'description', 'speaker_occupation', 'url', 'thumbnail_url', 'duration_minutes', 'views', 'tags_string', 'dominant_sentiment', 'published_date', 'film_year', 'source']],
                on='talk_id', how='left', suffixes=('', '_full'),
            )
            merged_recs['hybrid_score'] = merged_recs['similarity_score'].clip(0, 0.99)
            merged_recs['cf_predicted_rating'] = (
        cf_model.predict_batch("U0001", merged_recs['talk_id'].values)
        if hasattr(cf_model, 'predict_batch')
        else merged_recs['talk_id'].apply(lambda tid: cf_model.predict_rating("U0001", int(tid)))
    )
        else:
            merged_recs = pd.DataFrame()
        feed_heading = f'Nearest Semantic Neighbors for *"{selected_map_title}"*'

    else:
        merged_recs = _cached_personalized_feed(
            tuple(st.session_state.user_interests),
            tuple(st.session_state.favorites),
            tuple(st.session_state.watched_talks),
            tuple(st.session_state.dismissed_talks),
            tuple(sorted((int(k), int(v)) for k, v in st.session_state.user_ratings.items())),
            st.session_state.live_catalog_version,
            top_n=45,
        )
        feed_heading = "Top Talks Personalized From Your Interests, Saved & Rated Talks"

    if not merged_recs.empty:
        if st.session_state.dismissed_talks:
            merged_recs = merged_recs[~merged_recs['talk_id'].isin(st.session_state.dismissed_talks)]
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

        top_display = merged_recs.head(int(st.session_state.user_settings.get('cards_per_page', 9)))
        st.markdown(f"### Showing **{len(top_display)}** {feed_heading}")

        if fy_mode == '🧠 Mood & Goal AI' and not top_display.empty:
            fig_mood = px.scatter(
                top_display,
                x="duration_minutes",
                y="hybrid_score",
                size=np.log1p(top_display["views"].fillna(10000).astype(float)),
                color="dominant_sentiment",
                hover_name="title",
                hover_data={"main_speaker": True, "duration_minutes": ":.1f", "hybrid_score": ":.3f"},
                color_discrete_sequence=['#eb0028', '#e5e5e5', '#a3a3a3', '#ef4444', '#737373'] if is_dark_mode else ['#eb0028', '#121212', '#595959', '#991b1b', '#a3a3a3'],
                title="AI Mood Relevance vs. Talk Duration",
                labels={"duration_minutes": "Duration (Min)", "hybrid_score": "AI Match Score", "dominant_sentiment": "Tone"},
                template=PLOTLY_TEMPLATE,
            )
            fig_mood.update_layout(
                height=320, margin=dict(l=15, r=15, t=42, b=15),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T['text']), title_font=dict(color=T['text']), legend=dict(font=dict(color=T['text'])),
            )
            st.plotly_chart(fig_mood, use_container_width=True, theme=None)

        if top_display.empty:
            st.warning("No recommendations matched all active filters. Try widening Duration, Tone, or Topic filters.")
        else:
            render_talk_grid(top_display, key_prefix="fy", show_match_badge=True, allow_dismiss=True)
    else:
        st.info("No matching recommendations found. Try saving a few talks or adjusting your prompt.")

# -----------------------------------------------------------------------------
# PAGE 6: ABOUT PROJECT + LIVE INTERACTIVE PLOTLY DASHBOARDS
# -----------------------------------------------------------------------------
elif st.session_state.current_page == 'about':
    st.markdown("# 💡 Personalized TED Talks Recommendation System")
    st.markdown("### End-to-End Machine Learning System, Live Catalog Analytics & Interactive AI Studio")
    st.markdown("**Author:** Ayush Gupta &nbsp;|&nbsp; **Program:** Springboard Internship Program &nbsp;|&nbsp; **Branch:** `student/Ayush29-svg`")
    st.markdown("---")

    about_t1, about_t2, about_t3, about_t4 = st.tabs([
        "🚀 Overview & Architecture",
        "📊 Live Catalog Graphs",
        "🧠 ML Pipeline & Benchmarks",
        "⚙️ Setup & Deployment",
    ])

    with about_t1:
        st.markdown("## 1. Executive Summary & Unified Architecture")
        st.markdown(f"""
        **TalkWise** helps viewers discover relevant talks across **{len(df_talks):,} curated TED & TEDx talks** updated regularly with new releases:
        1. **Multi-Field TF-IDF + 256-dim LSA Semantic Embeddings** for synonym-aware similarity and conceptual search.
        2. **Watch-Next Related Graph** boosting authentic speaker and talk sequence continuity.
        3. **Collaborative Filtering (`TruncatedSVD`) + Live Online User Taste Re-Ranking** tuned by saved talks, 1–5★ ratings, and watched/hidden feedback.
        4. **Single-URL Experience (`{get_effective_ui_url()}`)** with embedded talk playback, interactive **Plotly** analytics, Mood & Goal search, Light/Dark modes, and a 2D Semantic Neighborhood Map.
        """)
        st.code("""
  [ Curated Catalog (7,886+ Talks & Incremental Updates) ]
                                  │
                                  ▼
        [ Dual Feature Space & Graph Signals ]
        ├── Sparse Content Soup TF-IDF (8,000 unigrams/bigrams)
        ├── 256-dim L2-Normalized LSA Semantic Embeddings
        ├── TED Watch-Next Graph (7,038 seed talks)
        └── 500-User Interaction Matrix (Regularized Bias + TruncatedSVD)
                                  │
                                  ▼
      [ Explainable Recommender & Search Engine ]
      ├── Online User Profile Centroid + Hybrid Fusion
      ├── Lexical + LSA Semantic & Quote Search
      └── Incremental Live Talk Indexing
                                  │
                                  ▼
    [ Single Unified TalkWise Web Application ]
    └── TalkWise Web App (http://localhost:8501 — Browse, For You, 2D Map, Profile & Settings)
        """, language="text")

    with about_t2:
        st.markdown("## Live Interactive Catalog & Timeline Analytics")
        yearly = (
            df_talks[df_talks['film_year'].between(2006, 2026)]
            .assign(collection=df_talks['source'].map({
                'ted_archive': 'Classic Collection',
                'tedx_2025': 'Global Series',
                'live_rss': 'Latest Releases',
            }).fillna('Curated Catalog'))
            .groupby(['film_year', 'collection'])
            .size()
            .reset_index(name='talks')
        )
        fig_yr = px.bar(
            yearly, x="film_year", y="talks", color="collection",
            title=f"Catalog Coverage by Release Year & Collection ({len(df_talks):,} Total Talks)",
            labels={"film_year": "Year", "talks": "Talks Count", "collection": "Collection"},
            color_discrete_map={
                "Classic Collection": "#a3a3a3" if is_dark_mode else "#121212",
                "Global Series": "#eb0028",
                "Latest Releases": "#e5e5e5" if is_dark_mode else "#737373",
            },
            template=PLOTLY_TEMPLATE,
        )
        fig_yr.update_layout(
            barmode="stack", height=380, margin=dict(l=20, r=20, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=T['text']), title_font=dict(color=T['text']), legend=dict(font=dict(color=T['text'])),
        )
        st.plotly_chart(fig_yr, use_container_width=True, theme=None)

        g_c1, g_c2 = st.columns(2)
        with g_c1:
            sent_df = df_talks['dominant_sentiment'].value_counts().head(8).reset_index()
            sent_df.columns = ['Sentiment', 'Talks']
            fig_sn = px.pie(
                sent_df, names='Sentiment', values='Talks', hole=0.4,
                title="Catalog Emotional Tone Distribution", template=PLOTLY_TEMPLATE,
                color_discrete_sequence=['#eb0028', '#e5e5e5', '#b91c1c', '#a3a3a3', '#dc2626', '#737373', '#d4d4d4', '#f87171'] if is_dark_mode else ['#eb0028', '#121212', '#595959', '#b91c1c', '#a3a3a3', '#262626', '#dc2626', '#737373'],
            )
            fig_sn.update_layout(
                height=340, margin=dict(l=10, r=10, t=45, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T['text']), title_font=dict(color=T['text']), legend=dict(font=dict(color=T['text'])),
            )
            st.plotly_chart(fig_sn, use_container_width=True, theme=None)
        with g_c2:
            cat_series = df_talks['tags_string'].apply(get_primary_category).value_counts().reset_index()
            cat_series.columns = ['Category', 'Talks']
            fig_cat = px.bar(cat_series.iloc[::-1], x='Talks', y='Category', orientation='h', color='Talks', color_continuous_scale=['#fecdd3', '#eb0028'], title="Talks Across Core Topics", template=PLOTLY_TEMPLATE)
            fig_cat.update_layout(
                height=340, margin=dict(l=10, r=10, t=45, b=10), coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T['text']), title_font=dict(color=T['text']),
            )
            st.plotly_chart(fig_cat, use_container_width=True, theme=None)

    with about_t3:
        st.markdown("## Model Evaluation & Ground-Truth Benchmarks")
        eval_sum_path = os.path.join(BASE_DIR, 'evaluation_reports', 'evaluation_summary.json')
        eval_summary = {}
        if os.path.exists(eval_sum_path):
            import json as _json
            with open(eval_sum_path, 'r') as ef:
                eval_summary = _json.load(ef)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Collaborative RMSE", f"{eval_summary.get('CF_Test_RMSE', 0.5729):.4f}")
        col_m2.metric("Watch-Next Recall@10", f"{eval_summary.get('Real_TED_Related_Recall_at_10', 0.9394) * 100:.1f}%")
        col_m3.metric("Catalog Size", f"{len(df_talks):,}")
        col_m4.metric("Watch-Next Precision@10", f"{eval_summary.get('Real_TED_Related_Precision_at_10', 0.4710) * 100:.1f}%")

        csv_eval = os.path.join(BASE_DIR, 'evaluation_reports', 'model_comparison_metrics.csv')
        if os.path.exists(csv_eval):
            eval_table = pd.read_csv(csv_eval)
            fig_eval = px.line(
                eval_table, x="K", y="NDCG@K", color="Model", markers=True,
                title="Live Offline NDCG@K Curve Across Models",
                template=PLOTLY_TEMPLATE,
                color_discrete_sequence=['#a3a3a3', '#e5e5e5' if is_dark_mode else '#121212', '#eb0028'],
            )
            fig_eval.update_layout(
                height=340, margin=dict(l=20, r=20, t=45, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T['text']), title_font=dict(color=T['text']), legend=dict(font=dict(color=T['text'])),
            )
            st.plotly_chart(fig_eval, use_container_width=True, theme=None)
            st.dataframe(eval_table, use_container_width=True)

    with about_t4:
        st.markdown("## Local Execution & Cloud Deployment")
        st.code("""
# 1. Clone and install dependencies
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
cd personalized-ted-talks-recommender
git checkout student/Ayush29-svg
pip install -r requirements.txt

# 2. Update catalog & retrain models
python src/run_pipeline.py

# 3. Run the automated pytest suite
python -m pytest tests/ -v

# 4. Launch Single-URL Web Application (http://localhost:8501)
python src/run_system.py
        """, language="bash")
        st.markdown("### Streamlit Community Cloud Deployment")
        st.markdown(
            "1. Push branch `student/Ayush29-svg` to GitHub.\n"
            "2. Open **share.streamlit.io** → **New app**, select branch `student/Ayush29-svg`, and set Main file path to `src/app.py`.\n"
            "3. Optionally configure `PUBLIC_UI_URL` and `PUBLIC_API_URL` in **App Settings → Secrets** if connecting an external OAuth backend."
        )
