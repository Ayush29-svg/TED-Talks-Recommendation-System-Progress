"""
TalkWise Interactive Gradio AI Studio & Live Analytics Lab
Provides Mood/Goal AI Prompt Recommendations, Interactive 2D LSA Semantic Neighborhood Graphs,
Verbatim Quote Search, and Live TED RSS Sync powered by Gradio + Plotly.
Author: Ayush Gupta
"""
import os
import sys
import html
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import gradio as gr
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
SRC_DIR = os.path.join(BASE_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    from src import live_updater, recommendation_engine, search_engine
except ImportError:
    import live_updater
    import recommendation_engine
    import search_engine


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('__main__', 'recommendation_engine'):
            module = 'src.recommendation_engine'
        elif module == 'search_engine':
            module = 'src.search_engine'
        return super().find_class(module, name)


_STATE = {}


def _get_assets():
    """Lazy-load catalog, recommendation models, and search engine once."""
    if _STATE:
        return _STATE['df'], _STATE['content'], _STATE['hybrid'], _STATE['search']

    csv_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
    models_path = os.path.join(BASE_DIR, 'models', 'recommendation_models.pkl')
    search_path = os.path.join(BASE_DIR, 'models', 'search_model.pkl')

    df = pd.read_csv(csv_path)
    with open(models_path, 'rb') as f:
        bundle = _SafeUnpickler(f).load()
    with open(search_path, 'rb') as f:
        s_eng = _SafeUnpickler(f).load()

    _STATE['df'] = df
    _STATE['content'] = bundle['content_model']
    _STATE['hybrid'] = bundle['hybrid_model']
    _STATE['search'] = s_eng
    return df, bundle['content_model'], bundle['hybrid_model'], s_eng


GRADIO_CSS = """
.gradio-container { max-width: 1280px !important; margin: auto; font-family: 'Inter', sans-serif; }
.tw-card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 16px; margin-top: 10px; }
.tw-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; overflow: hidden;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06); display: flex; flex-direction: column;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.tw-card:hover { transform: translateY(-4px); box-shadow: 0 12px 24px rgba(15, 23, 42, 0.12); }
.tw-thumb { width: 100%; height: 155px; object-fit: cover; background: linear-gradient(135deg, #0f172a, #e62b1e); }
.tw-body { padding: 14px; display: flex; flex-direction: column; gap: 6px; color: #0f172a; }
.tw-badge { display: inline-block; background: #fef2f2; color: #dc2626; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; width: fit-content; }
.tw-title { font-size: 15px; font-weight: 700; line-height: 1.3; color: #0f172a; }
.tw-meta { font-size: 12px; color: #64748b; }
.tw-reason { font-size: 12px; color: #059669; font-weight: 600; background: #ecfdf5; padding: 4px 8px; border-radius: 6px; }
.tw-link { color: #e62b1e; font-weight: 700; font-size: 13px; text-decoration: none; margin-top: 4px; }
"""


def _render_cards_html(df_res: pd.DataFrame, score_col: str = 'search_score', reason_col: str = 'why_recommended') -> str:
    if df_res.empty:
        return "<p style='color:#64748b;padding:12px;'>No matching talks found. Try broadening your query or duration filter.</p>"
    df_all, _, _, _ = _get_assets()
    lookup = df_all.set_index('talk_id').to_dict(orient='index')

    cards = ['<div class="tw-card-grid">']
    for _, row in df_res.iterrows():
        tid = int(row['talk_id'])
        full = lookup.get(tid, {})
        thumb = str(row.get('thumbnail_url') or full.get('thumbnail_url') or '').strip()
        if not thumb or thumb == 'nan':
            thumb = "https://images.unsplash.com/photo-1475721027785-f74eccf877e2?w=600&auto=format&fit=crop&q=80"
        title = html.escape(str(row.get('title') or full.get('title') or ''))
        speaker = html.escape(str(row.get('main_speaker') or full.get('main_speaker') or ''))
        url = html.escape(str(row.get('url') or full.get('url') or 'https://www.ted.com'))
        dur = int(float(row.get('duration_minutes') or full.get('duration_minutes') or 12))
        views = int(float(row.get('views') or full.get('views') or 0))
        score = float(row.get(score_col, 0.5))
        pct = int(min(99, max(10, round(score * 100))))
        reason = html.escape(str(row.get(reason_col) or f"Relevance score: {score:.2f}"))

        cards.append(
            f'<div class="tw-card">'
            f'<img class="tw-thumb" src="{thumb}" alt="" onerror="this.style.display=\'none\'" />'
            f'<div class="tw-body">'
            f'<span class="tw-badge">{pct}% Match · ⏱ {dur} min</span>'
            f'<div class="tw-title">{title}</div>'
            f'<div class="tw-meta">{speaker} · 👁 {views:,} views</div>'
            f'<div class="tw-reason">{reason}</div>'
            f'<a class="tw-link" href="{url}" target="_blank" rel="noopener noreferrer">Watch Talk on TED ↗</a>'
            f'</div></div>'
        )
    cards.append('</div>')
    return "".join(cards)


def run_mood_recommender(prompt: str, max_minutes: int, topic_filter: str, top_k: int):
    """Recommend TED Talks from a natural language mood/goal prompt and plot interactive chart."""
    df_all, _, _, s_eng = _get_assets()
    if not prompt or not prompt.strip():
        prompt = "inspiring talk on creativity and overcoming self doubt"

    res = s_eng.search(prompt, top_n=60, max_duration=max_minutes)
    if res.empty:
        fig_empty = go.Figure().update_layout(title="No matching talks found", template="plotly_white")
        return "<p>No matching talks found for those filters.</p>", fig_empty

    if topic_filter != "All Topics":
        kw = "global" if topic_filter == "Global Issues" else topic_filter.lower()
        sub = res[res['tags_string'].astype(str).str.contains(kw, case=False, na=False)]
        if not sub.empty:
            res = sub

    res = res.head(int(top_k)).copy()
    res['why_recommended'] = res['matched_quote'].fillna('').astype(str).apply(
        lambda q: (q[:95] + "...") if len(q) > 95 else q
    )

    fig = px.scatter(
        res,
        x="duration_minutes",
        y="search_score",
        size=np.log1p(res["views"].astype(float)),
        color="dominant_sentiment",
        hover_name="title",
        hover_data={"main_speaker": True, "views": ":,", "duration_minutes": ":.1f", "search_score": ":.3f"},
        title=f"AI Relevance vs. Duration ({len(res)} Talks Matched)",
        labels={"duration_minutes": "Duration (Minutes)", "search_score": "Semantic Match Score", "dominant_sentiment": "Tone"},
        template="plotly_white",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=45, b=20), height=380)
    return _render_cards_html(res, score_col="search_score", reason_col="why_recommended"), fig


def run_semantic_map(seed_title: str, top_k: int):
    """Project seed talk + top recommendations + context talks into 2D LSA space using PCA."""
    df_all, content_model, _, _ = _get_assets()
    matches = df_all[df_all['title'].astype(str).str.lower() == str(seed_title).strip().lower()]
    if matches.empty:
        matches = df_all[df_all['title'].astype(str).str.lower().str.contains(str(seed_title).strip().lower(), na=False)]
    if matches.empty:
        seed_tid = 1001
    else:
        seed_tid = int(matches.iloc[0]['talk_id'])

    recs = content_model.recommend_by_talk_id(seed_tid, top_n=int(top_k))
    seed_idx = content_model.talk_id_to_idx[seed_tid]

    # Sample background catalog points + seed + neighbors for 2D semantic neighborhood map
    rng = np.random.default_rng(42)
    bg_indices = rng.choice(len(content_model.talk_ids), size=min(80, len(content_model.talk_ids)), replace=False)
    rec_indices = [content_model.talk_id_to_idx[int(tid)] for tid in recs['talk_id'].values]

    all_idx = [seed_idx] + rec_indices + [int(i) for i in bg_indices if i != seed_idx and i not in rec_indices]
    lsa_sub = content_model.lsa_embeddings[all_idx].astype(np.float32)
    coords = PCA(n_components=2, random_state=42).fit_transform(lsa_sub)

    plot_rows = []
    rec_scores = dict(zip(recs['talk_id'].astype(int), recs['similarity_score']))
    rec_reasons = dict(zip(recs['talk_id'].astype(int), recs['why_recommended']))

    for pos, idx in enumerate(all_idx):
        tid = int(content_model.talk_ids[idx])
        if pos == 0:
            role = "Seed Talk"
            sim = 1.0
        elif idx in rec_indices:
            role = "Recommended Neighbor"
            sim = float(rec_scores.get(tid, 0.5))
        else:
            role = "Catalog Context"
            sim = 0.25
        plot_rows.append({
            "x": float(coords[pos, 0]),
            "y": float(coords[pos, 1]),
            "title": str(content_model.titles[idx]),
            "speaker": str(content_model.speakers[idx]),
            "role": role,
            "similarity": sim,
            "reason": rec_reasons.get(tid, "Catalog context"),
        })

    plot_df = pd.DataFrame(plot_rows)
    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        color="role",
        size="similarity",
        hover_name="title",
        hover_data={"speaker": True, "similarity": ":.3f", "reason": True, "x": False, "y": False},
        color_discrete_map={"Seed Talk": "#e62b1e", "Recommended Neighbor": "#059669", "Catalog Context": "#cbd5e1"},
        title=f"2D LSA Semantic Neighborhood Around: {content_model.titles[seed_idx]}",
        template="plotly_white",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=45, b=20), height=440)
    return fig, _render_cards_html(recs.head(9), score_col="similarity_score", reason_col="why_recommended")


def run_live_sync_panel():
    """Sync live TED RSS talks and render interactive Catalog Growth Timeline (2006-2026)."""
    df_all, content_model, _, s_eng = _get_assets()
    updated_df, new_df = live_updater.sync_live_ted_talks(df_all, max_new_oembed=15)
    if not new_df.empty:
        _STATE['df'] = updated_df
        content_model.add_live_talks(new_df)
        s_eng.add_live_talks(new_df)
        csv_path = os.path.join(BASE_DIR, 'data', 'processed', 'ted_talks_cleaned.csv')
        updated_df.to_csv(csv_path, index=False)
        status_msg = f"Synced {len(new_df)} brand-new live TED talks! Catalog size: {len(updated_df):,} talks."
    else:
        status_msg = f"Catalog already up to date with latest TED RSS feed ({len(updated_df):,} total talks)."

    yearly = (
        updated_df[updated_df['film_year'].between(2006, 2026)]
        .groupby(['film_year', 'source'])
        .size()
        .reset_index(name='talks')
    )
    fig = px.bar(
        yearly,
        x="film_year",
        y="talks",
        color="source",
        title="TalkWise Catalog Coverage by Year & Source (2006–2026)",
        labels={"film_year": "Year", "talks": "Talks Count", "source": "Data Source"},
        template="plotly_white",
        color_discrete_map={"ted_archive": "#0f172a", "tedx_2025": "#e62b1e", "live_rss": "#059669"},
    )
    fig.update_layout(barmode="stack", margin=dict(l=20, r=20, t=45, b=20), height=390)

    newest_df = updated_df.sort_values(by="published_date", ascending=False).head(6)
    return status_msg, fig, _render_cards_html(newest_df.assign(search_score=0.95, why_recommended="Latest Live TED Release"))


def build_gradio_demo() -> gr.Blocks:
    """Construct the TalkWise Gradio AI Studio Blocks application."""
    df_all, _, _, _ = _get_assets()
    sample_titles = sorted(df_all['title'].dropna().astype(str).unique().tolist())
    default_seed = "Do schools kill creativity?" if "Do schools kill creativity?" in sample_titles else sample_titles[0]

    with gr.Blocks(title="TalkWise Gradio AI Studio", fill_width=True) as demo:
        gr.Markdown(
            "# 💡 TalkWise AI Studio & Live Analytics Lab\n"
            f"Powered by **7,886+ TED & TEDx Talks** · Dual TF-IDF + 256-dim LSA Embeddings · Real TED Watch-Next Graph · Live TED RSS Sync"
        )

        with gr.Tabs():
            with gr.Tab("🧠 Mood & Goal AI Finder"):
                prompt_in = gr.Textbox(
                    label="What are you looking for or how are you feeling?",
                    value="Give me a motivating talk about overcoming self doubt and creativity",
                    lines=2,
                )
                with gr.Row():
                    dur_in = gr.Slider(5, 45, value=20, step=1, label="Max Duration (min)", scale=2, min_width=220)
                    topic_in = gr.Dropdown(
                        choices=["All Topics", "Technology", "Science", "Design", "Business", "Culture", "Global Issues", "Health", "Innovation", "Education", "Psychology", "Art", "Environment", "Creativity"],
                        value="All Topics",
                        label="Topic Focus",
                        scale=2,
                        min_width=200,
                    )
                    topk_in = gr.Slider(3, 15, value=9, step=3, label="Results", scale=2, min_width=220)
                mood_btn = gr.Button("✨ Discover AI Recommendations", variant="primary")
                mood_plot = gr.Plot(label="Live Relevance vs. Duration Graph")
                mood_cards = gr.HTML()
                mood_btn.click(run_mood_recommender, [prompt_in, dur_in, topic_in, topk_in], [mood_cards, mood_plot])

            with gr.Tab("🕸️ 2D Semantic Neighborhood Map"):
                with gr.Row():
                    seed_dd = gr.Dropdown(choices=sample_titles[:1500], value=default_seed, label="Seed TED Talk", allow_custom_value=True, scale=3)
                    nbr_k = gr.Slider(5, 25, value=15, step=1, label="Neighbors", scale=1)
                map_btn = gr.Button("🔭 Generate 2D LSA Semantic Graph", variant="primary")
                map_plot = gr.Plot(label="Interactive 2D Semantic Space")
                map_cards = gr.HTML()
                map_btn.click(run_semantic_map, [seed_dd, nbr_k], [map_plot, map_cards])

            with gr.Tab("📡 Live TED RSS Sync & Catalog Growth"):
                sync_btn = gr.Button("🔄 Sync Live TED.com RSS Feed & Refresh Timeline", variant="primary")
                sync_status = gr.Textbox(label="Live Sync Status", interactive=False)
                sync_plot = gr.Plot(label="2006–2026 Catalog Growth Timeline")
                sync_cards = gr.HTML()
                sync_btn.click(run_live_sync_panel, outputs=[sync_status, sync_plot, sync_cards])

        # Populate initial tab visuals on load
        demo.load(run_mood_recommender, [prompt_in, dur_in, topic_in, topk_in], [mood_cards, mood_plot])

    return demo


if __name__ == "__main__":
    app_demo = build_gradio_demo()
    app_demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft(), css=GRADIO_CSS)
