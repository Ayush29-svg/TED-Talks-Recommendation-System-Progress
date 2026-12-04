"""
Module 2: Data Preprocessing
Merges primary TED archive, mauropelucchi/tedx_dataset (update_2025), and live TED RSS feed;
cleans metadata and transcripts, resolves official thumbnails and related-video graphs,
engineers text features, and generates interaction matrices for recommendation models.
"""
import os
import re
import ast
import json
import logging
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

try:
    from live_updater import (
        load_tedx_2025_catalog,
        fetch_live_ted_rss,
        infer_sentiment_and_tags,
        _extract_slug,
    )
except ImportError:
    from src.live_updater import (
        load_tedx_2025_catalog,
        fetch_live_ted_rss,
        infer_sentiment_and_tags,
        _extract_slug,
    )


def sanitize_encoding(text: str) -> str:
    """Fix common Windows-1252 / Latin-1 mojibake characters cleanly."""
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


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Clean text by removing laughter/applause cues, URLs, punctuation, and extra whitespace."""
    if not isinstance(text, str) or not text.strip():
        return ""

    # Strip transcript stage cues like (Laughter), (Applause), [Music]
    text = re.sub(r'\([A-Za-z\s]+\)', ' ', text)
    text = re.sub(r'\[[A-Za-z\s]+\]', ' ', text)

    # Remove web links
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Lowercase
    text = text.lower()

    # Strip punctuation and symbols, keep alphanumeric words
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    tokens = text.split()
    if remove_stopwords:
        tokens = [w for w in tokens if w not in ENGLISH_STOP_WORDS and len(w) > 2]

    return " ".join(tokens)


def parse_literal(val, default):
    """Safely parse string representations of lists or dicts."""
    try:
        if isinstance(val, (list, dict)):
            return val
        if pd.isna(val) or val == "":
            return default
        return ast.literal_eval(str(val))
    except Exception:
        return default


def parse_ratings(ratings_list):
    """Extract total votes, primary sentiment, and voting breakdown across all 14 categories."""
    if not isinstance(ratings_list, list) or len(ratings_list) == 0:
        return 0, 'Inspiring', {}

    total_votes = sum(item.get('count', 0) for item in ratings_list if isinstance(item, dict))
    sorted_items = sorted(ratings_list, key=lambda x: x.get('count', 0), reverse=True)
    top_sentiment = sorted_items[0].get('name', 'Inspiring') if sorted_items else 'Inspiring'

    breakdown = {item.get('name'): item.get('count', 0) for item in ratings_list if isinstance(item, dict)}
    return total_votes, top_sentiment, breakdown


def build_user_interaction_matrix(df_talks: pd.DataFrame, num_users: int = 500) -> pd.DataFrame:
    """
    Generate realistic user-item viewing and rating interactions across diverse topic interests.
    Covers the full expanded catalog cleanly for collaborative filtering.
    """
    np.random.seed(42)
    logging.info(f"Building interaction matrix for {num_users} users across {len(df_talks)} talks...")

    interest_groups = {
        'tech_enthusiast': ['technology', 'computers', 'ai', 'future', 'robots', 'internet', 'innovation'],
        'science_buff': ['science', 'biology', 'physics', 'space', 'environment', 'genetics', 'evolution'],
        'arts_and_humanities': ['culture', 'art', 'music', 'humanity', 'history', 'society', 'storytelling'],
        'global_issues': ['global', 'climate', 'activism', 'peace', 'politics', 'inequality', 'women'],
        'business_and_economy': ['business', 'leadership', 'economics', 'entrepreneur', 'marketing', 'work'],
        'mind_and_health': ['health', 'psychology', 'brain', 'mental', 'medicine', 'happiness', 'mind']
    }

    all_talks = df_talks[['talk_id', 'tags_list', 'views', 'duration_minutes']].copy()
    talk_ids = all_talks['talk_id'].values
    tags_map = dict(zip(all_talks['talk_id'], all_talks['tags_list']))
    group_names = list(interest_groups.keys())

    # Precompute weights vector per group for speed across 8,000+ talks
    group_probs = {}
    for group in group_names:
        fav_tags = set(interest_groups[group])
        weights = all_talks['tags_list'].apply(
            lambda tags: 1.0 + 4.0 * len(set(tags).intersection(fav_tags))
        ).values
        group_probs[group] = weights / weights.sum()

    records = []
    for i in range(1, num_users + 1):
        user_id = f"U{i:04d}"
        group = group_names[i % len(group_names)]
        fav_tags = set(interest_groups[group])
        views_count = np.random.randint(25, 65)

        watched_talks = np.random.choice(
            talk_ids,
            size=min(views_count, len(talk_ids)),
            replace=False,
            p=group_probs[group],
        )

        for tid in watched_talks:
            talk_tags = set(tags_map.get(tid, []))
            overlap = len(talk_tags.intersection(fav_tags))
            base_score = 3.2 + (0.5 * min(overlap, 3)) + np.random.normal(0, 0.55)
            rating = int(np.clip(round(base_score), 1, 5))
            watch_ratio = float(np.clip(np.random.normal(0.75 + (0.05 * rating), 0.14), 0.20, 1.0))

            records.append({
                'user_id': user_id,
                'talk_id': int(tid),
                'rating': rating,
                'watch_ratio': round(watch_ratio, 2),
                'interest_profile': group,
            })

    interaction_df = pd.DataFrame(records)
    logging.info(f"Created {len(interaction_df):,} user interaction records across {interaction_df['talk_id'].nunique()} talks.")
    return interaction_df


def run_preprocessing_pipeline():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    raw_main_path = os.path.join(RAW_DIR, 'ted_main.csv')
    raw_trans_path = os.path.join(RAW_DIR, 'transcripts.csv')

    logging.info("Loading primary raw datasets...")
    df_main = pd.read_csv(raw_main_path, encoding='latin1')
    df_trans = pd.read_csv(raw_trans_path, encoding_errors='replace')
    logging.info(f"Loaded {len(df_main)} primary talks and {len(df_trans)} transcripts.")

    # 1. Base 2,628 talks keeping talk_id 1001..3628 intact
    df_base = pd.merge(df_main, df_trans, on='url', how='left')
    df_base.insert(0, 'talk_id', range(1001, 1001 + len(df_base)))
    df_base['has_transcript'] = df_base['transcript'].notnull()
    df_base['transcript'] = df_base['transcript'].fillna(df_base['title'].astype(str) + ". " + df_base['description'].astype(str))
    df_base['speaker_occupation'] = df_base['speaker_occupation'].fillna('Unknown')
    df_base['thumbnail_url'] = ''
    df_base['source'] = 'ted_archive'
    df_base['tedx_internal_id'] = np.nan

    # 2. Load mauropelucchi/tedx_dataset (update_2025)
    df_tedx, df_rel = load_tedx_2025_catalog()
    logging.info(f"Loaded tedx_2025 extended dataset: {len(df_tedx):,} talks, {len(df_rel):,} related edges.")

    # Build lookup to enrich base talks with official TED thumbnails + internal IDs
    tedx_by_slug = {}
    tedx_by_title = {}
    for _, row in df_tedx.iterrows():
        s = str(row.get('slug') or '').strip().lower()
        t = str(row.get('title') or '').strip().lower()
        if s and s not in tedx_by_slug:
            tedx_by_slug[s] = row
        if t and t not in tedx_by_title:
            tedx_by_title[t] = row

    for idx, row in df_base.iterrows():
        slug = _extract_slug(str(row.get('url', '')))
        t_low = str(row.get('title', '')).strip().lower()
        match = tedx_by_slug.get(slug)
        if match is None:
            match = tedx_by_title.get(t_low)
        if match is not None:
            if pd.notna(match.get('thumbnail_url')) and str(match.get('thumbnail_url')).strip():
                df_base.at[idx, 'thumbnail_url'] = str(match['thumbnail_url']).strip()
            if pd.notna(match.get('tedx_internal_id')):
                df_base.at[idx, 'tedx_internal_id'] = match['tedx_internal_id']

    # Deduplicate and append new talks from tedx_2025
    seen_titles = set(df_base['title'].astype(str).str.strip().str.lower())
    seen_slugs = set(df_base['url'].astype(str).apply(_extract_slug)) - {''}

    next_talk_id = int(df_base['talk_id'].max()) + 1
    extra_rows = []

    def append_external_rows(ext_df: pd.DataFrame, source_label: str):
        nonlocal next_talk_id
        added = 0
        for _, r in ext_df.iterrows():
            t_val = str(r.get('title') or '').strip()
            if not t_val or t_val == 'nan':
                continue
            t_low = t_val.lower()
            url_val = str(r.get('url') or '').strip()
            slug = _extract_slug(url_val)
            if t_low in seen_titles or (slug and slug in seen_slugs):
                continue

            seen_titles.add(t_low)
            if slug:
                seen_slugs.add(slug)

            desc_val = str(r.get('description') or f"{t_val}").strip()
            extra_rows.append({
                'talk_id': next_talk_id,
                'comments': int(r.get('comments', 25)) if pd.notna(r.get('comments')) else 25,
                'description': desc_val,
                'duration': int(r.get('duration', 720)) if pd.notna(r.get('duration')) else 720,
                'event': str(r.get('event') or 'TED / TEDx'),
                'film_date': int(r.get('film_date', 1609459200)),
                'languages': int(r.get('languages', 1)) if pd.notna(r.get('languages')) else 1,
                'main_speaker': str(r.get('main_speaker') or 'TED Speaker'),
                'name': f"{r.get('main_speaker', 'TED Speaker')}: {t_val}",
                'num_speaker': 1,
                'published_date': int(r.get('published_date', 1609459200)),
                'ratings': '[]',
                'related_talks': '[]',
                'speaker_occupation': str(r.get('speaker_occupation') or 'TED Speaker'),
                'tags': str(r.get('tags') or "['ted', 'ideas']"),
                'title': t_val,
                'url': url_val,
                'views': int(r.get('views', 200000)) if pd.notna(r.get('views')) else 200000,
                'transcript': f"{t_val}. {desc_val}",
                'has_transcript': False,
                'thumbnail_url': str(r.get('thumbnail_url') or ''),
                'source': source_label,
                'tedx_internal_id': r.get('tedx_internal_id', np.nan),
            })
            next_talk_id += 1
            added += 1
        return added

    added_tedx = append_external_rows(df_tedx, 'tedx_2025')
    logging.info(f"Appended {added_tedx:,} unique talks from tedx_2025.")

    # 3. Load cached or live TED RSS feed for brand-new 2025–2026 talks
    rss_cache_path = os.path.join(RAW_DIR, 'ted_rss_live.csv')
    if os.path.exists(rss_cache_path):
        df_rss = pd.read_csv(rss_cache_path)
    else:
        df_rss = fetch_live_ted_rss(enrich_newest_oembed=30)
        if not df_rss.empty:
            df_rss.to_csv(rss_cache_path, index=False)

    added_rss = 0
    if not df_rss.empty:
        added_rss = append_external_rows(df_rss, 'live_rss')
        logging.info(f"Appended {added_rss:,} live up-to-date talks from TED RSS.")

    df = pd.concat([df_base, pd.DataFrame(extra_rows)], ignore_index=True)
    logging.info(f"Merged catalog total: {len(df):,} unique TED / TEDx talks.")

    # Clean mojibake in display fields
    for col in ['title', 'main_speaker', 'speaker_occupation', 'description', 'event']:
        df[col] = df[col].fillna('').astype(str).apply(sanitize_encoding)

    # Parse tags and ratings
    logging.info("Parsing tags and community ratings...")
    df['tags_list'] = df['tags'].apply(lambda x: parse_literal(x, []))
    df['ratings_list'] = df['ratings'].apply(lambda x: parse_literal(x, []))

    rating_data = df['ratings_list'].apply(parse_ratings)
    total_votes_list = []
    sentiments_list = []
    ratings_breakdowns = []
    for (votes, top_sent, breakdown), (_, r) in zip(rating_data, df.iterrows()):
        if votes == 0:
            inferred_sent, _ = infer_sentiment_and_tags(r['title'], r['description'], " ".join(r['tags_list']))
            top_sent = inferred_sent
            votes = 100
        total_votes_list.append(votes)
        sentiments_list.append(top_sent)
        ratings_breakdowns.append(breakdown)

    df['total_rating_votes'] = total_votes_list
    df['dominant_sentiment'] = sentiments_list

    # Export talk-ratings matrix (for talks with rich ratings)
    ratings_matrix = pd.DataFrame(ratings_breakdowns).fillna(0)
    ratings_matrix.insert(0, 'talk_id', df['talk_id'])
    ratings_matrix.insert(1, 'title', df['title'])
    ratings_matrix.to_csv(os.path.join(PROCESSED_DIR, 'talk_ratings_matrix.csv'), index=False)

    # Date features
    df['film_datetime'] = pd.to_datetime(df['film_date'], unit='s', errors='coerce')
    df['published_datetime'] = pd.to_datetime(df['published_date'], unit='s', errors='coerce')
    df['film_year'] = df['film_datetime'].dt.year.fillna(2020).astype(int)
    df['published_year'] = df['published_datetime'].dt.year.fillna(2020).astype(int)
    df['published_month'] = df['published_datetime'].dt.month.fillna(1).astype(int)

    # Content metrics
    logging.info("Calculating content metrics...")
    df['duration_minutes'] = np.maximum((pd.to_numeric(df['duration'], errors='coerce').fillna(720) / 60.0).round(2), 0.5)
    df['transcript_word_count'] = df['transcript'].apply(lambda x: len(str(x).split()))
    df['transcript_char_count'] = df['transcript'].apply(lambda x: len(str(x)))
    df['description_word_count'] = df['description'].apply(lambda x: len(str(x).split()))
    df['tag_count'] = df['tags_list'].apply(lambda x: len(x) if isinstance(x, list) else 0)
    df['words_per_minute'] = (df['transcript_word_count'] / np.maximum(df['duration_minutes'], 0.1)).round(1)
    df['views'] = np.maximum(pd.to_numeric(df['views'], errors='coerce').fillna(100000).astype(int), 1)
    df['views_per_comment'] = (df['views'] / np.maximum(pd.to_numeric(df['comments'], errors='coerce').fillna(1), 1)).round(1)

    # Clean text columns
    logging.info("Normalizing text fields and building content soup...")
    df['cleaned_title'] = df['title'].apply(lambda x: clean_text(x, remove_stopwords=False))
    df['cleaned_description'] = df['description'].apply(lambda x: clean_text(x, remove_stopwords=True))
    df['cleaned_transcript'] = df['transcript'].apply(lambda x: clean_text(str(x)[:6000], remove_stopwords=True))
    df['tags_string'] = df['tags_list'].apply(
        lambda x: " ".join([re.sub(r'[^a-z0-9]', '', str(t).lower()) for t in x]) if isinstance(x, list) else ""
    )
    df['clean_speaker'] = df['main_speaker'].apply(lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', str(x)).strip())

    # Combined content soup for recommendation modeling
    df['content_soup'] = (
        df['cleaned_title'] + " " +
        df['clean_speaker'] + " " +
        df['speaker_occupation'].apply(lambda x: clean_text(str(x), remove_stopwords=True)) + " " +
        df['tags_string'] + " " +
        df['cleaned_description']
    )

    # Keep stored transcript excerpt compact (~1500 chars) so cleaned CSV remains < 25 MB across 8,000+ talks
    df['transcript'] = df['transcript'].astype(str).str.slice(0, 1500)
    df['cleaned_transcript'] = df['cleaned_transcript'].astype(str).str.slice(0, 1500)

    df['speaker_id'] = pd.factorize(df['main_speaker'])[0] + 1

    # Build TED Related Videos Graph (ground-truth edges from tedx_2025/related_videos.csv)
    logging.info("Constructing real TED related-videos ground-truth graph...")
    slug_to_tid = {_extract_slug(str(u)): int(tid) for tid, u in zip(df['talk_id'], df['url']) if _extract_slug(str(u))}
    internal_to_tid = {
        int(iid): int(tid)
        for tid, iid in zip(df['talk_id'], df['tedx_internal_id'])
        if pd.notna(iid)
    }
    related_graph = {}
    for _, erow in df_rel.iterrows():
        src_iid = erow.get('internalId')
        dst_iid = erow.get('related_id')
        dst_slug = str(erow.get('slug') or '').strip().lower()
        src_tid = internal_to_tid.get(int(src_iid)) if pd.notna(src_iid) else None
        dst_tid = internal_to_tid.get(int(dst_iid)) if pd.notna(dst_iid) else None
        if dst_tid is None and dst_slug:
            dst_tid = slug_to_tid.get(dst_slug)
        if src_tid and dst_tid and src_tid != dst_tid:
            lst = related_graph.setdefault(str(src_tid), [])
            if dst_tid not in lst:
                lst.append(dst_tid)

    graph_path = os.path.join(PROCESSED_DIR, 'ted_related_graph.json')
    with open(graph_path, 'w', encoding='utf-8') as gf:
        json.dump(related_graph, gf)
    logging.info(f"Saved related-videos graph ({len(related_graph):,} seed talks) to {graph_path}")

    # Build user interaction dataset
    interactions_df = build_user_interaction_matrix(df, num_users=500)
    interactions_df.to_csv(os.path.join(PROCESSED_DIR, 'user_item_interactions.csv'), index=False)

    # Save summary stats
    summary_stats = {
        'total_talks': int(len(df)),
        'total_features': int(df.shape[1]),
        'talks_with_verbatim_transcripts': int(df['has_transcript'].sum()),
        'talks_with_imputed_transcripts': int((~df['has_transcript']).sum()),
        'talks_with_official_thumbnails': int((df['thumbnail_url'].astype(str).str.len() > 10).sum()),
        'related_graph_seed_talks': int(len(related_graph)),
        'unique_speakers': int(df['main_speaker'].nunique()),
        'unique_occupations': int(df['speaker_occupation'].nunique()),
        'total_tags_catalogued': int(len(set([t for sublist in df['tags_list'] for t in sublist]))),
        'duration_minutes_mean': float(df['duration_minutes'].mean()),
        'duration_minutes_median': float(df['duration_minutes'].median()),
        'duration_minutes_min': float(df['duration_minutes'].min()),
        'duration_minutes_max': float(df['duration_minutes'].max()),
        'views_mean': float(df['views'].mean()),
        'views_median': float(df['views'].median()),
        'views_min': int(df['views'].min()),
        'views_max': int(df['views'].max()),
        'transcript_words_mean': float(df['transcript_word_count'].mean()),
        'transcript_words_median': float(df['transcript_word_count'].median()),
        'tags_per_talk_mean': float(df['tag_count'].mean()),
        'collaborative_users_count': int(interactions_df['user_id'].nunique()),
        'collaborative_interactions_count': int(len(interactions_df)),
        'collaborative_interaction_sparsity_pct': float((1 - (len(interactions_df) / (interactions_df['user_id'].nunique() * len(df)))) * 100),
        'missing_values_after_cleaning': {k: int(v) for k, v in df.isnull().sum().items() if v > 0 and k != 'tedx_internal_id'}
    }

    with open(os.path.join(PROCESSED_DIR, 'data_summary_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, indent=4)

    output_csv = os.path.join(PROCESSED_DIR, 'ted_talks_cleaned.csv')
    df.to_csv(output_csv, index=False)
    logging.info(f"Preprocessing completed. {len(df):,} talks saved to {output_csv} ({os.path.getsize(output_csv):,} bytes)")

    return df, summary_stats


if __name__ == '__main__':
    run_preprocessing_pipeline()
