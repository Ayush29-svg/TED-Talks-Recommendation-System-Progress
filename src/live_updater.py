"""
Live TED Talks & Extended Dataset Updater
Integrates:
1. mauropelucchi/tedx_dataset (update_2025: 7,967 talks, 14,194 real images, 49,218 tags, 37,725 related links)
2. Live official TED Talks RSS Feed (https://www.ted.com/talks/rss) for brand-new up-to-date talks through current date.
Author: Ayush Gupta
"""
import os
import re
import io
import json
import html
import logging
import email.utils
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
TEDX_2025_DIR = os.path.join(RAW_DIR, "tedx_2025")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

TEDX_2025_BASE_URL = "https://raw.githubusercontent.com/mauropelucchi/tedx_dataset/master/update_2025"
TED_RSS_URLS = [
    "https://www.ted.com/talks/rss",
    "https://pa.tedcdn.com/feeds/talks.rss",
    "https://feeds.feedburner.com/tedtalks_video",
]
TED_OEMBED_URL = "https://www.ted.com/services/v1/oembed.json"

TEDX_FILES = [
    "final_list.csv",
    "details.csv",
    "images.csv",
    "tags.csv",
    "related_videos.csv",
]


def _strip_html(raw_text: str) -> str:
    """Clean HTML markup and entities from RSS descriptions."""
    if not isinstance(raw_text, str):
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_key(title: str, speaker: str = "") -> str:
    """Normalize talk title (+ optional speaker) for reliable cross-source deduplication."""
    t = re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()
    s = re.sub(r"[^a-z0-9]+", " ", str(speaker or "").lower()).strip()
    return f"{t}::{s}" if s else t


def _extract_slug(url: str) -> str:
    """Extract canonical TED talk slug from URL."""
    if not isinstance(url, str) or not url.strip():
        return ""
    parsed = urllib.parse.urlparse(url.strip())
    path = parsed.path.rstrip("/")
    if not path:
        return ""
    slug = path.split("/")[-1].strip().lower()
    return slug


def _parse_duration_str(dur_str: str) -> int:
    """Parse iTunes duration string (e.g., '15:35', '1:02:10', or '780') to seconds."""
    if not dur_str:
        return 900
    s = str(dur_str).strip()
    if s.isdigit():
        return max(60, int(s))
    parts = [p for p in s.split(":") if p.isdigit()]
    if len(parts) == 2:
        return max(60, int(parts[0]) * 60 + int(parts[1]))
    if len(parts) == 3:
        return max(60, int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
    return 900


def download_tedx_2025_dataset(force: bool = False) -> Dict[str, str]:
    """Download mauropelucchi/tedx_dataset update_2025 CSV files locally if missing."""
    os.makedirs(TEDX_2025_DIR, exist_ok=True)
    paths: Dict[str, str] = {}
    for fname in TEDX_FILES:
        out_path = os.path.join(TEDX_2025_DIR, fname)
        paths[fname] = out_path
        if os.path.exists(out_path) and os.path.getsize(out_path) > 1000 and not force:
            continue
        url = f"{TEDX_2025_BASE_URL}/{fname}"
        logging.info(f"Downloading {url} -> {out_path} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "TalkWise-Updater/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
        with open(out_path, "wb") as f:
            f.write(data)
        logging.info(f"Saved {fname} ({len(data):,} bytes)")
    return paths


def fetch_ted_oembed(url: str, timeout: int = 8) -> Dict[str, str]:
    """Resolve short TED links (go.ted.com) and fetch official TED oEmbed metadata + thumbnail."""
    if not url:
        return {}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl().split("?")[0]
        oe_req = urllib.request.Request(
            f"{TED_OEMBED_URL}?url={urllib.parse.quote(final_url, safe=':/')}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(oe_req, timeout=timeout) as r2:
            data = json.loads(r2.read().decode("utf-8"))
            return {
                "url": data.get("url", final_url),
                "thumbnail_url": data.get("thumbnail_url", ""),
                "description": data.get("description", ""),
                "author_name": data.get("author_name", ""),
            }
    except Exception:
        return {}


def fetch_live_ted_rss(
    max_items: Optional[int] = None,
    enrich_newest_oembed: int = 25,
) -> pd.DataFrame:
    """
    Fetch live up-to-date TED Talks from the official TED RSS feed.
    Resolves oEmbed thumbnails and direct ted.com URLs for the newest releases.
    """
    xml_bytes = None
    used_url = ""
    for feed_url in TED_RSS_URLS:
        try:
            req = urllib.request.Request(feed_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                xml_bytes = resp.read()
                used_url = feed_url
                break
        except Exception as exc:
            logging.warning(f"RSS fetch failed for {feed_url}: {exc}")

    if not xml_bytes:
        return pd.DataFrame()

    root = ET.fromstring(xml_bytes)
    items = root.findall("./channel/item")
    if max_items:
        items = items[:max_items]

    itunes_ns = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"
    records: List[Dict[str, object]] = []

    for item in items:
        raw_title = (item.findtext("title") or "").strip()
        if "|" in raw_title:
            title_part, speaker_part = [p.strip() for p in raw_title.split("|", 1)]
        elif ":" in raw_title and len(raw_title.split(":", 1)[0].split()) <= 3:
            speaker_part, title_part = [p.strip() for p in raw_title.split(":", 1)]
        else:
            title_part, speaker_part = raw_title, "TED Speaker"

        if not title_part:
            continue

        pub_raw = (item.findtext("pubDate") or "").strip()
        try:
            pub_dt = email.utils.parsedate_to_datetime(pub_raw)
            pub_ts = int(pub_dt.timestamp())
        except Exception:
            pub_ts = int(datetime.utcnow().timestamp())

        dur_str = item.findtext(f"{itunes_ns}duration") or ""
        dur_sec = _parse_duration_str(dur_str)
        link = (item.findtext("link") or "").strip()
        raw_desc = item.findtext("description") or item.findtext(f"{itunes_ns}summary") or ""
        desc = _strip_html(raw_desc) or f"{title_part} by {speaker_part}."

        img_el = item.find(f"{itunes_ns}image")
        rss_img = img_el.attrib.get("href", "") if img_el is not None else ""
        # Show-cover PNG is generic; prefer empty unless replaced by oEmbed talk thumbnail
        if "show-cover" in rss_img:
            rss_img = ""

        records.append({
            "title": title_part,
            "main_speaker": speaker_part or "TED Speaker",
            "speaker_occupation": "TED Speaker",
            "description": desc,
            "duration": dur_sec,
            "event": "TED Talks",
            "film_date": pub_ts,
            "published_date": pub_ts,
            "url": link,
            "thumbnail_url": rss_img,
            "tags": "['ted', 'ideas', 'live']",
            "views": 150000,
            "comments": 25,
            "languages": 1,
            "source": f"ted_rss ({used_url})",
        })

    df_rss = pd.DataFrame(records)
    if df_rss.empty:
        return df_rss

    # Enrich the newest N talks with direct TED.com URLs and high-res talk thumbnails via oEmbed
    if enrich_newest_oembed > 0:
        n_enrich = min(enrich_newest_oembed, len(df_rss))
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {
                pool.submit(fetch_ted_oembed, df_rss.loc[idx, "url"]): idx
                for idx in range(n_enrich)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                info = fut.result()
                if info:
                    if info.get("url"):
                        df_rss.at[idx, "url"] = info["url"]
                    if info.get("thumbnail_url"):
                        df_rss.at[idx, "thumbnail_url"] = info["thumbnail_url"]
                    if info.get("description") and len(info["description"]) > len(str(df_rss.at[idx, "description"])):
                        df_rss.at[idx, "description"] = info["description"]

    return df_rss


def load_tedx_2025_catalog() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and join mauropelucchi/tedx_dataset update_2025 tables into standardized talk schema,
    returning (talks_df, related_edges_df).
    """
    paths = download_tedx_2025_dataset(force=False)
    df_list = pd.read_csv(paths["final_list.csv"])
    df_det = pd.read_csv(paths["details.csv"])
    df_imgs = pd.read_csv(paths["images.csv"])
    df_tags = pd.read_csv(paths["tags.csv"])
    df_rel = pd.read_csv(paths["related_videos.csv"])

    # Aggregate tags per talk id
    tags_grouped = (
        df_tags.dropna(subset=["tag"])
        .groupby("id")["tag"]
        .apply(lambda s: list(dict.fromkeys([str(x).strip().lower() for x in s if str(x).strip()])))
        .to_dict()
    )

    # First thumbnail per talk id (prefer 16x9 or first entry)
    df_imgs_clean = df_imgs.dropna(subset=["url"]).drop_duplicates(subset=["id"], keep="first")
    img_map = dict(zip(df_imgs_clean["id"], df_imgs_clean["url"]))

    # Popularity estimate from related_videos viewedCount where available
    rel_views = (
        df_rel.dropna(subset=["related_id", "viewedCount"])
        .groupby("related_id")["viewedCount"]
        .max()
        .to_dict()
    )

    # Merge final_list with details on id (keeping all talks with valid title & url)
    merged = pd.merge(df_list, df_det, on="id", how="left", suffixes=("", "_det"))

    rows = []
    for _, r in merged.iterrows():
        tid_ext = r.get("id")
        raw_title = str(r.get("title") or "").strip()
        if not raw_title or raw_title == "nan":
            continue
        title_clean = raw_title.split("|")[0].strip() if "|" in raw_title else raw_title

        speaker = str(r.get("presenterDisplayName") or r.get("speakers") or "TED Speaker").strip()
        if speaker == "nan" or not speaker:
            speaker = "TED Speaker"

        desc = str(r.get("description") or r.get("socialDescription") or "").strip()
        if desc == "nan" or not desc:
            desc = f"{title_clean} presented by {speaker}."

        dur_raw = r.get("duration")
        duration_sec = int(dur_raw) if pd.notna(dur_raw) and float(dur_raw) > 0 else 720

        pub_str = r.get("publishedAt")
        pub_ts = 1609459200  # 2021 fallback
        if pd.notna(pub_str) and str(pub_str).strip():
            try:
                dt = pd.to_datetime(pub_str, utc=True)
                pub_ts = int(dt.timestamp())
            except Exception:
                pass

        tag_list = tags_grouped.get(tid_ext, ["ted", "ideas"])
        internal_id = r.get("interalId")
        views_est = int(rel_views.get(internal_id, 250000)) if pd.notna(internal_id) else 250000

        rows.append({
            "tedx_id": int(tid_ext) if pd.notna(tid_ext) else None,
            "tedx_internal_id": int(internal_id) if pd.notna(internal_id) else None,
            "slug": str(r.get("slug") or "").strip().lower(),
            "title": title_clean,
            "main_speaker": speaker,
            "speaker_occupation": "TED / TEDx Speaker",
            "description": desc,
            "duration": duration_sec,
            "event": "TED / TEDx",
            "film_date": pub_ts,
            "published_date": pub_ts,
            "url": str(r.get("url") or "").strip(),
            "thumbnail_url": str(img_map.get(tid_ext, "")),
            "tags": repr(tag_list),
            "views": max(1000, views_est),
            "comments": max(10, int(views_est / 15000)),
            "languages": 1,
            "source": "tedx_2025",
        })

    talks_df = pd.DataFrame(rows)
    return talks_df, df_rel


def infer_sentiment_and_tags(title: str, description: str, tags_str: str = "") -> Tuple[str, str]:
    """Infer dominant community sentiment and clean topic tags for newly fetched live talks."""
    text = f"{title} {description} {tags_str}".lower()
    if any(k in text for k in ["laugh", "comedy", "humor", "funny", "joke", "satire"]):
        sentiment = "Funny"
    elif any(k in text for k in ["quantum", "universe", "brain", "neuro", "biology", "cosmos", "space", "genetics"]):
        sentiment = "Fascinating"
    elif any(k in text for k in ["justice", "rights", "war", "refugee", "courage", "prison", "racism", "abuse"]):
        sentiment = "Courageous"
    elif any(k in text for k in ["climate", "policy", "economy", "democracy", "government", "energy", "inequality"]):
        sentiment = "Persuasive"
    elif any(k in text for k in ["data", "statistics", "research", "history", "study", "analysis", "report"]):
        sentiment = "Informative"
    else:
        sentiment = "Inspiring"

    topic_map = {
        "technology": ["ai", "artificial intelligence", "tech", "software", "robot", "digital", "algorithm", "cyber"],
        "science": ["science", "physics", "biology", "chemistry", "quantum", "planet", "dna", "research"],
        "design": ["design", "architecture", "ux", "craft", "visual", "product"],
        "business": ["business", "startup", "company", "market", "economy", "work", "leadership", "career"],
        "culture": ["culture", "music", "story", "language", "film", "tradition", "community"],
        "global issues": ["climate", "global", "poverty", "war", "policy", "energy", "democracy", "world"],
        "health": ["health", "medicine", "doctor", "disease", "therapy", "mental", "sleep", "cancer"],
        "innovation": ["innovation", "future", "invention", "breakthrough", "startup"],
        "education": ["education", "school", "teach", "student", "learn", "university"],
        "psychology": ["psychology", "mind", "brain", "emotion", "habit", "stress", "anxiety", "happiness"],
        "art": ["art", "paint", "dance", "poetry", "sculpt", "museum"],
        "environment": ["environment", "climate", "nature", "ocean", "forest", "carbon", "solar", "clean energy"],
        "creativity": ["creativity", "creative", "imagination", "original", "spark"],
    }
    matched_tags = ["ted", "ideas"]
    for topic, kws in topic_map.items():
        if any(kw in text for kw in kws):
            matched_tags.append(topic.replace(" ", ""))
    return sentiment, " ".join(dict.fromkeys(matched_tags))


def sync_live_ted_talks(df_existing: pd.DataFrame, max_new_oembed: int = 20) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch live TED Talks RSS and merge any brand-new talks not already present in df_existing.
    Returns (updated_df, newly_added_df).
    """
    rss_df = fetch_live_ted_rss(enrich_newest_oembed=max_new_oembed)
    if rss_df.empty:
        return df_existing, pd.DataFrame()

    existing_titles = set(df_existing["title"].fillna("").str.strip().str.lower())
    existing_slugs = set(df_existing["url"].fillna("").apply(_extract_slug)) - {""}

    next_id = int(df_existing["talk_id"].max()) + 1 if not df_existing.empty else 1001
    new_records = []

    for _, r in rss_df.iterrows():
        t_clean = str(r["title"]).strip()
        slug = _extract_slug(str(r.get("url", "")))
        if t_clean.lower() in existing_titles or (slug and slug in existing_slugs):
            continue

        existing_titles.add(t_clean.lower())
        if slug:
            existing_slugs.add(slug)

        sentiment, tags_str = infer_sentiment_and_tags(t_clean, str(r.get("description", "")))
        pub_ts = int(r.get("published_date", int(datetime.now(timezone.utc).timestamp())))
        pub_dt = pd.to_datetime(pub_ts, unit="s", errors="coerce")
        dur_min = round(float(r.get("duration", 900)) / 60.0, 2)
        desc = str(r.get("description", "")).strip()
        speaker = str(r.get("main_speaker", "TED Speaker")).strip()
        soup = f"{t_clean.lower()} {speaker.lower()} {tags_str} {desc.lower()}"

        new_records.append({
            "talk_id": next_id,
            "comments": int(r.get("comments", 25)),
            "description": desc,
            "duration": int(r.get("duration", 900)),
            "event": "TED Talks (Live)",
            "film_date": pub_ts,
            "languages": 1,
            "main_speaker": speaker,
            "name": f"{speaker}: {t_clean}",
            "num_speaker": 1,
            "published_date": pub_ts,
            "ratings": "[]",
            "related_talks": "[]",
            "speaker_occupation": "TED Speaker",
            "tags": repr(tags_str.split()),
            "title": t_clean,
            "url": str(r.get("url", "")),
            "thumbnail_url": str(r.get("thumbnail_url", "")),
            "views": int(r.get("views", 150000)),
            "transcript": f"{t_clean}. {desc}",
            "has_transcript": False,
            "tags_list": tags_str.split(),
            "ratings_list": [],
            "total_rating_votes": 100,
            "dominant_sentiment": sentiment,
            "film_datetime": str(pub_dt),
            "published_datetime": str(pub_dt),
            "film_year": int(pub_dt.year) if pd.notna(pub_dt) else 2026,
            "published_year": int(pub_dt.year) if pd.notna(pub_dt) else 2026,
            "published_month": int(pub_dt.month) if pd.notna(pub_dt) else 12,
            "duration_minutes": dur_min,
            "transcript_word_count": len(desc.split()),
            "transcript_char_count": len(desc),
            "description_word_count": len(desc.split()),
            "tag_count": len(tags_str.split()),
            "words_per_minute": round(len(desc.split()) / max(dur_min, 0.1), 1),
            "views_per_comment": 6000.0,
            "cleaned_title": re.sub(r"[^a-z0-9\s]", " ", t_clean.lower()).strip(),
            "cleaned_description": re.sub(r"[^a-z0-9\s]", " ", desc.lower()).strip(),
            "cleaned_transcript": re.sub(r"[^a-z0-9\s]", " ", desc.lower()).strip(),
            "tags_string": tags_str,
            "clean_speaker": re.sub(r"[^a-zA-Z0-9\s]", "", speaker).strip(),
            "content_soup": re.sub(r"[^a-z0-9\s]", " ", soup).strip(),
            "speaker_id": 90000 + next_id,
            "source": "live_rss",
        })
        next_id += 1

    if not new_records:
        return df_existing, pd.DataFrame()

    df_new = pd.DataFrame(new_records)
    # Align columns cleanly
    for col in df_existing.columns:
        if col not in df_new.columns:
            df_new[col] = ""
    df_new = df_new[df_existing.columns]
    updated = pd.concat([df_existing, df_new], ignore_index=True)
    return updated, df_new


if __name__ == "__main__":
    tx_df, rel_df = load_tedx_2025_catalog()
    rss_df = fetch_live_ted_rss(enrich_newest_oembed=10)
    print(f"tedx_2025 catalog rows: {len(tx_df):,}, related edges: {len(rel_df):,}")
    print(f"live TED RSS rows: {len(rss_df):,}, newest: {rss_df.iloc[0]['title']} ({rss_df.iloc[0]['url']})")
