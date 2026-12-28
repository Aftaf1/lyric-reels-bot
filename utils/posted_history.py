"""Persistent Instagram publish deduplication (`data/posted_history.json`)."""

from __future__ import annotations

from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

DEFAULT_POSTED_HISTORY_PATH = Path("data/posted_history.json")

_NOISE_SUFFIX_RE = re.compile(
    r"\s*[\(\[]\s*(?:official\s*(?:music\s*)?(?:video|audio|lyric(?:s)?\s*video|visualizer)|"
    r"lyric(?:s)?|audio|hd|4k|full\s*song|from\s*[^\)\]]+|slowed\s*(?:&|\+|and)?\s*reverb)\s*[\)\]]",
    flags=re.IGNORECASE,
)
_YT_ID_RE = re.compile(r"(?:youtu\.be/|youtube\.com/(?:watch\?.*v=|shorts/|embed/))([A-Za-z0-9_-]{11})")
_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = {"si", "feature", "pp", "t", "fbclid", "igshid", "igsh"}


def normalize_text(text: str) -> str:
    """Normalize artist/title strings by removing common YouTube suffixes and punctuation."""
    cleaned = str(text or "").strip().lower()
    cleaned = _NOISE_SUFFIX_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\b(?:ft|feat|featuring)\b\.?", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def make_song_key(artist: str, title: str) -> str:
    return f"{normalize_text(artist)}::{normalize_text(title)}"


def extract_source_id(raw_url: str = "", explicit_id: str = "") -> str:
    """Extract canonical source/video ID when available."""
    exp = str(explicit_id or "").strip()
    if exp:
        return exp
    url = str(raw_url or "").strip()
    if not url:
        return ""
    match = _YT_ID_RE.search(url)
    if match:
        return match.group(1)
    return ""


def normalize_url(raw_url: str) -> str:
    """Canonicalize track source URLs and strip ephemeral tracking parameters."""
    text = str(raw_url or "").strip()
    if not text:
        return ""
    yt_match = _YT_ID_RE.search(text)
    if yt_match:
        return f"https://www.youtube.com/watch?v={yt_match.group(1)}"
    parsed = urlparse(text)
    if not parsed.scheme or not parsed.netloc:
        return text.lower().rstrip("/")
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS and not any(k.lower().startswith(p) for p in _TRACKING_PARAM_PREFIXES)
    ]
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/")
    query = urlencode(sorted(kept_params))
    return urlunparse((scheme, netloc, path, "", query, ""))


def load_posted_history(path: Path = DEFAULT_POSTED_HISTORY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "posted": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"version": 1, "posted": []}
    posted = data.get("posted")
    if not isinstance(posted, list):
        data["posted"] = []
    data.setdefault("version", 1)
    return data


def save_posted_history(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _normalize_primary_artist(artist: str) -> str:
    raw = str(artist or "").strip().lower()
    raw = re.split(r"\s+\b(?:feat|ft|featuring)\b\.?\s+", raw, maxsplit=1)[0]
    return normalize_text(raw)


def _candidate_fields(candidate: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    raw_artist = str(candidate.get("artist") or "")
    artist = normalize_text(raw_artist)
    primary_artist = _normalize_primary_artist(raw_artist)
    title = normalize_text(str(candidate.get("title") or candidate.get("song_title") or ""))
    raw_url = str(
        candidate.get("source_url")
        or candidate.get("youtube_url")
        or candidate.get("direct_url")
        or ""
    ).strip()
    norm_url = normalize_url(raw_url)
    source_id = extract_source_id(
        raw_url,
        explicit_id=str(candidate.get("source_id") or candidate.get("youtube_id") or ""),
    )
    return artist, primary_artist, title, f"{artist}::{title}", norm_url, source_id


def is_already_posted(candidate: dict[str, Any], history_data: dict[str, Any]) -> tuple[bool, str]:
    """Check whether a candidate matches any posted track by source ID, URL, or artist+title."""
    c_artist, c_primary, c_title, c_key, c_url, c_id = _candidate_fields(candidate)
    entries = history_data.get("posted") or []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_e_artist = str(entry.get("artist") or entry.get("normalized_artist") or "")
        e_artist = normalize_text(str(entry.get("normalized_artist") or entry.get("artist") or ""))
        e_primary = _normalize_primary_artist(raw_e_artist)
        e_title = normalize_text(str(entry.get("normalized_title") or entry.get("title") or ""))
        e_key = f"{e_artist}::{e_title}"
        e_url = normalize_url(str(entry.get("source_url") or ""))
        e_id = extract_source_id(
            str(entry.get("source_url") or ""),
            explicit_id=str(entry.get("source_id") or ""),
        )

        if c_id and e_id and c_id == e_id:
            return True, f"source_id:{c_id}"
        if c_url and e_url and c_url == e_url:
            return True, f"source_url:{c_url}"
        if c_artist and c_title and e_artist and e_title:
            if c_key == e_key or (c_primary and e_primary and f"{c_primary}::{c_title}" == f"{e_primary}::{e_title}"):
                return True, f"song_key:{c_primary or c_artist}::{c_title}"
            artist_sim = max(
                SequenceMatcher(None, c_artist, e_artist).ratio(),
                SequenceMatcher(None, c_primary, e_primary).ratio() if (c_primary and e_primary) else 0.0,
            )
            title_sim = SequenceMatcher(None, c_title, e_title).ratio()
            if artist_sim >= 0.85 and title_sim >= 0.90:
                return True, f"fuzzy_match:{c_key}~{e_key}"
    return False, ""


def posted_avoid_keys(history_data: dict[str, Any]) -> list[str]:
    """Return human-readable keys of previously published tracks for scout prompts."""
    out: list[str] = []
    for entry in history_data.get("posted") or []:
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("song_key") or "").strip()
        if not key:
            artist = normalize_text(str(entry.get("artist") or ""))
            title = normalize_text(str(entry.get("title") or ""))
            if artist or title:
                key = f"{artist}::{title}"
        if key:
            out.append(key)
    return out


def record_posted_track(
    path: Path = DEFAULT_POSTED_HISTORY_PATH,
    *,
    artist: str,
    title: str,
    source_url: str = "",
    source_id: str = "",
    ig_media_id: str = "",
    timestamp: str = "",
) -> dict[str, Any]:
    """Append a successfully published Instagram Reel track to `data/posted_history.json`."""
    data = load_posted_history(path)
    norm_artist = normalize_text(artist)
    norm_title = normalize_text(title)
    norm_url = normalize_url(source_url)
    canon_id = extract_source_id(source_url, explicit_id=source_id)
    posted_at = timestamp.strip() or datetime.now(timezone.utc).isoformat()
    entry = {
        "artist": str(artist or "").strip(),
        "title": str(title or "").strip(),
        "normalized_artist": norm_artist,
        "normalized_title": norm_title,
        "song_key": f"{norm_artist}::{norm_title}",
        "source_url": norm_url,
        "source_id": canon_id,
        "ig_media_id": str(ig_media_id or "").strip(),
        "posted_at": posted_at,
    }

    existing = data.setdefault("posted", [])
    if entry["ig_media_id"] and any(
        isinstance(x, dict) and str(x.get("ig_media_id") or "") == entry["ig_media_id"] for x in existing
    ):
        return data
    existing.append(entry)
    save_posted_history(path, data)
    return data
