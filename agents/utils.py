"""Shared helpers for the @lyrisongs multi-agent pipeline."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Iterator, Optional
from urllib.parse import quote_plus

import requests

DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

# Models confirmed to have hit a daily quota cap during the current process run.
_DAILY_EXHAUSTED_MODELS: set[str] = set()

SYSTEM_SERIF_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]

SYSTEM_SANS_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

LEGACY_TTF_UA = "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1; SV1)"


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def safe_slug(text: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_").lower()
    return (slug or "item")[:max_len]


MOJIBAKE_MARKERS = ("ðŸ", "â€", "â€™", "â€œ", "â€\x9d", "Ã©", "Ã ", "Ã±", "ï¸", "\ufffd")


def has_mojibake(text: str) -> bool:
    if not text:
        return False
    return any(m in text for m in MOJIBAKE_MARKERS)


def repair_mojibake(text: str) -> str:
    """Repair classic UTF-8-decoded-as-Latin-1/cp1252 mojibake without hurting valid emojis."""
    if not text or not any(m in text for m in ("ðŸ", "â€", "Ã©", "Ã ", "Ã±", "ï¸")):
        return text
    for enc in ("latin-1", "cp1252"):
        try:
            candidate = text.encode(enc).decode("utf-8")
            if sum(candidate.count(m) for m in MOJIBAKE_MARKERS) < sum(text.count(m) for m in MOJIBAKE_MARKERS):
                return candidate
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def read_utf8_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_utf8_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = repair_mojibake(text)
    path.write_text(cleaned, encoding="utf-8", newline="\n")


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        repair_mojibake(json.dumps(payload, indent=2, ensure_ascii=False)) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def parse_hex_color(value: str, fallback: tuple[int, int, int] = (230, 230, 230)) -> tuple[int, int, int]:
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", (value or "").strip())
    if not match:
        return fallback
    h = match.group(1)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def extract_json_object(text: str) -> dict:
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from Gemini response.")
    return data


def gemini_model_candidates(preferred: str = "") -> list[str]:
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    items = [m for m in [preferred, env_model, *DEFAULT_GEMINI_MODELS] if m]
    return list(dict.fromkeys(items))


def make_gemini_client(api_key: str, api_version: Optional[str] = None):
    from google import genai
    from google.genai import types

    if api_version:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version=api_version))
    return genai.Client(api_key=api_key)


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    if "429" not in msg and "resource_exhausted" not in msg:
        return False
    return any(
        m in msg
        for m in ("perday", "per day", "daily limit", "requests per day", "limit: 20")
    )


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return any(
        m in msg
        for m in ("503", "unavailable", "high demand", "overloaded", "temporarily", "429", "resource_exhausted", "deadline")
    )


def gemini_generate_json(
    api_key: str,
    contents: Any,
    preferred_model: str = "",
    enable_search: bool = False,
    api_version: Optional[str] = None,
    model_candidates: Optional[list[str]] = None,
    max_transient_retries: int = 1,
) -> tuple[dict, str]:
    """Generate a parsed JSON dict from Gemini with ordered model fallback, daily-429 skipping, and 503 backoff."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    from google.genai import types

    client = make_gemini_client(api_key, api_version=api_version)
    last_err: Optional[Exception] = None
    ordered = (
        list(dict.fromkeys(m for m in model_candidates if m))
        if model_candidates
        else gemini_model_candidates(preferred_model)
    )
    active_models = [m for m in ordered if m not in _DAILY_EXHAUSTED_MODELS] or ordered

    for model in active_models:
        for attempt in range(max_transient_retries + 1):
            try:
                config = None
                if enable_search:
                    config = types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                    )
                kwargs: dict[str, Any] = {"model": model, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                resp = client.models.generate_content(**kwargs)
                text = getattr(resp, "text", "") or ""
                return extract_json_object(text), model
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if _is_daily_quota_error(exc):
                    _DAILY_EXHAUSTED_MODELS.add(model)
                    print(f"[gemini] Model '{model}' hit daily 429 quota; skipping for remainder of run and falling back.")
                    break
                if _is_transient_gemini_error(exc) and attempt < max_transient_retries:
                    delay = 1.5 * (attempt + 1)
                    print(f"[gemini] Model '{model}' transient error ({exc}); retrying in {delay:.1f}s...")
                    time.sleep(delay)
                    continue
                print(f"[gemini] Model '{model}' failed (search={enable_search}): {exc}")
                break

    raise RuntimeError(f"All Gemini models failed: {last_err}")


@contextmanager
def temporary_cookie_file(yt_cookies: str, tmp_dir: Path) -> Iterator[Optional[Path]]:
    """Materialize YT_COOKIES (file path, raw Netscape text, or base64) safely with 0600 perms."""
    raw = (yt_cookies or "").strip()
    if not raw:
        yield None
        return

    existing = Path(raw)
    if existing.exists() and existing.is_file():
        yield existing
        return

    cookie_text = raw
    if "\t" not in cookie_text and not cookie_text.startswith("#"):
        try:
            decoded = base64.b64decode(cookie_text, validate=True).decode("utf-8", errors="strict")
            if "\t" in decoded or "Netscape" in decoded:
                cookie_text = decoded
        except Exception:  # noqa: BLE001
            pass

    cookie_path = tmp_dir / "yt_cookies.txt"
    fd = os.open(cookie_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(cookie_text)
        if not cookie_text.endswith("\n"):
            fh.write("\n")

    try:
        yield cookie_path
    finally:
        cookie_path.unlink(missing_ok=True)


def upload_and_wait_gemini_file(client: Any, file_path: Path, poll_timeout_sec: int = 180) -> Any:
    """Upload a media file via Gemini Files API and wait until ACTIVE."""
    uploaded = client.files.upload(file=str(file_path))
    deadline = time.time() + poll_timeout_sec
    while True:
        state = getattr(uploaded, "state", None)
        state_name = getattr(state, "name", str(state or "")).upper()
        if state_name in {"", "ACTIVE"}:
            return uploaded
        if state_name == "FAILED":
            raise RuntimeError(f"Gemini file processing failed for {file_path.name}.")
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for Gemini to process {file_path.name}.")
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)


def download_google_font(
    family: str,
    weight: str = "400",
    cache_dir: Path = Path(".cache/fonts"),
) -> Optional[Path]:
    """Fetch a TTF font file from Google Fonts CSS2 API and cache it locally."""
    clean_family = (family or "").strip()
    if not clean_family:
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_weight = re.sub(r"[^0-9]", "", str(weight)) or "400"
    dest = cache_dir / f"{safe_slug(clean_family)}-{safe_weight}.ttf"
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest

    encoded = quote_plus(clean_family)
    urls_to_try = [
        f"https://fonts.googleapis.com/css2?family={encoded}:wght@{safe_weight}&display=swap",
        f"https://fonts.googleapis.com/css2?family={encoded}&display=swap",
    ]
    for css_url in urls_to_try:
        try:
            css_resp = requests.get(css_url, headers={"User-Agent": LEGACY_TTF_UA}, timeout=15)
            if css_resp.status_code != 200:
                continue
            ttf_urls = re.findall(r"url\((https://[^)]+\.(?:ttf|otf))\)", css_resp.text)
            if not ttf_urls:
                continue
            font_resp = requests.get(ttf_urls[0], timeout=20)
            if font_resp.status_code == 200 and len(font_resp.content) > 10_000:
                dest.write_bytes(font_resp.content)
                return dest
        except Exception as exc:  # noqa: BLE001
            print(f"[fonts] Could not fetch Google Font '{clean_family}' ({safe_weight}): {exc}")

    return None


def resolve_font_path(
    family: str,
    weight: str = "400",
    fallback_kind: str = "serif",
    cache_dir: Path = Path(".cache/fonts"),
) -> Optional[Path]:
    fetched = download_google_font(family, weight=weight, cache_dir=cache_dir)
    if fetched:
        return fetched
    candidates = SYSTEM_SERIF_FONTS if fallback_kind == "serif" else SYSTEM_SANS_FONTS
    for p in candidates:
        if os.path.exists(p):
            return Path(p)
    return None
