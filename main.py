"""Entrypoint for generating and optionally publishing a daily vertical lyric Reel.

Environment variables:
    CF_ACCOUNT_ID       Cloudflare account ID for Workers AI (FLUX background images)
    CF_API_TOKEN        Cloudflare API token with Workers AI access
    GEMINI_API_KEY      Google Gemini API key for romanized lyrics & visual prompt generation
    YT_COOKIES          Optional Netscape cookies.txt content (raw, base64, or file path) for yt-dlp
    DRY_RUN             Skip Instagram upload when true (default: "true")
    IG_USER_ID          Instagram Business/Creator account ID for Graph API publishing
    IG_ACCESS_TOKEN     Instagram/Meta Graph API access token with instagram_content_publish

Optional tuning env vars:
    SONG_TITLE          Theme or song title context
    THEME               Mood/theme hint when generating original romanized lyrics
    LYRICS_TEXT         Optional newline-separated lyrics to romanize and pace
    AUDIO_URL           Optional YouTube/media URL to fetch via yt-dlp
    AUDIO_QUERY         Optional yt-dlp search query (e.g. "lofi rain beat no copyright")
    AUDIO_START_SEC     Optional start offset in seconds when trimming fetched audio (default: "0")
    REEL_DURATION       Output duration in seconds, clamped to 6..60 (default: "18")
    REEL_FPS            Output frame rate (default: "30")
    OUTPUT_PATH         Output video path (default: "output/reel.mp4")
    GEMINI_MODEL        Gemini model ID (default: "gemini-3.5-flash-lite")
    CF_IMAGE_MODEL      Cloudflare Workers AI model ID (default: "@cf/black-forest-labs/flux-1-schnell")
    IG_API_VERSION      Meta Graph API version (default: "v27.0")
    PUBLIC_VIDEO_URL    Optional publicly accessible MP4 URL (skips resumable byte upload)
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
from typing import Optional

from dotenv import load_dotenv
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
BG_SCALE_HEADROOM = 1.10

DEFAULT_THEMES = [
    "late night city rain and unspoken memories",
    "driving on an empty highway at 2am under neon lights",
    "quiet rooftop coffee watching the sunrise after a long week",
    "missing someone across different cities and time zones",
    "choosing peace and starting fresh under a starry sky",
    "golden hour train window reflections and slow healing",
    "monsoon breeze on a balcony with old cassette vibes",
]

FALLBACK_LYRIC_PACKS = [
    {
        "title": "Barish Aur Khamoshi",
        "mood": "Late Night Lo-Fi",
        "accent_hex": "#7DD3FC",
        "lines": [
            "Khidki pe barish ki dheemi si aawaaz",
            "Raat ke saaye mein chhupa har raaz",
            "Waqt thoda sa tham jaaye yahin",
            "Dil ko bas sukoon mil jaaye kahin",
        ],
        "visual_prompt": (
            "Cinematic vertical 9:16 night scene, rain droplets glowing on a window overlooking "
            "blurred neon city bokeh lights, moody teal and deep indigo atmosphere, ultra detailed, "
            "atmospheric fog, no text, no letters, no watermark"
        ),
        "caption": "Late night rain, quiet thoughts. Save this for your 2 AM playlist.",
        "hashtags": ["#HindiLofi", "#RomanizedLyrics", "#LateNightVibes", "#ReelsIndia", "#MoodyReels"],
    },
    {
        "title": "Sheher Ki Roshni",
        "mood": "Midnight Drive",
        "accent_hex": "#F59E0B",
        "lines": [
            "Suni sadkon pe chamke amber lights",
            "Hawa mein ghulti jaayein quiet nights",
            "Door kahin naya safar bulaaye",
            "Har mod pe bas apna man muskaaye",
        ],
        "visual_prompt": (
            "Cinematic vertical 9:16 photograph from inside a car on an empty highway at midnight, "
            "warm amber streetlights reflecting on wet asphalt, distant skyline glow, shallow depth "
            "of field, film grain, no text, no watermark"
        ),
        "caption": "Windows down, noise off. Tag someone who loves midnight drives.",
        "hashtags": ["#MidnightDrive", "#AestheticReels", "#LofiVibes", "#HindiQuotes", "#NightMood"],
    },
    {
        "title": "Subah Ki Chaai",
        "mood": "Soft Healing",
        "accent_hex": "#FBCFE8",
        "lines": [
            "Thandi hawa aur pehli dhoop ka rang",
            "Chhoot gaya peeche kal ka har tang",
            "Naye din ki ye halki si muskaan",
            "Khud se milna hai sabse aasaan",
        ],
        "visual_prompt": (
            "Cinematic vertical 9:16 dreamy sunrise over a quiet balcony overlooking misty hills, "
            "pastel rose gold and twilight blue sky, warm soft morning haze, serene minimalist "
            "composition, no text, no letters, no watermark"
        ),
        "caption": "A gentle reminder to slow down today.",
        "hashtags": ["#MorningVibes", "#PeacefulReels", "#PoetryReels", "#RomanizedHindi", "#HealingVibes"],
    },
]

FONT_SEARCH_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

UI_FONT_SEARCH_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


@dataclass
class ReelPlan:
    title: str
    mood: str
    lines: list[str]
    visual_prompt: str
    accent_hex: str
    caption: str
    hashtags: list[str]
    source: str


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_hex_color(value: str, fallback: tuple[int, int, int] = (125, 211, 252)) -> tuple[int, int, int]:
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", (value or "").strip())
    if not match:
        return fallback
    hex_str = match.group(1)
    return tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def extract_json_object(text: str) -> dict:
    cleaned = (text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from Gemini.")
    return data


def sanitize_lines(raw_lines: object, fallback_lines: list[str]) -> list[str]:
    if not isinstance(raw_lines, list):
        return fallback_lines
    cleaned = [re.sub(r"\s+", " ", str(item)).strip() for item in raw_lines]
    cleaned = [line for line in cleaned if line]
    return cleaned[:6] if cleaned else fallback_lines


def fallback_plan(theme: str, title_override: str = "", lyrics_text: str = "") -> ReelPlan:
    day_index = datetime.now(timezone.utc).timetuple().tm_yday
    pack = FALLBACK_LYRIC_PACKS[day_index % len(FALLBACK_LYRIC_PACKS)]
    lines = [line.strip() for line in lyrics_text.splitlines() if line.strip()][:6] if lyrics_text else list(pack["lines"])
    return ReelPlan(
        title=title_override or str(pack["title"]),
        mood=str(pack["mood"]),
        lines=lines,
        visual_prompt=str(pack["visual_prompt"]),
        accent_hex=str(pack["accent_hex"]),
        caption=str(pack["caption"]),
        hashtags=list(pack["hashtags"]),
        source="fallback",
    )


def prepare_lyric_plan(
    gemini_api_key: str,
    theme: str,
    title_override: str = "",
    lyrics_text: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> ReelPlan:
    if not gemini_api_key:
        print("[lyrics] GEMINI_API_KEY not set; using built-in romanized lyric fallback.")
        return fallback_plan(theme=theme, title_override=title_override, lyrics_text=lyrics_text)

    from google import genai

    if lyrics_text.strip():
        task_instruction = (
            "Romanize (to Latin script if not already), lightly polish line breaks for vertical video readability, "
            "and prepare the provided lyrics below without losing meaning:\n"
            f"{lyrics_text.strip()}\n"
        )
    else:
        task_instruction = (
            f"Write 4 short, original, poetic romanized Hindi/Hinglish lyric lines matching this theme: '{theme}'. "
            "Do NOT reproduce existing copyrighted song lyrics. Keep each line concise (5 to 9 words)."
        )

    prompt = (
        "You are a creative director for aesthetic vertical Instagram lyric Reels.\n"
        f"{task_instruction}\n"
        f"Optional title hint: {title_override or 'choose an evocative 2-4 word title'}.\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "title": "short 2-4 word romanized title",\n'
        '  "mood": "short 2-3 word mood label",\n'
        '  "lines": ["line 1", "line 2", "line 3", "line 4"],\n'
        '  "visual_prompt": "cinematic vertical 9:16 background image prompt matching the mood, no text, no watermark",\n'
        '  "accent_hex": "#RRGGBB soft luminous accent color matching the scene",\n'
        '  "caption": "1-2 short engaging lines for Instagram caption",\n'
        '  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"]\n'
        "}"
    )

    candidate_models = list(dict.fromkeys([model_name, "gemini-2.5-flash"]))
    client = genai.Client(api_key=gemini_api_key)
    last_error: Optional[Exception] = None

    for candidate in candidate_models:
        try:
            print(f"[lyrics] Generating romanized lyric plan with Gemini model '{candidate}'...")
            response = client.models.generate_content(model=candidate, contents=prompt)
            raw_text = getattr(response, "text", "") or ""
            payload = extract_json_object(raw_text)
            base_fb = fallback_plan(theme=theme, title_override=title_override, lyrics_text=lyrics_text)
            hashtags = [
                tag if str(tag).startswith("#") else f"#{tag}"
                for tag in (payload.get("hashtags") or base_fb.hashtags)
                if str(tag).strip()
            ][:8]
            plan = ReelPlan(
                title=title_override or str(payload.get("title") or base_fb.title).strip()[:48],
                mood=str(payload.get("mood") or base_fb.mood).strip()[:32],
                lines=sanitize_lines(payload.get("lines"), base_fb.lines),
                visual_prompt=str(payload.get("visual_prompt") or base_fb.visual_prompt).strip(),
                accent_hex=str(payload.get("accent_hex") or base_fb.accent_hex).strip(),
                caption=str(payload.get("caption") or base_fb.caption).strip()[:400],
                hashtags=hashtags or base_fb.hashtags,
                source=f"gemini:{candidate}",
            )
            if "no text" not in plan.visual_prompt.lower():
                plan.visual_prompt = f"{plan.visual_prompt}, no text, no letters, no watermark"
            return plan
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"[lyrics] Gemini model '{candidate}' failed: {exc}")

    print(f"[lyrics] Falling back to built-in lyric plan after Gemini error: {last_error}")
    return fallback_plan(theme=theme, title_override=title_override, lyrics_text=lyrics_text)


def cover_crop_resize(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    rgb = img.convert("RGB")
    src_w, src_h = rgb.size
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h

    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        rgb = rgb.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        rgb = rgb.crop((0, top, src_w, top + new_h))

    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)


def generate_fallback_background(accent_rgb: tuple[int, int, int], target_w: int, target_h: int) -> Image.Image:
    y = np.linspace(0.0, 1.0, target_h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, target_w, dtype=np.float32)[None, :]

    top_color = np.array([12, 16, 32], dtype=np.float32)
    mid_color = np.array([22, 18, 42], dtype=np.float32)
    bot_color = np.array([8, 10, 18], dtype=np.float32)
    accent = np.array(accent_rgb, dtype=np.float32)

    grad = np.where(
        y[:, :, None] < 0.5,
        top_color * (1.0 - y[:, :, None] * 2.0) + mid_color * (y[:, :, None] * 2.0),
        mid_color * (1.0 - (y[:, :, None] - 0.5) * 2.0) + bot_color * ((y[:, :, None] - 0.5) * 2.0),
    )

    orb1 = np.exp(-(((x - 0.25) / 0.42) ** 2 + ((y - 0.28) / 0.28) ** 2)) * 0.45
    orb2 = np.exp(-(((x - 0.78) / 0.38) ** 2 + ((y - 0.68) / 0.30) ** 2)) * 0.32
    glow = (orb1 + orb2)[:, :, None] * accent

    rng = np.random.default_rng(seed=42)
    grain = rng.normal(0.0, 2.5, size=(target_h, target_w, 1)).astype(np.float32)
    arr = np.clip(grad + glow + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    # Add subtle blurred bokeh specks
    overlay = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    py_rng = random.Random(7)
    for _ in range(28):
        cx = py_rng.randint(0, target_w)
        cy = py_rng.randint(0, target_h)
        r = py_rng.randint(10, 46)
        alpha = py_rng.randint(18, 52)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*accent_rgb, alpha))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=14))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def generate_background_image(
    cf_account_id: str,
    cf_api_token: str,
    prompt: str,
    accent_rgb: tuple[int, int, int],
    model_name: str = "@cf/black-forest-labs/flux-1-schnell",
) -> tuple[Image.Image, str]:
    target_w = int(round(VIDEO_WIDTH * BG_SCALE_HEADROOM))
    target_h = int(round(VIDEO_HEIGHT * BG_SCALE_HEADROOM))
    # Ensure even dimensions for downstream scaling
    target_w += target_w % 2
    target_h += target_h % 2

    if not cf_account_id or not cf_api_token:
        print("[visuals] CF_ACCOUNT_ID/CF_API_TOKEN not set; generating atmospheric gradient fallback.")
        return generate_fallback_background(accent_rgb, target_w, target_h), "fallback_gradient"

    url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/ai/run/{model_name}"
    headers = {
        "Authorization": f"Bearer {cf_api_token}",
        "Content-Type": "application/json",
    }
    payload_candidates = [
        {"prompt": prompt[:2000], "steps": 4, "width": 576, "height": 1024},
        {"prompt": prompt[:2000], "steps": 4},
    ]

    for idx, payload in enumerate(payload_candidates):
        try:
            print(f"[visuals] Requesting background from Cloudflare Workers AI ({model_name}, attempt {idx + 1})...")
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code == 400 and idx == 0:
                print("[visuals] Retrying FLUX request without explicit width/height...")
                continue
            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "").lower()
            if content_type.startswith("image/"):
                raw_bytes = resp.content
            else:
                data = resp.json()
                if data.get("success") is False:
                    raise RuntimeError(f"Cloudflare API error: {data.get('errors')}")
                result = data.get("result") or {}
                image_b64 = result.get("image") or data.get("image")
                if not image_b64:
                    raise RuntimeError(f"Unexpected Cloudflare response keys: {list(data.keys())}")
                if "," in image_b64 and image_b64.lstrip().startswith("data:"):
                    image_b64 = image_b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(image_b64)

            img = Image.open(BytesIO(raw_bytes))
            img.load()
            print("[visuals] Cloudflare FLUX background generated successfully.")
            return cover_crop_resize(img, target_w, target_h), f"cloudflare:{model_name}"
        except Exception as exc:  # noqa: BLE001
            if idx == len(payload_candidates) - 1:
                print(f"[visuals] Cloudflare image generation failed ({exc}); using fallback gradient.")

    return generate_fallback_background(accent_rgb, target_w, target_h), "fallback_gradient"


def prepare_cookie_file(yt_cookies: str, tmp_dir: Path) -> Optional[Path]:
    raw = (yt_cookies or "").strip()
    if not raw:
        return None

    existing = Path(raw)
    if existing.exists() and existing.is_file():
        return existing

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
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(cookie_text)
        if not cookie_text.endswith("\n"):
            handle.write("\n")
    return cookie_path


def fetch_audio_with_ytdlp(
    audio_url: str,
    audio_query: str,
    yt_cookies: str,
    tmp_dir: Path,
) -> tuple[Optional[Path], str]:
    target = (audio_url or "").strip()
    if not target and (audio_query or "").strip():
        target = f"ytsearch1:{audio_query.strip()}"
    if not target:
        return None, "synthetic_ambient"

    import yt_dlp

    cookie_path: Optional[Path] = None
    created_cookie = False
    try:
        cookie_path = prepare_cookie_file(yt_cookies, tmp_dir)
        created_cookie = bool(cookie_path and cookie_path.parent == tmp_dir)
        out_tmpl = str(tmp_dir / "source_audio.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_tmpl,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 2,
        }
        if cookie_path:
            ydl_opts["cookiefile"] = str(cookie_path)
            print("[audio] Using YT_COOKIES with yt-dlp.")

        print(f"[audio] Fetching audio via yt-dlp: {target}")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(target, download=True)

        matches = sorted(p for p in tmp_dir.glob("source_audio.*") if p.is_file() and p.stat().st_size > 0)
        if not matches:
            raise RuntimeError("yt-dlp completed but produced no audio file.")
        print(f"[audio] Downloaded audio track: {matches[0].name}")
        return matches[0], "yt-dlp"
    except Exception as exc:  # noqa: BLE001
        print(f"[audio] yt-dlp fetch failed ({exc}); falling back to ambient FFmpeg bed.")
        return None, "synthetic_ambient"
    finally:
        if created_cookie and cookie_path and cookie_path.exists():
            cookie_path.unlink(missing_ok=True)


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    # Fallback wrap for unbroken long words
    if len(lines) == 1:
        bbox = draw.textbbox((0, 0), lines[0], font=font)
        if (bbox[2] - bbox[0]) > max_width:
            return textwrap.wrap(lines[0], width=18)
    return lines


def build_scrim_overlay(width: int, height: int) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    # Stronger dark scrim in the middle band for lyric legibility and at top/bottom edges
    center_band = np.exp(-((y - 0.50) / 0.28) ** 2) * 0.42
    top_fade = np.clip((0.26 - y) / 0.26, 0.0, 1.0) * 0.42
    bottom_fade = np.clip((y - 0.72) / 0.28, 0.0, 1.0) * 0.55
    radial = np.clip((x**2 + ((y - 0.5) * 1.4) ** 2) * 0.34, 0.0, 0.45)

    alpha = np.clip(0.18 + center_band + top_fade + bottom_fade + radial, 0.0, 0.80)
    return alpha[:, :, None]


def render_static_chrome(plan: ReelPlan, accent_rgb: tuple[int, int, int]) -> Image.Image:
    layer = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    mood_font = load_font(UI_FONT_SEARCH_CANDIDATES, 28)
    title_font = load_font(FONT_SEARCH_CANDIDATES, 48)
    small_font = load_font(UI_FONT_SEARCH_CANDIDATES, 26)

    # Mood pill near top safe zone
    mood_text = plan.mood.upper()
    mb = draw.textbbox((0, 0), mood_text, font=mood_font)
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    px, py = 32, 16
    pill_x0 = (VIDEO_WIDTH - (mw + px * 2)) // 2
    pill_y0 = 240
    pill_x1 = pill_x0 + mw + px * 2
    pill_y1 = pill_y0 + mh + py * 2
    draw.rounded_rectangle(
        (pill_x0, pill_y0, pill_x1, pill_y1),
        radius=36,
        fill=(12, 14, 24, 155),
        outline=(*accent_rgb, 180),
        width=2,
    )
    draw.text(
        (VIDEO_WIDTH // 2, pill_y0 + py + mh // 2),
        mood_text,
        font=mood_font,
        fill=(*accent_rgb, 245),
        anchor="mm",
    )

    # Title directly below pill
    title_lines = wrap_text_lines(draw, plan.title, title_font, VIDEO_WIDTH - 160)[:2]
    ty = pill_y1 + 52
    for tline in title_lines:
        draw.text((VIDEO_WIDTH // 2 + 2, ty + 3), tline, font=title_font, fill=(0, 0, 0, 175), anchor="mm")
        draw.text((VIDEO_WIDTH // 2, ty), tline, font=title_font, fill=(255, 255, 255, 245), anchor="mm")
        ty += 62

    # Thin luminous divider under title
    div_w = 120
    div_y = ty + 14
    draw.rounded_rectangle(
        (VIDEO_WIDTH // 2 - div_w // 2, div_y, VIDEO_WIDTH // 2 + div_w // 2, div_y + 4),
        radius=2,
        fill=(*accent_rgb, 215),
    )

    # Subtle bottom cue above Instagram UI safe zone
    tag_text = " ".join(plan.hashtags[:2]) if plan.hashtags else "#LyricsReels"
    draw.text(
        (VIDEO_WIDTH // 2, VIDEO_HEIGHT - 270),
        tag_text,
        font=small_font,
        fill=(226, 232, 240, 180),
        anchor="mm",
    )

    return layer


def render_lyric_card(text: str, accent_rgb: tuple[int, int, int]) -> Image.Image:
    card_h = 560
    layer = Image.new("RGBA", (VIDEO_WIDTH, card_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    lyric_font = load_font(FONT_SEARCH_CANDIDATES, 66)

    max_w = VIDEO_WIDTH - 180
    lines = wrap_text_lines(draw, text, lyric_font, max_w)[:4]
    line_step = 88
    total_h = max(1, len(lines)) * line_step
    start_y = (card_h - total_h) // 2 + line_step // 2

    # Soft accent glow strip behind active lyric block
    glow = Image.new("RGBA", (VIDEO_WIDTH, card_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.rounded_rectangle(
        (110, max(40, start_y - 90), VIDEO_WIDTH - 110, min(card_h - 40, start_y + total_h - 10)),
        radius=48,
        fill=(*accent_rgb, 26),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=32))
    layer = Image.alpha_composite(layer, glow)
    draw = ImageDraw.Draw(layer)

    y = start_y
    for line in lines:
        draw.text((VIDEO_WIDTH // 2, y + 4), line, font=lyric_font, fill=(0, 0, 0, 210), anchor="mm")
        draw.text((VIDEO_WIDTH // 2, y), line, font=lyric_font, fill=(255, 255, 255, 255), anchor="mm")
        y += line_step

    return layer


def composite_rgba_slice(
    frame_rgb: np.ndarray,
    overlay_rgba: np.ndarray,
    top: int = 0,
    opacity: float = 1.0,
) -> None:
    if opacity <= 0.001:
        return
    oh, ow = overlay_rgba.shape[:2]
    fh, fw = frame_rgb.shape[:2]

    dst_y0 = max(0, top)
    dst_y1 = min(fh, top + oh)
    if dst_y1 <= dst_y0:
        return

    src_y0 = dst_y0 - top
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    ov_slice = overlay_rgba[src_y0:src_y1, : min(ow, fw)]
    alpha = (ov_slice[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    src_rgb = ov_slice[:, :, :3].astype(np.float32)
    dst_rgb = frame_rgb[dst_y0:dst_y1, : min(ow, fw)].astype(np.float32)
    frame_rgb[dst_y0:dst_y1, : min(ow, fw)] = np.clip(dst_rgb * (1.0 - alpha) + src_rgb * alpha, 0, 255).astype(
        np.uint8
    )


def render_reel_video(
    plan: ReelPlan,
    background: Image.Image,
    output_path: Path,
    duration_sec: int,
    fps: int,
    audio_path: Optional[Path],
    audio_start_sec: float = 0.0,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg before running main.py.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    accent_rgb = parse_hex_color(plan.accent_hex)
    scrim_alpha = build_scrim_overlay(VIDEO_WIDTH, VIDEO_HEIGHT)
    chrome_rgba = np.array(render_static_chrome(plan, accent_rgb), dtype=np.uint8)
    lyric_cards = [np.array(render_lyric_card(line, accent_rgb), dtype=np.uint8) for line in plan.lines]

    total_frames = duration_sec * fps
    seg_duration = duration_sec / max(1, len(lyric_cards))
    fade_sec = min(0.55, seg_duration * 0.22)
    fade_out_start = max(0.0, duration_sec - 1.2)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostats",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
    ]

    if audio_path and audio_path.exists():
        if audio_start_sec > 0:
            cmd.extend(["-ss", f"{audio_start_sec:.2f}"])
        cmd.extend(["-stream_loop", "-1", "-i", str(audio_path)])
        audio_filter = f"[1:a]aresample=44100,aformat=channel_layouts=stereo,afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.2f}:d=1.2[aout]"
    else:
        # Warm lo-fi ambient chord bed (A minor 9 harmonics, gentle low-pass + fade)
        lavfi_expr = (
            "aevalsrc=0.055*sin(2*PI*220*t)+0.045*sin(2*PI*261.63*t)"
            "+0.04*sin(2*PI*329.63*t)+0.03*sin(2*PI*392.00*t):s=44100:d="
            f"{duration_sec}"
        )
        cmd.extend(["-f", "lavfi", "-i", lavfi_expr])
        audio_filter = (
            f"[1:a]lowpass=f=900,aformat=channel_layouts=stereo,"
            f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_start:.2f}:d=1.2[aout]"
        )

    cmd.extend(
        [
            "-filter_complex",
            audio_filter,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-t",
            str(duration_sec),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(fps * 2),
            "-keyint_min",
            str(fps * 2),
            "-sc_threshold",
            "0",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )

    bg_w, bg_h = background.size
    bar_y0, bar_y1 = VIDEO_HEIGHT - 220, VIDEO_HEIGHT - 214
    bar_x0, bar_x1 = 180, VIDEO_WIDTH - 180
    bar_track_w = bar_x1 - bar_x0

    print(f"[render] Encoding {VIDEO_WIDTH}x{VIDEO_HEIGHT} @ {fps}fps ({duration_sec}s, {total_frames} frames) -> {output_path}")
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                t = frame_idx / fps
                progress = frame_idx / max(1, total_frames - 1)

                # Smooth Ken Burns zoom-in across the oversized background image
                zoom = 1.0 + 0.08 * progress
                crop_w = int(round(bg_w / zoom))
                crop_h = int(round(crop_w * (VIDEO_HEIGHT / VIDEO_WIDTH)))
                if crop_h > bg_h:
                    crop_h = bg_h
                    crop_w = int(round(crop_h * (VIDEO_WIDTH / VIDEO_HEIGHT)))
                left = (bg_w - crop_w) // 2
                top = (bg_h - crop_h) // 2

                bg_frame = background.crop((left, top, left + crop_w, top + crop_h)).resize(
                    (VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.BILINEAR
                )
                frame_rgb = np.array(bg_frame, dtype=np.uint8)

                # Apply dark readability scrim
                frame_rgb = (frame_rgb.astype(np.float32) * (1.0 - scrim_alpha)).astype(np.uint8)

                # Static chrome (pill, title, divider, subtle hashtags)
                composite_rgba_slice(frame_rgb, chrome_rgba, top=0, opacity=1.0)

                # Active romanized lyric line with smooth fade & gentle upward glide
                seg_idx = min(len(lyric_cards) - 1, int(t / seg_duration))
                seg_t = t - seg_idx * seg_duration
                fade_in = min(1.0, seg_t / max(0.01, fade_sec))
                fade_out = min(1.0, (seg_duration - seg_t) / max(0.01, fade_sec))
                opacity = max(0.0, min(fade_in, fade_out))
                ease_in = 1.0 - (1.0 - fade_in) ** 3
                y_slide = int((1.0 - ease_in) * 28)
                composite_rgba_slice(frame_rgb, lyric_cards[seg_idx], top=700 + y_slide, opacity=opacity)

                # Minimal playback progress bar
                frame_rgb[bar_y0:bar_y1, bar_x0:bar_x1] = np.clip(
                    frame_rgb[bar_y0:bar_y1, bar_x0:bar_x1].astype(np.float32) * 0.45 + 255.0 * 0.14,
                    0,
                    255,
                ).astype(np.uint8)
                fill_end = bar_x0 + max(1, int(bar_track_w * progress))
                frame_rgb[bar_y0:bar_y1, bar_x0:fill_end] = np.array(accent_rgb, dtype=np.uint8)

                proc.stdin.write(frame_rgb.tobytes())

                if frame_idx % (fps * 3) == 0 or frame_idx == total_frames - 1:
                    pct = int(round((frame_idx + 1) / total_frames * 100))
                    print(f"[render] Progress: {pct}% ({frame_idx + 1}/{total_frames})")

            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                stderr_file.seek(0)
                err_text = stderr_file.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg failed with exit code {rc}:\n{err_text[-1500:]}")
        except BrokenPipeError as exc:
            proc.wait()
            stderr_file.seek(0)
            err_text = stderr_file.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg closed pipe early:\n{err_text[-1500:]}") from exc
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()


def verify_rendered_video(video_path: Path) -> dict:
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Rendered video missing or empty: {video_path}")

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {"size_bytes": video_path.stat().st_size}

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    probe = json.loads(out)
    streams = probe.get("streams") or []
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    if not has_video or not has_audio:
        raise RuntimeError(f"Output video invalid (video={has_video}, audio={has_audio}): {video_path}")

    video_stream = next(s for s in streams if s.get("codec_type") == "video")
    audio_stream = next(s for s in streams if s.get("codec_type") == "audio")
    summary = {
        "path": str(video_path),
        "size_bytes": video_path.stat().st_size,
        "duration_sec": float((probe.get("format") or {}).get("duration") or 0.0),
        "width": video_stream.get("width"),
        "height": video_stream.get("height"),
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_stream.get("codec_name"),
    }
    print(f"[verify] Verified output: {json.dumps(summary)}")
    return summary


def upload_to_instagram_reel(
    video_path: Path,
    caption: str,
    ig_user_id: str,
    ig_access_token: str,
    api_version: str = "v27.0",
    public_video_url: str = "",
) -> dict:
    graph_base = f"https://graph.facebook.com/{api_version}"
    create_url = f"{graph_base}/{ig_user_id}/media"

    if public_video_url:
        print("[instagram] Creating Reels container using PUBLIC_VIDEO_URL...")
        create_resp = requests.post(
            create_url,
            data={
                "media_type": "REELS",
                "video_url": public_video_url,
                "caption": caption,
                "share_to_feed": "true",
                "access_token": ig_access_token,
            },
            timeout=60,
        )
        create_resp.raise_for_status()
        creation_id = create_resp.json()["id"]
    else:
        file_size = video_path.stat().st_size
        print(f"[instagram] Initializing resumable Reels upload session ({file_size} bytes)...")
        create_resp = requests.post(
            create_url,
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": caption,
                "share_to_feed": "true",
                "access_token": ig_access_token,
            },
            timeout=60,
        )
        create_resp.raise_for_status()
        create_data = create_resp.json()
        creation_id = create_data["id"]
        upload_uri = create_data.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{api_version}/{creation_id}"

        print("[instagram] Uploading MP4 bytes to Meta rupload endpoint...")
        video_bytes = video_path.read_bytes()
        upload_resp = requests.post(
            upload_uri,
            headers={
                "Authorization": f"OAuth {ig_access_token}",
                "offset": "0",
                "file_size": str(len(video_bytes)),
                "Content-Type": "application/octet-stream",
            },
            data=video_bytes,
            timeout=(30, 300),
        )
        upload_resp.raise_for_status()

    # Poll container status until Meta finishes transcoding
    status_url = f"{graph_base}/{creation_id}"
    for attempt in range(1, 31):
        status_resp = requests.get(
            status_url,
            params={"fields": "status_code,status", "access_token": ig_access_token},
            timeout=30,
        )
        status_resp.raise_for_status()
        status_data = status_resp.json()
        status_code = status_data.get("status_code", "UNKNOWN")
        print(f"[instagram] Processing status ({attempt}/30): {status_code}")
        if status_code == "FINISHED":
            break
        if status_code in {"ERROR", "EXPIRED"}:
            raise RuntimeError(f"Instagram container failed: {status_data}")
        time.sleep(5)
    else:
        raise RuntimeError(f"Timed out waiting for Instagram container {creation_id} to finish processing.")

    publish_resp = requests.post(
        f"{graph_base}/{ig_user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": ig_access_token},
        timeout=60,
    )
    publish_resp.raise_for_status()
    published = publish_resp.json()
    print(f"[instagram] Published Reel successfully! Media ID: {published.get('id')}")
    return {"creation_id": creation_id, "media_id": published.get("id")}


def main() -> int:
    load_dotenv()

    cf_account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    cf_api_token = os.getenv("CF_API_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    yt_cookies = os.getenv("YT_COOKIES", "")
    dry_run = env_bool("DRY_RUN", default=True)
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    ig_access_token = os.getenv("IG_ACCESS_TOKEN", "").strip()

    song_title = os.getenv("SONG_TITLE", "").strip()
    theme = os.getenv("THEME", "").strip() or DEFAULT_THEMES[
        datetime.now(timezone.utc).timetuple().tm_yday % len(DEFAULT_THEMES)
    ]
    lyrics_text = os.getenv("LYRICS_TEXT", "")
    audio_url = os.getenv("AUDIO_URL", "").strip()
    audio_query = os.getenv("AUDIO_QUERY", "").strip()
    audio_start_sec = max(0.0, float(os.getenv("AUDIO_START_SEC", "0") or 0))
    duration_sec = max(6, min(60, int(os.getenv("REEL_DURATION", "18") or 18)))
    fps = max(24, min(60, int(os.getenv("REEL_FPS", "30") or 30)))
    output_path = Path(os.getenv("OUTPUT_PATH", "output/reel.mp4").strip() or "output/reel.mp4")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    cf_image_model = (
        os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()
        or "@cf/black-forest-labs/flux-1-schnell"
    )
    ig_api_version = os.getenv("IG_API_VERSION", "v27.0").strip() or "v27.0"
    public_video_url = os.getenv("PUBLIC_VIDEO_URL", "").strip()

    print(
        f"[config] output={output_path} duration={duration_sec}s fps={fps} dry_run={dry_run} "
        f"gemini={'set' if gemini_api_key else 'unset'} "
        f"cloudflare={'set' if (cf_account_id and cf_api_token) else 'unset'} "
        f"yt_cookies={'set' if yt_cookies.strip() else 'unset'} "
        f"ig_creds={'set' if (ig_user_id and ig_access_token) else 'unset'}"
    )

    plan = prepare_lyric_plan(
        gemini_api_key=gemini_api_key,
        theme=theme,
        title_override=song_title,
        lyrics_text=lyrics_text,
        model_name=gemini_model,
    )
    accent_rgb = parse_hex_color(plan.accent_hex)
    background, visual_source = generate_background_image(
        cf_account_id=cf_account_id,
        cf_api_token=cf_api_token,
        prompt=plan.visual_prompt,
        accent_rgb=accent_rgb,
        model_name=cf_image_model,
    )

    with tempfile.TemporaryDirectory(prefix="lyric_reel_") as tmp_str:
        audio_path, audio_source = fetch_audio_with_ytdlp(
            audio_url=audio_url,
            audio_query=audio_query,
            yt_cookies=yt_cookies,
            tmp_dir=Path(tmp_str),
        )
        render_reel_video(
            plan=plan,
            background=background,
            output_path=output_path,
            duration_sec=duration_sec,
            fps=fps,
            audio_path=audio_path,
            audio_start_sec=audio_start_sec,
        )

    video_info = verify_rendered_video(output_path)
    full_caption = f"{plan.caption}\n\n{' '.join(plan.hashtags)}".strip()

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "visual_source": visual_source,
        "audio_source": audio_source,
        "plan": asdict(plan),
        "video": video_info,
        "instagram_uploaded": False,
        "instagram_result": None,
    }

    if dry_run:
        print(f"[instagram] DRY_RUN=true — skipping Instagram upload. Reel saved to {output_path}.")
    elif not ig_user_id or not ig_access_token:
        print(
            "[instagram] IG_USER_ID or IG_ACCESS_TOKEN is empty — skipping Instagram upload. "
            f"Reel saved to {output_path}."
        )
    else:
        ig_result = upload_to_instagram_reel(
            video_path=output_path,
            caption=full_caption,
            ig_user_id=ig_user_id,
            ig_access_token=ig_access_token,
            api_version=ig_api_version,
            public_video_url=public_video_url,
        )
        metadata["instagram_uploaded"] = True
        metadata["instagram_result"] = ig_result

    meta_path = output_path.parent / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] Saved metadata to {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
