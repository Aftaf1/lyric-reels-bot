"""Agent 7: Remotion Motion-Design Renderer (multi-plane editorial collage + drop-in clips).

Pipeline:
  1. Audio mastering via FFmpeg (`master_audio`: audio_mode + loudnorm + 0.2s fades).
  2. Beat detection via `librosa` (with FFmpeg PCM onset fallback).
  3. Multi-plane visuals preparation:
       - Generates a tactile parchment/paper texture (`media/paper_texture.jpg`) so
         foreground grain and texture blend over both artwork and typography.
       - If `.mp4`/`.mov`/`.webm` clips exist in `assets/clips/`, auto-trim,
         scale/crop to the active aspect mode, palette-grade, strip audio, and
         optionally layer archival collage frames/inserts in `collage_editorial` mode.
       - Otherwise build layered scenes using Cloudflare Workers AI FLUX, optional
         Unsplash/Pexels editorial queries, keyless public-domain museum Open Access
         artwork (Art Institute of Chicago / Met Museum), and archival procedural art,
         plus distinct midground cutout/plate inserts (`media/insert_*.jpg`).
  4. Write `output/remotion_props.json` (UTF-8) using exact word-level timestamps
     from `agents/lyric_sync.py`.
  5. Render 9:16 `LyricReel` via `node remotion/render.mjs` -> `output/reel.mp4`.
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import requests

from agents.utils import clamp, env_bool, load_json, parse_hex_color, save_json

OUT_W = 1080
OUT_H = 1920
LETTERBOX_W = 1080
LETTERBOX_H = 608
ROTATED_W = 1920
ROTATED_H = 1080
BG_HEADROOM = 1.12
CROSS_DISSOLVE_SEC = 0.25

DEFAULT_ASSET_MODE = "collage_editorial"
VALID_ASSET_MODES = {"collage_editorial", "dropin_clips", "artwork"}
CUTOUT_SHAPES = ["arch", "oval_frame", "torn_paper", "editorial_rect", "polaroid"]
FRAME_STYLES = ["ornate_gold", "double_museum", "thin_editorial", "film_border"]
ROMAN_NUMERALS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
ARTIC_SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
MET_SEARCH_URL = "https://collectionapi.metmuseum.org/public/collection/v1/search"
MET_OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects"
UNSPLASH_SEARCH_URL = "https://api.unsplash.com/search/photos"
PEXELS_SEARCH_URL = "https://api.pexels.com/v1/search"
EDITORIAL_USER_AGENT = "lyric-reels-bot/1.0 (editorial collage pipeline)"
_QUERY_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "by", "from",
    "into", "onto", "that", "this", "is", "are", "was", "were", "be", "being", "been", "as",
    "its", "their", "his", "her", "our", "your", "no", "not", "shot", "image", "frame", "scene",
    "camera", "cinematic", "style", "original", "visual", "essay", "beyond", "craft", "benchmark",
    "tailored", "anchored", "aesthetic", "editorial", "fine", "art", "mood", "color", "palette",
    "soft", "warm", "dark", "light", "lighting", "texture", "depth", "close", "wide", "very",
}


def probe_duration(media_path: Path) -> float:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 17.0
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
        encoding="utf-8",
    ).strip()
    return max(0.5, float(out or 17.0))


def master_audio(raw_audio_path: Path, audio_mode: str, out_wav: Path) -> float:
    """Apply audio mode (slowed+reverb / sped_up / original), loudnorm, and 0.2s fades."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    shaped_wav = out_wav.with_name("hook_shaped.wav")
    fx_filters: list[str] = []
    if audio_mode == "slowed_reverb":
        fx_filters.extend(
            [
                "asetrate=44100*0.92",
                "aresample=44100",
                "aecho=0.8:0.85:60|95:0.22|0.14",
                "lowpass=f=11500",
            ]
        )
    elif audio_mode == "sped_up":
        fx_filters.append("atempo=1.05")
    else:
        fx_filters.append("aresample=44100")

    fx_filters.extend(["aformat=channel_layouts=stereo", "loudnorm=I=-14:TP=-1.5:LRA=11"])
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(raw_audio_path),
            "-af",
            ",".join(fx_filters),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(shaped_wav),
        ],
        check=True,
    )

    shaped_dur = probe_duration(shaped_wav)
    final_hook_dur = min(shaped_dur, 50.0)
    fade_out_st = max(0.25, final_hook_dur - 0.2)

    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(shaped_wav),
            "-t",
            f"{final_hook_dur:.3f}",
            "-af",
            f"afade=t=in:st=0:d=0.2,afade=t=out:st={fade_out_st:.3f}:d=0.2",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    shaped_wav.unlink(missing_ok=True)
    dur = probe_duration(out_wav)
    print(f"[renderer] Audio mastered (mode={audio_mode}, loudnorm=-14 LUFS, fades=0.2s): {dur:.2f}s")
    return dur


def detect_beats(audio_wav: Path, duration_sec: float) -> tuple[list[float], str]:
    """Detect beat timestamps via librosa with FFmpeg PCM onset fallback."""
    try:
        import librosa

        y, sr = librosa.load(str(audio_wav), sr=22050, mono=True)
        _, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
        if len(beat_times) < 4:
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=False)
            beat_times = librosa.frames_to_time(onset_frames, sr=sr).tolist()
        clean = sorted(round(float(t), 3) for t in beat_times if 0.0 <= t <= duration_sec)
        if clean:
            print(f"[renderer] Detected {len(clean)} beats via librosa.")
            return clean, "librosa"
    except Exception as exc:  # noqa: BLE001
        print(f"[renderer] librosa beat detection unavailable ({exc}); using FFmpeg onset detection.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            raw = subprocess.check_output(
                [ffmpeg_bin, "-nostats", "-loglevel", "error", "-i", str(audio_wav), "-ac", "1", "-ar", "11025", "-f", "f32le", "pipe:1"]
            )
            samples = np.frombuffer(raw, dtype=np.float32)
            hop = 551
            n = len(samples) // hop
            if n > 8:
                rms = np.sqrt(np.mean(samples[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
                flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
                thresh = float(np.mean(flux) + 1.15 * np.std(flux))
                peaks = [i * 0.05 for i in range(1, len(flux) - 1) if flux[i] > thresh and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
                spaced: list[float] = []
                for p in peaks:
                    if not spaced or p - spaced[-1] >= 0.35:
                        spaced.append(round(p, 3))
                if spaced:
                    print(f"[renderer] Detected {len(spaced)} onsets via FFmpeg PCM flux.")
                    return spaced, "ffmpeg_onset"
        except Exception as exc:  # noqa: BLE001
            print(f"[renderer] FFmpeg onset fallback failed: {exc}")

    return [round(float(t), 3) for t in np.arange(0.0, duration_sec, 0.5)], "uniform_grid"


def snap_shots_to_beats(shots: list[dict], beats: list[float], hook_duration: float) -> list[dict]:
    if not shots:
        return []
    n = len(shots)
    raw_end = max(0.1, float(shots[-1].get("end_sec") or hook_duration))
    scale = hook_duration / raw_end

    snapped_starts = [0.0]
    for i in range(1, n):
        ideal = float(shots[i]["start_sec"]) * scale
        min_t = snapped_starts[-1] + 1.4
        max_t = hook_duration - (n - i) * 1.4
        ideal = clamp(ideal, min_t, max(min_t, max_t))
        near = [b for b in beats if abs(b - ideal) <= 0.35 and min_t <= b <= max_t]
        chosen = min(near, key=lambda b: abs(b - ideal)) if near else ideal
        snapped_starts.append(round(chosen, 3))

    out = []
    for i, shot in enumerate(shots):
        start = snapped_starts[i]
        end = hook_duration if i == n - 1 else snapped_starts[i + 1]
        out.append({**shot, "start_sec": round(start, 3), "end_sec": round(end, 3), "duration_sec": round(end - start, 3)})
    return out


_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_CAMERA_MOTION_CYCLE = ("zoom_in", "pan_right", "zoom_out", "pan_left", "tilt_up", "drift_diagonal")


def _rel_luma_hex(hex_color: str) -> float:
    r, g, b = parse_hex_color(hex_color)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def _hex_contrast_ratio(hex_a: str, hex_b: str) -> float:
    la = _rel_luma_hex(hex_a)
    lb = _rel_luma_hex(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _lift_dark_slot_hex(hex_color: str, target_luma: float, sat_boost: float = 1.24) -> str:
    """Lift near-black palette slots toward target_luma while keeping hue direction intact."""
    r, g, b = [float(v) for v in parse_hex_color(hex_color)]
    cur = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    if cur >= target_luma:
        return f"#{int(r):02X}{int(g):02X}{int(b):02X}"
    mean_rgb = (r + g + b) / 3.0
    r = max(0.0, mean_rgb + (r - mean_rgb) * sat_boost)
    g = max(0.0, mean_rgb + (g - mean_rgb) * sat_boost)
    b = max(0.0, mean_rgb + (b - mean_rgb) * sat_boost)
    cur2 = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    if cur2 < 0.03:
        rr = int(clamp(target_luma * 255 * 1.12, 0, 255))
        gg = int(clamp(target_luma * 255 * 0.96, 0, 255))
        bb = int(clamp(target_luma * 255 * 0.74, 0, 255))
        return f"#{rr:02X}{gg:02X}{bb:02X}"
    gain = target_luma / max(cur2, 1e-4)
    rr = int(clamp(round(r * gain), 0, 255))
    gg = int(clamp(round(g * gain), 0, 255))
    bb = int(clamp(round(b * gain), 0, 255))
    return f"#{rr:02X}{gg:02X}{bb:02X}"


def _adopt_blueprint_palette(base_palette: dict[str, Any], drive_blueprint: Optional[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    """Merge contrast-safe measured hex colors from drive_blueprint without collapsing accents to near-black."""
    merged = dict(base_palette or {})
    if not drive_blueprint or not isinstance(drive_blueprint, dict):
        return merged, False
    mapped = ((drive_blueprint.get("dominant_palette") or {}).get("mapped_palette")) or {}
    if not isinstance(mapped, dict):
        return merged, False
    adopted = False
    for key in ("bg", "primary", "secondary", "text", "accent"):
        val = str(mapped.get(key) or "").strip()
        if _HEX_COLOR_RE.match(val):
            merged[key] = val.upper()
            adopted = True
    if adopted:
        bg_hex = str(merged.get("bg") or "#0D0B0E")
        text_hex = str(merged.get("text") or "#F8F3EA")
        if _rel_luma_hex(bg_hex) < 0.35:
            # Lift only crushed near-black slots so rich editorial colors (e.g. #9E2A2B, #E09F3E) stay exact.
            if _rel_luma_hex(str(merged.get("primary") or "#000000")) < 0.22:
                merged["primary"] = _lift_dark_slot_hex(str(merged["primary"]), 0.44, sat_boost=1.28)
            if _rel_luma_hex(str(merged.get("secondary") or "#000000")) < 0.16:
                merged["secondary"] = _lift_dark_slot_hex(str(merged["secondary"]), 0.30, sat_boost=1.18)
            if _rel_luma_hex(str(merged.get("accent") or "#000000")) < 0.42:
                merged["accent"] = _lift_dark_slot_hex(str(merged["accent"]), 0.50, sat_boost=1.32)
        if _hex_contrast_ratio(bg_hex, text_hex) < 4.5:
            merged["text"] = "#141216" if _rel_luma_hex(bg_hex) > 0.6 else "#F8F3EA"
    return merged, adopted


def _build_blueprint_cut_schedule(
    shots: list[dict],
    blueprint: Optional[dict[str, Any]],
    beats: list[float],
    hook_duration: float,
    min_shot_sec: float = 0.85,
    max_segments: int = 24,
) -> list[dict]:
    """Schedule hard visual cuts from measured viral/drive blueprint cadence without copying reference total duration."""
    if not shots:
        return []
    if not blueprint or not isinstance(blueprint, dict):
        return snap_shots_to_beats(shots, beats, hook_duration)

    raw_cuts = [float(t) for t in (blueprint.get("cut_timestamps") or []) if isinstance(t, (int, float))]
    raw_cuts = sorted(t for t in raw_cuts if t > 0.25)
    ref_cpm = float(blueprint.get("cuts_per_min") or 0.0)
    ref_avg_shot = float(blueprint.get("avg_shot_duration_sec") or 0.0)

    if not raw_cuts and ref_cpm < 6.0:
        return snap_shots_to_beats(shots, beats, hook_duration)

    # For 40-50s Reels, keep effective shot cadence crisp inside ~2.2-2.9s (~15-19 distinct hard cuts, cpm >= 18).
    long_reel = hook_duration >= 30.0
    eff_min = max(min_shot_sec, 2.2) if long_reel else min_shot_sec
    eff_max = 2.90 if long_reel else 3.20

    target_cuts: list[float] = []
    if raw_cuts:
        ref_dur = float(blueprint.get("analyzed_duration_sec") or blueprint.get("duration_sec") or (raw_cuts[-1] + max(1.0, ref_avg_shot)))
        boundaries = [0.0, *raw_cuts, max(raw_cuts[-1] + 0.5, ref_dur)]
        raw_intervals = [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)]
        intervals = [clamp(iv, eff_min, eff_max) for iv in raw_intervals]
        cursor = 0.0
        idx = 0
        while len(target_cuts) < max_segments - 1:
            step = intervals[idx % len(intervals)]
            cursor += step
            if cursor >= hook_duration - min_shot_sec:
                break
            target_cuts.append(round(cursor, 3))
            idx += 1
    else:
        base_step = ref_avg_shot if ref_avg_shot > 0 else (60.0 / max(6.0, ref_cpm))
        step = clamp(base_step, eff_min, eff_max)
        cursor = step
        while cursor < hook_duration - min_shot_sec and len(target_cuts) < max_segments - 1:
            target_cuts.append(round(cursor, 3))
            cursor += step

    if not target_cuts:
        return snap_shots_to_beats(shots, beats, hook_duration)

    # Lightly snap cuts (+/- 0.20s) to nearby audio beats while maintaining min_shot_sec spacing.
    starts = [0.0]
    for raw_t in target_cuts:
        lo = starts[-1] + min_shot_sec
        hi = hook_duration - min_shot_sec
        if lo > hi:
            break
        ideal = clamp(raw_t, lo, hi)
        near = [b for b in beats if abs(b - ideal) <= 0.20 and lo <= b <= hi]
        chosen = min(near, key=lambda b: abs(b - ideal)) if near else ideal
        starts.append(round(chosen, 3))

    scheduled: list[dict] = []
    n_orig = len(shots)
    for i, start in enumerate(starts):
        end = hook_duration if i == len(starts) - 1 else starts[i + 1]
        base = dict(shots[i % n_orig])
        base.update(
            {
                "index": i + 1,
                "base_shot_idx": i % n_orig,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "duration_sec": round(end - start, 3),
                "camera_motion": _CAMERA_MOTION_CYCLE[i % len(_CAMERA_MOTION_CYCLE)],
                "blueprint_paced": True,
            }
        )
        scheduled.append(base)
    return scheduled


def _cover_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    rgb = img.convert("RGB")
    sw, sh = rgb.size
    tr = target_w / target_h
    sr = sw / sh
    if sr > tr:
        nw = int(sh * tr)
        rgb = rgb.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
    elif sr < tr:
        nh = int(sw / tr)
        rgb = rgb.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _choose_asset_mode(creative_plan: dict, render_config: dict) -> str:
    env_mode = os.getenv("ASSET_MODE", "").strip().lower()
    if env_mode in VALID_ASSET_MODES:
        return env_mode
    for candidate in (render_config.get("asset_mode"), creative_plan.get("asset_mode")):
        norm = str(candidate or "").strip().lower()
        if norm in VALID_ASSET_MODES:
            return norm
    return DEFAULT_ASSET_MODE


def _build_editorial_query(shot: dict, creative_plan: dict) -> str:
    raw_hint = str(shot.get("editorial_query") or "").strip()
    if raw_hint:
        return raw_hint[:100]
    raw_text = " ".join(
        [
            str(shot.get("metaphor_concept") or ""),
            str(shot.get("flux_prompt") or "")[:140],
            str(creative_plan.get("original_concept") or "")[:120],
        ]
    ).lower()
    tokens = re.findall(r"[a-z]{4,}", raw_text)
    keywords: list[str] = []
    for tok in tokens:
        if tok in _QUERY_STOPWORDS or tok in keywords:
            continue
        keywords.append(tok)
        if len(keywords) >= 4:
            break
    if not keywords:
        return "romantic oil painting chiaroscuro portrait"
    return " ".join(keywords)


def _download_image_from_url(url: str, timeout: int = 15) -> Optional[Image.Image]:
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": EDITORIAL_USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200 or not resp.content:
            return None
        decoded = Image.open(BytesIO(resp.content))
        decoded.load()
        if min(decoded.size) < 280:
            return None
        return decoded.convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def _fetch_public_domain_museum_art(
    query: str,
    count: int = 2,
    timeout: int = 12,
    skip_ids: Optional[set[str]] = None,
) -> list[tuple[Image.Image, str]]:
    """Query keyless public-domain Open Access museum APIs (Art Institute of Chicago -> Met fallback)."""
    results: list[tuple[Image.Image, str]] = []
    seen = set(skip_ids or set())
    headers = {"User-Agent": EDITORIAL_USER_AGENT}

    # 1. Art Institute of Chicago Open Access (IIIF public domain)
    try:
        resp = requests.get(
            ARTIC_SEARCH_URL,
            params={
                "q": query,
                "query[term][is_public_domain]": "true",
                "fields": "id,title,image_id",
                "limit": max(6, count * 3),
            },
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code == 200:
            payload = resp.json() or {}
            iiif_base = str(((payload.get("config") or {}).get("iiif_url")) or "https://www.artic.edu/iiif/2").rstrip("/")
            for item in payload.get("data") or []:
                image_id = str(item.get("image_id") or "").strip()
                if not image_id:
                    continue
                uid = f"artic:{image_id}"
                if uid in seen:
                    continue
                seen.add(uid)
                img_url = f"{iiif_base}/{image_id}/full/843,/0/default.jpg"
                img = _download_image_from_url(img_url, timeout=timeout)
                if img is not None:
                    results.append((img, uid))
                    if len(results) >= count:
                        return results
    except Exception as exc:  # noqa: BLE001
        print(f"[renderer] Art Institute search skipped ({exc}).")

    # 2. Metropolitan Museum of Art Open Access fallback
    try:
        search_resp = requests.get(
            MET_SEARCH_URL,
            params={"hasImages": "true", "isPublicDomain": "true", "q": query},
            headers=headers,
            timeout=timeout,
        )
        if search_resp.status_code == 200:
            object_ids = (search_resp.json() or {}).get("objectIDs") or []
            for oid in object_ids[: max(6, count * 3)]:
                uid = f"met:{oid}"
                if uid in seen:
                    continue
                seen.add(uid)
                obj_resp = requests.get(f"{MET_OBJECT_URL}/{oid}", headers=headers, timeout=timeout)
                if obj_resp.status_code != 200:
                    continue
                obj = obj_resp.json() or {}
                if not obj.get("isPublicDomain"):
                    continue
                img_url = str(obj.get("primaryImageSmall") or obj.get("primaryImage") or "").strip()
                img = _download_image_from_url(img_url, timeout=timeout)
                if img is not None:
                    results.append((img, uid))
                    if len(results) >= count:
                        return results
    except Exception as exc:  # noqa: BLE001
        print(f"[renderer] Met Museum search skipped ({exc}).")

    return results


def _fetch_editorial_stock_image(
    query: str,
    unsplash_key: str = "",
    pexels_key: str = "",
    count: int = 2,
    timeout: int = 12,
    skip_ids: Optional[set[str]] = None,
) -> list[tuple[Image.Image, str]]:
    """Fetch editorial fine-art/archival photos from Unsplash or Pexels when API keys are set."""
    results: list[tuple[Image.Image, str]] = []
    seen = set(skip_ids or set())
    editorial_q = f"{query} fine art archival vintage editorial"

    if unsplash_key:
        try:
            resp = requests.get(
                UNSPLASH_SEARCH_URL,
                params={"query": editorial_q, "orientation": "portrait", "per_page": max(4, count * 2)},
                headers={"Authorization": f"Client-ID {unsplash_key}", "User-Agent": EDITORIAL_USER_AGENT},
                timeout=timeout,
            )
            if resp.status_code == 200:
                for item in (resp.json() or {}).get("results") or []:
                    pid = f"unsplash:{item.get('id')}"
                    if not item.get("id") or pid in seen:
                        continue
                    seen.add(pid)
                    urls = item.get("urls") or {}
                    img_url = str(urls.get("regular") or urls.get("full") or "").strip()
                    img = _download_image_from_url(img_url, timeout=timeout)
                    if img is not None:
                        results.append((img, pid))
                        if len(results) >= count:
                            return results
        except Exception as exc:  # noqa: BLE001
            print(f"[renderer] Unsplash editorial fetch skipped ({exc}).")

    if pexels_key and len(results) < count:
        try:
            resp = requests.get(
                PEXELS_SEARCH_URL,
                params={"query": editorial_q, "orientation": "portrait", "per_page": max(4, count * 2)},
                headers={"Authorization": pexels_key, "User-Agent": EDITORIAL_USER_AGENT},
                timeout=timeout,
            )
            if resp.status_code == 200:
                for item in (resp.json() or {}).get("photos") or []:
                    pid = f"pexels:{item.get('id')}"
                    if not item.get("id") or pid in seen:
                        continue
                    seen.add(pid)
                    src = item.get("src") or {}
                    img_url = str(src.get("large2x") or src.get("large") or src.get("portrait") or "").strip()
                    img = _download_image_from_url(img_url, timeout=timeout)
                    if img is not None:
                        results.append((img, pid))
                        if len(results) >= count:
                            return results
        except Exception as exc:  # noqa: BLE001
            print(f"[renderer] Pexels editorial fetch skipped ({exc}).")

    return results


def _generate_paper_parchment_texture(palette: dict, w: int, h: int, dest_path: Path) -> Path:
    """Generate a tactile archival parchment/paper fiber + halftone grain texture offline."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # Low-frequency parchment blotches
    low = rng.normal(128.0, 22.0, (max(16, h // 32), max(16, w // 32))).astype(np.float32)
    low_img = Image.fromarray(np.clip(low, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BICUBIC)
    low_arr = np.asarray(low_img, dtype=np.float32)

    # Mid-frequency fibrous paper grain
    mid = rng.normal(0.0, 14.0, (max(32, h // 6), max(32, w // 6))).astype(np.float32)
    mid_img = Image.fromarray(np.clip(mid + 128.0, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR)
    mid_arr = np.asarray(mid_img, dtype=np.float32) - 128.0

    # Fine tooth / stipple noise + subtle horizontal laid-paper ribs
    fine = rng.normal(0.0, 10.5, (h, w)).astype(np.float32)
    y_idx = np.arange(h, dtype=np.float32)[:, None]
    ribs = np.sin(y_idx * (2.0 * np.pi / 7.0)) * 3.8

    luminance = np.clip(low_arr + mid_arr * 0.72 + fine * 0.65 + ribs, 24.0, 245.0)

    # Subtle warm archival tint nudged by palette primary/text
    text_rgb = np.array(parse_hex_color(palette.get("text", "#F4ECE0")), dtype=np.float32)
    pri_rgb = np.array(parse_hex_color(palette.get("primary", "#B8944A")), dtype=np.float32)
    tint = (0.72 * text_rgb + 0.28 * pri_rgb) / 255.0
    tint = np.clip(tint * 0.25 + 0.78, 0.72, 1.06)

    rgb = np.stack([luminance * tint[0], luminance * tint[1], luminance * tint[2]], axis=-1)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    # Delicate archival foxing specks and faint fiber scratches
    draw = ImageDraw.Draw(img, "RGBA")
    py_rng = random.Random(409)
    for _ in range(180):
        fx = py_rng.randint(0, w - 1)
        fy = py_rng.randint(0, h - 1)
        fr = py_rng.randint(1, 3)
        draw.ellipse((fx - fr, fy - fr, fx + fr, fy + fr), fill=(72, 56, 40, py_rng.randint(18, 42)))
    for _ in range(90):
        sx = py_rng.randint(0, w - 1)
        sy = py_rng.randint(0, h - 1)
        dx = py_rng.randint(-42, 42)
        dy = py_rng.randint(-12, 12)
        alpha = py_rng.randint(12, 28)
        col = (245, 238, 224, alpha) if py_rng.random() < 0.5 else (62, 48, 36, alpha)
        draw.line((sx, sy, sx + dx, sy + dy), fill=col, width=1)

    img.save(dest_path, format="JPEG", quality=88)
    return dest_path


def _prepare_collage_insert_image(
    source_img: Image.Image,
    target_w: int,
    target_h: int,
    palette: dict,
    shot_idx: int,
    secondary_crop: bool = False,
) -> Image.Image:
    """Create a high-contrast duotone/archival-graded midground cutout insert."""
    rgb = source_img.convert("RGB")
    if secondary_crop:
        sw, sh = rgb.size
        # Take an offset detail crop so midground insert feels distinct from background plane
        cw = max(120, int(sw * 0.66))
        ch = max(120, int(sh * 0.62))
        x_fracs = [0.08, 0.28, 0.16, 0.32]
        y_fracs = [0.10, 0.22, 0.28, 0.08]
        x0 = min(sw - cw, max(0, int(sw * x_fracs[shot_idx % len(x_fracs)])))
        y0 = min(sh - ch, max(0, int(sh * y_fracs[shot_idx % len(y_fracs)])))
        rgb = rgb.crop((x0, y0, x0 + cw, y0 + ch))

    cropped = _cover_crop(rgb, target_w, target_h)
    cropped = ImageEnhance.Contrast(cropped).enhance(1.18)
    cropped = ImageEnhance.Color(cropped).enhance(0.68)

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]

    shadow_rgb = np.array(parse_hex_color(palette.get("bg", "#101016")), dtype=np.float32) / 255.0
    high_rgb = (
        0.65 * (np.array(parse_hex_color(palette.get("text", "#F8F3EA")), dtype=np.float32) / 255.0)
        + 0.35 * (np.array(parse_hex_color(palette.get("accent", "#E3C070")), dtype=np.float32) / 255.0)
    )
    split_toned = shadow_rgb * (1.0 - lum) + high_rgb * lum
    blended = np.clip(arr * 0.66 + split_toned * 0.34, 0.0, 1.0)

    # Subtle inner vignette so insert sits richly inside ornate/museum frames
    yy = np.linspace(-1.0, 1.0, target_h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, target_w, dtype=np.float32)[None, :]
    radial = np.clip(np.sqrt(xx * xx + yy * yy) / 1.38, 0.0, 1.0)
    vig = (1.0 - 0.34 * (radial ** 2.2))[:, :, None]

    out = np.clip(blended * vig * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _procedural_scene(palette: dict, shot_idx: int, perspective: str, w: int, h: int) -> Image.Image:
    bg = np.array(parse_hex_color(palette.get("bg", "#101018")), dtype=np.float32)
    pri = np.array(parse_hex_color(palette.get("primary", "#B8944A")), dtype=np.float32)
    sec = np.array(parse_hex_color(palette.get("secondary", "#5B212A")), dtype=np.float32)
    acc = np.array(parse_hex_color(palette.get("accent", "#E3C070")), dtype=np.float32)

    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = random.Random(101 + shot_idx * 41)

    mix = np.clip(0.62 * y + 0.38 * (x if shot_idx % 2 == 0 else (1.0 - x)), 0.0, 1.0)[:, :, None]
    base = bg * (1.0 - mix * 0.65) + pri * (mix * 0.42)

    cx1, cy1 = rng.uniform(0.18, 0.82), rng.uniform(0.20, 0.65)
    cx2, cy2 = rng.uniform(0.18, 0.82), rng.uniform(0.45, 0.86)
    orb1 = np.exp(-(((x - cx1) / rng.uniform(0.28, 0.46)) ** 2 + ((y - cy1) / rng.uniform(0.24, 0.40)) ** 2))[:, :, None]
    orb2 = np.exp(-(((x - cx2) / rng.uniform(0.24, 0.40)) ** 2 + ((y - cy2) / rng.uniform(0.22, 0.36)) ** 2))[:, :, None]
    arr = np.clip(base + orb1 * sec * 0.38 + orb2 * acc * 0.28, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGBA")

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    acc_t = tuple(int(v) for v in acc)
    bg_t = tuple(int(v) for v in bg)

    if perspective == "overhead":
        for r in (0.18, 0.32, 0.48):
            rad = int(min(w, h) * r)
            d.ellipse((w // 2 - rad, h // 2 - rad, w // 2 + rad, h // 2 + rad), outline=(*acc_t, 56), width=3)
    elif perspective in {"wide_silhouette", "low_angle_tracking"}:
        horizon = int(h * rng.uniform(0.60, 0.74))
        d.rectangle((0, horizon, w, h), fill=(*bg_t, 180))
        d.ellipse((int(w * cx1) - 210, horizon - 210, int(w * cx1) + 210, horizon + 210), fill=(*acc_t, 64))
    elif perspective == "reflection_frame":
        for i in range(6):
            rx = int(w * (i + 0.5) / 6)
            d.rectangle((rx - 30, 0, rx + 30, h), fill=(*acc_t, rng.randint(14, 34)))
    else:
        for _ in range(24):
            bx = rng.randint(0, w)
            by = rng.randint(0, h)
            br = rng.randint(18, max(24, min(w, h) // 14))
            d.ellipse((bx - br, by - br, bx + br, by + br), fill=(*acc_t, rng.randint(18, 52)))

    ov = ov.filter(ImageFilter.GaussianBlur(radius=22))
    return Image.alpha_composite(img, ov).convert("RGB")


def _procedural_archival_scene(palette: dict, shot_idx: int, perspective: str, w: int, h: int) -> Image.Image:
    """Richer archival/painterly fallback scene with subtle orbital geometry, brushstrokes, and grain."""
    base_img = _procedural_scene(palette, shot_idx, perspective, w, h).convert("RGBA")
    acc = parse_hex_color(palette.get("accent", "#E3C070"))
    txt = parse_hex_color(palette.get("text", "#F8F3EA"))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    rng = random.Random(709 + shot_idx * 53)

    # Fine archival orbital & horizon geometry for editorial depth
    cx = int(w * rng.uniform(0.38, 0.62))
    cy = int(h * rng.uniform(0.32, 0.58))
    for r_frac, alpha in ((0.24, 34), (0.36, 22), (0.49, 14)):
        r = int(min(w, h) * r_frac)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(*acc, alpha), width=2)
    draw.line((0, cy, w, cy), fill=(*txt, 16), width=1)
    draw.line((cx, 0, cx, h), fill=(*txt, 14), width=1)

    # Subtle layered gouache/brushstroke arcs
    for _ in range(18):
        x0 = rng.randint(-w // 5, w)
        y0 = rng.randint(0, h)
        span_w = rng.randint(w // 4, w // 2)
        span_h = rng.randint(40, 180)
        color = acc if rng.random() < 0.45 else txt
        draw.arc(
            (x0, y0, x0 + span_w, y0 + span_h),
            start=rng.randint(0, 180),
            end=rng.randint(185, 355),
            fill=(*color, rng.randint(14, 28)),
            width=rng.randint(2, 6),
        )

    composited = Image.alpha_composite(base_img, overlay).convert("RGB")
    # Inject tactile archival stipple grain directly into offline fallback canvas
    arr = np.asarray(composited, dtype=np.float32)
    np_rng = np.random.default_rng(1300 + shot_idx)
    grain = np_rng.normal(0.0, 5.2, (h, w, 1)).astype(np.float32)
    return Image.fromarray(np.clip(arr + grain, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _insert_dimensions(vw: int, vh: int, cutout_shape: str) -> tuple[int, int]:
    is_landscape = vw > vh
    if cutout_shape == "oval_frame":
        w = int(vw * (0.28 if is_landscape else 0.54))
        h = int(w * 1.24)
    elif cutout_shape == "polaroid":
        w = int(vw * (0.28 if is_landscape else 0.58))
        h = int(w * 1.12)
    elif cutout_shape == "arch":
        w = int(vw * (0.28 if is_landscape else 0.58))
        h = int(w * 1.32)
    else:
        w = int(vw * (0.30 if is_landscape else 0.60))
        h = int(w * 1.22)
    w = max(240, min(680, w + (w % 2)))
    h = max(260, min(860, h + (h % 2)))
    return w, h


def _load_local_cutouts(cutouts_dir: Path) -> list[Path]:
    """Return sorted usable transparent PNG/WebP/image cutouts from assets/cutouts/."""
    if not cutouts_dir or not cutouts_dir.exists():
        return []
    return sorted(
        p
        for p in cutouts_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg"} and p.stat().st_size > 1_000
    )


def _composite_cutout_on_archival(
    cutout_path: Path,
    palette: dict,
    shot_idx: int,
    perspective: str,
    target_w: int,
    target_h: int,
) -> Image.Image:
    """Composite a local cutout over a textured archival plate so fallback scenes remain layered and never blank."""
    base = _procedural_archival_scene(palette, shot_idx, perspective, target_w, target_h).convert("RGBA")
    with Image.open(cutout_path) as raw:
        fg = raw.convert("RGBA")
    max_w = int(target_w * 0.78)
    max_h = int(target_h * 0.72)
    scale = min(max_w / max(1, fg.width), max_h / max(1, fg.height))
    nw = max(1, int(round(fg.width * scale)))
    nh = max(1, int(round(fg.height * scale)))
    fg = fg.resize((nw, nh), Image.Resampling.LANCZOS)
    px = (target_w - nw) // 2
    py = int((target_h - nh) * 0.46)
    base.alpha_composite(fg, dest=(px, py))
    return base.convert("RGB")


_TRANSITION_TO_SFX = {
    "whip_pan": ("whoosh.wav", "whoosh", 0.28),
    "flash": ("sub_hit.wav", "sub_hit", 0.30),
    "zoom_punch": ("sub_hit.wav", "sub_hit", 0.29),
    "hard_cut": ("paper_flip.wav", "paper_flip", 0.26),
}
_SFX_KIND_FILES = {
    "whoosh": "whoosh.wav",
    "riser": "riser.wav",
    "paper_flip": "paper_flip.wav",
    "sub_hit": "sub_hit.wav",
}


def _stage_seeded_textures_and_cutouts(
    media_dir: Path,
    textures_dir: Path = Path("assets/textures"),
    cutouts_dir: Path = Path("assets/cutouts"),
) -> tuple[dict[str, str], list[str]]:
    """Copy seeded overlay PNGs from assets/textures/ and transparent PNG cutouts from assets/cutouts/ into Remotion public media."""
    overlay_map: dict[str, str] = {}
    tex_out = media_dir / "textures"
    mapping = {
        "grainOverlaySrc": "film_grain_overlay.png",
        "lightLeakOverlaySrc": "warm_light_leak.png",
        "vignetteOverlaySrc": "torn_edge_vignette.png",
    }
    for prop_key, fname in mapping.items():
        src = textures_dir / fname
        if src.exists() and src.is_file() and src.stat().st_size > 100:
            tex_out.mkdir(parents=True, exist_ok=True)
            dst = tex_out / fname
            shutil.copy2(src, dst)
            overlay_map[prop_key] = f"media/textures/{fname}"

    staged_cutouts: list[str] = []
    usable = _load_local_cutouts(cutouts_dir)
    if usable:
        cut_out = media_dir / "cutouts"
        cut_out.mkdir(parents=True, exist_ok=True)
        for src in usable[:8]:
            dst = cut_out / src.name
            shutil.copy2(src, dst)
            staged_cutouts.append(f"media/cutouts/{src.name}")
    return overlay_map, staged_cutouts


def _make_blueprint_cut_variant(
    base_img: Image.Image,
    cut_idx: int,
    palette: dict[str, Any],
    target_w: int,
    target_h: int,
) -> Image.Image:
    """Create a visibly distinct framing/crop/grade plate so every blueprint hard cut reads as a new shot."""
    src = base_img.convert("RGB")
    w, h = src.size
    mode = cut_idx % 6
    if mode in {1, 3, 5}:
        src = ImageOps.mirror(src)
    # Tight asymmetric camera crops (extreme close-up / offset angle feel)
    crop_boxes = [
        (0.0, 0.0, 1.0, 1.0),
        (0.14, 0.06, 0.90, 0.80),
        (0.04, 0.16, 0.84, 0.96),
        (0.18, 0.14, 0.98, 0.94),
        (0.08, 0.02, 0.92, 0.78),
        (0.12, 0.12, 0.88, 0.88),
    ]
    x0f, y0f, x1f, y1f = crop_boxes[mode]
    cropped = src.crop((int(w * x0f), int(h * y0f), max(int(w * x0f) + 16, int(w * x1f)), max(int(h * y0f) + 16, int(h * y1f))))
    out = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Distinct editorial exposure/contrast/warmth shift across alternating cuts for strong scene delta
    arr = np.asarray(out, dtype=np.float32)
    pr, pg, pb = parse_hex_color(str(palette.get("primary") or "#B8944A"))
    ar, ag, ab = parse_hex_color(str(palette.get("accent") or "#E3C070"))
    tint = np.array(
        [pr, pg, pb] if cut_idx % 2 == 0 else [ar, ag, ab],
        dtype=np.float32,
    )
    mix_amt = 0.16 if cut_idx % 3 == 0 else 0.24
    bright_mult = (0.76, 1.18, 0.88, 1.24, 0.80, 1.12)[mode]
    mean_v = float(np.mean(arr))
    contrast_mult = (1.16, 1.08, 1.22, 1.06, 1.18, 1.12)[mode]
    arr = (arr - mean_v) * contrast_mult + mean_v
    arr = arr * (1.0 - mix_amt) + tint * mix_amt
    arr = arr * bright_mult
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _sample_norm_curve_py(curve: list[Any], norm_t: float, fallback: float = 0.5) -> float:
    vals = [float(v) for v in curve if isinstance(v, (int, float))]
    if len(vals) < 2:
        return fallback
    lo_v, hi_v = min(vals), max(vals)
    if hi_v - lo_v < 1e-4:
        return fallback
    pos = clamp(norm_t, 0.0, 1.0) * (len(vals) - 1)
    idx_lo = int(pos)
    idx_hi = min(len(vals) - 1, idx_lo + 1)
    frac = pos - idx_lo
    raw = vals[idx_lo] + (vals[idx_hi] - vals[idx_lo]) * frac
    return round(clamp((raw - lo_v) / (hi_v - lo_v), 0.0, 1.0), 3)


def _assign_scene_blocks_and_transitions(
    scenes: list[dict[str, Any]],
    drive_blueprint: Optional[dict[str, Any]],
    viral_blueprint: Optional[dict[str, Any]],
    asset_mode: str,
    staged_cutouts: list[str],
) -> list[dict[str, Any]]:
    """Assign alternating sceneBlock, energy-aligned transitionIn, and staged transparent cutoutSrc to each scene."""
    if not scenes:
        return []
    pacing_bp = viral_blueprint or drive_blueprint or {}
    style_bp = drive_blueprint or viral_blueprint or {}
    energy_curve = list((drive_blueprint or {}).get("motion_energy_curve") or pacing_bp.get("motion_energy_curve") or [])
    total_span = max(1.0, max(float(sc.get("end_sec") or 0.0) for sc in scenes))
    bp_transitions = list(pacing_bp.get("transition_types") or [])
    first_2s_motion = float(pacing_bp.get("first_2s_motion_energy") or 0.0)
    density_band = str(((style_bp.get("visual_density") or {}).get("density_band")) or "")
    high_tx = ["whip_pan", "flash", "zoom_punch"]
    block_cycle = ["EditorialTitleSlam", "MultiPlaneCollageScene", "AtmosphericDepthScene"]

    out: list[dict[str, Any]] = []
    prev_block = ""
    for idx, sc in enumerate(scenes):
        entry = dict(sc)
        st = float(entry.get("start_sec") or 0.0)
        en = float(entry.get("end_sec") or (st + 2.5))
        norm_mid = ((st + en) * 0.5) / total_span
        scene_energy = _sample_norm_curve_py(energy_curve, norm_mid, fallback=0.5)
        entry["sceneEnergy"] = scene_energy

        # Match nearest measured transition timestamp within +/- 0.8s, otherwise align transition punch to Drive curve energy
        matched_tx = ""
        if idx > 0 and bp_transitions:
            near = [t for t in bp_transitions if abs(float(t.get("time_sec") or 0.0) - st) <= 0.8]
            if near:
                matched_tx = str(min(near, key=lambda t: abs(float(t.get("time_sec") or 0.0) - st)).get("type") or "")
        if not matched_tx:
            if idx == 0:
                matched_tx = "flash" if (first_2s_motion >= 0.05 or scene_energy >= 0.55) else "zoom_punch"
            elif scene_energy >= 0.55:
                matched_tx = high_tx[idx % len(high_tx)]
            elif scene_energy <= 0.30:
                matched_tx = "hard_cut"
            else:
                matched_tx = "zoom_punch" if idx % 2 == 0 else "hard_cut"
        if matched_tx not in {"hard_cut", "whip_pan", "flash", "zoom_punch"}:
            matched_tx = "hard_cut"
        entry["transitionIn"] = matched_tx

        if entry.get("sceneBlock"):
            block = str(entry["sceneBlock"])
        elif idx == 0 and (first_2s_motion >= 0.04 or matched_tx in {"flash", "zoom_punch"}):
            block = "EditorialTitleSlam"
        elif asset_mode == "collage_editorial" or density_band == "layered_collage" or entry.get("foregroundSrc"):
            # Rotate all 3 distinct scene blocks so consecutive cuts visibly transform layout & framing.
            if len(scenes) >= 4:
                block = "MultiPlaneCollageScene" if idx % 3 == 1 else ("AtmosphericDepthScene" if idx % 3 == 2 else "EditorialTitleSlam")
            else:
                block = "AtmosphericDepthScene" if (len(scenes) >= 3 and idx % 3 == 2) else "MultiPlaneCollageScene"
        else:
            block = block_cycle[idx % len(block_cycle)]
        if prev_block and block == prev_block and len(scenes) >= 2:
            block = next(b for b in block_cycle if b != prev_block)
        prev_block = block
        entry["sceneBlock"] = block

        if staged_cutouts and block in {"MultiPlaneCollageScene", "AtmosphericDepthScene"}:
            entry["cutoutSrc"] = staged_cutouts[idx % len(staged_cutouts)]
        out.append(entry)

    # Guarantee block variety whenever there are >= 2 scenes.
    if len(out) >= 2 and len({s.get("sceneBlock") for s in out}) == 1:
        out[0]["sceneBlock"] = "EditorialTitleSlam" if out[0].get("sceneBlock") != "EditorialTitleSlam" else "MultiPlaneCollageScene"
    return out


def _build_sfx_events(
    scenes: list[dict[str, Any]],
    drive_blueprint: Optional[dict[str, Any]],
    viral_blueprint: Optional[dict[str, Any]],
    hook_duration: float,
    media_dir: Path,
    sfx_dir: Path = Path("assets/sfx"),
    max_events: Optional[int] = None,
    min_gap_sec: float = 0.65,
) -> list[dict[str, Any]]:
    """Stage seeded assets/sfx/*.wav files and map scene cuts (priority) + onset peaks to ducked Remotion <Audio> SFX (0.25-0.32)."""
    if not sfx_dir or not sfx_dir.exists() or hook_duration <= 0.6:
        return []
    eff_max_events = int(max_events) if max_events is not None else max(8, min(18, int(round(hook_duration / 2.8))))
    available: dict[str, Path] = {}
    for fname in set(_SFX_KIND_FILES.values()):
        cand = sfx_dir / fname
        if cand.exists() and cand.is_file() and cand.stat().st_size > 200:
            available[fname] = cand
    if not available:
        return []

    sfx_out = media_dir / "sfx"
    sfx_out.mkdir(parents=True, exist_ok=True)
    for fname, src in available.items():
        shutil.copy2(src, sfx_out / fname)

    candidates: list[tuple[int, float, str, str, float]] = []  # (priority, time_sec, fname, kind, vol)
    # 1. Opening impact cue (priority 0 — subtle ducked hit beneath track intro)
    if "sub_hit.wav" in available:
        candidates.append((0, 0.04, "sub_hit.wav", "sub_hit", 0.29))

    # 2. Scene cut transition SFX cues (priority 0 — aligned strictly to cuts)
    for sc in scenes[1:]:
        t_cut = float(sc.get("start_sec") or 0.0)
        tx = str(sc.get("transitionIn") or "hard_cut")
        fname, kind, vol = _TRANSITION_TO_SFX.get(tx, ("paper_flip.wav", "paper_flip", 0.26))
        if fname in available and 0.25 <= t_cut <= hook_duration - 0.35:
            candidates.append((0, round(t_cut, 3), fname, kind, vol))

    # 3. Pre-outro riser swell leading into the final white outro card (priority 0)
    if "riser.wav" in available and hook_duration >= 2.6:
        candidates.append((0, round(max(0.4, hook_duration - 1.55), 3), "riser.wav", "riser", 0.26))

    # 4. Blueprint-measured audio transient peaks (priority 1 — fills open gaps without overriding cuts)
    sfx_bp = viral_blueprint if (viral_blueprint and viral_blueprint.get("sfx_timestamps")) else (drive_blueprint or {})
    for peak in list(sfx_bp.get("sfx_timestamps") or [])[:16]:
        ts = float(peak.get("time_sec") or 0.0)
        if not (0.20 <= ts <= hook_duration - 0.30):
            continue
        kind = str(peak.get("sfx_kind") or "whoosh")
        fname = _SFX_KIND_FILES.get(kind, "whoosh.wav")
        if fname not in available:
            continue
        strength = clamp(float(peak.get("strength") or 0.5), 0.2, 1.0)
        vol = round(0.25 + 0.06 * strength, 3)
        candidates.append((1, round(ts, 3), fname, kind, vol))

    # Select priority-0 cut cues first so nearby transients never swallow scene cuts, then fill remaining gaps.
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen: list[dict[str, Any]] = []
    for _prio, ts, fname, kind, vol in candidates:
        if len(chosen) >= eff_max_events:
            break
        if any(abs(ts - ev["time_sec"]) < min_gap_sec for ev in chosen):
            continue
        chosen.append(
            {
                "time_sec": round(clamp(ts, 0.0, max(0.0, hook_duration - 0.15)), 3),
                "src": f"media/sfx/{fname}",
                "sfx_kind": kind,
                "volume": round(clamp(vol, 0.25, 0.32), 3),
            }
        )
    chosen.sort(key=lambda ev: ev["time_sec"])
    return chosen


def _prepare_dropin_video_clips(
    clips_dir: Path,
    shots: list[dict],
    palette: dict,
    vw: int,
    vh: int,
    fps: int,
    media_dir: Path,
    cross_dissolve_sec: float = CROSS_DISSOLVE_SEC,
    asset_mode: str = DEFAULT_ASSET_MODE,
    creative_plan: Optional[dict] = None,
    frame_style: str = "ornate_gold",
    unsplash_key: str = "",
    pexels_key: str = "",
) -> list[dict[str, Any]]:
    """Auto-trim, crop/scale, color-grade, and strip audio from drop-in clips in assets/clips/."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not clips_dir.exists():
        return []

    found = sorted(
        p for p in clips_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"} and p.stat().st_size > 20_000
    )
    if not found:
        return []

    acc_r, acc_g, acc_b = parse_hex_color(palette.get("accent", "#E3C070"))
    # Subtle palette shift toward Reel accent color
    rm = round(((acc_r / 255.0) - 0.5) * 0.14, 3)
    gm = round(((acc_g / 255.0) - 0.5) * 0.14, 3)
    bm = round(((acc_b / 255.0) - 0.5) * 0.14, 3)

    use_collage = asset_mode == "collage_editorial"
    used_ids: set[str] = set()
    scenes: list[dict[str, Any]] = []
    for idx, shot in enumerate(shots):
        clip = found[idx % len(found)]
        clip_dur = max(0.5, float(shot["duration_sec"]) + cross_dissolve_sec + 0.25)
        out_name = f"clip_{idx}.mp4"
        out_file = media_dir / out_name
        vf = (
            f"scale={vw}:{vh}:force_original_aspect_ratio=increase,"
            f"crop={vw}:{vh},fps={fps},"
            f"eq=contrast=1.06:brightness=-0.04:saturation=0.90,"
            f"colorbalance=rm={rm}:gm={gm}:bm={bm}"
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                "-i",
                str(clip),
                "-t",
                f"{clip_dur:.3f}",
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                str(out_file),
            ],
            check=True,
        )
        scene_entry: dict[str, Any] = {
            "index": shot["index"],
            "kind": "video",
            "src": f"media/{out_name}",
            "start_sec": shot["start_sec"],
            "end_sec": shot["end_sec"],
            "duration_sec": shot["duration_sec"],
            "camera_motion": shot.get("camera_motion", "zoom_in"),
            "assetSource": "dropin_video",
        }
        if use_collage:
            cutout_shape = CUTOUT_SHAPES[idx % len(CUTOUT_SHAPES)]
            scene_frame_style = frame_style if frame_style in FRAME_STYLES else FRAME_STYLES[idx % len(FRAME_STYLES)]
            query = _build_editorial_query(shot, creative_plan or {})
            inserts = _fetch_public_domain_museum_art(query, count=1, skip_ids=used_ids)
            if not inserts and (unsplash_key or pexels_key):
                inserts = _fetch_editorial_stock_image(
                    query, unsplash_key=unsplash_key, pexels_key=pexels_key, count=1, skip_ids=used_ids
                )
            scene_entry["cutoutShape"] = cutout_shape
            scene_entry["frameStyle"] = scene_frame_style
            scene_entry["parallaxFactor"] = round(1.36 + (idx % 3) * 0.09, 2)
            scene_entry["accentLabel"] = f"PLATE {ROMAN_NUMERALS[idx % len(ROMAN_NUMERALS)]}"
            if inserts:
                insert_img, insert_uid = inserts[0]
                used_ids.add(insert_uid)
                iw, ih = _insert_dimensions(vw, vh, cutout_shape)
                graded = _prepare_collage_insert_image(insert_img, iw, ih, palette, idx, secondary_crop=False)
                insert_name = f"insert_{idx}.jpg"
                graded.save(media_dir / insert_name, format="JPEG", quality=90)
                scene_entry["foregroundSrc"] = f"media/{insert_name}"
                scene_entry["assetSource"] = f"dropin_video+{insert_uid.split(':')[0]}"
        scenes.append(scene_entry)
    print(f"[renderer] Prepared {len(scenes)} graded video clip scene(s) from {clips_dir} ({len(found)} source clip(s)).")
    return scenes


def _prepare_artwork_scenes(
    shots: list[dict],
    creative_plan: dict,
    cf_account_id: str,
    cf_api_token: str,
    vw: int,
    vh: int,
    fw: int,
    fh: int,
    media_dir: Path,
    asset_mode: str = DEFAULT_ASSET_MODE,
    unsplash_key: str = "",
    pexels_key: str = "",
    frame_style: str = "ornate_gold",
    cutouts_dir: Path = Path("assets/cutouts"),
) -> tuple[list[dict[str, Any]], str]:
    target_w = int(round(vw * BG_HEADROOM))
    target_h = int(round(vh * BG_HEADROOM))
    target_w += target_w % 2
    target_h += target_h % 2

    model_name = os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip() or "@cf/black-forest-labs/flux-1-schnell"
    strict_visuals = env_bool("STRICT_VISUALS", default=False)
    palette = creative_plan.get("color_palette") or {}
    use_collage = asset_mode == "collage_editorial"

    scenes: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    used_external_ids: set[str] = set()
    museum_cache: dict[str, list[tuple[Image.Image, str]]] = {}
    prepared_base_shots: dict[int, tuple[Image.Image, str, str, Optional[Image.Image], str]] = {}
    local_cutouts = _load_local_cutouts(cutouts_dir)
    cf_rate_limited = False

    def bump(tag: str) -> None:
        source_counts[tag] = source_counts.get(tag, 0) + 1

    for idx, shot in enumerate(shots):
        img: Optional[Image.Image] = None
        bg_source = ""
        insert_raw: Optional[Image.Image] = None
        insert_source = ""
        query = _build_editorial_query(shot, creative_plan)
        base_idx = shot.get("base_shot_idx")
        reused_base = prepared_base_shots.get(int(base_idx)) if isinstance(base_idx, int) else None
        if reused_base is not None:
            base_img, _base_src_name, base_bg_source, base_insert_raw, base_insert_source = reused_base
            variant_img = _make_blueprint_cut_variant(base_img, idx, palette, target_w, target_h)
            variant_name = f"scene_{idx}.jpg"
            variant_img.save(media_dir / variant_name, format="JPEG", quality=92)
            scene_entry: dict[str, Any] = {
                "index": shot["index"],
                "kind": "image",
                "src": f"media/{variant_name}",
                "start_sec": shot["start_sec"],
                "end_sec": shot["end_sec"],
                "duration_sec": shot["duration_sec"],
                "camera_motion": shot.get("camera_motion", "zoom_in"),
                "assetSource": f"{base_bg_source}:blueprint_cut",
            }
            if use_collage:
                cutout_shape = CUTOUT_SHAPES[idx % len(CUTOUT_SHAPES)]
                scene_frame_style = frame_style if frame_style in FRAME_STYLES else FRAME_STYLES[idx % len(FRAME_STYLES)]
                iw, ih = _insert_dimensions(vw, vh, cutout_shape)
                if base_insert_raw is not None:
                    insert_img = _prepare_collage_insert_image(base_insert_raw, iw, ih, palette, idx, secondary_crop=True)
                    combined_source = f"{base_bg_source}+{base_insert_source}:cut"
                else:
                    insert_img = _prepare_collage_insert_image(base_img, iw, ih, palette, idx, secondary_crop=True)
                    combined_source = f"{base_bg_source}+detail_plate:cut"
                insert_name = f"insert_{idx}.jpg"
                insert_img.save(media_dir / insert_name, format="JPEG", quality=90)
                scene_entry["foregroundSrc"] = f"media/{insert_name}"
                scene_entry["cutoutShape"] = cutout_shape
                scene_entry["frameStyle"] = scene_frame_style
                scene_entry["parallaxFactor"] = round(1.36 + (idx % 3) * 0.09, 2)
                scene_entry["accentLabel"] = f"PLATE {ROMAN_NUMERALS[idx % len(ROMAN_NUMERALS)]}"
                scene_entry["assetSource"] = combined_source
            scenes.append(scene_entry)
            continue

        # 1. Primary background plane: Cloudflare FLUX (enriched for archival collage depth)
        if cf_account_id and cf_api_token and not cf_rate_limited:
            url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/ai/run/{model_name}"
            headers = {"Authorization": f"Bearer {cf_api_token}", "Content-Type": "application/json"}
            prompt_str = str(shot["flux_prompt"])
            if use_collage and "archival" not in prompt_str.lower():
                prompt_str = (
                    f"{prompt_str} Fine-art editorial archival collage aesthetic, layered chiaroscuro depth, "
                    "no text, no words, no letters, no watermark."
                )
            prompt_str = prompt_str[:2000]
            for attempt_idx, payload in enumerate(
                [{"prompt": prompt_str, "steps": 4, "width": fw, "height": fh}, {"prompt": prompt_str, "steps": 4}]
            ):
                try:
                    print(f"[renderer] FLUX shot {shot['index']}/{len(shots)} ({fw}x{fh}, try {attempt_idx + 1})...")
                    resp = requests.post(url, headers=headers, json=payload, timeout=120)
                    if resp.status_code == 429:
                        cf_rate_limited = True
                        print(
                            f"[renderer] FLUX shot {shot['index']} hit HTTP 429 rate limit; "
                            "skipping FLUX for remaining shots and falling back to Unsplash / local cutouts / archival plates."
                        )
                        break
                    if resp.status_code == 400 and attempt_idx == 0:
                        continue
                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "").lower()
                    if ctype.startswith("image/"):
                        raw_bytes = resp.content
                    else:
                        data = resp.json()
                        if data.get("success") is False:
                            raise RuntimeError(f"Cloudflare error: {data.get('errors')}")
                        b64 = (data.get("result") or {}).get("image") or data.get("image")
                        if not b64:
                            raise RuntimeError("Missing result.image in Cloudflare response.")
                        if "," in b64 and b64.lstrip().startswith("data:"):
                            b64 = b64.split(",", 1)[1]
                        raw_bytes = base64.b64decode(b64)
                    decoded = Image.open(BytesIO(raw_bytes))
                    decoded.load()
                    img = _cover_crop(decoded, target_w, target_h)
                    bg_source = "cloudflare_flux"
                    break
                except Exception as exc:  # noqa: BLE001
                    if "429" in str(exc):
                        cf_rate_limited = True
                        print(
                            f"[renderer] FLUX shot {shot['index']} rate-limited ({exc}); "
                            "falling back to Unsplash / local cutouts / archival plates."
                        )
                        break
                    if attempt_idx == 1:
                        print(f"[renderer] FLUX shot {shot['index']} failed ({exc}); trying editorial/museum/cutout fallback.")

        # 2. Secondary fallback: UNSPLASH_ACCESS_KEY (and optional PEXELS_API_KEY) in any asset mode
        editorial_pool: list[tuple[Image.Image, str]] = []
        if (unsplash_key or pexels_key) and (img is None or (use_collage and insert_raw is None)):
            need_editorial = (2 if use_collage else 1) if img is None else 1
            editorial_pool = _fetch_editorial_stock_image(
                query,
                unsplash_key=unsplash_key,
                pexels_key=pexels_key,
                count=need_editorial,
                skip_ids=used_external_ids,
            )
            if img is None and editorial_pool:
                cand_img, cand_uid = editorial_pool.pop(0)
                used_external_ids.add(cand_uid)
                img = _cover_crop(cand_img, target_w, target_h)
                bg_source = cand_uid.split(":")[0]
            if use_collage and insert_raw is None and editorial_pool:
                ins_img, ins_uid = editorial_pool.pop(0)
                used_external_ids.add(ins_uid)
                insert_raw = ins_img
                insert_source = ins_uid.split(":")[0]

        # 3. Keyless public-domain museum Open Access artwork (Art Institute of Chicago / Met Museum)
        if use_collage and (img is None or insert_raw is None):
            cached = museum_cache.get(query)
            if cached is None:
                cached = _fetch_public_domain_museum_art(query, count=2, skip_ids=used_external_ids)
                museum_cache[query] = list(cached)
            while cached and img is None:
                cand_img, cand_uid = cached.pop(0)
                if cand_uid in used_external_ids:
                    continue
                used_external_ids.add(cand_uid)
                img = _cover_crop(cand_img, target_w, target_h)
                bg_source = cand_uid.split(":")[0]
            while cached and insert_raw is None:
                ins_img, ins_uid = cached.pop(0)
                if ins_uid in used_external_ids:
                    continue
                used_external_ids.add(ins_uid)
                insert_raw = ins_img
                insert_source = ins_uid.split(":")[0]

        # 4. Local cutouts fallback (assets/cutouts/*.png|webp|jpg) before procedural archival canvas
        if local_cutouts and (img is None or (use_collage and insert_raw is None)):
            if img is None:
                cut_path = local_cutouts[idx % len(local_cutouts)]
                try:
                    img = _composite_cutout_on_archival(
                        cut_path, palette, shot["index"], shot.get("camera_perspective", "extreme_close_up"), target_w, target_h
                    )
                    bg_source = "local_cutout"
                except Exception as exc:  # noqa: BLE001
                    print(f"[renderer] Local cutout background failed for {cut_path.name}: {exc}")
            if use_collage and insert_raw is None:
                ins_cut_path = local_cutouts[(idx + 1) % len(local_cutouts)]
                try:
                    with Image.open(ins_cut_path) as raw_cut:
                        rgba_cut = raw_cut.convert("RGBA")
                        plate_bg = Image.new("RGBA", rgba_cut.size, (*parse_hex_color(palette.get("bg", "#0D0B0E")), 255))
                        plate_bg.alpha_composite(rgba_cut)
                        insert_raw = plate_bg.convert("RGB")
                        insert_source = "local_cutout"
                except Exception as exc:  # noqa: BLE001
                    print(f"[renderer] Local cutout insert failed for {ins_cut_path.name}: {exc}")

        # 5. Strict check or upgraded offline archival fallback (guarantees a scene is never blank)
        if img is None:
            if strict_visuals:
                raise RuntimeError(
                    f"No remote artwork or local cutout available for shot {shot['index']} (STRICT_VISUALS=true)."
                )
            img = _procedural_archival_scene(
                palette, shot["index"], shot.get("camera_perspective", "extreme_close_up"), target_w, target_h
            )
            bg_source = "procedural_archival"

        out_name = f"scene_{idx}.jpg"
        img.save(media_dir / out_name, format="JPEG", quality=92)
        bump(bg_source)
        if isinstance(base_idx, int):
            prepared_base_shots[int(base_idx)] = (img, out_name, bg_source, insert_raw, insert_source)

        scene_entry = {
            "index": shot["index"],
            "kind": "image",
            "src": f"media/{out_name}",
            "start_sec": shot["start_sec"],
            "end_sec": shot["end_sec"],
            "duration_sec": shot["duration_sec"],
            "camera_motion": shot.get("camera_motion", "zoom_in"),
            "assetSource": bg_source,
        }

        if use_collage:
            cutout_shape = CUTOUT_SHAPES[idx % len(CUTOUT_SHAPES)]
            scene_frame_style = frame_style if frame_style in FRAME_STYLES else FRAME_STYLES[idx % len(FRAME_STYLES)]
            iw, ih = _insert_dimensions(vw, vh, cutout_shape)
            if insert_raw is not None:
                insert_img = _prepare_collage_insert_image(insert_raw, iw, ih, palette, idx, secondary_crop=False)
                combined_source = f"{bg_source}+{insert_source}"
            else:
                insert_img = _prepare_collage_insert_image(img, iw, ih, palette, idx, secondary_crop=True)
                combined_source = f"{bg_source}+detail_plate"
            insert_name = f"insert_{idx}.jpg"
            insert_img.save(media_dir / insert_name, format="JPEG", quality=90)
            scene_entry["foregroundSrc"] = f"media/{insert_name}"
            scene_entry["cutoutShape"] = cutout_shape
            scene_entry["frameStyle"] = scene_frame_style
            scene_entry["parallaxFactor"] = round(1.36 + (idx % 3) * 0.09, 2)
            scene_entry["accentLabel"] = f"PLATE {ROMAN_NUMERALS[idx % len(ROMAN_NUMERALS)]}"
            scene_entry["assetSource"] = combined_source

        scenes.append(scene_entry)

    source = ",".join(f"{k}:{v}" for k, v in sorted(source_counts.items())) or "procedural_archival"
    print(f"[renderer] Prepared {len(scenes)} {asset_mode} scene(s) ({source}).")
    return scenes, source


def _encode_audio_for_remotion(mastered_wav: Path, total_dur: float, out_m4a: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(mastered_wav),
            "-filter_complex",
            f"[0:a]apad=whole_dur={total_dur:.3f}[aout]",
            "-map",
            "[aout]",
            "-t",
            f"{total_dur:.3f}",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out_m4a),
        ],
        check=True,
    )


def _verify_video(video_path: Path) -> dict:
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Output video missing or empty: {video_path}")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {"path": str(video_path), "size_bytes": video_path.stat().st_size}
    probe = json.loads(
        subprocess.check_output(
            [ffprobe_bin, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video_path)],
            text=True,
            encoding="utf-8",
        )
    )
    streams = probe.get("streams") or []
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vs or not aus:
        raise RuntimeError(f"Rendered video missing stream (video={bool(vs)}, audio={bool(aus)}).")
    summary = {
        "path": str(video_path),
        "size_bytes": video_path.stat().st_size,
        "duration_sec": round(float((probe.get("format") or {}).get("duration") or 0.0), 3),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "video_codec": vs.get("codec_name"),
        "audio_codec": aus.get("codec_name"),
    }
    print(f"[renderer] Verified Remotion MP4: {json.dumps(summary)}")
    return summary


def _cfg_num(cfg: dict[str, Any], key: str, default: float) -> float:
    val = cfg.get(key)
    if val is None:
        return float(default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def run(
    track_info: dict,
    metaphor_plan: dict,
    hook_plan: dict,
    creative_plan: dict,
    output_path: Path = Path("output/reel.mp4"),
    cf_account_id: str = "",
    cf_api_token: str = "",
    tmp_dir: Path = Path("output/.tmp"),
    mastered_audio_path: Optional[Path] = None,
    lyrics_data: Optional[dict[str, Any]] = None,
    clips_dir: Path = Path("assets/clips"),
    remotion_dir: Path = Path("remotion"),
    props_out_path: Path = Path("output/remotion_props.json"),
    render_config: Optional[dict[str, Any]] = None,
    reuse_existing_media: bool = False,
    drive_blueprint: Optional[dict[str, Any]] = None,
    viral_blueprint: Optional[dict[str, Any]] = None,
    cutouts_dir: Path = Path("assets/cutouts"),
    textures_dir: Path = Path("assets/textures"),
    sfx_dir: Path = Path("assets/sfx"),
) -> dict:
    """Prepare media assets & word-synced props and render output/reel.mp4 with Remotion."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rcfg = dict(render_config) if render_config is not None else (load_json(Path("data/render_config.json"), default={}) or {})
    cross_dissolve_sec = max(0.35, min(1.1, _cfg_num(rcfg, "cross_dissolve_sec", CROSS_DISSOLVE_SEC)))
    grain_strength = max(0.02, min(0.14, _cfg_num(rcfg, "grain_strength", float(creative_plan.get("grain_strength") if creative_plan.get("grain_strength") is not None else 0.06))))
    vignette_strength = max(0.2, min(0.75, _cfg_num(rcfg, "vignette_strength", float(creative_plan.get("vignette_strength") if creative_plan.get("vignette_strength") is not None else 0.42))))
    glow_intensity = max(0.02, min(0.4, _cfg_num(rcfg, "glow_intensity", 0.16)))
    light_leak_opacity = max(0.0, min(0.35, _cfg_num(rcfg, "light_leak_opacity", 0.14)))
    scrim_opacity = max(0.1, min(0.75, _cfg_num(rcfg, "scrim_opacity", 0.36)))
    font_size_scale = max(0.72, min(1.4, _cfg_num(rcfg, "font_size_scale", 1.0)))
    word_gap_em = max(0.24, min(0.7, _cfg_num(rcfg, "word_gap_em", 0.36)))
    active_word_scale = max(1.01, min(1.30, _cfg_num(rcfg, "active_word_scale", 1.18)))
    ken_burns_zoom = max(1.06, min(1.26, _cfg_num(rcfg, "ken_burns_zoom", 1.13)))
    particle_count = max(0, min(40, int(round(_cfg_num(rcfg, "particle_count", 18)))))
    micro_hook_dur = max(0.8, min(3.0, _cfg_num(rcfg, "hook_micro_duration_sec", float(hook_plan.get("micro_hook_duration_sec") or 1.8))))
    asset_mode = _choose_asset_mode(creative_plan, rcfg)
    frame_style = str(rcfg.get("frame_style") or creative_plan.get("frame_style") or "ornate_gold").strip()
    if frame_style not in {*FRAME_STYLES, "none"}:
        frame_style = "ornate_gold"
    paper_texture_opacity = max(0.0, min(0.45, _cfg_num(rcfg, "paper_texture_opacity", 0.20)))
    unsplash_key = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()
    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    palette, palette_adopted = _adopt_blueprint_palette(dict(creative_plan.get("color_palette") or {}), drive_blueprint)
    plan_for_render = {**creative_plan, "color_palette": palette}
    pacing_bp = viral_blueprint or drive_blueprint
    pacing_cpm = float((pacing_bp or {}).get("cuts_per_min") or 0.0)
    if pacing_cpm >= 28.0:
        cross_dissolve_sec = min(cross_dissolve_sec, 0.10)
    elif pacing_cpm >= 10.0 or pacing_bp:
        cross_dissolve_sec = min(cross_dissolve_sec, 0.12)
    if palette_adopted:
        print(f"[renderer] Adopted measured Drive blueprint palette: {palette}")

    # 1. Master audio (reuse pre-mastered WAV if main.py already ran it before lyric_sync)
    if mastered_audio_path and mastered_audio_path.exists():
        mastered_wav = mastered_audio_path
        hook_duration = probe_duration(mastered_wav)
    else:
        raw_audio = Path(track_info["raw_audio_path"])
        mastered_wav = tmp_dir / "hook_mastered.wav"
        hook_duration = master_audio(raw_audio, creative_plan.get("audio_mode", "original"), mastered_wav)

    # 2. Detect beats & schedule scene cuts (executing viral/drive blueprint cadence when available)
    beats, beat_source = detect_beats(mastered_wav, hook_duration)
    if pacing_bp:
        shots = _build_blueprint_cut_schedule(creative_plan["shots"], pacing_bp, beats, hook_duration)
        print(
            f"[renderer] Scheduled {len(shots)} blueprint-paced segment(s) "
            f"(source={'viral' if viral_blueprint else 'drive'}, ref_cpm={pacing_cpm:.1f}, dissolve={cross_dissolve_sec:.2f}s)."
        )
    else:
        shots = snap_shots_to_beats(creative_plan["shots"], beats, hook_duration)
    creative_plan["shots"] = shots
    blueprint_sig = json.dumps(
        {
            "drive_src": (drive_blueprint or {}).get("source_video"),
            "viral_src": (viral_blueprint or {}).get("source_video"),
            "shot_count": len(shots),
            "cuts": [s["start_sec"] for s in shots],
            "bg": palette.get("bg"),
            "textures": sorted(p.name for p in textures_dir.glob("*.png")) if textures_dir.exists() else [],
            "sfx": sorted(p.name for p in sfx_dir.glob("*.wav")) if sfx_dir.exists() else [],
            "cutouts": [p.name for p in _load_local_cutouts(cutouts_dir)[:8]],
        },
        sort_keys=True,
    )

    fps = max(24, min(60, int(os.getenv("REEL_FPS", "30") or 30)))
    outro_dur = max(1.0, min(2.4, _cfg_num(rcfg, "outro_duration_sec", float(creative_plan.get("outro_duration_sec") or 1.4))))
    total_dur = hook_duration + outro_dur

    aspect_mode = str(creative_plan.get("aspect_ratio_mode") or rcfg.get("aspect_ratio_mode") or "full_9_16")
    if aspect_mode not in {"full_9_16", "letterbox_16_9", "rotated_16_9"}:
        aspect_mode = "full_9_16"
    if aspect_mode == "full_9_16":
        vw, vh, fw, fh = OUT_W, OUT_H, 576, 1024
    elif aspect_mode == "letterbox_16_9":
        vw, vh, fw, fh = LETTERBOX_W, LETTERBOX_H, 1024, 576
    else:
        vw, vh, fw, fh = ROTATED_W, ROTATED_H, 1024, 576

    # 3. Clean & stage remotion/public/media/ (or reuse during retry loop for apples-to-apples tuning)
    media_dir = remotion_dir / "public" / "media"
    media_meta_path = media_dir / "media_meta.json"
    reused = False
    scenes: list[dict[str, Any]] = []
    visual_source = ""
    paper_texture_src = ""
    overlay_map: dict[str, str] = {}
    sfx_events: list[dict[str, Any]] = []

    if reuse_existing_media and media_meta_path.exists():
        meta = load_json(media_meta_path, default={}) or {}
        cached_scenes = meta.get("scenes") or []
        cached_overlays = dict(meta.get("overlay_map") or {})
        cached_sfx = list(meta.get("sfx_events") or [])
        audio_m4a = media_dir / "audio_mastered.m4a"
        cached_paper = str(meta.get("paper_texture_src") or "")
        paper_ok = (not cached_paper) or (remotion_dir / "public" / cached_paper).exists()
        inserts_ok = all(
            (not sc.get("foregroundSrc")) or (remotion_dir / "public" / str(sc["foregroundSrc"])).exists()
            for sc in cached_scenes
        )
        cutouts_ok = all(
            (not sc.get("cutoutSrc")) or (remotion_dir / "public" / str(sc["cutoutSrc"])).exists()
            for sc in cached_scenes
        )
        overlays_ok = all((remotion_dir / "public" / str(p)).exists() for p in cached_overlays.values())
        sfx_ok = all((remotion_dir / "public" / str(ev.get("src") or "")).exists() for ev in cached_sfx)
        files_ok = (
            meta.get("aspect_mode") == aspect_mode
            and meta.get("asset_mode", DEFAULT_ASSET_MODE) == asset_mode
            and meta.get("blueprint_sig") == blueprint_sig
            and len(cached_scenes) == len(shots)
            and audio_m4a.exists()
            and paper_ok
            and inserts_ok
            and cutouts_ok
            and overlays_ok
            and sfx_ok
            and all((remotion_dir / "public" / str(sc.get("src") or "")).exists() for sc in cached_scenes)
            and abs(float(meta.get("total_dur") or 0.0) - total_dur) < 0.05
        )
        if files_ok:
            scenes = cached_scenes
            paper_texture_src = cached_paper
            overlay_map = cached_overlays
            sfx_events = cached_sfx
            visual_source = f"{meta.get('visual_source', 'cached')}:reused"
            reused = True
            print(f"[renderer] Reusing staged media assets ({visual_source}, aspect={aspect_mode}, mode={asset_mode}).")

    if not reused:
        if media_dir.exists():
            shutil.rmtree(media_dir)
        media_dir.mkdir(parents=True, exist_ok=True)

        audio_m4a = media_dir / "audio_mastered.m4a"
        _encode_audio_for_remotion(mastered_wav, total_dur, audio_m4a)

        if asset_mode == "collage_editorial":
            tex_file = media_dir / "paper_texture.jpg"
            _generate_paper_parchment_texture(palette, vw, vh, tex_file)
            paper_texture_src = "media/paper_texture.jpg"

        overlay_map, staged_cutouts = _stage_seeded_textures_and_cutouts(
            media_dir,
            textures_dir=textures_dir,
            cutouts_dir=cutouts_dir,
        )

        # Drop-in video clips take priority over generated/fetched background artwork
        scenes = _prepare_dropin_video_clips(
            clips_dir,
            shots,
            palette,
            vw,
            vh,
            fps,
            media_dir,
            cross_dissolve_sec=cross_dissolve_sec,
            asset_mode=asset_mode,
            creative_plan=plan_for_render,
            frame_style=frame_style,
            unsplash_key=unsplash_key,
            pexels_key=pexels_key,
        )
        if scenes:
            visual_source = f"dropin_clips:{len(scenes)}"
        else:
            scenes, visual_source = _prepare_artwork_scenes(
                shots,
                plan_for_render,
                cf_account_id,
                cf_api_token,
                vw,
                vh,
                fw,
                fh,
                media_dir,
                asset_mode=asset_mode,
                unsplash_key=unsplash_key,
                pexels_key=pexels_key,
                frame_style=frame_style,
                cutouts_dir=cutouts_dir,
            )

        scenes = _assign_scene_blocks_and_transitions(
            scenes,
            drive_blueprint=drive_blueprint,
            viral_blueprint=viral_blueprint,
            asset_mode=asset_mode,
            staged_cutouts=staged_cutouts,
        )
        sfx_events = _build_sfx_events(
            scenes,
            drive_blueprint=drive_blueprint,
            viral_blueprint=viral_blueprint,
            hook_duration=hook_duration,
            media_dir=media_dir,
            sfx_dir=sfx_dir,
        )
        if overlay_map or sfx_events:
            print(
                f"[renderer] Staged seeded overlays={sorted(overlay_map.keys())}, "
                f"cutouts={len(staged_cutouts)}, sfx_events={len(sfx_events)}."
            )

        save_json(
            media_meta_path,
            {
                "aspect_mode": aspect_mode,
                "asset_mode": asset_mode,
                "frame_style": frame_style,
                "blueprint_sig": blueprint_sig,
                "paper_texture_src": paper_texture_src,
                "overlay_map": overlay_map,
                "sfx_events": sfx_events,
                "total_dur": round(total_dur, 3),
                "visual_source": visual_source,
                "scenes": scenes,
            },
        )

    # 4. Exact word-level synced phrases from lyric_sync (never hallucinated duplicates)
    phrases = (lyrics_data or {}).get("phrases") or []
    if not phrases:
        phrases = [
            {
                "index": s["index"],
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "duration_sec": s["duration_sec"],
                "text": s["lyric"],
                "words": [],
            }
            for s in shots
        ]

    font_pairing = dict(creative_plan.get("font_pairing") or {})
    font_pairing.setdefault("display_font", "Cormorant Garamond")
    font_pairing.setdefault("display_condensed_font", "Bodoni Moda")
    font_pairing.setdefault("script_font", "Pinyon Script")
    font_pairing.setdefault("body_font", "Plus Jakarta Sans")

    remotion_props = {
        "fps": fps,
        "hookDurationSec": round(hook_duration, 3),
        "outroDurationSec": round(outro_dur, 3),
        "crossDissolveSec": round(cross_dissolve_sec, 3),
        "aspectRatioMode": aspect_mode,
        "showRotateIcon": bool(aspect_mode == "rotated_16_9" and creative_plan.get("show_rotate_icon")),
        "audioSrc": "media/audio_mastered.m4a",
        "songTitle": str(track_info.get("title") or ""),
        "artist": str(track_info.get("artist") or ""),
        "brandHandle": str(creative_plan.get("brand_handle") or "lyrisongs"),
        "brandingMode": str(creative_plan.get("branding_mode") or "minimal_watermark"),
        "microHookText": str(hook_plan.get("micro_hook_text") or ""),
        "microHookDurationSec": round(micro_hook_dur, 3),
        "palette": palette,
        "fontPairing": font_pairing,
        "grainStrength": round(grain_strength, 3),
        "vignetteStrength": round(vignette_strength, 3),
        "glowIntensity": round(glow_intensity, 3),
        "lightLeakOpacity": round(light_leak_opacity, 3),
        "scrimOpacity": round(scrim_opacity, 3),
        "fontSizeScale": round(font_size_scale, 3),
        "wordGapEm": round(word_gap_em, 3),
        "activeWordScale": round(active_word_scale, 3),
        "kenBurnsZoom": round(ken_burns_zoom, 3),
        "particleCount": particle_count,
        "assetMode": asset_mode,
        "paperTextureSrc": paper_texture_src,
        "paperTextureOpacity": round(paper_texture_opacity, 3),
        "grainOverlaySrc": overlay_map.get("grainOverlaySrc", ""),
        "lightLeakOverlaySrc": overlay_map.get("lightLeakOverlaySrc", ""),
        "vignetteOverlaySrc": overlay_map.get("vignetteOverlaySrc", ""),
        "frameStyle": frame_style,
        "enableCollageFrames": bool(asset_mode == "collage_editorial"),
        "driveBlueprint": drive_blueprint,
        "viralBlueprint": viral_blueprint,
        "sfxEvents": sfx_events,
        "beats": beats,
        "scenes": scenes,
        "phrases": phrases,
    }
    save_json(props_out_path, remotion_props)

    # 5. Ensure Remotion dependencies are present & render via node render.mjs
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("Node.js not found on PATH; required for Remotion rendering.")
    if not (remotion_dir / "node_modules" / "remotion").exists():
        print("[renderer] Installing Remotion dependencies...")
        subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=str(remotion_dir), check=True)

    render_script = remotion_dir / "render.mjs"
    print(f"[renderer] Rendering via Remotion LyricReel ({aspect_mode}, {total_dur:.2f}s @ {fps}fps) -> {output_path}")
    subprocess.run(
        [
            node_bin,
            str(render_script.resolve()),
            "--props",
            str(props_out_path.resolve()),
            "--output",
            str(output_path.resolve()),
        ],
        cwd=str(remotion_dir),
        check=True,
    )

    verified = _verify_video(output_path)
    return {
        "engine": "remotion",
        "video": verified,
        "aspect_ratio_mode": aspect_mode,
        "hook_duration_sec": round(hook_duration, 3),
        "outro_duration_sec": round(outro_dur, 3),
        "expected_total_duration_sec": round(total_dur, 3),
        "cross_dissolve_sec": round(cross_dissolve_sec, 3),
        "beat_source": beat_source,
        "beat_count": len(beats),
        "visual_source": visual_source,
        "asset_mode": asset_mode,
        "frame_style": frame_style,
        "paper_texture_src": paper_texture_src,
        "overlay_textures": sorted(overlay_map.keys()),
        "sfx_event_count": len(sfx_events),
        "scene_blocks": [str(sc.get("sceneBlock") or "") for sc in scenes],
        "drive_blueprint_used": bool(drive_blueprint),
        "viral_blueprint_used": bool(viral_blueprint),
        "blueprint_palette_adopted": bool(palette_adopted),
        "scheduled_shot_count": len(shots),
        "props_path": str(props_out_path),
    }
