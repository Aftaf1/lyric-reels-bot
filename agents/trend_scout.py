"""Agent 2: Trend Scout.

Selects a trending India or Global track (Hindi, English, Punjabi, Tamil, indie, etc.)
that has not been used in `history.json`, chooses the optimal trending Reels duration
strictly inside the **40–50s** target window (~45s default),
restricts selection to viral/trending vocal tracks (rejecting obscure/non-viral or
instrumental tracks), locates the track, and extracts the highest vocal-energy slice
using `yt-dlp` + FFmpeg.

STRICT RULES:
  - Never falls back to synthetic audio. Raises RuntimeError if download fails.
  - Never copies or mirrors total duration from Google Drive reference videos.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Optional

import numpy as np

from agents.utils import clamp, gemini_generate_json, load_json, normalize_key, temporary_cookie_file
from utils.posted_history import (
    DEFAULT_POSTED_HISTORY_PATH,
    is_already_posted,
    load_posted_history,
    posted_avoid_keys,
)

TARGET_MIN_TOTAL_SEC = 40.0
TARGET_MAX_TOTAL_SEC = 50.0
DEFAULT_TARGET_TOTAL_SEC = 45.0
SWEET_SPOT_MIN_TOTAL_SEC = TARGET_MIN_TOTAL_SEC
SWEET_SPOT_MAX_TOTAL_SEC = TARGET_MAX_TOTAL_SEC
EXTENDED_MAX_TOTAL_SEC = TARGET_MAX_TOTAL_SEC
DEFAULT_OUTRO_DURATION_SEC = 1.4
MIN_HOOK_DURATION_SEC = 38.0
MAX_OVERRIDE_HOOK_SEC = 49.0
MIN_VIRAL_SCORE = 7.5

_INSTRUMENTAL_KEYWORDS = (
    "instrumental",
    "karaoke",
    "bgm",
    "lofi beat",
    "type beat",
    "no vocals",
    "piano cover",
    "guitar cover",
    "flute cover",
    "ringtone",
    "beat only",
    "minus one",
    "8d audio instrumental",
)

CURATED_TRENDING_POOL = [
    {
        "title": "Jo Tum Mere Ho",
        "artist": "Anuv Jain",
        "language": "Hindi",
        "region": "India",
        "mood_hint": "vulnerable quiet rain nostalgia",
        "energy_level": "moody",
        "viral_score": 9.6,
        "trending_velocity": "explosive",
        "is_instrumental": False,
        "search_query": "Jo Tum Mere Ho Anuv Jain official audio",
        "hook_lyrics_hint": "Jo tum mere ho toh main kuch nahi maangoon",
    },
    {
        "title": "Jhol",
        "artist": "Maanu x Annural Khalid",
        "language": "Urdu/Punjabi",
        "region": "India/South Asia",
        "mood_hint": "warm soulful late night romance",
        "energy_level": "moody",
        "viral_score": 9.5,
        "trending_velocity": "explosive",
        "is_instrumental": False,
        "search_query": "Jhol Maanu Annural Khalid Coke Studio audio",
        "hook_lyrics_hint": "Chann vekheya te yaad teri aayi",
    },
    {
        "title": "Birds of a Feather",
        "artist": "Billie Eilish",
        "language": "English",
        "region": "Global",
        "mood_hint": "bittersweet warm devotion nostalgic pop",
        "energy_level": "mid",
        "viral_score": 9.5,
        "trending_velocity": "explosive",
        "is_instrumental": False,
        "search_query": "Birds of a Feather Billie Eilish official audio",
        "hook_lyrics_hint": "Birds of a feather we should stick together",
    },
    {
        "title": "Husn",
        "artist": "Anuv Jain",
        "language": "Hindi",
        "region": "India",
        "mood_hint": "longing heartbreak acoustic indie",
        "energy_level": "moody",
        "viral_score": 9.3,
        "trending_velocity": "evergreen_viral",
        "is_instrumental": False,
        "search_query": "Husn Anuv Jain official audio",
        "hook_lyrics_hint": "Dekho dekho kaisi baatein yahan ki, saath reh ke bhi dooriyaan",
    },
    {
        "title": "Tauba Tauba",
        "artist": "Karan Aujla",
        "language": "Punjabi",
        "region": "India/Global",
        "mood_hint": "high energy confident night drive anthem",
        "energy_level": "upbeat",
        "viral_score": 9.2,
        "trending_velocity": "explosive",
        "is_instrumental": False,
        "search_query": "Tauba Tauba Karan Aujla official audio",
        "hook_lyrics_hint": "Husn tera tauba tauba",
    },
    {
        "title": "Sailor Song",
        "artist": "Gigi Perez",
        "language": "English",
        "region": "Global",
        "mood_hint": "raw aching midnight indie folk",
        "energy_level": "moody",
        "viral_score": 9.1,
        "trending_velocity": "rising",
        "is_instrumental": False,
        "search_query": "Sailor Song Gigi Perez official audio",
        "hook_lyrics_hint": "I saw her in the rightest way",
    },
    {
        "title": "Aasa Kooda",
        "artist": "Sai Abhyankkar",
        "language": "Tamil",
        "region": "India",
        "mood_hint": "bright upbeat indie viral groove",
        "energy_level": "upbeat",
        "viral_score": 9.0,
        "trending_velocity": "rising",
        "is_instrumental": False,
        "search_query": "Aasa Kooda Sai Abhyankkar audio",
        "hook_lyrics_hint": "Aasa kooda vechen un mela",
    },
    {
        "title": "Choo Lo",
        "artist": "The Local Train",
        "language": "Hindi",
        "region": "India",
        "mood_hint": "aching nostalgic indie rock catharsis",
        "energy_level": "mid",
        "viral_score": 8.9,
        "trending_velocity": "evergreen_viral",
        "is_instrumental": False,
        "search_query": "Choo Lo The Local Train official audio",
        "hook_lyrics_hint": "Khada hoon aaj bhi wahin",
    },
]


def _song_key(title: str, artist: str) -> str:
    return f"{normalize_key(title)}::{normalize_key(artist)}"


def _used_song_keys(history: dict) -> set[str]:
    keys: set[str] = set()
    for entry in history.get("reels") or []:
        if entry.get("song_key"):
            keys.add(str(entry["song_key"]))
        elif entry.get("song_title") or entry.get("artist"):
            keys.add(_song_key(str(entry.get("song_title", "")), str(entry.get("artist", ""))))
    return keys


_VELOCITY_RANK = {"explosive": 3, "rising": 2, "evergreen_viral": 1}


def _is_viral_non_instrumental_candidate(candidate: dict[str, Any]) -> tuple[bool, str]:
    """Reject obscure/non-viral tracks and instrumentals/BGM/type-beats."""
    if not isinstance(candidate, dict) or not str(candidate.get("title") or "").strip():
        return False, "missing title"
    if candidate.get("is_instrumental") is True:
        return False, "flagged as instrumental"
    blob = " ".join(
        str(candidate.get(k) or "")
        for k in ("title", "artist", "search_query", "mood_hint", "hook_lyrics_hint")
    ).lower()
    for term in _INSTRUMENTAL_KEYWORDS:
        if term in blob:
            return False, f"instrumental keyword '{term}'"
    raw_vs = candidate.get("viral_score")
    if raw_vs is not None and str(raw_vs).strip() != "":
        try:
            if float(raw_vs) < MIN_VIRAL_SCORE:
                return False, f"viral_score {float(raw_vs):.1f} < {MIN_VIRAL_SCORE:.1f}"
        except (TypeError, ValueError):
            pass
    return True, "ok"


def _viral_sort_key(candidate: dict[str, Any]) -> tuple[float, int]:
    try:
        vs = float(candidate.get("viral_score") or 0.0)
    except (TypeError, ValueError):
        vs = 0.0
    vel = _VELOCITY_RANK.get(str(candidate.get("trending_velocity") or "").strip().lower(), 0)
    return (vs, vel)


def _pick_candidates(
    gemini_api_key: str,
    used_keys: set[str],
    title_override: str = "",
    artist_override: str = "",
    song_query_override: str = "",
    song_url_override: str = "",
    posted_history_data: Optional[dict[str, Any]] = None,
) -> list[dict]:
    posted_data = posted_history_data or {"version": 1, "posted": []}
    if song_url_override or song_query_override or title_override:
        title = title_override or song_query_override or "Selected Track"
        artist = artist_override or "Unknown Artist"
        cand = {
            "title": title,
            "artist": artist,
            "language": os.getenv("SONG_LANGUAGE", "Auto").strip() or "Auto",
            "region": "Custom",
            "mood_hint": os.getenv("THEME", "emotional viral lyric hook").strip(),
            "energy_level": os.getenv("ENERGY_LEVEL", "mid").strip() or "mid",
            "viral_score": 10.0,
            "trending_velocity": "explosive",
            "is_instrumental": False,
            "search_query": song_query_override or f"{title} {artist} official audio",
            "direct_url": song_url_override,
            "hook_lyrics_hint": os.getenv("LYRICS_TEXT", "").strip(),
        }
        dup, reason = is_already_posted(cand, posted_data)
        if dup:
            print(f"[trend_scout] Override track '{title}' by {artist} already in posted_history ({reason}); picking next fresh track instead.")
        else:
            return [cand]

    avoid_list = sorted(set(used_keys) | set(posted_avoid_keys(posted_data)))[-40:]
    if gemini_api_key:
        prompt = (
            "You are a music trend scout for @lyrisongs, a viral Instagram lyric Reels account.\n"
            "Recommend 5 currently VIRAL or massively trending India or Global VOCAL songs (strictly NO obscure tracks, NO instrumentals, NO BGM, NO karaoke/type-beats, NO long instrumental intros/outros).\n"
            "Prioritize tracks with explosive current Instagram Reels / Shorts velocity and unmistakable, memorable sung lyrics.\n"
            "Rank candidates by viral velocity and emotional lyric hook impact across Hindi, Punjabi, English, Tamil, indie, etc.\n"
            "For EACH track, choose a target total Reels duration strictly inside 40–50 seconds (~45s default) so the full chorus/emotional arc plays cleanly.\n"
            f"Do NOT repeat any of these previously used songs: {avoid_list}\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "candidates": [\n'
            "    {\n"
            '      "title": "Song Title",\n'
            '      "artist": "Artist Name",\n'
            '      "language": "Hindi | English | Punjabi | Tamil | ...",\n'
            '      "region": "India | Global",\n'
            '      "mood_hint": "short mood tags",\n'
            '      "energy_level": "moody | mid | upbeat",\n'
            '      "viral_score": 9.3,\n'
            '      "trending_velocity": "explosive | rising | evergreen_viral",\n'
            '      "is_instrumental": false,\n'
            '      "search_query": "exact YouTube search query for official vocal audio",\n'
            '      "hook_lyrics_hint": "brief hint of the most viral chorus phrase (romanized if non-English)",\n'
            '      "approx_hook_start_sec": 45,\n'
            '      "recommended_duration_sec": 45.0,\n'
            '      "payoff_requires_extension": false,\n'
            '      "duration_rationale": "why this 40–50s viral vocal arc holds retention"\n'
            "    }\n"
            "  ]\n"
            "}"
        )
        for enable_search in (True, False):
            try:
                data, model = gemini_generate_json(gemini_api_key, prompt, enable_search=enable_search)
                raw_cands = data.get("candidates") or []
                filtered = []
                for c in raw_cands:
                    ok_viral, viral_reason = _is_viral_non_instrumental_candidate(c)
                    if not ok_viral:
                        print(f"[trend_scout] Rejected candidate '{c.get('title') if isinstance(c, dict) else c}': {viral_reason}.")
                        continue
                    key = _song_key(str(c.get("title", "")), str(c.get("artist", "")))
                    if key in used_keys:
                        continue
                    dup, dup_reason = is_already_posted(c, posted_data)
                    if dup:
                        print(f"[trend_scout] Skipping already-posted candidate '{c.get('title')}' ({dup_reason}).")
                        continue
                    c.setdefault("search_query", f"{c['title']} {c.get('artist', '')} official audio")
                    filtered.append(c)
                if filtered:
                    filtered.sort(key=_viral_sort_key, reverse=True)
                    print(
                        f"[trend_scout] Selected {len(filtered)} viral vocal candidates via Gemini ({model}, search={enable_search}); "
                        f"top='{filtered[0].get('title')}' (viral_score={filtered[0].get('viral_score')})."
                    )
                    return filtered
            except Exception as exc:  # noqa: BLE001
                print(f"[trend_scout] Gemini candidate discovery failed (search={enable_search}): {exc}")

    # Deterministic fallback selection pool ranked strictly by viral velocity (audio itself MUST still download!)
    fresh_pool = [
        c
        for c in sorted(CURATED_TRENDING_POOL, key=_viral_sort_key, reverse=True)
        if _is_viral_non_instrumental_candidate(c)[0]
        and _song_key(c["title"], c["artist"]) not in used_keys
        and not is_already_posted(c, posted_data)[0]
    ]
    if not fresh_pool:
        fresh_pool = [
            c
            for c in sorted(CURATED_TRENDING_POOL, key=_viral_sort_key, reverse=True)
            if _is_viral_non_instrumental_candidate(c)[0] and not is_already_posted(c, posted_data)[0]
        ]
    if not fresh_pool:
        raise RuntimeError("All curated candidate tracks are already present in data/posted_history.json.")
    print("[trend_scout] Using viral-ranked curated candidate list (will download real audio via yt-dlp).")
    return fresh_pool[:5]


def _build_ejs_opts(yt_dlp: Any) -> dict[str, Any]:
    """Return yt-dlp EJS JS-runtime options supported by the installed version."""
    opts: dict[str, Any] = {}
    supported_dests: set[str] | None = None
    try:
        parser = yt_dlp.options.create_parser()
        supported_dests = {
            opt.dest for group in getattr(parser, "option_groups", []) for opt in getattr(group, "option_list", [])
        }
        supported_dests.update(opt.dest for opt in getattr(parser, "option_list", []))
    except Exception:  # noqa: BLE001
        supported_dests = None

    if supported_dests is None or "js_runtimes" in supported_dests:
        if shutil.which("node"):
            opts["js_runtimes"] = {"node": {}}
        elif shutil.which("deno"):
            opts["js_runtimes"] = {"deno": {}}
    if supported_dests is None or "remote_components" in supported_dests:
        opts["remote_components"] = ["ejs:github"]
    return opts


def _log_available_formats(yt_dlp: Any, target: str, ydl_opts: dict[str, Any], label: str) -> None:
    """Inspect and log format counts when YouTube reports 'Requested format is not available'."""
    diag_opts = {
        **ydl_opts,
        "skip_download": True,
        "ignore_no_formats_error": True,
        "no_warnings": False,
        "quiet": True,
    }
    diag_opts.pop("format", None)
    try:
        with yt_dlp.YoutubeDL(diag_opts) as diag_ydl:
            meta = diag_ydl.extract_info(target, download=False)
            if meta and "entries" in meta:
                entries = [e for e in meta["entries"] if e]
                meta = entries[0] if entries else None
        formats = (meta or {}).get("formats") or []
        audio_only = [f for f in formats if f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none")]
        media = [f for f in formats if f.get("acodec") not in (None, "none") or f.get("vcodec") not in (None, "none")]
        image_only = [f for f in formats if f.get("ext") in {"mhtml", "jpg", "webp"} or (f.get("vcodec") == "none" and f.get("acodec") == "none")]
        sample = [
            f"{f.get('format_id')}:{f.get('ext')}(v={f.get('vcodec')},a={f.get('acodec')})"
            for f in formats[:10]
        ]
        print(
            f"[trend_scout] Format diag for '{label}': total={len(formats)}, "
            f"media={len(media)}, audio_only={len(audio_only)}, image_or_none={len(image_only)}, "
            f"sample={sample}"
        )
    except Exception as diag_exc:  # noqa: BLE001
        print(f"[trend_scout] Format diag failed for '{label}': {diag_exc}")


def _download_track(candidate: dict, yt_cookies: str, tmp_dir: Path, idx: int) -> dict:
    import yt_dlp

    title = str(candidate.get("title") or "").strip()
    artist = str(candidate.get("artist") or "").strip()
    target = str(candidate.get("direct_url") or "").strip()
    if not target:
        query = str(candidate.get("search_query") or f"{title} {artist} audio").strip()
        target = f"ytsearch1:{query}"

    sc_terms = f"{title} {artist}".strip() if (title and not title.startswith("http") and title != "Selected Track") else str(candidate.get("search_query") or "").strip()
    sc_target = f"scsearch1:{sc_terms}" if sc_terms and not sc_terms.startswith("http") else ""

    out_tmpl = str(tmp_dir / f"full_track_{idx}.%(ext)s")
    base_opts: dict[str, Any] = {
        "format": "bestaudio*/best",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "socket_timeout": 30,
    }
    ejs_opts = _build_ejs_opts(yt_dlp)
    if ejs_opts:
        print(f"[trend_scout] Enabled yt-dlp EJS options: {ejs_opts}")

    attempts: list[tuple[str, str, dict[str, Any]]] = []
    with temporary_cookie_file(yt_cookies, tmp_dir) as cookie_path:
        if cookie_path:
            cf = str(cookie_path)
            attempts.append(("cookies:bestaudio*/best", target, {"cookiefile": cf, "format": "bestaudio*/best", **ejs_opts}))
            attempts.append(
                (
                    "cookies:tv,android_vr",
                    target,
                    {
                        "cookiefile": cf,
                        "format": "bestaudio*/best",
                        "ignoreconfig": True,
                        "extractor_args": {"youtube": {"player_client": ["tv", "android_vr"]}},
                        **ejs_opts,
                    },
                )
            )
            attempts.append(
                (
                    "cookies:web_safari,mweb,default",
                    target,
                    {
                        "cookiefile": cf,
                        "format": "ba/b",
                        "ignoreconfig": True,
                        "extractor_args": {"youtube": {"player_client": ["web_safari", "mweb", "default"]}},
                        **ejs_opts,
                    },
                )
            )
            attempts.append(
                (
                    "cookies:auto_format",
                    target,
                    {
                        "cookiefile": cf,
                        "format": None,
                        "ignoreconfig": True,
                        "extractor_args": {"youtube": {"player_client": ["web_safari", "mweb", "default"]}},
                        **ejs_opts,
                    },
                )
            )
        attempts.append(
            (
                "no_cookies:android,ios,web_safari",
                target,
                {"extractor_args": {"youtube": {"player_client": ["android", "ios", "web_safari"]}}, **ejs_opts},
            )
        )
        attempts.append(
            (
                "no_cookies:tv_embedded,mweb",
                target,
                {"extractor_args": {"youtube": {"player_client": ["tv_embedded", "mweb"]}}, **ejs_opts},
            )
        )
        if sc_target:
            attempts.append(
                (
                    "soundcloud:scsearch1",
                    sc_target,
                    {"format": "bestaudio*/best"},
                )
            )

        print(f"[trend_scout] Downloading candidate track: {title or candidate.get('title')} — {artist or candidate.get('artist')} ({target})")
        info = None
        used_label = ""
        used_target = target
        attempt_errors: list[str] = []
        for label, attempt_target, extra_opts in attempts:
            # Clear partial leftovers from any failed prior attempt
            for stale in tmp_dir.glob(f"full_track_{idx}.*"):
                stale.unlink(missing_ok=True)
            ydl_opts = {**base_opts, **extra_opts}
            if extra_opts.get("format") is None and "format" in extra_opts:
                ydl_opts.pop("format", None)
            try:
                print(f"[trend_scout] Attempting yt-dlp strategy '{label}'...")
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(attempt_target, download=True)
                    if info and "entries" in info:
                        entries = [e for e in info["entries"] if e]
                        if not entries:
                            raise RuntimeError(f"No results found for {attempt_target}")
                        info = entries[0]
                used_label = label
                used_target = attempt_target
                break
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                low_err = err_msg.lower()
                attempt_errors.append(f"{label}: {err_msg}")
                if "requested format is not available" in low_err:
                    print(f"[trend_scout] Strategy '{label}' hit 'Requested format is not available'; trying next fallback...")
                    if label.startswith("cookies:"):
                        _log_available_formats(yt_dlp, attempt_target, ydl_opts, label)
                elif "the page needs to be reloaded" in low_err:
                    print(f"[trend_scout] Strategy '{label}' hit 'The page needs to be reloaded'; trying next fallback...")
                else:
                    print(f"[trend_scout] Strategy '{label}' failed: {err_msg}")
        else:
            raise RuntimeError(f"All yt-dlp strategies failed ({' | '.join(attempt_errors)})")

    downloaded = sorted(
        p for p in tmp_dir.glob(f"full_track_{idx}.*") if p.is_file() and p.stat().st_size > 20_000
    )
    if not downloaded:
        raise RuntimeError(f"yt-dlp produced no valid audio file for {candidate.get('title')}")

    platform = "soundcloud" if used_label.startswith("soundcloud:") else "youtube"
    print(f"[trend_scout] Downloaded successfully via '{used_label}' ({platform}): {downloaded[0].name}")
    return {
        "full_audio_path": downloaded[0],
        "source_platform": platform,
        "youtube_url": (info or {}).get("webpage_url") or used_target,
        "youtube_id": (info or {}).get("id") or "",
        "video_title": (info or {}).get("title") or candidate.get("title", ""),
        "full_duration_sec": float((info or {}).get("duration") or 0.0),
    }


def _find_best_hook_start(audio_path: Path, full_duration: float, hook_duration: float, approx_start: Optional[float] = None) -> float:
    """Locate the highest vocal-energy chorus/hook window matching hook_duration (skipping intros/outros & bass-only drops)."""
    if full_duration <= hook_duration + 2.0:
        return 0.0

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return max(0.0, min(full_duration - hook_duration, approx_start or full_duration * 0.24))

    try:
        # Decode mono 8kHz float PCM quickly via FFmpeg for vocal-band (300–3400 Hz) + RMS modulation analysis
        cmd = [
            ffmpeg_bin,
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        raw_pcm = subprocess.check_output(cmd)
        samples = np.frombuffer(raw_pcm, dtype=np.float32)
        sr = 8000
        total_sec = len(samples) / sr
        if total_sec <= hook_duration + 2.0:
            return 0.0

        hop = sr // 2  # 0.5s windows
        n_hops = len(samples) // hop
        trimmed = samples[: n_hops * hop].reshape(n_hops, hop)
        rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)

        # Measure energy specifically inside human vocal formant range (300–3400 Hz)
        window_fn = np.hanning(hop).astype(np.float32)
        spec = np.abs(np.fft.rfft(trimmed * window_fn, axis=1)) ** 2
        freqs = np.fft.rfftfreq(hop, d=1.0 / sr)
        vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        vocal_e = np.sqrt(np.mean(spec[:, vocal_mask], axis=1) + 1e-12)
        total_e = np.sqrt(np.mean(spec, axis=1) + 1e-12)
        vocal_ratio = np.clip(vocal_e / np.maximum(total_e, 1e-6), 0.0, 2.0)

        # Combined per-hop score favors sustained vocal band energy over bass-heavy instrumental pads
        hop_score = vocal_e * (0.55 + 0.45 * np.minimum(1.5, vocal_ratio)) + 0.25 * rms

        win_hops = int(round(hook_duration * 2))
        if win_hops >= len(hop_score):
            return 0.0

        csum = np.concatenate(([0.0], np.cumsum(hop_score)))
        win_mean = (csum[win_hops:] - csum[:-win_hops]) / win_hops
        # Syllable modulation variance (sung vocals fluctuate faster than sustained drone/pads)
        csum_v = np.concatenate(([0.0], np.cumsum(vocal_e)))
        csum_v2 = np.concatenate(([0.0], np.cumsum(vocal_e**2)))
        v_mean = (csum_v[win_hops:] - csum_v[:-win_hops]) / win_hops
        v_var = np.maximum(0.0, (csum_v2[win_hops:] - csum_v2[:-win_hops]) / win_hops - v_mean**2)
        v_std = np.sqrt(v_var)
        window_energy = win_mean * (1.0 + 0.35 * np.minimum(1.2, v_std / np.maximum(v_mean, 1e-5)))

        # Restrict to song body (skip cold intros and fade-out outros when track length allows)
        min_idx = min(max(0, len(window_energy) - 1), max(0, int(len(rms) * 0.12)))
        max_idx = max(min_idx + 1, min(len(window_energy), int(len(rms) * 0.85)))
        scores = window_energy[min_idx:max_idx].copy()

        # Softly bias toward Gemini's estimated hook timestamp when provided
        if approx_start is not None and 5.0 < approx_start < total_sec - hook_duration:
            centers = np.arange(min_idx, max_idx) * 0.5
            gauss_bias = 1.0 + 0.20 * np.exp(-((centers - approx_start) / 30.0) ** 2)
            scores = scores * gauss_bias

        best_idx = min_idx + int(np.argmax(scores))
        start_sec = best_idx * 0.5
        return round(clamp(start_sec, 0.0, max(0.0, total_sec - hook_duration)), 2)
    except Exception as exc:  # noqa: BLE001
        print(f"[trend_scout] Vocal energy peak scan failed ({exc}); using approx start.")
        return round(clamp(approx_start or full_duration * 0.24, 0.0, max(0.0, full_duration - hook_duration)), 2)


def _extract_hook_wav(full_audio: Path, start_sec: float, duration_sec: float, out_wav: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH; cannot extract hook segment.")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.2f}",
        "-i",
        str(full_audio),
        "-t",
        f"{duration_sec:.2f}",
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    if not out_wav.exists() or out_wav.stat().st_size < 100_000:
        raise RuntimeError(f"Extracted hook WAV is missing or too small: {out_wav}")


def _choose_optimal_reel_duration(
    candidate: dict[str, Any],
    *,
    outro_sec: float = DEFAULT_OUTRO_DURATION_SEC,
    env_override: str = "",
) -> dict[str, Any]:
    """Choose optimal trending Reels duration strictly inside [40.0, 50.0]s (~45.0s default).

    Overrides older 7–15s caps and strictly ignores Google Drive reference total durations.
    """
    outro = clamp(float(outro_sec or DEFAULT_OUTRO_DURATION_SEC), 1.0, 2.4)
    raw_override = str(env_override or "").strip()
    if raw_override:
        hook_sec = round(clamp(float(raw_override), 5.6, MAX_OVERRIDE_HOOK_SEC), 2)
        total_sec = round(hook_sec + outro, 2)
        return {
            "target_total_duration_sec": total_sec,
            "hook_duration_sec": hook_sec,
            "outro_duration_sec": round(outro, 2),
            "payoff_requires_extension": total_sec > TARGET_MAX_TOTAL_SEC,
            "duration_rationale": "Explicit HOOK_DURATION_SEC override.",
            "duration_source": "env_override",
        }

    # 1. Use Gemini retention recommendation when provided, strictly clamped inside [40.0, 50.0]s total.
    raw_rec = candidate.get("recommended_duration_sec")
    if raw_rec is not None and str(raw_rec).strip() != "":
        try:
            rec_total = float(raw_rec)
            total_sec = round(clamp(rec_total, TARGET_MIN_TOTAL_SEC, TARGET_MAX_TOTAL_SEC), 2)
            hook_sec = round(clamp(total_sec - outro, MIN_HOOK_DURATION_SEC, TARGET_MAX_TOTAL_SEC - outro), 2)
            final_total = round(hook_sec + outro, 2)
            rationale = str(candidate.get("duration_rationale") or "").strip()
            if not rationale or rec_total < TARGET_MIN_TOTAL_SEC or rec_total > TARGET_MAX_TOTAL_SEC:
                rationale = f"Clamped strictly to the {TARGET_MIN_TOTAL_SEC:.0f}–{TARGET_MAX_TOTAL_SEC:.0f}s viral Reel target window ({final_total:.1f}s total)."
            return {
                "target_total_duration_sec": final_total,
                "hook_duration_sec": hook_sec,
                "outro_duration_sec": round(outro, 2),
                "payoff_requires_extension": False,
                "duration_rationale": rationale,
                "duration_source": "gemini_retention_plan",
            }
        except (TypeError, ValueError):
            pass

    # 2. Deterministic heuristic strictly inside [40.0, 50.0]s (~45.0s default).
    energy = str(candidate.get("energy_level") or "mid").strip().lower()
    mood = str(candidate.get("mood_hint") or "").strip().lower()
    hint = str(candidate.get("hook_lyrics_hint") or "").strip()
    words = [w for w in re.split(r"\s+", hint) if w]
    clauses = [c.strip() for c in re.split(r"[,;/\n]+", hint) if c.strip()]
    word_count = len(words)
    slow_story = energy == "moody" or any(
        tok in mood for tok in ("story", "narrative", "slow", "aching", "longing", "heartbreak", "catharsis")
    )

    if word_count >= 18 and len(clauses) >= 3 and slow_story:
        total_sec = 47.5
        rationale = f"Full 47.5s narrative vocal arc inside the 40–50s target window for the {word_count}-word lyric payoff."
    elif energy == "upbeat":
        total_sec = 42.5
        rationale = "Energetic 42.5s viral chorus cut inside the 40–50s target window with brisk scene pacing."
    elif slow_story:
        total_sec = 46.0
        rationale = "Atmospheric 46.0s vocal arc inside the 40–50s target window (~45s default) for emotional build."
    else:
        total_sec = DEFAULT_TARGET_TOTAL_SEC
        rationale = "Default 45.0s viral Reel target inside the 40–50s window for full chorus delivery."

    total_sec = clamp(total_sec, TARGET_MIN_TOTAL_SEC, TARGET_MAX_TOTAL_SEC)
    hook_sec = round(clamp(total_sec - outro, MIN_HOOK_DURATION_SEC, TARGET_MAX_TOTAL_SEC - outro), 2)
    return {
        "target_total_duration_sec": round(hook_sec + outro, 2),
        "hook_duration_sec": hook_sec,
        "outro_duration_sec": round(outro, 2),
        "payoff_requires_extension": False,
        "duration_rationale": rationale,
        "duration_source": "retention_heuristic",
    }


def run(
    history_path: Path = Path("history.json"),
    tmp_dir: Path = Path("output/.tmp"),
    gemini_api_key: str = "",
    yt_cookies: str = "",
    posted_history_path: Path = DEFAULT_POSTED_HISTORY_PATH,
    outro_duration_sec: float = DEFAULT_OUTRO_DURATION_SEC,
) -> dict:
    """Pick a fresh viral vocal track, size to 40-50s, and extract highest vocal-energy slice WAV."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    history = load_json(history_path, default={"version": 1, "reels": []})
    posted_history_data = load_posted_history(posted_history_path)
    used_keys = _used_song_keys(history)

    env_hook_override = os.getenv("HOOK_DURATION_SEC", "").strip()
    forced_start_raw = os.getenv("AUDIO_START_SEC", "").strip()
    forced_start = max(0.0, float(forced_start_raw)) if forced_start_raw else None

    candidates = _pick_candidates(
        gemini_api_key=gemini_api_key,
        used_keys=used_keys,
        title_override=os.getenv("SONG_TITLE", "").strip(),
        artist_override=os.getenv("SONG_ARTIST", "").strip(),
        song_query_override=os.getenv("SONG_QUERY", "").strip(),
        song_url_override=os.getenv("SONG_URL", "").strip(),
        posted_history_data=posted_history_data,
    )

    errors: list[str] = []
    for idx, candidate in enumerate(candidates):
        dup, dup_reason = is_already_posted(candidate, posted_history_data)
        if dup:
            print(f"[trend_scout] Skipping duplicate candidate '{candidate.get('title')}' ({dup_reason}).")
            errors.append(f"{candidate.get('title')}: duplicate ({dup_reason})")
            continue
        try:
            dur_plan = _choose_optimal_reel_duration(
                candidate,
                outro_sec=outro_duration_sec,
                env_override=env_hook_override,
            )
            hook_duration = dur_plan["hook_duration_sec"]
            dl_meta = _download_track(candidate, yt_cookies=yt_cookies, tmp_dir=tmp_dir, idx=idx)
            resolved_check = {
                "title": str(candidate.get("title") or dl_meta["video_title"]).strip(),
                "artist": str(candidate.get("artist") or "Unknown Artist").strip(),
                "youtube_url": dl_meta["youtube_url"],
                "youtube_id": dl_meta["youtube_id"],
            }
            dup_dl, dup_dl_reason = is_already_posted(resolved_check, posted_history_data)
            if dup_dl:
                dl_meta["full_audio_path"].unlink(missing_ok=True)
                print(
                    f"[trend_scout] Downloaded track '{resolved_check['title']}' matched posted_history "
                    f"({dup_dl_reason}); skipping to next candidate."
                )
                errors.append(f"{resolved_check['title']}: duplicate after resolve ({dup_dl_reason})")
                continue
            # Also guard against resolved YouTube/SoundCloud video title revealing an instrumental/BGM upload
            resolved_title_blob = str(dl_meta.get("video_title") or "").lower()
            hit_inst = next((kw for kw in _INSTRUMENTAL_KEYWORDS if kw in resolved_title_blob), "")
            if hit_inst:
                dl_meta["full_audio_path"].unlink(missing_ok=True)
                print(f"[trend_scout] Skipping resolved instrumental upload '{dl_meta.get('video_title')}' (matched '{hit_inst}').")
                errors.append(f"{resolved_check['title']}: resolved instrumental ({hit_inst})")
                continue
            approx_raw = candidate.get("approx_hook_start_sec")
            approx_start = float(approx_raw) if approx_raw is not None else None
            hook_start = (
                forced_start
                if forced_start is not None
                else _find_best_hook_start(
                    dl_meta["full_audio_path"],
                    full_duration=dl_meta["full_duration_sec"],
                    hook_duration=hook_duration,
                    approx_start=approx_start,
                )
            )
            hook_wav = tmp_dir / "hook_raw.wav"
            _extract_hook_wav(dl_meta["full_audio_path"], hook_start, hook_duration, hook_wav)
            # Keep full downloaded track temporarily so Step 7 (lyric_sync) can re-slice if no vocals are detected;
            # main.py unlinks full_audio_path immediately after Step 7 completes.

            title = str(candidate.get("title") or dl_meta["video_title"]).strip()
            artist = str(candidate.get("artist") or "Unknown Artist").strip()
            result = {
                "title": title,
                "artist": artist,
                "song_key": _song_key(title, artist),
                "language": str(candidate.get("language") or "Auto").strip(),
                "region": str(candidate.get("region") or "India/Global").strip(),
                "mood_hint": str(candidate.get("mood_hint") or "emotional").strip(),
                "energy_level": str(candidate.get("energy_level") or "mid").strip().lower(),
                "viral_score": candidate.get("viral_score"),
                "trending_velocity": str(candidate.get("trending_velocity") or "viral"),
                "hook_lyrics_hint": str(candidate.get("hook_lyrics_hint") or "").strip(),
                "search_query": str(candidate.get("search_query") or ""),
                "youtube_url": dl_meta["youtube_url"],
                "youtube_id": dl_meta["youtube_id"],
                "hook_start_sec": hook_start,
                "hook_duration_sec": hook_duration,
                "target_total_duration_sec": dur_plan["target_total_duration_sec"],
                "payoff_requires_extension": dur_plan["payoff_requires_extension"],
                "duration_rationale": dur_plan["duration_rationale"],
                "duration_source": dur_plan["duration_source"],
                "raw_audio_path": str(hook_wav),
                "full_audio_path": str(dl_meta["full_audio_path"]),
            }
            print(
                f"[trend_scout] Viral duration chosen: total={dur_plan['target_total_duration_sec']:.2f}s "
                f"(hook={hook_duration:.2f}s + outro={dur_plan['outro_duration_sec']:.2f}s, "
                f"viral_score={result['viral_score']}, source={dur_plan['duration_source']}) — "
                f"{dur_plan['duration_rationale']}"
            )
            print(
                f"[trend_scout] Hook extracted: '{title}' by {artist} "
                f"({result['language']}, {hook_start:.1f}s -> {hook_start + hook_duration:.1f}s)"
            )
            return result
        except Exception as exc:  # noqa: BLE001
            msg = f"{candidate.get('title')}: {exc}"
            errors.append(msg)
            print(f"[trend_scout] Candidate failed: {msg}")

    raise RuntimeError(
        "Trend Scout failed to download/extract a real audio hook (synthetic audio fallback is strictly disabled). "
        f"Errors: {' | '.join(errors)}"
    )
