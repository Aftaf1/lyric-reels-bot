"""Agent 2: Trend Scout.

Selects a trending India or Global track (Hindi, English, Punjabi, Tamil, indie, etc.)
that has not been used in `history.json`, chooses the optimal trending Reels duration
per track from short-form retention signals (defaulting to the 7–15s sweet spot for
lyric hooks and seamless loops, extending only if the lyric payoff requires it),
locates the YouTube track, and extracts the exact hook WAV using `yt-dlp` + FFmpeg.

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

SWEET_SPOT_MIN_TOTAL_SEC = 7.0
SWEET_SPOT_MAX_TOTAL_SEC = 15.0
EXTENDED_MAX_TOTAL_SEC = 22.0
DEFAULT_OUTRO_DURATION_SEC = 1.4
MIN_HOOK_DURATION_SEC = 5.6
MAX_OVERRIDE_HOOK_SEC = 25.0

CURATED_TRENDING_POOL = [
    {
        "title": "Husn",
        "artist": "Anuv Jain",
        "language": "Hindi",
        "region": "India",
        "mood_hint": "longing heartbreak acoustic indie",
        "energy_level": "moody",
        "search_query": "Husn Anuv Jain official audio",
        "hook_lyrics_hint": "Dekho dekho kaisi baatein yahan ki, saath reh ke bhi dooriyaan",
    },
    {
        "title": "Jhol",
        "artist": "Maanu x Annural Khalid",
        "language": "Urdu/Punjabi",
        "region": "India/South Asia",
        "mood_hint": "warm soulful late night romance",
        "energy_level": "moody",
        "search_query": "Jhol Maanu Annural Khalid Coke Studio audio",
        "hook_lyrics_hint": "Chann vekheya te yaad teri aayi",
    },
    {
        "title": "Aasa Kooda",
        "artist": "Sai Abhyankkar",
        "language": "Tamil",
        "region": "India",
        "mood_hint": "bright upbeat indie viral groove",
        "energy_level": "upbeat",
        "search_query": "Aasa Kooda Sai Abhyankkar audio",
        "hook_lyrics_hint": "Aasa kooda vechen un mela",
    },
    {
        "title": "Birds of a Feather",
        "artist": "Billie Eilish",
        "language": "English",
        "region": "Global",
        "mood_hint": "bittersweet warm devotion nostalgic pop",
        "energy_level": "mid",
        "search_query": "Birds of a Feather Billie Eilish official audio",
        "hook_lyrics_hint": "Birds of a feather we should stick together",
    },
    {
        "title": "Tauba Tauba",
        "artist": "Karan Aujla",
        "language": "Punjabi",
        "region": "India/Global",
        "mood_hint": "high energy confident night drive anthem",
        "energy_level": "upbeat",
        "search_query": "Tauba Tauba Karan Aujla official audio",
        "hook_lyrics_hint": "Husn tera tauba tauba",
    },
    {
        "title": "Jo Tum Mere Ho",
        "artist": "Anuv Jain",
        "language": "Hindi",
        "region": "India",
        "mood_hint": "vulnerable quiet rain nostalgia",
        "energy_level": "moody",
        "search_query": "Jo Tum Mere Ho Anuv Jain official audio",
        "hook_lyrics_hint": "Jo tum mere ho toh main kuch nahi maangoon",
    },
    {
        "title": "Sailor Song",
        "artist": "Gigi Perez",
        "language": "English",
        "region": "Global",
        "mood_hint": "raw aching midnight indie folk",
        "energy_level": "moody",
        "search_query": "Sailor Song Gigi Perez official audio",
        "hook_lyrics_hint": "I saw her in the rightest way",
    },
    {
        "title": "Choo Lo",
        "artist": "The Local Train",
        "language": "Hindi",
        "region": "India",
        "mood_hint": "aching nostalgic indie rock catharsis",
        "energy_level": "mid",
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
            "Recommend 3 currently popular or evergreen-viral India or Global songs suitable for high-retention lyric Reels.\n"
            "Mix languages across picks (Hindi, English, Punjabi, Tamil, indie, etc.) with emotionally gripping hooks.\n"
            "For EACH track, choose the optimal trending Reels total duration from short-form retention signals:\n"
            "- Default strictly to the 7–15s sweet spot for punchy lyric hooks and seamless replay loops.\n"
            "- Extend beyond 15s (up to 22s max) ONLY if the lyric payoff genuinely requires the extra buildup/resolution.\n"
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
            '      "search_query": "exact YouTube search query for official audio",\n'
            '      "hook_lyrics_hint": "brief hint of the most viral chorus phrase (romanized if non-English)",\n'
            '      "approx_hook_start_sec": 45,\n'
            '      "recommended_duration_sec": 12.5,\n'
            '      "payoff_requires_extension": false,\n'
            '      "duration_rationale": "why this total Reel length maximizes completion and looping"\n'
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
                    if not isinstance(c, dict) or not c.get("title"):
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
                    print(f"[trend_scout] Selected {len(filtered)} fresh song candidates via Gemini ({model}, search={enable_search}).")
                    return filtered
            except Exception as exc:  # noqa: BLE001
                print(f"[trend_scout] Gemini candidate discovery failed (search={enable_search}): {exc}")

    # Deterministic fallback selection pool (audio itself MUST still download from YouTube!)
    fresh_pool = [
        c
        for c in CURATED_TRENDING_POOL
        if _song_key(c["title"], c["artist"]) not in used_keys and not is_already_posted(c, posted_data)[0]
    ]
    if not fresh_pool:
        fresh_pool = [c for c in CURATED_TRENDING_POOL if not is_already_posted(c, posted_data)[0]]
    if not fresh_pool:
        raise RuntimeError("All curated candidate tracks are already present in data/posted_history.json.")
    print("[trend_scout] Using curated trending candidate list (will download real audio via yt-dlp).")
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
    """Locate the highest-energy chorus/hook window matching hook_duration (skipping intro/outro tails)."""
    if full_duration <= hook_duration + 2.0:
        return 0.0

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return max(0.0, min(full_duration - hook_duration, approx_start or full_duration * 0.28))

    try:
        # Decode mono 8kHz float PCM quickly via FFmpeg for RMS energy envelope analysis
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

        win_hops = int(round(hook_duration * 2))
        if win_hops >= len(rms):
            return 0.0

        csum = np.concatenate(([0.0], np.cumsum(rms)))
        window_energy = (csum[win_hops:] - csum[:-win_hops]) / win_hops

        # Restrict to middle body of track (avoid cold intros and fade-out outros)
        min_idx = max(0, int(len(rms) * 0.14))
        max_idx = max(min_idx + 1, min(len(window_energy), int(len(rms) * 0.78)))
        scores = window_energy[min_idx:max_idx].copy()

        # Softly bias toward Gemini's estimated hook timestamp when provided
        if approx_start is not None and 5.0 < approx_start < total_sec - hook_duration:
            centers = (np.arange(min_idx, max_idx) * 0.5)
            gauss_bias = 1.0 + 0.22 * np.exp(-((centers - approx_start) / 28.0) ** 2)
            scores = scores * gauss_bias

        best_idx = min_idx + int(np.argmax(scores))
        start_sec = best_idx * 0.5
        return round(clamp(start_sec, 0.0, max(0.0, total_sec - hook_duration)), 2)
    except Exception as exc:  # noqa: BLE001
        print(f"[trend_scout] Energy peak scan failed ({exc}); using approx start.")
        return round(clamp(approx_start or full_duration * 0.28, 0.0, max(0.0, full_duration - hook_duration)), 2)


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
    """Choose optimal trending Reels duration per track from short-form retention signals.

    Strictly ignores Google Drive reference video total durations.
    Default sweet spot: 7–15s total Reel (hook + outro) for completion & seamless loops.
    Extends up to 22s total ONLY when the lyric payoff genuinely requires it.
    """
    outro = clamp(float(outro_sec or DEFAULT_OUTRO_DURATION_SEC), 1.0, 2.4)
    raw_override = str(env_override or "").strip()
    if raw_override:
        hook_sec = round(clamp(float(raw_override), MIN_HOOK_DURATION_SEC, MAX_OVERRIDE_HOOK_SEC), 2)
        total_sec = round(hook_sec + outro, 2)
        return {
            "target_total_duration_sec": total_sec,
            "hook_duration_sec": hook_sec,
            "outro_duration_sec": round(outro, 2),
            "payoff_requires_extension": total_sec > SWEET_SPOT_MAX_TOTAL_SEC,
            "duration_rationale": "Explicit HOOK_DURATION_SEC override.",
            "duration_source": "env_override",
        }

    # 1. Use Gemini retention recommendation when provided with the candidate.
    raw_rec = candidate.get("recommended_duration_sec")
    if raw_rec is not None and str(raw_rec).strip() != "":
        try:
            rec_total = float(raw_rec)
            extended_req = bool(candidate.get("payoff_requires_extension"))
            max_cap = EXTENDED_MAX_TOTAL_SEC if extended_req else SWEET_SPOT_MAX_TOTAL_SEC
            total_sec = round(clamp(rec_total, SWEET_SPOT_MIN_TOTAL_SEC, max_cap), 2)
            hook_sec = round(max(MIN_HOOK_DURATION_SEC, total_sec - outro), 2)
            rationale = str(candidate.get("duration_rationale") or "").strip()
            if not rationale:
                rationale = (
                    "Extended slightly for emotional lyric payoff."
                    if extended_req and total_sec > SWEET_SPOT_MAX_TOTAL_SEC
                    else "Sized inside 7–15s retention sweet spot for completion and seamless looping."
                )
            return {
                "target_total_duration_sec": round(hook_sec + outro, 2),
                "hook_duration_sec": hook_sec,
                "outro_duration_sec": round(outro, 2),
                "payoff_requires_extension": bool(extended_req and (hook_sec + outro) > SWEET_SPOT_MAX_TOTAL_SEC),
                "duration_rationale": rationale,
                "duration_source": "gemini_retention_plan",
            }
        except (TypeError, ValueError):
            pass

    # 2. Deterministic retention heuristic (when Gemini is unavailable or candidate is an override).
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
        total_sec = 17.0
        extended = True
        rationale = f"Extended to {total_sec:.1f}s because the {word_count}-word multi-line lyric needs room for its payoff."
    elif energy == "upbeat" or (word_count > 0 and word_count <= 7):
        total_sec = 10.5
        extended = False
        rationale = "Tight 10.5s punchy hook optimized for high completion and seamless replay loop."
    elif slow_story:
        total_sec = 14.2
        extended = False
        rationale = "Atmospheric 14.2s hook stays inside the 7–15s sweet spot while letting the emotional phrase breathe."
    else:
        total_sec = 12.6
        extended = False
        rationale = "Balanced 12.6s hook inside the 7–15s retention sweet spot for lyric clarity and looping."

    total_sec = clamp(total_sec, SWEET_SPOT_MIN_TOTAL_SEC, EXTENDED_MAX_TOTAL_SEC if extended else SWEET_SPOT_MAX_TOTAL_SEC)
    hook_sec = round(max(MIN_HOOK_DURATION_SEC, total_sec - outro), 2)
    return {
        "target_total_duration_sec": round(hook_sec + outro, 2),
        "hook_duration_sec": hook_sec,
        "outro_duration_sec": round(outro, 2),
        "payoff_requires_extension": extended,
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
    """Pick a fresh trending track, choose optimal retention duration, and extract hook WAV."""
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
            # Clean up full downloaded track promptly
            dl_meta["full_audio_path"].unlink(missing_ok=True)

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
            }
            print(
                f"[trend_scout] Retention duration chosen: total={dur_plan['target_total_duration_sec']:.2f}s "
                f"(hook={hook_duration:.2f}s + outro={dur_plan['outro_duration_sec']:.2f}s, "
                f"extended={dur_plan['payoff_requires_extension']}, source={dur_plan['duration_source']}) — "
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
