"""Viral Reel Scout Agent with Strict 8.8/10 Reference Style Gate.

Runs during the daily cron (before rendering) to discover fresh, unseen public
Instagram lyric Reels, filter by engagement (when scraper metrics exist),
enforce a strict 8.8/10 Gemini Vision style-similarity gate against
`data/master_playbook.json` (built from `assets/references/`), merge genuinely
stronger traits from passing Reels into `data/master_playbook.json`, persist
evaluated URLs in `data/watchlist.json` (`seen_urls`), and trigger
`agents/self_coder.py` when a passing Reel demonstrates a technique missing from
`remotion/src/` or `agents/`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html as html_lib
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Optional
from urllib.parse import unquote

from PIL import Image
import requests

from agents import reference_synthesizer, self_coder
from agents.utils import (
    clamp,
    extract_json_object,
    gemini_generate_json,
    gemini_model_candidates,
    load_json,
    make_gemini_client,
    safe_slug,
    save_json,
    temporary_cookie_file,
)
from utils.alerts import send_alert

_RATE_LIMIT_MARKERS = ("429", "too many requests", "rate limit", "rate_limit", "please wait a few minutes")
_LOGIN_BLOCK_MARKERS = (
    "login required",
    "login_required",
    "sign in",
    "not logged in",
    "checkpoint",
    "challenge_required",
    "instagram sent an empty media response",
    "cookies are no longer valid",
    "unauthorized",
)


def _classify_ig_block(text: str, status_code: Optional[int] = None) -> str:
    """Return 'rate_limit', 'login_block', or '' for Instagram scraping/download errors."""
    if status_code == 429:
        return "rate_limit"
    if status_code in {401, 403}:
        return "login_block"
    low = str(text or "").lower()
    if any(m in low for m in _RATE_LIMIT_MARKERS):
        return "rate_limit"
    if any(m in low for m in _LOGIN_BLOCK_MARKERS):
        return "login_block"
    return ""

DEFAULT_WATCHLIST: dict[str, Any] = {
    "niche_queries": [
        "hindi aesthetic lyric reel",
        "punjabi lyrics reel",
        "aesthetic song lyrics edits",
    ],
    "creator_handles": [],
    "max_clips_per_run": 3,
    "min_style_similarity": 8.8,
    "min_engagement": {"likes": 10000, "views": 100000},
    "seen_urls": [],
}

MAX_SEEN_URLS = 500
REEL_URL_RE = re.compile(
    r"https?://(?:www\.|m\.)?instagram\.com/(?:[A-Za-z0-9._]+/)?(?:reel|reels)/([A-Za-z0-9_-]{5,30})",
    flags=re.IGNORECASE,
)


def normalize_reel_url(raw_url: str) -> str:
    """Canonicalize any Instagram Reel URL to https://www.instagram.com/reel/<CODE>/."""
    text = unquote(html_lib.unescape(str(raw_url or "").strip()))
    match = REEL_URL_RE.search(text)
    if not match:
        return ""
    code = match.group(1)
    return f"https://www.instagram.com/reel/{code}/"


def _to_int_metric(val: Any) -> Optional[int]:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        num = int(float(val))
        return num if num >= 0 else None
    except (TypeError, ValueError):
        return None


def _engagement_score(cand: dict[str, Any]) -> int:
    views = _to_int_metric(cand.get("views")) or 0
    likes = _to_int_metric(cand.get("likes")) or 0
    comments = _to_int_metric(cand.get("comments")) or 0
    return views + likes * 10 + comments * 20


def _passes_engagement(cand: dict[str, Any], min_eng: dict[str, Any]) -> tuple[bool, str]:
    """Enforce min_engagement whenever metrics are returned by the scraper API."""
    min_likes = int(min_eng.get("likes") or 0)
    min_views = int(min_eng.get("views") or 0)
    likes = _to_int_metric(cand.get("likes"))
    views = _to_int_metric(cand.get("views"))

    if likes is None and views is None:
        return True, "no_metrics_returned"

    failures: list[str] = []
    if likes is not None and min_likes > 0 and likes < min_likes:
        failures.append(f"likes={likes}<{min_likes}")
    if views is not None and min_views > 0 and views < min_views:
        failures.append(f"views={views}<{min_views}")

    if failures:
        return False, ", ".join(failures)
    return True, f"likes={likes if likes is not None else 'n/a'}, views={views if views is not None else 'n/a'}"


def _discover_via_apify(
    apify_token: str,
    handles: list[str],
    queries: list[str],
    limit: int = 12,
    block_events: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    headers = {"Authorization": f"Bearer {apify_token}", "Content-Type": "application/json"}

    clean_handles = [h.strip().lstrip("@") for h in handles if h.strip().lstrip("@")]
    if clean_handles:
        try:
            url = "https://api.apify.com/v2/acts/apify~instagram-reel-scraper/run-sync-get-dataset-items"
            payload = {"username": clean_handles[:5], "resultsLimit": max(6, limit)}
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            block_kind = _classify_ig_block(resp.text[:300] if resp.status_code >= 400 else "", status_code=resp.status_code)
            if block_kind and block_events is not None:
                block_events.append({"source": "apify:reel_scraper", "kind": block_kind, "status": resp.status_code})
            if resp.status_code < 400:
                items = resp.json() if isinstance(resp.json(), list) else []
                for it in items:
                    norm = normalize_reel_url(it.get("url") or (f"https://www.instagram.com/reel/{it.get('shortCode')}/" if it.get("shortCode") else ""))
                    if not norm:
                        continue
                    candidates.append(
                        {
                            "url": norm,
                            "source": "apify:reel_scraper",
                            "likes": _to_int_metric(it.get("likesCount") or it.get("likes")),
                            "views": _to_int_metric(it.get("videoViewCount") or it.get("videoPlayCount") or it.get("views")),
                            "comments": _to_int_metric(it.get("commentsCount") or it.get("comments")),
                            "caption": str(it.get("caption") or "")[:200],
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_scout] Apify handle scrape failed: {exc}")

    # Hashtag discovery from niche queries
    hashtags = []
    for q in queries[:3]:
        tag = re.sub(r"[^a-z0-9]", "", q.lower())
        if tag and tag not in hashtags:
            hashtags.append(tag[:30])
    if hashtags:
        try:
            url = "https://api.apify.com/v2/acts/apify~instagram-hashtag-scraper/run-sync-get-dataset-items"
            payload = {"hashtags": hashtags, "resultsType": "reels", "resultsLimit": max(6, limit)}
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            block_kind = _classify_ig_block(resp.text[:300] if resp.status_code >= 400 else "", status_code=resp.status_code)
            if block_kind and block_events is not None:
                block_events.append({"source": "apify:hashtag_scraper", "kind": block_kind, "status": resp.status_code})
            if resp.status_code < 400:
                items = resp.json() if isinstance(resp.json(), list) else []
                for it in items:
                    norm = normalize_reel_url(it.get("url") or (f"https://www.instagram.com/reel/{it.get('shortCode')}/" if it.get("shortCode") else ""))
                    if not norm:
                        continue
                    candidates.append(
                        {
                            "url": norm,
                            "source": "apify:hashtag_scraper",
                            "likes": _to_int_metric(it.get("likesCount") or it.get("likes")),
                            "views": _to_int_metric(it.get("videoViewCount") or it.get("videoPlayCount") or it.get("views")),
                            "comments": _to_int_metric(it.get("commentsCount") or it.get("comments")),
                            "caption": str(it.get("caption") or "")[:200],
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_scout] Apify hashtag scrape failed: {exc}")

    return candidates


def _discover_via_scrapfly(
    scrapfly_key: str,
    handles: list[str],
    queries: list[str],
    block_events: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    targets: list[tuple[str, str]] = []
    for h in handles[:3]:
        clean = h.strip().lstrip("@")
        if clean:
            targets.append((f"https://www.instagram.com/{clean}/reels/", "scrapfly:profile"))
    for q in queries[:3]:
        search_url = f"https://duckduckgo.com/html/?q={requests.utils.quote(f'site:instagram.com/reel/ {q}')}"
        targets.append((search_url, "scrapfly:search"))

    for target_url, src in targets:
        try:
            resp = requests.get(
                "https://api.scrapfly.io/scrape",
                params={"key": scrapfly_key, "url": target_url, "render_js": "false"},
                timeout=45,
            )
            if resp.status_code >= 400:
                block_kind = _classify_ig_block(resp.text[:300], status_code=resp.status_code)
                if block_kind and block_events is not None:
                    block_events.append({"source": src, "kind": block_kind, "status": resp.status_code})
                continue
            body = str((resp.json().get("result") or {}).get("content") or "")
            if "instagram.com" in target_url:
                block_kind = _classify_ig_block(body[:2000])
                if block_kind and block_events is not None and not REEL_URL_RE.search(body):
                    block_events.append({"source": src, "kind": block_kind, "status": resp.status_code})
            for match in REEL_URL_RE.finditer(body):
                norm = f"https://www.instagram.com/reel/{match.group(1)}/"
                candidates.append(
                    {"url": norm, "source": src, "likes": None, "views": None, "comments": None, "caption": ""}
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_scout] Scrapfly request failed for {target_url}: {exc}")
    return candidates


def _discover_via_web_search(queries: list[str], gemini_api_key: str = "") -> list[dict[str, Any]]:
    """Zero-cost fallback discovering public instagram.com/reel/ URLs via web search."""
    candidates: list[dict[str, Any]] = []
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    for q in queries[:4]:
        search_q = f"site:instagram.com/reel/ {q}"
        try:
            resp = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": search_q},
                headers=headers,
                timeout=20,
            )
            if resp.status_code < 400 and resp.text:
                decoded = unquote(html_lib.unescape(resp.text))
                for match in REEL_URL_RE.finditer(decoded):
                    norm = f"https://www.instagram.com/reel/{match.group(1)}/"
                    candidates.append(
                        {
                            "url": norm,
                            "source": "web_search:ddg",
                            "likes": None,
                            "views": None,
                            "comments": None,
                            "caption": "",
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_scout] Web search fallback failed for '{q}': {exc}")

    # Optional Gemini Google Search grounding if DDG returned nothing
    if not candidates and gemini_api_key:
        try:
            prompt = (
                "Find fresh, popular public Instagram Reel URLs matching these lyric-reel queries: "
                f"{queries[:3]}. Return ONLY valid JSON:\n"
                '{"reels": [{"url": "https://www.instagram.com/reel/CODE/", "caption": "short note"}]}'
            )
            data, model = gemini_generate_json(gemini_api_key, prompt, enable_search=True)
            for item in (data.get("reels") or []):
                if not isinstance(item, dict):
                    continue
                norm = normalize_reel_url(str(item.get("url") or ""))
                if norm:
                    candidates.append(
                        {
                            "url": norm,
                            "source": f"gemini_search:{model}",
                            "likes": None,
                            "views": None,
                            "comments": None,
                            "caption": str(item.get("caption") or "")[:200],
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_scout] Gemini grounded search skipped: {exc}")

    return candidates


def _dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_url: dict[str, dict[str, Any]] = {}
    for c in candidates:
        norm = normalize_reel_url(str(c.get("url") or ""))
        if not norm:
            continue
        prev = by_url.get(norm)
        if prev is None or _engagement_score(c) > _engagement_score(prev):
            by_url[norm] = {**c, "url": norm}
    ranked = sorted(by_url.values(), key=_engagement_score, reverse=True)
    return ranked


def _download_reel(
    url: str,
    out_dir: Path,
    yt_cookies: str = "",
    block_events: Optional[list[dict[str, Any]]] = None,
) -> Optional[Path]:
    """Download a public Instagram Reel to out_dir via yt-dlp; return None gracefully on blocks/failures."""
    yt_dlp_bin = shutil.which("yt-dlp")
    out_dir.mkdir(parents=True, exist_ok=True)
    code_match = REEL_URL_RE.search(url)
    slug = safe_slug(code_match.group(1) if code_match else url, max_len=32)
    dest_tmpl = str(out_dir / f"{slug}.%(ext)s")

    if not yt_dlp_bin:
        try:
            import yt_dlp  # type: ignore

            with temporary_cookie_file(yt_cookies, out_dir) as cookie_path:
                opts: dict[str, Any] = {
                    "outtmpl": dest_tmpl,
                    "format": "mp4/best",
                    "quiet": True,
                    "no_warnings": True,
                    "noplaylist": True,
                    "socket_timeout": 25,
                }
                if cookie_path:
                    opts["cookiefile"] = str(cookie_path)
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([url])
        except Exception as exc:  # noqa: BLE001
            err_txt = str(exc)
            block_kind = _classify_ig_block(err_txt)
            if block_kind and block_events is not None:
                block_events.append({"source": "yt_dlp:module", "url": url, "kind": block_kind, "detail": err_txt[:180]})
            print(f"[viral_scout] yt-dlp module download failed for {url}: {exc}")
            return None
    else:
        with temporary_cookie_file(yt_cookies, out_dir) as cookie_path:
            cmd = [
                yt_dlp_bin,
                "--no-playlist",
                "--no-warnings",
                "-f",
                "mp4/best",
                "-o",
                dest_tmpl,
                "--socket-timeout",
                "25",
            ]
            if cookie_path:
                cmd.extend(["--cookies", str(cookie_path)])
            cmd.append(url)
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=75)
                if res.returncode != 0:
                    err_tail = (res.stderr or res.stdout)[-300:]
                    block_kind = _classify_ig_block(err_tail)
                    if block_kind and block_events is not None:
                        block_events.append({"source": "yt_dlp:cli", "url": url, "kind": block_kind, "detail": err_tail[:180]})
                    print(f"[viral_scout] yt-dlp CLI failed for {url}: {err_tail[-240:]}")
                    return None
            except Exception as exc:  # noqa: BLE001
                err_txt = str(exc)
                block_kind = _classify_ig_block(err_txt)
                if block_kind and block_events is not None:
                    block_events.append({"source": "yt_dlp:cli", "url": url, "kind": block_kind, "detail": err_txt[:180]})
                print(f"[viral_scout] yt-dlp CLI error for {url}: {exc}")
                return None

    files = sorted(p for p in out_dir.glob(f"{slug}.*") if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"} and p.stat().st_size > 20_000)
    return files[0] if files else None


def evaluate_candidate_style_gate(
    candidate_kfs: list[Path],
    reference_keyframes: list[str],
    master_playbook: dict[str, Any],
    specs: dict[str, Any],
    avg_cut_sec: float,
    stats: dict[str, Any],
    min_style_similarity: float,
    gemini_api_key: str,
) -> dict[str, Any]:
    """Strict 8.8/10 Gemini Vision Reference Style Gate + trait/missing-technique extractor."""
    if not gemini_api_key or not candidate_kfs:
        return {
            "passed": False,
            "style_similarity_score": 0.0,
            "exact_format_match": False,
            "reason": "Gemini Vision unavailable for strict 8.8/10 style gate.",
            "source": "gate_unavailable",
            "extracted_traits": {},
            "missing_techniques": [],
            "needs_code_edit": False,
            "target_files": [],
            "code_edit_instructions": "",
        }

    ref_paths = [Path(p) for p in reference_keyframes if Path(p).exists()][:4]
    try:
        client = make_gemini_client(gemini_api_key)
        cand_imgs = [Image.open(p).convert("RGB") for p in candidate_kfs[:4]]
        ref_imgs = [Image.open(p).convert("RGB") for p in ref_paths]
        prompt = (
            "You are a ruthless Reference Style Gatekeeper for @lyrisongs.\n"
            f"The FIRST {len(cand_imgs)} images are keyframes from a newly discovered candidate Instagram Reel.\n"
            + (
                f"The NEXT {len(ref_imgs)} images are keyframes from our gold-standard reference set (`assets/references/`).\n"
                if ref_imgs
                else "Compare strictly against `master_playbook` below.\n"
            )
            + f"Current `data/master_playbook.json` traits: {master_playbook.get('synthesized_traits')}\n"
            f"Candidate specs: aspect={specs.get('aspect_ratio')}, duration={specs.get('duration_sec')}s, "
            f"avg_cut_sec={avg_cut_sec}, brightness={stats.get('brightness')}, contrast={stats.get('contrast')}, "
            f"letterbox_fraction={stats.get('letterbox_fraction')}\n\n"
            "Ignore mobile screen-recording UI (status bars, Like/Share icons, handles, nav bars).\n"
            f"STRICT GATE: Score `style_similarity_score` from 0.0 to 10.0. Only give >= {min_style_similarity} "
            "if it is a high-craft aesthetic lyric-reel match (full-bleed 9:16, cinematic grading, "
            "editorial typography hierarchy, kinetic word rhythm, zero clutter/memes/talking-heads/watermarked spam).\n"
            "If it PASSES, also extract its strongest craft traits across pacing, framing, typography, active-word "
            "highlight, color grading, film texture/light leaks, hook, and outro — and identify any visual effect, "
            "transition, or typography technique missing from our Remotion/Python pipeline (`remotion/src/LyricReel.tsx`, "
            "`remotion/src/Root.tsx`, `remotion/src/types.ts`, `agents/renderer.py`, `agents/lyric_sync.py`, "
            "`agents/creative_director.py`, `agents/hook_specialist.py`, `agents/metaphor_analyst.py`).\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "style_similarity_score": 0.0,\n'
            '  "exact_format_match": false,\n'
            '  "reason": "1 crisp sentence explaining pass/discard",\n'
            '  "extracted_traits": {\n'
            '    "framing": "",\n'
            '    "pacing": {"target_avg_cut_sec": 2.2, "cross_dissolve_sec": 0.55, "energy": "", "rule": ""},\n'
            '    "typography_hierarchy": {"display_style": "", "secondary_style": "", "placement": "", "rule": ""},\n'
            '    "active_word_highlight": {"style": ""},\n'
            '    "color_grading": {"contrast_target": "", "saturation_style": ""},\n'
            '    "film_texture": {"grain_strength": 0.06, "light_leak_opacity": 0.14, "vignette_strength": 0.42},\n'
            '    "hook_treatment": {"window_sec": 1.8, "rule": ""},\n'
            '    "outro_polish": {"duration_sec": 1.4, "style": ""}\n'
            "  },\n"
            '  "stronger_than_playbook": false,\n'
            '  "missing_techniques": [],\n'
            '  "needs_code_edit": false,\n'
            '  "target_files": [],\n'
            '  "code_edit_instructions": ""\n'
            "}"
        )
        contents: list[Any] = [prompt, *cand_imgs, *ref_imgs]
        for model in gemini_model_candidates():
            try:
                resp = client.models.generate_content(model=model, contents=contents)
                parsed = extract_json_object(getattr(resp, "text", "") or "")
                sim_score = round(clamp(float(parsed.get("style_similarity_score") or 0.0), 0.0, 10.0), 1)
                exact_match = parsed.get("exact_format_match") is True
                passed = (sim_score >= min_style_similarity) and exact_match
                return {
                    "passed": passed,
                    "style_similarity_score": sim_score,
                    "exact_format_match": exact_match,
                    "reason": str(parsed.get("reason") or (f"Matched >= {min_style_similarity}/10 reference style." if passed else "Below strict style threshold.")).strip(),
                    "source": f"gemini_vision:{model}",
                    "extracted_traits": parsed.get("extracted_traits") if isinstance(parsed.get("extracted_traits"), dict) else {},
                    "stronger_than_playbook": parsed.get("stronger_than_playbook") is True,
                    "missing_techniques": [str(x) for x in (parsed.get("missing_techniques") or []) if x],
                    "needs_code_edit": parsed.get("needs_code_edit") is True,
                    "target_files": [str(x) for x in (parsed.get("target_files") or []) if x],
                    "code_edit_instructions": str(parsed.get("code_edit_instructions") or "").strip(),
                }
            except Exception as exc:  # noqa: BLE001
                print(f"[viral_scout] Style gate model '{model}' failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"[viral_scout] Style gate skipped: {exc}")

    return {
        "passed": False,
        "style_similarity_score": 0.0,
        "exact_format_match": False,
        "reason": "All Gemini Vision models failed during 8.8/10 style gate.",
        "source": "gate_error",
        "extracted_traits": {},
        "missing_techniques": [],
        "needs_code_edit": False,
        "target_files": [],
        "code_edit_instructions": "",
    }


def _merge_stronger_traits(master_playbook: dict[str, Any], gate_res: dict[str, Any], candidate: dict[str, Any], avg_cut_sec: float) -> bool:
    """Merge non-empty genuinely stronger traits from an 8.8+/10 qualifying Reel into master_playbook.json."""
    extracted = gate_res.get("extracted_traits") or {}
    if not isinstance(extracted, dict):
        return False

    traits = dict(master_playbook.get("synthesized_traits") or {})
    updated = False

    if gate_res.get("stronger_than_playbook"):
        for key in ("framing", "active_word_highlight", "hook_treatment", "outro_polish", "typography_hierarchy", "color_grading"):
            val = extracted.get(key)
            if isinstance(val, str) and val.strip():
                traits[key] = val.strip()
                updated = True
            elif isinstance(val, dict):
                merged = dict(traits.get(key) or {}) if isinstance(traits.get(key), dict) else {}
                for sk, sv in val.items():
                    if isinstance(sv, str) and sv.strip():
                        merged[sk] = sv.strip()
                        updated = True
                    elif isinstance(sv, (int, float)):
                        merged[sk] = sv
                        updated = True
                if merged:
                    traits[key] = merged

        ft = extracted.get("film_texture")
        if isinstance(ft, dict):
            cur_ft = dict(traits.get("film_texture") or {})
            if ft.get("grain_strength") is not None:
                cur_ft["grain_strength"] = round(clamp(float(ft["grain_strength"]), 0.02, 0.12), 3)
                updated = True
            if ft.get("light_leak_opacity") is not None:
                cur_ft["light_leak_opacity"] = round(clamp(float(ft["light_leak_opacity"]), 0.0, 0.30), 2)
                updated = True
            if ft.get("vignette_strength") is not None:
                cur_ft["vignette_strength"] = round(clamp(float(ft["vignette_strength"]), 0.22, 0.65), 2)
                updated = True
            traits["film_texture"] = cur_ft

        pc = extracted.get("pacing")
        if isinstance(pc, dict):
            cur_pc = dict(traits.get("pacing") or {})
            if pc.get("target_avg_cut_sec") is not None:
                cur_pc["target_avg_cut_sec"] = round(clamp(float(pc["target_avg_cut_sec"]), 1.2, 3.5), 2)
                updated = True
            if pc.get("cross_dissolve_sec") is not None:
                cur_pc["cross_dissolve_sec"] = round(clamp(float(pc["cross_dissolve_sec"]), 0.35, 0.9), 2)
                updated = True
            if str(pc.get("rule") or "").strip():
                cur_pc["rule"] = str(pc["rule"]).strip()
                updated = True
            traits["pacing"] = cur_pc

    master_playbook["synthesized_traits"] = traits
    master_playbook["default_aspect_ratio_mode"] = "full_9_16"
    master_playbook["target_score_threshold"] = 9.3

    scouted = list(master_playbook.get("scouted_references") or [])
    scouted.append(
        {
            "url": candidate["url"],
            "scouted_at_utc": datetime.now(timezone.utc).isoformat(),
            "style_similarity_score": gate_res["style_similarity_score"],
            "likes": candidate.get("likes"),
            "views": candidate.get("views"),
            "avg_cut_sec": avg_cut_sec,
            "missing_techniques": gate_res.get("missing_techniques") or [],
            "traits_merged": updated,
        }
    )
    master_playbook["scouted_references"] = scouted[-50:]
    master_playbook["source_count"] = int(master_playbook.get("source_count") or 0) + 1
    return True


DEFAULT_TRENDING_CACHE_DIR = Path(".cache/trending_ref")
TRENDING_SLICE_FILENAME = "trending_ref_20s.mp4"
TRENDING_META_FILENAME = "trending_ref_meta.json"
TRENDING_BLUEPRINT_FILENAME = "viral_blueprint.json"
TRENDING_KEYFRAMES_DIRNAME = "keyframes"
TRENDING_SLICE_MAX_SEC = 20.0
TRENDING_SLICE_MAX_BYTES = 25 * 1024 * 1024

SHORTS_URL_RE = re.compile(
    r"https?://(?:www\.|m\.)?youtube\.com/shorts/([A-Za-z0-9_-]{8,15})",
    flags=re.IGNORECASE,
)
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")
_NON_LYRIC_NOISE_MARKERS = (
    "tutorial",
    "how to",
    "reaction",
    "podcast",
    "full song",
    "jukebox",
    "1 hour",
    "playlist",
    "compilation",
    "capcut tutorial",
    "interview",
    "trailer",
    "making of",
    "karaoke",
    "instrumental",
    "guitar cover",
    "dance cover",
)
_LYRIC_KEYWORDS = (
    "lyric",
    "lyrics",
    "aesthetic",
    "edit",
    "status",
    "lofi",
    "reel",
    "song",
    "slowed",
    "reverb",
    "lines",
    "poetry",
)
_FALLBACK_SHORTS_QUERIES: tuple[str, ...] = (
    "hindi aesthetic lyrics edit shorts",
    "punjabi lyrics aesthetic vertical shorts",
    "english aesthetic song lyrics edit 9:16 shorts",
    "aesthetic lyric reel edit shorts",
)


def _detect_silent_intro_sec(clip_path: Path, max_skip_sec: float = 4.0) -> float:
    """Return leading dead-silence duration (up to max_skip_sec) so the <=20s slice keeps the real hook."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not clip_path.exists():
        return 0.0
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostats",
                "-loglevel",
                "info",
                "-t",
                f"{max_skip_sec + 2.0:.1f}",
                "-i",
                str(clip_path),
                "-af",
                "silencedetect=noise=-38dB:d=0.6",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        stderr = proc.stderr or ""
        m_start = _SILENCE_START_RE.search(stderr)
        m_end = _SILENCE_END_RE.search(stderr)
        if m_start and m_end:
            s0 = float(m_start.group(1))
            s1 = float(m_end.group(1))
            if s0 <= 0.15 and 0.6 <= s1 <= max_skip_sec:
                return round(s1, 2)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _summarize_viral_blueprint(bp: dict[str, Any]) -> dict[str, Any]:
    """Build a compact summary of the 7-aspect viral blueprint for metadata/logging."""
    pal_raw = bp.get("dominant_palette")
    raw_colors = pal_raw.get("hex_colors") if isinstance(pal_raw, dict) else (pal_raw if isinstance(pal_raw, list) else [])
    hex_colors = [
        str(c.get("hex") if isinstance(c, dict) else c).strip()
        for c in (raw_colors or [])
        if c and str(c.get("hex") if isinstance(c, dict) else c).strip()
    ]
    mean_motion = float(bp.get("avg_motion_energy") or 0.0)
    if mean_motion <= 0.0:
        nums = [float(x) for x in (bp.get("motion_energy_curve") or []) if isinstance(x, (int, float))]
        mean_motion = round(sum(nums) / len(nums), 4) if nums else 0.0
    depth_prof = bp.get("depth_motion_profile") or {}
    vis_density = bp.get("visual_density") if isinstance(bp.get("visual_density"), dict) else {}
    return {
        "duration_sec": float(bp.get("duration_sec") or 0.0),
        "cuts_per_min": float(bp.get("cuts_per_min") or 0.0),
        "avg_shot_duration_sec": float(bp.get("avg_shot_duration_sec") or 0.0),
        "cut_timestamps": list(bp.get("cut_timestamps") or [])[:24],
        "dominant_palette": hex_colors[:6],
        "text_zone_ratio": float(bp.get("text_zone_ratio") or 0.0),
        "motion_energy_mean": round(mean_motion, 4),
        "depth_motion_speed": float(depth_prof.get("parallax_speed") or depth_prof.get("mean_speed") or 0.0),
        "transition_types": list(bp.get("transition_types") or [])[:8],
        "sfx_peak_count": len(bp.get("sfx_timestamps") or []),
        "frame_coverage_ratio": float(vis_density.get("frame_coverage_ratio") or bp.get("frame_coverage_ratio") or 0.0),
        "density_label": str(vis_density.get("density_label") or ""),
    }


def analyze_cached_trending_clip(
    clip_path: Path,
    cache_dir: Path = DEFAULT_TRENDING_CACHE_DIR,
    *,
    meta: Optional[dict[str, Any]] = None,
    keyframe_count: int = 4,
) -> tuple[Optional[dict[str, Any]], list[str]]:
    """Run full 7-aspect reference_blueprint extraction and extract reusable keyframes for a cached trending clip."""
    if not clip_path.exists() or clip_path.stat().st_size <= 20_000:
        return None, []

    cache_dir.mkdir(parents=True, exist_ok=True)
    bp_path = cache_dir / TRENDING_BLUEPRINT_FILENAME
    kf_dir = cache_dir / TRENDING_KEYFRAMES_DIRNAME
    blueprint: Optional[dict[str, Any]] = None
    kf_paths: list[str] = []

    try:
        import reference_blueprint

        extracted = reference_blueprint.extract_blueprint(
            clip_path,
            out_json=bp_path,
            role="viral",
        )
        if int(extracted.get("frames_sampled") or 0) > 0:
            blueprint = extracted
    except Exception as exc:  # noqa: BLE001
        print(f"[viral_scout] Viral blueprint extraction failed for {clip_path.name}: {exc}")

    try:
        specs = reference_synthesizer._probe_video_specs(clip_path)
        dur = float((blueprint or {}).get("duration_sec") or specs.get("duration_sec") or 0.0)
        if dur <= 0.0:
            dur = TRENDING_SLICE_MAX_SEC
        kfs = reference_synthesizer._extract_keyframes(clip_path, kf_dir, dur, count=keyframe_count)
        kf_paths = [str(p) for p in kfs if p and Path(p).exists()]
    except Exception as exc:  # noqa: BLE001
        print(f"[viral_scout] Viral keyframe extraction failed for {clip_path.name}: {exc}")

    meta_path = cache_dir / TRENDING_META_FILENAME
    merged_meta = dict(meta) if isinstance(meta, dict) else dict(load_json(meta_path, default={}) or {})
    if blueprint is not None:
        merged_meta["blueprint_path"] = str(bp_path)
        merged_meta["blueprint_summary"] = _summarize_viral_blueprint(blueprint)
    if kf_paths:
        merged_meta["viral_keyframes"] = kf_paths
    if blueprint is not None or kf_paths:
        save_json(meta_path, merged_meta)
        bp_sum = merged_meta.get("blueprint_summary") or {}
        print(
            f"[viral_scout] Analyzed trending clip -> blueprint={bp_path.name} "
            f"(cuts/min={bp_sum.get('cuts_per_min', 0.0)}, avg_shot={bp_sum.get('avg_shot_duration_sec', 0.0)}s, "
            f"sfx_peaks={bp_sum.get('sfx_peak_count', 0)}, palette={bp_sum.get('dominant_palette', [])[:3]}, "
            f"keyframes={len(kf_paths)})"
        )
    return blueprint, kf_paths


def cache_trending_reel_slice(
    clip_path: Path,
    *,
    url: str,
    cache_dir: Path = DEFAULT_TRENDING_CACHE_DIR,
    likes: Any = None,
    views: Any = None,
    style_score: Optional[float] = None,
    accepted_style_gate: bool = False,
    max_sec: float = TRENDING_SLICE_MAX_SEC,
    max_bytes: int = TRENDING_SLICE_MAX_BYTES,
) -> Optional[Path]:
    """Trim and cache a <=20s compact MP4 slice of a viral/trending lyric Reel and run 7-aspect visual analysis."""
    if not clip_path.exists() or clip_path.stat().st_size <= 20_000:
        return None
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("[viral_scout] ffmpeg not found; cannot cache trimmed trending Reel slice.")
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / TRENDING_SLICE_FILENAME
    tmp_dest = cache_dir / f".{TRENDING_SLICE_FILENAME}.tmp.mp4"
    tmp_dest.unlink(missing_ok=True)
    skip_sec = _detect_silent_intro_sec(clip_path)
    cmd = [ffmpeg_bin, "-y", "-nostats", "-loglevel", "error"]
    if skip_sec > 0.0:
        cmd.extend(["-ss", f"{skip_sec:.2f}"])
    cmd.extend(
        [
            "-i",
            str(clip_path),
            "-t",
            f"{max_sec:.2f}",
            "-vf",
            "scale='min(720,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(tmp_dest),
        ]
    )
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0 or not tmp_dest.exists() or tmp_dest.stat().st_size <= 20_000:
            tmp_dest.unlink(missing_ok=True)
            err = (proc.stderr or "").strip()[:160]
            print(f"[viral_scout] Failed caching trending Reel slice for {url}: {err or 'empty output'}")
            return None
        if tmp_dest.stat().st_size > max_bytes:
            tmp_dest.unlink(missing_ok=True)
            print(f"[viral_scout] Trending Reel slice exceeded {max_bytes / (1024 * 1024):.1f} MB; skipping cache update.")
            return None
        tmp_dest.replace(dest)
        meta = {
            "url": url,
            "cached_at_utc": datetime.now(timezone.utc).isoformat(),
            "likes": likes,
            "views": views,
            "style_score": style_score,
            "accepted_style_gate": bool(accepted_style_gate),
            "slice_max_sec": max_sec,
            "intro_silence_skipped_sec": skip_sec,
            "size_bytes": dest.stat().st_size,
        }
        save_json(cache_dir / TRENDING_META_FILENAME, meta)
        print(
            f"[viral_scout] Cached trending Reel slice -> {dest} "
            f"({dest.stat().st_size / (1024 * 1024):.2f} MB, <= {max_sec:.0f}s, skip_silence={skip_sec:.2f}s)"
        )
        analyze_cached_trending_clip(dest, cache_dir=cache_dir, meta=meta)
        return dest
    except Exception as exc:  # noqa: BLE001
        tmp_dest.unlink(missing_ok=True)
        print(f"[viral_scout] Failed caching trending Reel slice ({type(exc).__name__}: {exc})")
        return None


FALLBACK_TRENDING_CACHE_DIRS: tuple[Path, ...] = (
    Path("assets/trending_ref"),
    Path("references/trending"),
)


def load_cached_trending_reel(
    cache_dir: Path = DEFAULT_TRENDING_CACHE_DIR,
    extra_dirs: Optional[tuple[Path, ...]] = None,
) -> tuple[Optional[Path], dict[str, Any]]:
    """Return cached <=20s trending Reel MP4 path and metadata (scanning fallback local dirs automatically)."""
    search_dirs: list[Path] = [cache_dir]
    if extra_dirs is not None:
        search_dirs.extend(extra_dirs)
    elif cache_dir == DEFAULT_TRENDING_CACHE_DIR:
        search_dirs.extend(FALLBACK_TRENDING_CACHE_DIRS)

    valid_exts = {".mp4", ".mov", ".webm"}
    any_dir_existed = False
    too_small_found: list[str] = []

    for d in search_dirs:
        if not d.exists() or not d.is_dir():
            continue
        any_dir_existed = True
        exact = d / TRENDING_SLICE_FILENAME
        meta_path = d / TRENDING_META_FILENAME
        if exact.exists() and exact.is_file():
            if exact.stat().st_size > 20_000:
                meta = load_json(meta_path, default={}) or {}
                out_meta = dict(meta) if isinstance(meta, dict) else {}
                out_meta.setdefault("cache_dir", str(d))
                return exact, out_meta
            too_small_found.append(f"{exact} ({exact.stat().st_size}B)")

        # Pick newest valid local video slice inside cache/fallback directory
        candidates = sorted(
            (p for p in d.iterdir() if p.is_file() and p.suffix.lower() in valid_exts),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in candidates:
            if cand.stat().st_size > 20_000:
                meta = load_json(meta_path, default={}) or {}
                out_meta = dict(meta) if isinstance(meta, dict) else {}
                out_meta.setdefault("url", f"local_cache:{cand.name}")
                out_meta.setdefault("source", "local_cache")
                out_meta.setdefault("cache_dir", str(d))
                return cand, out_meta
            too_small_found.append(f"{cand} ({cand.stat().st_size}B)")

    checked_str = ", ".join(str(d) for d in search_dirs)
    if too_small_found:
        reason = f"Only invalid/undersized clip(s) found ({', '.join(too_small_found[:3])}) in {checked_str}"
    elif not any_dir_existed:
        reason = f"{cache_dir}/ missing (no local trending clip found in {checked_str})"
    else:
        reason = f"{cache_dir}/ is empty (no valid .mp4/.mov/.webm found in {checked_str})"
    return None, {"missing_reason": reason, "searched_dirs": [str(d) for d in search_dirs]}


def _shorts_ejs_cli_args() -> list[str]:
    """Return yt-dlp CLI JS-runtime args matching trend_scout so YouTube Shorts formats resolve cleanly."""
    args: list[str] = []
    if shutil.which("node"):
        args.extend(["--js-runtimes", "node"])
    elif shutil.which("deno"):
        args.extend(["--js-runtimes", "deno"])
    args.extend(["--remote-components", "ejs:github"])
    return args


def _build_yt_dlp_ejs_opts(yt_dlp: Any) -> dict[str, Any]:
    """Return yt-dlp Python API EJS JS-runtime options supported by the installed version."""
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


def _is_valid_lyric_short_info(entry: dict[str, Any]) -> tuple[bool, str, tuple[int, int, int, float]]:
    """Filter public Short candidates to vertical 5-75s lyric edits and return a ranking tuple."""
    title = str(entry.get("title") or "").strip()
    low_title = title.lower()
    if any(noise in low_title for noise in _NON_LYRIC_NOISE_MARKERS):
        return False, "noise_title", (0, 0, 0, 0.0)

    dur = entry.get("duration")
    dur_val = float(dur) if isinstance(dur, (int, float)) else 0.0
    if dur_val > 0.0 and not (5.0 <= dur_val <= 75.0):
        return False, f"duration_out_of_range({dur_val:.1f}s)", (0, 0, 0, 0.0)

    width = int(entry.get("width") or 0)
    height = int(entry.get("height") or 0)
    raw_url = str(entry.get("webpage_url") or entry.get("url") or "").lower()
    is_shorts_url = "/shorts/" in raw_url
    is_vertical = 0
    if width > 0 and height > 0:
        if width > height * 1.15:
            return False, f"landscape({width}x{height})", (0, 0, 0, 0.0)
        is_vertical = 1 if height >= width else 0
    elif is_shorts_url:
        is_vertical = 1

    kw_hits = sum(1 for kw in _LYRIC_KEYWORDS if kw in low_title)
    if is_vertical == 0 and not is_shorts_url and kw_hits == 0:
        return False, "missing_vertical_and_lyric_signal", (0, 0, 0, 0.0)

    views = min(int(entry.get("view_count") or 0), 50_000_000)
    dur_fit = -abs((dur_val or 18.0) - 18.0)
    return True, "ok", (is_vertical, kw_hits, views, dur_fit)


def _discover_shorts_urls_via_ddg(queries: list[str]) -> list[str]:
    """Zero-key fallback scraping public youtube.com/shorts/ URLs via DuckDuckGo HTML."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    found: list[str] = []
    seen: set[str] = set()
    for q in queries[:3]:
        try:
            resp = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": f"site:youtube.com/shorts/ {q}"},
                headers=headers,
                timeout=20,
            )
            if resp.status_code < 400 and resp.text:
                decoded = unquote(html_lib.unescape(resp.text))
                for match in SHORTS_URL_RE.finditer(decoded):
                    url = f"https://www.youtube.com/shorts/{match.group(1)}"
                    if url not in seen:
                        seen.add(url)
                        found.append(url)
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_scout] DDG Shorts backup failed for '{q}': {exc}")
    return found


def _build_shorts_download_strategies(
    ejs_opts: dict[str, Any],
    cookie_path: Optional[Path] = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Build multi-client yt-dlp strategies mirroring trend_scout's resilient fallback chain."""
    fmt_pref = "best[ext=mp4][height<=1280]/best[height<=1280]/bestvideo[height<=1280]+bestaudio/b/best"
    strategies: list[tuple[str, dict[str, Any]]] = []
    if cookie_path:
        cf = str(cookie_path)
        strategies.append(
            (
                "cookies:web_safari,mweb,default",
                {
                    "cookiefile": cf,
                    "format": fmt_pref,
                    "ignoreconfig": True,
                    "extractor_args": {"youtube": {"player_client": ["web_safari", "mweb", "default"]}},
                    **ejs_opts,
                },
            )
        )
        strategies.append(
            (
                "cookies:tv,android_vr",
                {
                    "cookiefile": cf,
                    "format": fmt_pref,
                    "ignoreconfig": True,
                    "extractor_args": {"youtube": {"player_client": ["tv", "android_vr"]}},
                    **ejs_opts,
                },
            )
        )
        strategies.append(
            (
                "cookies:auto_format",
                {
                    "cookiefile": cf,
                    "format": None,
                    "ignoreconfig": True,
                    "extractor_args": {"youtube": {"player_client": ["web_safari", "mweb", "default"]}},
                    **ejs_opts,
                },
            )
        )
    strategies.append(
        (
            "no_cookies:android,ios,web_safari",
            {
                "format": fmt_pref,
                "ignoreconfig": True,
                "extractor_args": {"youtube": {"player_client": ["android", "ios", "web_safari"]}},
                **ejs_opts,
            },
        )
    )
    strategies.append(
        (
            "no_cookies:tv_embedded,mweb",
            {
                "format": fmt_pref,
                "ignoreconfig": True,
                "extractor_args": {"youtube": {"player_client": ["tv_embedded", "mweb"]}},
                **ejs_opts,
            },
        )
    )
    strategies.append(
        (
            "no_cookies:auto_format",
            {
                "format": None,
                "ignoreconfig": True,
                **ejs_opts,
            },
        )
    )
    return strategies


def _build_shorts_search_queries(queries: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in [*queries[:2], *_FALLBACK_SHORTS_QUERIES]:
        q = str(raw or "").strip()
        if not q:
            continue
        norm = q.lower()
        if norm not in seen:
            seen.add(norm)
            cleaned.append(q if "short" in norm else f"{q} shorts")
    return cleaned[:4]


def _finalize_downloaded_short(
    cand_clip: Path,
    *,
    yt_url: str,
    views: Any,
    likes: Any,
    strategy_label: str,
    trending_cache_dir: Path,
) -> tuple[Optional[Path], dict[str, Any]]:
    """Reject clearly landscape clips, cache <=20s slice, run 7-aspect blueprint analysis, and enrich metadata."""
    try:
        specs = reference_synthesizer._probe_video_specs(cand_clip)
        w = int(specs.get("width") or 0)
        h = int(specs.get("height") or 0)
        if w > 0 and h > 0 and w > h * 1.15:
            print(f"[viral_scout] Skipping landscape Short candidate {yt_url} ({w}x{h}).")
            return None, {}
    except Exception:  # noqa: BLE001
        pass

    cached = cache_trending_reel_slice(
        cand_clip,
        url=yt_url,
        cache_dir=trending_cache_dir,
        likes=likes,
        views=views,
        style_score=None,
        accepted_style_gate=False,
    )
    if cached is None:
        return None, {}
    _, meta = load_cached_trending_reel(trending_cache_dir)
    meta["source"] = "youtube_shorts_fallback"
    meta["download_strategy"] = strategy_label
    save_json(trending_cache_dir / TRENDING_META_FILENAME, meta)
    print(f"[viral_scout] Populated trending ref via '{strategy_label}': {yt_url} (views={views})")
    return cached, meta


def _discover_and_cache_public_shorts_fallback(
    queries: list[str],
    out_dir: Path,
    trending_cache_dir: Path,
    yt_cookies: str = "",
) -> tuple[Optional[Path], dict[str, Any]]:
    """Multi-strategy fallback caching & analyzing a <=20s vertical lyric edit via YouTube Shorts when IG is blocked/empty."""
    out_dir.mkdir(parents=True, exist_ok=True)
    search_queries = _build_shorts_search_queries(queries)
    dest_tmpl = str(out_dir / "yt_short_%(id)s.%(ext)s")

    # Primary: yt_dlp Python module with metadata ranking + player_client fallback chain
    yt_dlp_mod = None
    try:
        import yt_dlp as _yt_dlp  # type: ignore

        yt_dlp_mod = _yt_dlp
    except ImportError:
        yt_dlp_mod = None

    if yt_dlp_mod is not None:
        ejs_opts = _build_yt_dlp_ejs_opts(yt_dlp_mod)
        ranked_entries: list[tuple[tuple[int, int, int, float], dict[str, Any]]] = []
        seen_ids: set[str] = set()

        with temporary_cookie_file(yt_cookies, out_dir) as cookie_path:
            # Stage A: flat ytsearch metadata probe (fast, avoids downloading landscape/noise clips)
            probe_base: dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "skip_download": True,
                "extract_flat": "in_playlist",
                "socket_timeout": 20,
                **ejs_opts,
            }
            if cookie_path:
                probe_base["cookiefile"] = str(cookie_path)
            for q in search_queries:
                try:
                    with yt_dlp_mod.YoutubeDL(probe_base) as ydl:
                        info = ydl.extract_info(f"ytsearch6:{q}", download=False)
                    for entry in (info or {}).get("entries") or []:
                        if not isinstance(entry, dict):
                            continue
                        vid = str(entry.get("id") or "").strip()
                        raw_url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
                        if raw_url and not raw_url.startswith("http") and vid:
                            raw_url = f"https://www.youtube.com/watch?v={vid}"
                        if not vid and raw_url:
                            m = SHORTS_URL_RE.search(raw_url)
                            vid = m.group(1) if m else raw_url[-12:]
                        if not vid or vid in seen_ids:
                            continue
                        ok, _, rank = _is_valid_lyric_short_info({**entry, "url": raw_url})
                        if not ok:
                            continue
                        seen_ids.add(vid)
                        ranked_entries.append((rank, {**entry, "id": vid, "resolved_url": raw_url or f"https://www.youtube.com/shorts/{vid}"}))
                except Exception as exc:  # noqa: BLE001
                    print(f"[viral_scout] Shorts metadata search failed for '{q}': {exc}")

            ranked_entries.sort(key=lambda item: item[0], reverse=True)
            candidate_targets: list[dict[str, Any]] = [item[1] for item in ranked_entries[:4]]

            # Stage B: DDG site:youtube.com/shorts/ backup if ytsearch returned 0 candidates
            if not candidate_targets:
                for ddg_url in _discover_shorts_urls_via_ddg(search_queries)[:4]:
                    m = SHORTS_URL_RE.search(ddg_url)
                    vid = m.group(1) if m else safe_slug(ddg_url, max_len=16)
                    if vid not in seen_ids:
                        seen_ids.add(vid)
                        candidate_targets.append({"id": vid, "resolved_url": ddg_url, "view_count": None, "like_count": None})

            # Stage C: Resilient multi-client download attempts (capped at 4 URLs)
            strategies = _build_shorts_download_strategies(ejs_opts, cookie_path=cookie_path)
            for cand in candidate_targets[:4]:
                target_url = str(cand.get("resolved_url") or "")
                if not target_url:
                    continue
                for strat_label, strat_opts in strategies:
                    for stale in out_dir.glob("yt_short_*.*"):
                        stale.unlink(missing_ok=True)
                    ydl_opts: dict[str, Any] = {
                        "outtmpl": dest_tmpl,
                        "noplaylist": True,
                        "quiet": True,
                        "no_warnings": True,
                        "retries": 2,
                        "socket_timeout": 20,
                        **strat_opts,
                    }
                    if strat_opts.get("format") is None and "format" in strat_opts:
                        ydl_opts.pop("format", None)
                    try:
                        with yt_dlp_mod.YoutubeDL(ydl_opts) as ydl:
                            dl_info = ydl.extract_info(target_url, download=True)
                        if isinstance(dl_info, dict) and "entries" in dl_info:
                            entries = [e for e in dl_info["entries"] if e]
                            dl_info = entries[0] if entries else {}
                    except Exception as exc:  # noqa: BLE001
                        print(f"[viral_scout] Shorts fallback attempt failed ({target_url}, {strat_label}): {str(exc)[:180]}")
                        continue

                    files = sorted(
                        (
                            p
                            for p in out_dir.glob("yt_short_*.*")
                            if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"} and p.stat().st_size > 20_000
                        ),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if files:
                        cand_clip = files[0]
                        yt_id = cand_clip.stem.replace("yt_short_", "")
                        yt_url = f"https://www.youtube.com/shorts/{yt_id}"
                        views = (dl_info or {}).get("view_count") if isinstance(dl_info, dict) else cand.get("view_count")
                        likes = (dl_info or {}).get("like_count") if isinstance(dl_info, dict) else cand.get("like_count")
                        cached, meta = _finalize_downloaded_short(
                            cand_clip,
                            yt_url=yt_url,
                            views=views,
                            likes=likes,
                            strategy_label=f"yt_dlp_mod:{strat_label}",
                            trending_cache_dir=trending_cache_dir,
                        )
                        if cached is not None:
                            return cached, meta
                        # Landscape clip rejected; move to next candidate URL instead of retrying formats
                        break

    # Secondary CLI fallback when yt_dlp Python package is absent
    yt_dlp_bin = shutil.which("yt-dlp")
    if yt_dlp_bin:
        ejs_args = _shorts_ejs_cli_args()
        ddg_urls = _discover_shorts_urls_via_ddg(search_queries)[:2]
        search_targets = [*(f"ytsearch3:{q}" for q in search_queries[:2]), *ddg_urls]
        cli_clients = ("android,ios,web_safari", "tv_embedded,mweb")
        format_selectors: tuple[Optional[str], ...] = (
            "best[ext=mp4][height<=1280]/best[height<=1280]/b/best",
            None,
        )
        for target in search_targets:
            for use_cookies in ([True, False] if yt_cookies else [False]):
                for client_arg in (("web_safari,mweb,default", "tv,android_vr") if use_cookies else cli_clients):
                    for fmt_sel in format_selectors:
                        for stale in out_dir.glob("yt_short_*.*"):
                            stale.unlink(missing_ok=True)
                        with temporary_cookie_file(yt_cookies if use_cookies else "", out_dir) as cookie_path:
                            cmd = [
                                yt_dlp_bin,
                                "--no-playlist",
                                "--no-warnings",
                                "--ignore-config",
                                "--max-downloads",
                                "1",
                                "--match-filter",
                                "duration <= 75 & duration >= 5",
                                "--extractor-args",
                                f"youtube:player_client={client_arg}",
                                *ejs_args,
                                "-o",
                                dest_tmpl,
                                "--socket-timeout",
                                "20",
                            ]
                            if fmt_sel:
                                cmd.extend(["-f", fmt_sel])
                            if cookie_path:
                                cmd.extend(["--cookies", str(cookie_path)])
                            cmd.append(target)
                            try:
                                proc = subprocess.run(
                                    cmd,
                                    capture_output=True,
                                    text=True,
                                    encoding="utf-8",
                                    errors="replace",
                                    timeout=55,
                                )
                                if proc.returncode not in (0, 101):
                                    err_tail = (proc.stderr or proc.stdout or "").strip()[-200:]
                                    print(
                                        f"[viral_scout] Shorts CLI fallback failed "
                                        f"({target}, cookies={use_cookies}, clients={client_arg}, fmt={fmt_sel or 'auto'}): {err_tail}"
                                    )
                            except Exception as exc:  # noqa: BLE001
                                print(f"[viral_scout] Shorts CLI fallback error ({target}, cookies={use_cookies}): {exc}")
                            files = sorted(
                                (
                                    p
                                    for p in out_dir.glob("yt_short_*.*")
                                    if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"} and p.stat().st_size > 20_000
                                ),
                                key=lambda p: p.stat().st_mtime,
                                reverse=True,
                            )
                            if files:
                                cand_clip = files[0]
                                yt_id = cand_clip.stem.replace("yt_short_", "")
                                yt_url = f"https://www.youtube.com/shorts/{yt_id}"
                                cached, meta = _finalize_downloaded_short(
                                    cand_clip,
                                    yt_url=yt_url,
                                    views=None,
                                    likes=None,
                                    strategy_label=f"yt_dlp_cli:{'cookies' if use_cookies else 'no_cookies'}:{client_arg}",
                                    trending_cache_dir=trending_cache_dir,
                                )
                                if cached is not None:
                                    return cached, meta
    elif yt_dlp_mod is None:
        print("[viral_scout] yt-dlp not found; drop a <=20s .mp4 into assets/trending_ref/ for local viral benchmarking.")
        return None, {}

    print(
        "[viral_scout] No downloadable trending clip found across IG + public YouTube Shorts strategies. "
        "Viral Parity will remain blocked (no silent pass)."
    )
    return None, {}


def _attach_trending_analysis(
    summary: dict[str, Any],
    cached_trending_path: Optional[Path],
    cached_trending_meta: dict[str, Any],
    trending_cache_dir: Path,
) -> None:
    """Populate viral_blueprint, viral_blueprint_path, and viral_keyframes in scout summary."""
    meta = dict(cached_trending_meta or {})
    if cached_trending_path is None or not cached_trending_path.exists():
        summary["trending_video_path"] = ""
        summary["trending_video_meta"] = meta
        summary["viral_blueprint"] = None
        summary["viral_blueprint_path"] = ""
        summary["viral_keyframes"] = []
        return

    bp_path_raw = str(meta.get("blueprint_path") or "").strip()
    bp_path = Path(bp_path_raw) if bp_path_raw else (trending_cache_dir / TRENDING_BLUEPRINT_FILENAME)
    kfs = [str(p) for p in (meta.get("viral_keyframes") or []) if p and Path(p).exists()]
    bp_data: Optional[dict[str, Any]] = None
    if bp_path.exists():
        loaded_bp = load_json(bp_path, default=None)
        if isinstance(loaded_bp, dict) and int(loaded_bp.get("frames_sampled") or 0) > 0:
            bp_data = loaded_bp

    if (bp_data is None or not kfs) and cached_trending_path.stat().st_size > 20_000:
        analyzed_bp, analyzed_kfs = analyze_cached_trending_clip(
            cached_trending_path,
            cache_dir=trending_cache_dir,
            meta=meta,
        )
        if analyzed_bp is not None:
            bp_data = analyzed_bp
            bp_path = trending_cache_dir / TRENDING_BLUEPRINT_FILENAME
            meta["blueprint_path"] = str(bp_path)
            meta["blueprint_summary"] = _summarize_viral_blueprint(analyzed_bp)
        if analyzed_kfs:
            kfs = analyzed_kfs
            meta["viral_keyframes"] = kfs

    summary["trending_video_path"] = str(cached_trending_path)
    summary["trending_video_meta"] = meta
    summary["viral_blueprint"] = bp_data
    summary["viral_blueprint_path"] = str(bp_path) if (bp_data is not None and bp_path.exists()) else ""
    summary["viral_keyframes"] = kfs


def run(
    watchlist_path: Path = Path("data/watchlist.json"),
    master_playbook_path: Path = Path("data/master_playbook.json"),
    reference_keyframes: Optional[list[str]] = None,
    tmp_dir: Path = Path("output/.tmp"),
    repo_root: Optional[Path] = None,
    gemini_api_key: str = "",
    yt_cookies: str = "",
    apify_token: str = "",
    scrapfly_key: str = "",
    trending_cache_dir: Path = DEFAULT_TRENDING_CACHE_DIR,
    cache_only: bool = False,
) -> dict[str, Any]:
    """Discover, engagement-filter, 8.8/10 style-gate, synthesize, and cache <=20s trending Reel slice."""
    watchlist = dict(DEFAULT_WATCHLIST)
    loaded = load_json(watchlist_path, default={}) or {}
    if isinstance(loaded, dict):
        watchlist.update(loaded)

    queries = [str(q).strip() for q in (watchlist.get("niche_queries") or []) if str(q).strip()]
    handles = [str(h).strip() for h in (watchlist.get("creator_handles") or []) if str(h).strip()]
    max_clips = 1 if cache_only else max(1, min(10, int(watchlist.get("max_clips_per_run") or 3)))
    max_download_attempts = max(3, max_clips * 2)
    min_sim = float(watchlist.get("min_style_similarity") if watchlist.get("min_style_similarity") is not None else 8.8)
    min_eng = watchlist.get("min_engagement") if isinstance(watchlist.get("min_engagement"), dict) else {"likes": 10000, "views": 100000}
    seen_list: list[str] = [normalize_reel_url(u) or str(u) for u in (watchlist.get("seen_urls") or []) if u]
    seen_set = set(seen_list)

    apify_tok = (apify_token or os.getenv("APIFY_TOKEN", "")).strip()
    scrapfly_tok = (scrapfly_key or os.getenv("SCRAPFLY_KEY", "")).strip()

    raw_candidates: list[dict[str, Any]] = []
    discovery_sources: list[str] = []
    block_events: list[dict[str, Any]] = []
    if apify_tok:
        discovery_sources.append("apify")
        raw_candidates.extend(_discover_via_apify(apify_tok, handles, queries, limit=max_clips * 4, block_events=block_events))
    if scrapfly_tok and len(raw_candidates) < max_clips * 2:
        discovery_sources.append("scrapfly")
        raw_candidates.extend(_discover_via_scrapfly(scrapfly_tok, handles, queries, block_events=block_events))
    if not raw_candidates:
        discovery_sources.append("web_search_fallback")
        raw_candidates.extend(_discover_via_web_search(queries, gemini_api_key=gemini_api_key))

    ranked = _dedupe_candidates(raw_candidates)
    summary: dict[str, Any] = {
        "discovery_source": "+".join(discovery_sources) or "none",
        "cache_only": bool(cache_only),
        "discovered_count": len(ranked),
        "skipped_seen": 0,
        "filtered_engagement": 0,
        "downloaded": 0,
        "download_failed": 0,
        "rate_limited": False,
        "login_blocked": False,
        "block_events": block_events,
        "accepted": [],
        "discarded": [],
        "playbook_updated": False,
        "code_files_changed": [],
        "code_edits": [],
        "candidates_log": [],
    }

    scout_dir = tmp_dir / "viral_scout"
    scout_dir.mkdir(parents=True, exist_ok=True)
    cached_trending_path: Optional[Path] = None
    cached_trending_meta: dict[str, Any] = {}

    if not ranked:
        cached_trending_path, cached_trending_meta = load_cached_trending_reel(trending_cache_dir)
        if cached_trending_path is None:
            fb_path, fb_meta = _discover_and_cache_public_shorts_fallback(
                queries, scout_dir / "shorts_fallback", trending_cache_dir, yt_cookies=yt_cookies
            )
            if fb_path is not None:
                cached_trending_path, cached_trending_meta = fb_path, fb_meta
                summary["discovery_source"] = f"{summary['discovery_source']}+youtube_shorts_fallback"
                summary["downloaded"] += 1
        _attach_trending_analysis(summary, cached_trending_path, cached_trending_meta, trending_cache_dir)
        summary["rate_limited"] = any(e.get("kind") == "rate_limit" for e in block_events)
        summary["login_blocked"] = any(e.get("kind") == "login_block" for e in block_events)
        if summary["rate_limited"] or summary["login_blocked"]:
            send_alert(
                "Instagram block detected in viral_scout",
                f"Discovery hit IG blocks (rate_limited={summary['rate_limited']}, login_blocked={summary['login_blocked']}).",
                level="warning",
                context=f"events={len(block_events)}, source={summary['discovery_source']}",
            )
        print(
            "[viral_scout] No new candidate Instagram Reel URLs discovered"
            + (
                f" (cached fallback={cached_trending_path}, viral_kfs={len(summary.get('viral_keyframes') or [])}, "
                f"blueprint={'set' if summary.get('viral_blueprint') else 'missing'})."
                if cached_trending_path
                else "."
            )
        )
        return summary

    master_playbook = load_json(master_playbook_path, default={}) or {}
    ref_kfs = list(reference_keyframes or [])
    processed_downloads = 0
    download_attempts = 0
    seen_dirty = False
    playbook_dirty = False
    best_accepted_clip: Optional[dict[str, Any]] = None
    best_downloaded_clip: Optional[dict[str, Any]] = None
    root = repo_root or Path(__file__).resolve().parent.parent

    for cand in ranked:
        if processed_downloads >= max_clips or download_attempts >= max_download_attempts:
            break
        url = cand["url"]
        if not cache_only and url in seen_set:
            summary["skipped_seen"] += 1
            continue

        eng_ok, eng_detail = _passes_engagement(cand, min_eng)
        if not eng_ok:
            summary["filtered_engagement"] += 1
            summary["discarded"].append({"url": url, "reason": f"engagement ({eng_detail})"})
            summary["candidates_log"].append(
                {"url": url, "likes": cand.get("likes"), "views": cand.get("views"), "style_score": None, "status": "DISCARDED (engagement)", "reason": eng_detail}
            )
            if not cache_only:
                seen_list.append(url)
                seen_set.add(url)
                seen_dirty = True
            continue

        download_attempts += 1
        clip_path = _download_reel(url, scout_dir / safe_slug(url[-18:]), yt_cookies=yt_cookies, block_events=block_events)
        if clip_path is None:
            summary["download_failed"] += 1
            last_block = block_events[-1]["kind"] if block_events and block_events[-1].get("url") == url else ""
            reason = f"blocked ({last_block})" if last_block else "yt-dlp unavailable or blocked"
            summary["candidates_log"].append(
                {"url": url, "likes": cand.get("likes"), "views": cand.get("views"), "style_score": None, "status": "DOWNLOAD_FAILED", "reason": reason}
            )
            if last_block == "rate_limit":
                print(f"[viral_scout] Rate limit detected on {url}; aborting remaining IG downloads gracefully.")
                break
            continue

        processed_downloads += 1
        summary["downloaded"] += 1

        if cache_only:
            best_downloaded_clip = {
                "path": clip_path,
                "url": url,
                "likes": cand.get("likes"),
                "views": cand.get("views"),
                "style_score": None,
                "accepted_style_gate": False,
                "eng_rank": int(cand.get("views") or 0) or int(cand.get("likes") or 0) * 10,
            }
            summary["candidates_log"].append(
                {"url": url, "likes": cand.get("likes"), "views": cand.get("views"), "style_score": None, "status": "CACHED (cache_only)", "reason": "trending_ref cache-fill"}
            )
            break

        specs = reference_synthesizer._probe_video_specs(clip_path)
        avg_cut, _ = reference_synthesizer._estimate_avg_cut_length(clip_path, specs["duration_sec"])
        kfs = reference_synthesizer._extract_keyframes(clip_path, scout_dir / f"kf_{processed_downloads}", specs["duration_sec"], count=4)
        stats = reference_synthesizer._analyze_frame_stats(kfs)

        gate_res = evaluate_candidate_style_gate(
            candidate_kfs=kfs,
            reference_keyframes=ref_kfs,
            master_playbook=master_playbook,
            specs=specs,
            avg_cut_sec=avg_cut,
            stats=stats,
            min_style_similarity=min_sim,
            gemini_api_key=gemini_api_key,
        )

        clip_entry = {
            "path": clip_path,
            "url": url,
            "likes": cand.get("likes"),
            "views": cand.get("views"),
            "style_score": float(gate_res.get("style_similarity_score") or 0.0),
            "accepted_style_gate": bool(gate_res.get("passed")),
        }
        eng_rank = int(cand.get("views") or 0) or int(cand.get("likes") or 0) * 10
        if best_downloaded_clip is None or eng_rank > best_downloaded_clip["eng_rank"]:
            best_downloaded_clip = {**clip_entry, "eng_rank": eng_rank}

        # Record evaluated URL so it is never re-analyzed
        seen_list.append(url)
        seen_set.add(url)
        seen_dirty = True

        if not gate_res["passed"]:
            summary["discarded"].append({"url": url, "style_score": gate_res["style_similarity_score"], "reason": gate_res["reason"]})
            summary["candidates_log"].append(
                {
                    "url": url,
                    "likes": cand.get("likes"),
                    "views": cand.get("views"),
                    "style_score": gate_res["style_similarity_score"],
                    "status": "DISCARDED (style gate)",
                    "reason": gate_res["reason"],
                }
            )
            print(f"[viral_scout] DISCARDED {url} (style={gate_res['style_similarity_score']}/10 < {min_sim}): {gate_res['reason']}")
            continue

        # Passed BOTH engagement filter AND strict reference style gate!
        if best_accepted_clip is None or clip_entry["style_score"] > best_accepted_clip["style_score"]:
            best_accepted_clip = clip_entry

        merged = _merge_stronger_traits(master_playbook, gate_res, cand, avg_cut)
        if merged:
            playbook_dirty = True
            summary["playbook_updated"] = True

        edit_note = ""
        if gate_res.get("needs_code_edit") and gate_res.get("code_edit_instructions") and gate_res.get("target_files"):
            edit_res = self_coder.apply_edits(
                repo_root=root,
                target_files=gate_res["target_files"],
                instructions=gate_res["code_edit_instructions"],
                critic_issues=gate_res.get("missing_techniques") or [gate_res["reason"]],
                gemini_api_key=gemini_api_key,
            )
            summary["code_edits"].append(
                {
                    "url": url,
                    "applied": bool(edit_res.get("applied")),
                    "touched_files": edit_res.get("touched_files") or [],
                    "summary": edit_res.get("summary") or edit_res.get("reason") or "",
                }
            )
            if edit_res.get("applied"):
                for f in edit_res.get("touched_files") or []:
                    if f not in summary["code_files_changed"]:
                        summary["code_files_changed"].append(f)
                edit_note = f" | self_coder={edit_res.get('touched_files')}"

        summary["accepted"].append(
            {
                "url": url,
                "style_score": gate_res["style_similarity_score"],
                "likes": cand.get("likes"),
                "views": cand.get("views"),
                "missing_techniques": gate_res.get("missing_techniques") or [],
                "reason": gate_res["reason"],
            }
        )
        summary["candidates_log"].append(
            {
                "url": url,
                "likes": cand.get("likes"),
                "views": cand.get("views"),
                "style_score": gate_res["style_similarity_score"],
                "status": f"ACCEPTED (>= {min_sim}/10)",
                "reason": f"{gate_res['reason']}{edit_note}",
            }
        )
        print(f"[viral_scout] ACCEPTED {url} (style={gate_res['style_similarity_score']}/10, merged={merged}){edit_note}")

    # Cache the best trending Reel slice (<=20s) for Viral/Retention Parity benchmarking.
    chosen_trending = best_accepted_clip or best_downloaded_clip
    if chosen_trending is not None:
        cached_trending_path = cache_trending_reel_slice(
            chosen_trending["path"],
            url=chosen_trending["url"],
            cache_dir=trending_cache_dir,
            likes=chosen_trending.get("likes"),
            views=chosen_trending.get("views"),
            style_score=chosen_trending.get("style_score"),
            accepted_style_gate=chosen_trending.get("accepted_style_gate", False),
        )
        if cached_trending_path is not None:
            _, cached_trending_meta = load_cached_trending_reel(trending_cache_dir)
    if cached_trending_path is None:
        cached_trending_path, cached_trending_meta = load_cached_trending_reel(trending_cache_dir)
    if cached_trending_path is None:
        fb_path, fb_meta = _discover_and_cache_public_shorts_fallback(
            queries, scout_dir / "shorts_fallback", trending_cache_dir, yt_cookies=yt_cookies
        )
        if fb_path is not None:
            cached_trending_path, cached_trending_meta = fb_path, fb_meta
            summary["discovery_source"] = f"{summary['discovery_source']}+youtube_shorts_fallback"
            summary["downloaded"] += 1
    _attach_trending_analysis(summary, cached_trending_path, cached_trending_meta, trending_cache_dir)

    if seen_dirty and not cache_only:
        watchlist["seen_urls"] = list(dict.fromkeys(seen_list))[-MAX_SEEN_URLS:]
        watchlist["last_run_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(watchlist_path, watchlist)
    if playbook_dirty and not cache_only:
        master_playbook["synthesized_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(master_playbook_path, master_playbook)

    summary["rate_limited"] = any(e.get("kind") == "rate_limit" for e in block_events)
    summary["login_blocked"] = any(e.get("kind") == "login_block" for e in block_events)
    if summary["rate_limited"] or summary["login_blocked"]:
        send_alert(
            "Instagram block detected in viral_scout",
            f"viral_scout hit Instagram blocks (rate_limited={summary['rate_limited']}, login_blocked={summary['login_blocked']}).",
            level="warning",
            context=f"events={len(block_events)}, downloaded={summary['downloaded']}, failed={summary['download_failed']}",
        )

    print(
        f"[viral_scout] Done | source={summary['discovery_source']} cache_only={cache_only} discovered={summary['discovered_count']} "
        f"downloaded={summary['downloaded']} accepted={len(summary['accepted'])} "
        f"discarded={len(summary['discarded'])} blocks={len(block_events)} code_edits={len(summary['code_files_changed'])} "
        f"trending_cache={'set' if summary.get('trending_video_path') else 'empty'} "
        f"viral_bp={'set' if summary.get('viral_blueprint') else 'missing'} "
        f"viral_kfs={len(summary.get('viral_keyframes') or [])}"
    )
    return summary
