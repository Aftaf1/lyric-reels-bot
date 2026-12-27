"""Agent 1: Viral Reference Analyzer.

Scans `references/` for unanalyzed `.mp4` files and downloads any new URLs listed
in `references/urls.txt` via `yt-dlp`. Dissects up to 3 reference Reels per run
using Gemini's multimodal video API (with retry/backoff on 429 rate limits),
ignoring all mobile screen-recording UI overlays and other creators' handles.

STRICT ORIGINALITY RULE:
    Extracted JSONs in `references/analyzed/` and patterns merged into
    `viral_playbook.json` capture ONLY abstract quality benchmarks (pacing,
    hook mechanics, framing, metaphor depth, typography polish) — never scenes,
    layouts, or creator identities to clone.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Optional

from agents.utils import (
    extract_json_object,
    gemini_model_candidates,
    load_json,
    make_gemini_client,
    safe_slug,
    save_json,
    temporary_cookie_file,
    upload_and_wait_gemini_file,
)

DEFAULT_MAX_PER_RUN = 3
INTER_VIDEO_PAUSE_SEC = 6.0
RATE_LIMIT_BACKOFFS = (15, 30, 60)

UI_NOISE_PATTERNS = [
    r"(?<!\w)@[a-zA-Z0-9._]{2,}",
    r"\b(?:reels?\s*/\s*friends|follow\s+button|bottom\s+nav(?:igation)?\s+bar|status\s+bar|"
    r"dynamic\s+island|like\s+button|comment\s+icon|repost\s+icon|share\s+icon|save\s+icon|"
    r"audio\s+ticker|profile\s+handle|battery\s+icon|signal\s+bars?)\b",
]


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "rate limit", "quota", "too many requests"))


def _sanitize_text(value: str) -> str:
    cleaned = value
    for pat in UI_NOISE_PATTERNS:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;-|")
    return cleaned


def _sanitize_payload(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_text(obj)
    if isinstance(obj, list):
        return [_sanitize_payload(x) for x in obj]
    if isinstance(obj, dict):
        return {k: (v if k in {"source_file", "source_url", "analyzed_at_utc", "_analyzed_with_model", "usage_policy"} else _sanitize_payload(v)) for k, v in obj.items()}
    return obj


def _read_reference_urls(urls_file: Path) -> list[str]:
    if not urls_file.exists():
        return []
    urls: list[str] = []
    for raw_line in urls_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("http://") or line.startswith("https://"):
            urls.append(line)
    return list(dict.fromkeys(urls))


def _url_stem(url: str) -> str:
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"url_{digest}"


def _download_reference_url(url: str, target_dir: Path, stem: str, yt_cookies: str) -> Optional[Path]:
    import yt_dlp

    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ref_cookie_") as cdir:
        with temporary_cookie_file(yt_cookies, Path(cdir)) as cookie_path:
            out_tmpl = str(target_dir / f"{stem}.%(ext)s")
            ydl_opts: dict[str, Any] = {
                "format": "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[height<=1280]/best",
                "merge_output_format": "mp4",
                "outtmpl": out_tmpl,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "retries": 2,
            }
            if cookie_path:
                ydl_opts["cookiefile"] = str(cookie_path)
            try:
                print(f"[viral_analyzer] Downloading reference URL: {url}")
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.extract_info(url, download=True)
                found = sorted(p for p in target_dir.glob(f"{stem}.*") if p.suffix.lower() == ".mp4" and p.stat().st_size > 0)
                return found[0] if found else None
            except Exception as exc:  # noqa: BLE001
                print(f"[viral_analyzer] Failed to download reference {url}: {exc}")
                return None


def _analyze_video_with_gemini(video_path: Path, gemini_api_key: str) -> dict:
    prompt = (
        "You are an elite viral short-form video analyst studying the underlying CRAFT of lyric Reels.\n\n"
        "CRITICAL SCREEN-RECORDING FILTER (MANDATORY):\n"
        "- Completely IGNORE all mobile screen-recording UI overlays and platform chrome: phone status bars "
        "(time, battery, Wi-Fi/signal, notch/Dynamic Island), Instagram 'Reels / Friends' headers, "
        "Like/Comment/Repost/Share/Save icons and counters, profile handles (@...), Follow buttons, "
        "post captions, audio ticker strips, and bottom navigation bars.\n"
        "- Analyze ONLY the actual underlying video canvas itself (editing quality, visual metaphors, "
        "color palette, framing/aspect ratio, cut pacing, transitions, and lyric typography).\n"
        "- NEVER mention UI buttons, phone chrome, or any creator's @handle anywhere in your JSON output.\n\n"
        "CRITICAL ORIGINALITY RULE (QUALITY BENCHMARK ONLY — NEVER CLONE):\n"
        "- Distill abstract, reusable craft principles (rhythm, contrast mechanics, framing ratios, "
        "metaphor depth, typography polish).\n"
        "- Do NOT prescribe literal shots, exact characters, or templates to copy.\n\n"
        "Return ONLY valid JSON with these exact top-level keys:\n"
        "{\n"
        '  "summary": "2-sentence overview of the underlying craft that stops scrolling and earns saves/shares",\n'
        '  "hook_0_2s": {"visual_mechanic": "...", "audio_mechanic": "...", "micro_hook_style": "...", "retention_trigger": "..."},\n'
        '  "pacing": {"estimated_duration_sec": 16, "estimated_cuts": 6, "avg_shot_sec": 2.4, "beat_sync_style": "..."},\n'
        '  "aspect_ratio_framing": "full_9_16 | letterbox_16_9 | rotated_16_9",\n'
        '  "color_palette": {"bg": "#RRGGBB", "primary": "#RRGGBB", "secondary": "#RRGGBB", "text": "#RRGGBB", "accent": "#RRGGBB"},\n'
        '  "art_direction": "abstract craft-level lighting/texture description (no text, no UI, no handles, no specific scenes to clone)",\n'
        '  "typography": {"display_font_style": "...", "body_font_style": "...", "placement": "...", "animation_style": "fade_rise | pop_scale | type_reveal"},\n'
        '  "transitions": ["flash_white", "whip_blur"],\n'
        '  "visual_metaphor_style": "abstract principle of how imagery conveys lyric emotion",\n'
        '  "outro_style": "how the final 1-2s resolves",\n'
        '  "winning_hook_pattern": "1 crisp abstract quality rule to add to our playbook",\n'
        '  "suggested_archetype": {\n'
        '    "id": "unique_snake_case_id",\n'
        '    "name": "Abstract Craft Archetype Name",\n'
        '    "mood_tags": ["mood1", "mood2", "mood3"],\n'
        '    "art_direction_prompt": "abstract benchmark texture/lighting style, no text, no letters, no watermark",\n'
        '    "branding_affinity": "minimal_watermark | watermark_plus_credit"\n'
        "  }\n"
        "}"
    )

    last_err: Optional[Exception] = None
    for api_ver in ("v1beta", None):
        client = make_gemini_client(gemini_api_key, api_version=api_ver)
        uploaded = None
        try:
            print(f"[viral_analyzer] Uploading {video_path.name} to Gemini Files API (api_version={api_ver or 'default'})...")
            uploaded = upload_and_wait_gemini_file(client, video_path)
            for model in gemini_model_candidates():
                for retry_idx in range(len(RATE_LIMIT_BACKOFFS) + 1):
                    try:
                        resp = client.models.generate_content(model=model, contents=[uploaded, prompt])
                        parsed = extract_json_object(getattr(resp, "text", "") or "")
                        parsed = _sanitize_payload(parsed)
                        parsed["usage_policy"] = "quality_benchmark_only_never_clone"
                        parsed["_analyzed_with_model"] = model
                        return parsed
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        if _is_rate_limit_error(exc) and retry_idx < len(RATE_LIMIT_BACKOFFS):
                            wait_s = RATE_LIMIT_BACKOFFS[retry_idx]
                            print(f"[viral_analyzer] Rate limit (429) on '{model}' — sleeping {wait_s}s before retry {retry_idx + 1}...")
                            time.sleep(wait_s)
                            continue
                        print(f"[viral_analyzer] Model '{model}' failed on {video_path.name}: {exc}")
                        break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if _is_rate_limit_error(exc):
                wait_s = RATE_LIMIT_BACKOFFS[0]
                print(f"[viral_analyzer] Upload hit 429 for {video_path.name}; pausing {wait_s}s...")
                time.sleep(wait_s)
            else:
                print(f"[viral_analyzer] Upload failed for {video_path.name} (api_version={api_ver or 'default'}): {exc}")
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:  # noqa: BLE001
                    pass

    raise RuntimeError(f"Gemini video analysis failed for {video_path.name}: {last_err}")


def _merge_into_playbook(playbook: dict, breakdown: dict, source_name: str) -> bool:
    changed = False

    hook_rule = _sanitize_text(str(breakdown.get("winning_hook_pattern") or ""))
    if hook_rule:
        hooks = playbook.setdefault("hook_patterns", [])
        if hook_rule not in hooks:
            hooks.append(hook_rule)
            changed = True

    transitions = breakdown.get("transitions") or []
    if isinstance(transitions, list):
        existing_tr = playbook.setdefault("winning_transitions", [])
        for tr in transitions:
            tr_clean = safe_slug(str(tr), 32)
            if tr_clean and tr_clean not in existing_tr:
                existing_tr.append(tr_clean)
                changed = True

    ref_patterns = playbook.setdefault("reference_patterns", [])
    if not any(r.get("source") == source_name for r in ref_patterns):
        ref_patterns.append(
            {
                "source": source_name,
                "usage_policy": "quality_benchmark_only_never_clone",
                "analyzed_at": datetime.now(timezone.utc).isoformat(),
                "summary": _sanitize_text(str(breakdown.get("summary") or "")),
                "aspect_ratio_framing": breakdown.get("aspect_ratio_framing", ""),
                "color_palette": breakdown.get("color_palette", {}),
                "visual_metaphor_style": _sanitize_text(str(breakdown.get("visual_metaphor_style") or "")),
                "pacing": breakdown.get("pacing", {}),
            }
        )
        changed = True

    suggested = breakdown.get("suggested_archetype") or {}
    arch_id = safe_slug(str(suggested.get("id") or ""), 48)
    raw_art_prompt = _sanitize_text(str(suggested.get("art_direction_prompt") or ""))
    if arch_id and raw_art_prompt:
        archetypes = playbook.setdefault("archetypes", [])
        if not any(a.get("id") == arch_id for a in archetypes):
            if "no text" not in raw_art_prompt.lower():
                raw_art_prompt = f"{raw_art_prompt}, no text, no letters, no watermark"
            palette = breakdown.get("color_palette") or {}
            framing = str(breakdown.get("aspect_ratio_framing") or "full_9_16").strip()
            if framing not in {"full_9_16", "letterbox_16_9", "rotated_16_9"}:
                framing = "full_9_16"
            pacing = breakdown.get("pacing") or {}
            typo = breakdown.get("typography") or {}
            new_arch = {
                "id": arch_id,
                "name": _sanitize_text(str(suggested.get("name") or arch_id.replace("_", " ").title()))[:48],
                "usage_mode": "quality_benchmark_only",
                "benchmark_group": "analyzed_reference",
                "mood_tags": [_sanitize_text(str(t)) for t in (suggested.get("mood_tags") or ["viral", "benchmark"])][:6],
                "color_palette": {
                    "bg": palette.get("bg", "#0E0E12"),
                    "primary": palette.get("primary", "#E11D48"),
                    "secondary": palette.get("secondary", "#F59E0B"),
                    "text": palette.get("text", "#F8FAFC"),
                    "accent": palette.get("accent", "#FBBF24"),
                },
                "art_direction_prompt": raw_art_prompt,
                "preferred_aspect_modes": [framing],
                "typography_pair": {
                    "display_font": "Playfair Display",
                    "display_weight": "700",
                    "body_font": "Space Grotesk",
                    "body_weight": "500",
                    "animation_style": typo.get("animation_style", "fade_rise")
                    if typo.get("animation_style") in {"fade_rise", "pop_scale", "type_reveal"}
                    else "fade_rise",
                },
                "pacing": {
                    "avg_shot_sec": float(pacing.get("avg_shot_sec") or 2.4),
                    "cut_energy": "dynamic",
                    "hook_window_sec": 1.8,
                    "transition_style": (transitions[0] if transitions else "flash_white"),
                },
                "branding_affinity": suggested.get("branding_affinity", "minimal_watermark")
                if suggested.get("branding_affinity") in {"minimal_watermark", "watermark_plus_credit"}
                else "minimal_watermark",
                "grain_strength": 0.08,
                "vignette_strength": 0.42,
                "metaphor_guidance": _sanitize_text(str(breakdown.get("visual_metaphor_style") or "Original human-relatable metaphors.")),
                "outro_style": "white_flash_lyrisongs",
            }
            archetypes.append(new_arch)
            changed = True

    return changed


def run(
    references_dir: Path = Path("references"),
    playbook_path: Path = Path("viral_playbook.json"),
    gemini_api_key: str = "",
    yt_cookies: str = "",
    max_per_run: Optional[int] = None,
) -> dict:
    """Scan references/ and references/urls.txt, analyze up to 3 new Reels, and update viral_playbook.json."""
    limit = max(1, int(max_per_run if max_per_run is not None else (os.getenv("MAX_REFERENCES_PER_RUN", str(DEFAULT_MAX_PER_RUN)) or DEFAULT_MAX_PER_RUN)))

    analyzed_dir = references_dir / "analyzed"
    downloads_dir = references_dir / ".tmp"
    urls_file = references_dir / "urls.txt"
    analyzed_dir.mkdir(parents=True, exist_ok=True)

    existing_analyzed = {p.stem for p in analyzed_dir.glob("*.json")}
    candidate_queue: list[tuple[str, Optional[Path], Optional[str]]] = []

    # 1. Local .mp4 files in references/
    for mp4_path in sorted(references_dir.glob("*.mp4")):
        stem = safe_slug(mp4_path.stem)
        if stem not in existing_analyzed:
            candidate_queue.append((stem, mp4_path, None))

    # 2. New URLs in references/urls.txt
    for url in _read_reference_urls(urls_file):
        stem = _url_stem(url)
        if stem not in existing_analyzed:
            candidate_queue.append((stem, None, url))

    total_pending = len(candidate_queue)
    if total_pending == 0:
        print("[viral_analyzer] No new reference videos or URLs found; skipping cleanly.")
        return {"skipped": True, "analyzed_count": 0, "deferred_count": 0, "playbook_updated": False, "analyzed_files": []}

    if not gemini_api_key:
        print("[viral_analyzer] GEMINI_API_KEY not set; skipping multimodal reference analysis.")
        return {"skipped": True, "reason": "missing_gemini_api_key", "analyzed_count": 0, "deferred_count": total_pending, "playbook_updated": False}

    batch = candidate_queue[:limit]
    deferred_count = max(0, total_pending - len(batch))
    if deferred_count:
        print(f"[viral_analyzer] Found {total_pending} unanalyzed reference(s); processing {len(batch)} this run and deferring {deferred_count} to next run.")
    else:
        print(f"[viral_analyzer] Processing {len(batch)} unanalyzed reference(s) (limit={limit}/run).")

    playbook = load_json(playbook_path, default={})
    playbook_updated = False
    analyzed_files: list[str] = []

    for idx, (stem, local_path, source_url) in enumerate(batch):
        video_path = local_path
        downloaded_temp = False
        try:
            if source_url and video_path is None:
                video_path = _download_reference_url(source_url, downloads_dir, stem, yt_cookies=yt_cookies)
                downloaded_temp = video_path is not None
            if video_path is None:
                continue

            if idx > 0:
                print(f"[viral_analyzer] Pausing {INTER_VIDEO_PAUSE_SEC:.0f}s between reference analyses to respect quota...")
                time.sleep(INTER_VIDEO_PAUSE_SEC)

            breakdown = _analyze_video_with_gemini(video_path, gemini_api_key=gemini_api_key)
            breakdown["source_file"] = video_path.name
            if source_url:
                breakdown["source_url"] = source_url
            breakdown["analyzed_at_utc"] = datetime.now(timezone.utc).isoformat()
            breakdown["usage_policy"] = "quality_benchmark_only_never_clone"

            out_json = analyzed_dir / f"{stem}.json"
            save_json(out_json, breakdown)
            analyzed_files.append(str(out_json))
            if _merge_into_playbook(playbook, breakdown, stem):
                playbook_updated = True
            print(f"[viral_analyzer] Saved clean analysis -> {out_json}")
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_analyzer] Failed analyzing {stem}: {exc}")
        finally:
            if downloaded_temp and video_path is not None and video_path.parent == downloads_dir and video_path.exists():
                video_path.unlink(missing_ok=True)

    if playbook_updated:
        save_json(playbook_path, playbook)
        print(f"[viral_analyzer] Merged abstract benchmark patterns into {playbook_path}.")

    return {
        "skipped": False,
        "analyzed_count": len(analyzed_files),
        "deferred_count": deferred_count,
        "playbook_updated": playbook_updated,
        "analyzed_files": analyzed_files,
    }
