"""Agent 1: Viral Reference Analyzer.

Scans `references/` for unanalyzed `.mp4` files and downloads any new URLs listed
in `references/urls.txt` via `yt-dlp`. Dissects each reference Reel using Gemini's
multimodal video API, writes JSON breakdowns into `references/analyzed/`, and
merges winning patterns into `viral_playbook.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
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
        "You are an elite viral short-form video analyst studying lyric Reels.\n"
        "Watch this video carefully and dissect every visual, typographic, pacing, and emotional choice.\n"
        "Return ONLY valid JSON with these exact top-level keys:\n"
        "{\n"
        '  "summary": "2-sentence overview of why this Reel stops scrolling and gets saves/shares",\n'
        '  "hook_0_2s": {"visual_mechanic": "...", "audio_mechanic": "...", "micro_hook_style": "...", "retention_trigger": "..."},\n'
        '  "pacing": {"estimated_duration_sec": 16, "estimated_cuts": 6, "avg_shot_sec": 2.4, "beat_sync_style": "..."},\n'
        '  "aspect_ratio_framing": "full_9_16 | letterbox_16_9 | rotated_16_9",\n'
        '  "color_palette": {"bg": "#RRGGBB", "primary": "#RRGGBB", "secondary": "#RRGGBB", "text": "#RRGGBB", "accent": "#RRGGBB"},\n'
        '  "art_direction": "concise prompt-ready style description, no text/watermark",\n'
        '  "typography": {"display_font_style": "...", "body_font_style": "...", "placement": "...", "animation_style": "fade_rise | pop_scale | type_reveal"},\n'
        '  "transitions": ["flash_white", "hard_cut"],\n'
        '  "visual_metaphor_style": "how imagery represents lyrics emotionally rather than literally",\n'
        '  "outro_style": "how the final 1-2s resolves",\n'
        '  "winning_hook_pattern": "1 crisp actionable rule to add to our playbook",\n'
        '  "suggested_archetype": {\n'
        '    "id": "unique_snake_case_id",\n'
        '    "name": "Readable Archetype Name",\n'
        '    "mood_tags": ["mood1", "mood2", "mood3"],\n'
        '    "art_direction_prompt": "... no text, no letters, no watermark",\n'
        '    "branding_affinity": "minimal_watermark | watermark_plus_credit"\n'
        "  }\n"
        "}"
    )

    last_err: Optional[Exception] = None
    # Files API works most consistently on v1beta; also try default v1 if needed.
    for api_ver in ("v1beta", None):
        client = make_gemini_client(gemini_api_key, api_version=api_ver)
        uploaded = None
        try:
            print(f"[viral_analyzer] Uploading {video_path.name} to Gemini Files API (api_version={api_ver or 'default'})...")
            uploaded = upload_and_wait_gemini_file(client, video_path)
            for model in gemini_model_candidates():
                try:
                    resp = client.models.generate_content(model=model, contents=[uploaded, prompt])
                    parsed = extract_json_object(getattr(resp, "text", "") or "")
                    parsed["_analyzed_with_model"] = model
                    return parsed
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    print(f"[viral_analyzer] Model '{model}' failed on {video_path.name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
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

    hook_rule = str(breakdown.get("winning_hook_pattern") or "").strip()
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
                "analyzed_at": datetime.now(timezone.utc).isoformat(),
                "summary": breakdown.get("summary", ""),
                "aspect_ratio_framing": breakdown.get("aspect_ratio_framing", ""),
                "color_palette": breakdown.get("color_palette", {}),
                "visual_metaphor_style": breakdown.get("visual_metaphor_style", ""),
            }
        )
        changed = True

    suggested = breakdown.get("suggested_archetype") or {}
    arch_id = safe_slug(str(suggested.get("id") or ""), 48)
    if arch_id and suggested.get("art_direction_prompt"):
        archetypes = playbook.setdefault("archetypes", [])
        if not any(a.get("id") == arch_id for a in archetypes):
            palette = breakdown.get("color_palette") or {}
            framing = str(breakdown.get("aspect_ratio_framing") or "full_9_16").strip()
            if framing not in {"full_9_16", "letterbox_16_9", "rotated_16_9"}:
                framing = "full_9_16"
            pacing = breakdown.get("pacing") or {}
            typo = breakdown.get("typography") or {}
            new_arch = {
                "id": arch_id,
                "name": str(suggested.get("name") or arch_id.replace("_", " ").title())[:48],
                "mood_tags": list(suggested.get("mood_tags") or ["viral", "reference"])[:6],
                "color_palette": {
                    "bg": palette.get("bg", "#0E0E12"),
                    "primary": palette.get("primary", "#E11D48"),
                    "secondary": palette.get("secondary", "#F59E0B"),
                    "text": palette.get("text", "#F8FAFC"),
                    "accent": palette.get("accent", "#FBBF24"),
                },
                "art_direction_prompt": str(suggested.get("art_direction_prompt")),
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
                "grain_strength": 0.09,
                "vignette_strength": 0.42,
                "metaphor_guidance": str(breakdown.get("visual_metaphor_style") or "Evocative human metaphors."),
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
) -> dict:
    """Scan references/ and references/urls.txt, analyze new Reels, and update viral_playbook.json."""
    analyzed_dir = references_dir / "analyzed"
    downloads_dir = references_dir / ".tmp"
    urls_file = references_dir / "urls.txt"
    analyzed_dir.mkdir(parents=True, exist_ok=True)

    existing_analyzed = {p.stem for p in analyzed_dir.glob("*.json")}
    pending_videos: list[tuple[str, Path, Optional[str]]] = []

    # 1. Local .mp4 files in references/
    for mp4_path in sorted(references_dir.glob("*.mp4")):
        stem = safe_slug(mp4_path.stem)
        if stem not in existing_analyzed:
            pending_videos.append((stem, mp4_path, None))

    # 2. New URLs in references/urls.txt
    urls = _read_reference_urls(urls_file)
    new_urls = [u for u in urls if _url_stem(u) not in existing_analyzed]

    if not pending_videos and not new_urls:
        print("[viral_analyzer] No new reference videos or URLs found; skipping cleanly.")
        return {"skipped": True, "analyzed_count": 0, "playbook_updated": False, "analyzed_files": []}

    if not gemini_api_key:
        print("[viral_analyzer] GEMINI_API_KEY not set; skipping multimodal reference analysis.")
        return {"skipped": True, "reason": "missing_gemini_api_key", "analyzed_count": 0, "playbook_updated": False}

    for url in new_urls:
        stem = _url_stem(url)
        dl_path = _download_reference_url(url, downloads_dir, stem, yt_cookies=yt_cookies)
        if dl_path:
            pending_videos.append((stem, dl_path, url))

    if not pending_videos:
        print("[viral_analyzer] No reference videos available to analyze after download attempts.")
        return {"skipped": True, "analyzed_count": 0, "playbook_updated": False, "analyzed_files": []}

    playbook = load_json(playbook_path, default={})
    playbook_updated = False
    analyzed_files: list[str] = []

    for stem, video_path, source_url in pending_videos:
        try:
            breakdown = _analyze_video_with_gemini(video_path, gemini_api_key=gemini_api_key)
            breakdown["source_file"] = video_path.name
            if source_url:
                breakdown["source_url"] = source_url
            breakdown["analyzed_at_utc"] = datetime.now(timezone.utc).isoformat()

            out_json = analyzed_dir / f"{stem}.json"
            save_json(out_json, breakdown)
            analyzed_files.append(str(out_json))
            if _merge_into_playbook(playbook, breakdown, stem):
                playbook_updated = True
            print(f"[viral_analyzer] Saved analysis -> {out_json}")
        except Exception as exc:  # noqa: BLE001
            print(f"[viral_analyzer] Failed analyzing {video_path.name}: {exc}")
        finally:
            if source_url and video_path.parent == downloads_dir and video_path.exists():
                video_path.unlink(missing_ok=True)

    if playbook_updated:
        save_json(playbook_path, playbook)
        print(f"[viral_analyzer] Merged new winning patterns into {playbook_path}.")

    return {
        "skipped": False,
        "analyzed_count": len(analyzed_files),
        "playbook_updated": playbook_updated,
        "analyzed_files": analyzed_files,
    }
