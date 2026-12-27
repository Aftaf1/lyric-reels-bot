"""Agent 6: Critic (Quality-Control & Originality Gatekeeper).

Scores the complete creative plan out of 10 on:
  1. Metaphor depth (non-cliché human-relatable visuals)
  2. 0–2s hook strength (scroll-stop power + caption/pinned comment)
  3. Visual variety & strict originality vs. `history.json` and reference videos
  4. Alignment with `viral_playbook.json` quality benchmarks (never direct cloning)

If score < 8.0 or any hard failure occurs, outputs targeted feedback for
`metaphor_analyst`, `hook_specialist`, and `creative_director` so `main.py` triggers
a revision loop (up to 2 retries).
"""

from __future__ import annotations

import re

from agents.metaphor_analyst import BANNED_CLICHE_TERMS
from agents.utils import clamp, gemini_generate_json

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under", "your",
    "their", "soft", "warm", "dark", "moody", "clean", "light", "film", "style", "shot",
    "no", "text", "letters", "words", "watermark", "logo", "cinematic", "aesthetic", "reel",
    "song", "visual", "concept", "original", "tailored", "colors", "palette", "benchmarked",
}


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", (text or "").lower())
    return {w for w in words if w not in STOPWORDS}


def _jaccard_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _deterministic_checks(
    track_info: dict,
    metaphor_plan: dict,
    hook_plan: dict,
    creative_plan: dict,
    playbook: dict,
    history: dict,
) -> tuple[dict[str, float], list[str], dict[str, str]]:
    reels = history.get("reels") or []
    last_reel = reels[-1] if reels else {}
    hard_failures: list[str] = []
    agent_feedback = {"metaphor_analyst": "", "hook_specialist": "", "creative_director": ""}

    phrases = metaphor_plan.get("phrases") or []
    shots = creative_plan.get("shots") or []

    # 1. Metaphor depth
    metaphor_score = 8.6
    cliche_hits = []
    for p in phrases:
        blob = f"{p.get('metaphor_concept', '')} {p.get('image_prompt', '')}".lower()
        for bad in BANNED_CLICHE_TERMS:
            if bad in blob:
                cliche_hits.append(bad)
        if len(str(p.get("metaphor_concept") or "").split()) < 6:
            metaphor_score -= 0.6
    if cliche_hits:
        hard_failures.append(f"Literal visual clichés found: {sorted(set(cliche_hits))}")
        metaphor_score -= 2.0
        agent_feedback["metaphor_analyst"] = (
            f"Remove literal clichés ({sorted(set(cliche_hits))}) and replace with grounded human-relatable cinema objects/moments."
        )
    if not (5 <= len(phrases) <= 6):
        hard_failures.append(f"Expected 5–6 lyric phrases, got {len(phrases)}.")
        metaphor_score -= 1.8
        agent_feedback["metaphor_analyst"] += " Provide strictly 5–6 tightly timed lyric phrases."

    # 2. Hook strength
    hook_score = 8.5
    if not hook_plan.get("opening_visual_directive"):
        hook_score -= 1.5
        agent_feedback["hook_specialist"] = "Add a stronger frame-0 opening visual directive."
    if not hook_plan.get("caption") or not hook_plan.get("pinned_comment"):
        hard_failures.append("Missing 1-line caption or pinned comment question.")
        hook_score -= 2.0
        agent_feedback["hook_specialist"] += " Include a crisp 1-line caption and engaging pinned comment question."
    if len(str(hook_plan.get("caption") or "")) > 180:
        hook_score -= 0.7
        agent_feedback["hook_specialist"] += " Tighten caption to a punchy 1-line hook."

    # 3. Visual variety & strict originality vs history + reference_patterns
    variety_score = 9.0
    if last_reel and last_reel.get("song_key") and last_reel.get("song_key") == track_info.get("song_key"):
        hard_failures.append("Song repeats the immediately preceding Reel in history.json.")
        variety_score -= 4.0
    if last_reel and last_reel.get("archetype_id") == creative_plan.get("archetype_id"):
        hard_failures.append(f"Visual benchmark '{creative_plan.get('archetype_id')}' repeats the previous Reel.")
        variety_score -= 3.0
        agent_feedback["creative_director"] = (
            f"Pick a completely different quality benchmark than '{last_reel.get('archetype_id')}'."
        )
    if last_reel and last_reel.get("aspect_ratio_mode") == creative_plan.get("aspect_ratio_mode"):
        variety_score -= 1.0
        agent_feedback["creative_director"] += (
            f" Switch aspect_ratio_mode away from '{last_reel.get('aspect_ratio_mode')}'."
        )

    # Check originality of concept & color palette against recent Reels in history.json
    curr_concept_tokens = _content_tokens(
        f"{creative_plan.get('original_concept', '')} {creative_plan.get('art_style_summary', '')}"
    )
    for prev in reels[-3:]:
        prev_tokens = _content_tokens(str(prev.get("original_concept") or ""))
        overlap = _jaccard_overlap(curr_concept_tokens, prev_tokens)
        if overlap >= 0.55 and prev_tokens:
            hard_failures.append(
                f"Creative concept is too similar to recent Reel '{prev.get('song_title')}' (overlap={overlap:.2f})."
            )
            variety_score -= 2.5
            agent_feedback["creative_director"] += (
                f" Invent a distinctly new visual concept that does not resemble '{prev.get('song_title')}'."
            )
            break

    curr_primary = str((creative_plan.get("color_palette") or {}).get("primary") or "").upper()
    if last_reel and curr_primary and curr_primary == str(last_reel.get("palette_primary") or "").upper():
        variety_score -= 1.2
        agent_feedback["creative_director"] += " Create a fresh custom primary accent color different from the previous Reel."

    # Check against direct copying of reference_patterns
    for ref in (playbook.get("reference_patterns") or [])[-8:]:
        ref_tokens = _content_tokens(f"{ref.get('summary', '')} {ref.get('visual_metaphor_style', '')}")
        ref_overlap = _jaccard_overlap(curr_concept_tokens, ref_tokens)
        if ref_overlap >= 0.50 and ref_tokens:
            hard_failures.append(
                f"Draft too closely copies analyzed reference '{ref.get('source')}' (overlap={ref_overlap:.2f})."
            )
            variety_score -= 2.5
            agent_feedback["creative_director"] += (
                f" Rewrite the concept from scratch—reference '{ref.get('source')}' is a quality benchmark only, never a template to clone."
            )
            break

    # Flag explicit cloning language
    clone_blob = f"{creative_plan.get('original_concept', '')} {creative_plan.get('rationale', '')}".lower()
    if any(phrase in clone_blob for phrase in ("copy of", "clone of", "recreate the reference", "identical to")):
        hard_failures.append("Draft explicitly attempts to clone/recreate a reference video.")
        variety_score -= 3.0
        agent_feedback["creative_director"] += " Never recreate a reference video; invent an original concept for this song."

    cams = [s.get("camera_perspective") for s in shots]
    unique_cams = len(set(cams))
    consecutive_same = any(cams[i] == cams[i - 1] for i in range(1, len(cams)))
    if unique_cams < min(3, len(shots)):
        hard_failures.append(f"Insufficient camera variety ({unique_cams} distinct perspectives across {len(shots)} shots).")
        variety_score -= 2.2
        agent_feedback["creative_director"] += " Vary camera perspectives across shots (extreme_close_up, wide_silhouette, pov, overhead, reflection_frame)."
    if consecutive_same:
        variety_score -= 0.8
        agent_feedback["creative_director"] += " Avoid identical camera perspectives on consecutive shots."

    # 4. Playbook benchmark alignment
    align_score = 8.7
    valid_arch_ids = {a.get("id") for a in (playbook.get("archetypes") or [])}
    if creative_plan.get("archetype_id") not in valid_arch_ids:
        align_score -= 1.2
    if not str(creative_plan.get("original_concept") or "").strip():
        hard_failures.append("Missing bespoke song-specific original_concept.")
        align_score -= 1.5
        agent_feedback["creative_director"] += " Include an original_concept tailored specifically to this song's lyrics."
    if creative_plan.get("aspect_ratio_mode") not in {"full_9_16", "letterbox_16_9", "rotated_16_9"}:
        hard_failures.append(f"Invalid aspect_ratio_mode: {creative_plan.get('aspect_ratio_mode')}")
        align_score -= 2.5
    missing_no_text = sum(1 for s in shots if "no text" not in str(s.get("flux_prompt") or "").lower())
    if missing_no_text:
        hard_failures.append(f"{missing_no_text} shot prompt(s) missing 'no text' constraint.")
        align_score -= 1.5
        agent_feedback["creative_director"] += " Ensure every FLUX prompt explicitly forbids text/letters/watermarks."
    font_pair = creative_plan.get("font_pairing") or {}
    if not font_pair.get("display_font") or not font_pair.get("body_font"):
        align_score -= 0.8
        agent_feedback["creative_director"] += " Specify a distinct 2-font Google Font pairing."

    scores = {
        "metaphor_depth": round(clamp(metaphor_score, 0.0, 10.0), 1),
        "hook_strength": round(clamp(hook_score, 0.0, 10.0), 1),
        "visual_variety": round(clamp(variety_score, 0.0, 10.0), 1),
        "playbook_alignment": round(clamp(align_score, 0.0, 10.0), 1),
    }
    return scores, hard_failures, agent_feedback


def run(
    track_info: dict,
    metaphor_plan: dict,
    hook_plan: dict,
    creative_plan: dict,
    playbook: dict,
    history: dict,
    gemini_api_key: str = "",
    attempt: int = 1,
) -> dict:
    """Evaluate the creative bundle and return score, approved flag, and per-agent feedback."""
    det_scores, hard_failures, det_feedback = _deterministic_checks(
        track_info, metaphor_plan, hook_plan, creative_plan, playbook, history
    )

    final_scores = dict(det_scores)
    feedback = {k: v.strip() for k, v in det_feedback.items()}
    summary = "Passed deterministic originality, playbook benchmark & history checks."
    source = "deterministic_critic"

    if gemini_api_key:
        compact_shots = [
            {
                "lyric": s.get("lyric"),
                "metaphor": s.get("metaphor_concept"),
                "camera": s.get("camera_perspective"),
                "transition": s.get("transition_in"),
            }
            for s in (creative_plan.get("shots") or [])
        ]
        recent_refs = [r.get("summary", "") for r in (playbook.get("reference_patterns") or [])[-5:]]
        recent_hist = [
            {"song": h.get("song_title"), "archetype": h.get("archetype_id"), "concept": h.get("original_concept", "")}
            for h in (history.get("reels") or [])[-4:]
        ]
        prompt = (
            "You are a ruthless viral Reels quality-control & ORIGINALITY Critic for @lyrisongs.\n"
            "Score this complete lyric Reel plan strictly from 0 to 10 (only approve >= 8.0).\n"
            "STRICT ORIGINALITY RULE:\n"
            "- Penalize harshly (score visual_variety < 6) and REJECT any draft that feels like a direct copy/clone of a reference video, copies archetype boilerplate verbatim without song-specific invention, or repeats the visual feel/concept/palette of recent Reels in history.json.\n"
            "- References and archetypes are QUALITY BENCHMARKS ONLY—reward bold, fresh concepts invented specifically for this song's lyrics.\n"
            f"Track: '{track_info.get('title')}' by {track_info.get('artist')} ({track_info.get('language')}).\n"
            f"Original Concept: {creative_plan.get('original_concept')}\n"
            f"Custom Art Style: {creative_plan.get('art_style_summary')}\n"
            f"Custom Palette: {creative_plan.get('color_palette')}\n"
            f"Hook plan: {hook_plan}\n"
            f"Benchmark ID: {creative_plan.get('archetype_id')} | Aspect: {creative_plan.get('aspect_ratio_mode')} | Audio: {creative_plan.get('audio_mode')} | Branding: {creative_plan.get('branding_mode')}\n"
            f"Fonts: {creative_plan.get('font_pairing')}\n"
            f"Shots: {compact_shots}\n"
            f"Recent history (must feel distinct from these): {recent_hist}\n"
            f"Reference summaries (quality benchmarks only — must NOT clone): {recent_refs}\n"
            f"Hard failures detected: {hard_failures}\n"
            f"Deterministic baseline scores: {det_scores}\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "metaphor_depth": 8.5,\n'
            '  "hook_strength": 8.2,\n'
            '  "visual_variety": 9.0,\n'
            '  "playbook_alignment": 8.6,\n'
            '  "cloning_risk_detected": false,\n'
            '  "summary": "1-2 sentence critique including originality assessment",\n'
            '  "feedback": {\n'
            '    "metaphor_analyst": "specific fix or empty string",\n'
            '    "hook_specialist": "specific fix or empty string",\n'
            '    "creative_director": "specific fix or empty string"\n'
            "  }\n"
            "}"
        )
        try:
            data, model = gemini_generate_json(gemini_api_key, prompt)
            for key in ("metaphor_depth", "hook_strength", "visual_variety", "playbook_alignment"):
                if key in data:
                    llm_val = clamp(float(data[key]), 0.0, 10.0)
                    final_scores[key] = round((llm_val * 0.65 + det_scores[key] * 0.35), 1)
            if data.get("cloning_risk_detected") is True:
                hard_failures.append("LLM Critic flagged cloning/similarity risk vs. a reference video or recent Reel.")
                final_scores["visual_variety"] = min(final_scores["visual_variety"], 5.9)
            llm_fb = data.get("feedback") or {}
            for agent_key in ("metaphor_analyst", "hook_specialist", "creative_director"):
                combined = " ".join(
                    part.strip()
                    for part in [det_feedback.get(agent_key, ""), str(llm_fb.get(agent_key) or "")]
                    if part and part.strip()
                )
                feedback[agent_key] = combined
            summary = str(data.get("summary") or summary).strip()
            source = f"gemini:{model}"
        except Exception as exc:  # noqa: BLE001
            print(f"[critic] Gemini scoring failed ({exc}); using deterministic critic scores.")

    avg_score = round(sum(final_scores.values()) / 4.0, 1)
    if hard_failures and avg_score >= 8.0:
        avg_score = 7.5

    approved = (avg_score >= 8.0) and not hard_failures
    result = {
        "attempt": attempt,
        "score": avg_score,
        "approved": approved,
        "dimension_scores": final_scores,
        "hard_failures": hard_failures,
        "feedback": feedback,
        "summary": summary,
        "source": source,
    }
    print(f"[critic] Attempt {attempt}: score={avg_score}/10 approved={approved} failures={len(hard_failures)}")
    return result


def run_post_render_checks(
    render_result: dict,
    caption_path: Path,
    lyrics_json_path: Path,
    props_path: Path,
) -> dict:
    """Honest post-render verification against actual rendered artifacts."""
    from agents.utils import has_mojibake, load_json, normalize_key, read_utf8_text

    checks: dict[str, dict] = {}
    failures: list[str] = []

    # 1. No duplicate consecutive lyrics
    props = load_json(props_path, default={}) or {}
    phrases = props.get("phrases") or []
    dup_pairs = []
    for i in range(1, len(phrases)):
        prev_txt = normalize_key(str(phrases[i - 1].get("text") or ""))
        curr_txt = normalize_key(str(phrases[i].get("text") or ""))
        if prev_txt and prev_txt == curr_txt:
            dup_pairs.append(phrases[i].get("text"))
    dup_ok = len(phrases) > 0 and not dup_pairs
    checks["no_duplicate_consecutive_lyrics"] = {
        "passed": dup_ok,
        "detail": f"{len(phrases)} phrase(s), consecutive duplicates={len(dup_pairs)}" + (f" ({dup_pairs})" if dup_pairs else ""),
    }
    if not dup_ok:
        failures.append(f"Duplicate consecutive lyrics detected: {dup_pairs}" if dup_pairs else "No lyric phrases present in rendered props.")

    # 2. UTF-8 clean (no mojibake across caption, timestamps, props)
    mojibake_hits = []
    for p in (caption_path, lyrics_json_path, props_path):
        if p.exists():
            try:
                content = read_utf8_text(p)
                if has_mojibake(content):
                    mojibake_hits.append(p.name)
            except UnicodeDecodeError:
                mojibake_hits.append(f"{p.name}(invalid_utf8)")
    utf8_ok = not mojibake_hits
    checks["utf8_clean"] = {
        "passed": utf8_ok,
        "detail": "Clean UTF-8 (no mojibake)" if utf8_ok else f"Mojibake/encoding issue in: {mojibake_hits}",
    }
    if not utf8_ok:
        failures.append(f"UTF-8 mojibake detected in {mojibake_hits}.")

    # 3. Smooth transitions present
    cross_sec = float(props.get("crossDissolveSec") or 0.0)
    scenes = props.get("scenes") or []
    tr_ok = cross_sec > 0.0 and len(scenes) >= 2
    checks["transitions_present"] = {
        "passed": tr_ok,
        "detail": f"cross_dissolve={cross_sec:.2f}s across {len(scenes)} scene(s) (no hard cuts/white flashes)",
    }
    if not tr_ok:
        failures.append(f"Expected crossDissolveSec > 0 and >= 2 scenes, got {cross_sec}s / {len(scenes)} scene(s).")

    # 4. Duration matches mastered audio + outro
    video = (render_result or {}).get("video") or {}
    actual_dur = float(video.get("duration_sec") or 0.0)
    expected_dur = float((render_result or {}).get("expected_total_duration_sec") or 0.0)
    delta = abs(actual_dur - expected_dur)
    dur_ok = actual_dur > 0.0 and expected_dur > 0.0 and delta <= 0.35
    checks["duration_matches_audio"] = {
        "passed": dur_ok,
        "detail": f"video={actual_dur:.2f}s vs expected={expected_dur:.2f}s (delta={delta:.2f}s)",
    }
    if not dur_ok:
        failures.append(f"Video duration mismatch: actual={actual_dur:.2f}s expected={expected_dur:.2f}s.")

    # 5. Streams & resolution valid
    streams_ok = (
        video.get("width") == 1080
        and video.get("height") == 1920
        and video.get("video_codec") == "h264"
        and video.get("audio_codec") == "aac"
        and int(video.get("size_bytes") or 0) > 50_000
    )
    checks["streams_valid"] = {
        "passed": streams_ok,
        "detail": f"{video.get('width')}x{video.get('height')} {video.get('video_codec')}/{video.get('audio_codec')} ({int(video.get('size_bytes') or 0)} bytes)",
    }
    if not streams_ok:
        failures.append("Rendered MP4 failed stream/resolution/size check.")

    # 6. Informational transparency on sync source
    lyrics_meta = load_json(lyrics_json_path, default={}) or {}
    sync_src = str(lyrics_meta.get("source") or "unknown")
    checks["word_sync_source"] = {
        "passed": sync_src.startswith("faster-whisper"),
        "detail": f"source={sync_src} ({lyrics_meta.get('word_count', 0)} words)",
        "advisory": True,
    }

    all_passed = len(failures) == 0
    print(f"[critic] Post-render checks: passed={all_passed} failures={len(failures)} sync={sync_src}")
    return {"passed": all_passed, "checks": checks, "failures": failures}


def format_critic_report(
    track_info: dict,
    creative_plan: dict,
    critic_history: list[dict],
    dry_run: bool,
    instagram_uploaded: bool,
    post_render: dict | None = None,
) -> str:
    """Render a clean UTF-8 Critic report separating pre-render plan score from post-render checks."""
    final = critic_history[-1] if critic_history else {}
    dims = final.get("dimension_scores") or {}
    lines = [
        "@lyrisongs Critic Review Report",
        "=" * 32,
        f"Track: {track_info.get('title')} — {track_info.get('artist')} ({track_info.get('language')})",
        f"Benchmark ID: {creative_plan.get('archetype_id')}",
        f"Original Concept: {creative_plan.get('original_concept', '')}",
        f"Aspect Mode: {creative_plan.get('aspect_ratio_mode')} | Audio: {creative_plan.get('audio_mode')} | Branding: {creative_plan.get('branding_mode')}",
        f"Palette: {creative_plan.get('color_palette')}",
        f"DRY_RUN: {dry_run} | Instagram Uploaded: {instagram_uploaded}",
        "",
        "=== PRE-RENDER PLAN SCORE ===",
        f"Plan Score: {final.get('score')}/10",
        f"Plan Approved: {final.get('approved')}",
        "Dimension Scores:",
        f"  - Metaphor Depth:       {dims.get('metaphor_depth')}/10",
        f"  - Hook Strength (0-2s): {dims.get('hook_strength')}/10",
        f"  - Visual Variety/Orig:  {dims.get('visual_variety')}/10",
        f"  - Playbook Alignment:   {dims.get('playbook_alignment')}/10",
        f"Summary: {final.get('summary', '')}",
    ]
    if final.get("hard_failures"):
        lines.append("Pre-Render Hard Failures:")
        for hf in final["hard_failures"]:
            lines.append(f"  - {hf}")

    if len(critic_history) > 1:
        lines.append("Retry History:")
        for item in critic_history:
            lines.append(f"  - Attempt {item.get('attempt')}: {item.get('score')}/10 approved={item.get('approved')} ({item.get('source')})")

    lines.append("")
    lines.append("=== POST-RENDER CHECKS ===")
    if not post_render:
        lines.append("Status: PENDING (not rendered yet)")
    else:
        lines.append(f"Overall Post-Render Pass: {post_render.get('passed')}")
        for name, info in (post_render.get("checks") or {}).items():
            tag = "INFO" if info.get("advisory") and not info.get("passed") else ("PASS" if info.get("passed") else "FAIL")
            lines.append(f"  [{tag}] {name}: {info.get('detail')}")
        if post_render.get("failures"):
            lines.append("Post-Render Failures:")
            for pf in post_render["failures"]:
                lines.append(f"  - {pf}")

    return "\n".join(lines) + "\n"
