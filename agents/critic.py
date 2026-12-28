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

from pathlib import Path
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
    hook_duration = float(track_info.get("hook_duration_sec") or 12.0)
    if hook_duration < 8.5:
        min_phrases, max_phrases = 3, 4
    elif hook_duration < 12.0:
        min_phrases, max_phrases = 4, 5
    else:
        min_phrases, max_phrases = 5, 6
    if not (min_phrases <= len(phrases) <= max_phrases):
        hard_failures.append(f"Expected {min_phrases}–{max_phrases} lyric phrases for {hook_duration:.1f}s hook, got {len(phrases)}.")
        metaphor_score -= 1.8
        agent_feedback["metaphor_analyst"] += f" Provide strictly {min_phrases}–{max_phrases} tightly timed lyric phrases."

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


RENDER_CONFIG_BOUNDS: dict[str, tuple[float, float]] = {
    "cross_dissolve_sec": (0.35, 1.0),
    "grain_strength": (0.02, 0.14),
    "vignette_strength": (0.18, 0.68),
    "glow_intensity": (0.04, 0.36),
    "light_leak_opacity": (0.0, 0.32),
    "scrim_opacity": (0.15, 0.65),
    "font_size_scale": (0.78, 1.25),
    "word_gap_em": (0.28, 0.56),
    "active_word_scale": (1.03, 1.16),
    "ken_burns_zoom": (1.06, 1.25),
    "particle_count": (6.0, 36.0),
    "outro_duration_sec": (1.2, 2.0),
    "phrase_max_words": (3.0, 8.0),
    "hook_micro_duration_sec": (1.2, 2.4),
}


def sanitize_config_patch(raw_patch: object) -> dict:
    if not isinstance(raw_patch, dict):
        return {}
    clean: dict = {}
    for key, val in raw_patch.items():
        if key == "aspect_ratio_mode" and val == "full_9_16":
            clean[key] = "full_9_16"
        elif key in RENDER_CONFIG_BOUNDS:
            try:
                low, high = RENDER_CONFIG_BOUNDS[key]
                num = clamp(float(val), low, high)
                clean[key] = int(round(num)) if key in {"particle_count", "phrase_max_words"} else round(num, 3)
            except (TypeError, ValueError):
                continue
    return clean


def extract_rendered_keyframes(video_path: Path, out_dir: Path, duration_sec: float, count: int = 5) -> list[Path]:
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists() or duration_sec <= 0.3:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("reel_kf_*.jpg"):
        old.unlink(missing_ok=True)
    fracs = [0.06, 0.25, 0.48, 0.72, 0.94] if count == 5 else [i / max(1, count - 1) for i in range(count)]
    frames: list[Path] = []
    for idx, frac in enumerate(fracs):
        ts = clamp(duration_sec * frac, 0.15, max(0.15, duration_sec - 0.15))
        dest = out_dir / f"reel_kf_{idx}.jpg"
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostats",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=360:-2",
                    "-q:v",
                    "4",
                    str(dest),
                ],
                check=True,
                timeout=20,
            )
            if dest.exists() and dest.stat().st_size > 1000:
                frames.append(dest)
        except Exception:  # noqa: BLE001
            continue
    return frames


def _detect_letterbox_on_frames(frame_paths: list[Path], check_count: int = 4) -> tuple[bool, float]:
    """Detect unused top/bottom black bars across hook frames (excluding end card)."""
    import numpy as np
    from PIL import Image

    sample = frame_paths[:check_count]
    if not sample:
        return False, 0.0
    hits = 0
    for fp in sample:
        arr = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        band = max(4, int(luma.shape[0] * 0.11))
        top_bar = luma[:band, :]
        bot_bar = luma[-band:, :]
        if (float(np.mean(top_bar)) < 0.055 and float(np.std(top_bar)) < 0.032) and (
            float(np.mean(bot_bar)) < 0.055 and float(np.std(bot_bar)) < 0.032
        ):
            hits += 1
    frac = hits / max(1, len(sample))
    return frac >= 0.5, round(frac, 2)


def _measure_frame_motion(frame_paths: list[Path], check_count: int = 4) -> float:
    import numpy as np
    from PIL import Image

    sample = frame_paths[:check_count]
    if len(sample) < 2:
        return 0.0
    diffs = []
    prev = np.array(Image.open(sample[0]).convert("RGB").resize((180, 320)), dtype=np.float32) / 255.0
    for fp in sample[1:]:
        curr = np.array(Image.open(fp).convert("RGB").resize((180, 320)), dtype=np.float32) / 255.0
        diffs.append(float(np.mean(np.abs(curr - prev))))
        prev = curr
    return round(float(np.mean(diffs)), 4)


def run_vision_critic(
    video_path: Path,
    render_result: dict,
    caption_path: Path,
    lyrics_json_path: Path,
    props_path: Path,
    master_playbook: dict,
    render_config: dict,
    reference_keyframes: list[str],
    out_frames_dir: Path,
    gemini_api_key: str = "",
    attempt: int = 1,
    target_score: float = 9.3,
) -> dict:
    """Real multimodal Vision Critic inspecting rendered output/reel.mp4 vs master_playbook & references."""
    import numpy as np
    from PIL import Image
    from agents.utils import extract_json_object, gemini_model_candidates, has_mojibake, load_json, make_gemini_client, normalize_key, read_utf8_text

    video = (render_result or {}).get("video") or {}
    actual_dur = float(video.get("duration_sec") or 0.0)
    expected_dur = float((render_result or {}).get("expected_total_duration_sec") or 0.0)
    props = load_json(props_path, default={}) or {}
    lyrics_meta = load_json(lyrics_json_path, default={}) or {}
    phrases = props.get("phrases") or lyrics_meta.get("phrases") or []

    reel_frames = extract_rendered_keyframes(video_path, out_frames_dir, actual_dur, count=5)
    aspect_mode = str(props.get("aspectRatioMode") or "full_9_16")
    lb_detected, lb_frac = _detect_letterbox_on_frames(reel_frames, check_count=4)
    motion_delta = _measure_frame_motion(reel_frames, check_count=4)

    hard_failures: list[str] = []
    penalties: list[str] = []
    issues: list[str] = []
    config_patch: dict = {}
    needs_code_edit = False
    target_files: list[str] = []
    code_edit_instructions = ""

    # 1. Deterministic hard checks
    if aspect_mode != "full_9_16" or lb_detected:
        msg = f"Letterboxing/black-bar framing detected (aspect_ratio_mode={aspect_mode}, bar_fraction={lb_frac})."
        hard_failures.append(msg)
        penalties.append("LETTERBOX_PENALTY (-2.5)")
        issues.append(msg)
        config_patch["aspect_ratio_mode"] = "full_9_16"

    dup_pairs = []
    for i in range(1, len(phrases)):
        if normalize_key(str(phrases[i - 1].get("text") or "")) == normalize_key(str(phrases[i].get("text") or "")) and normalize_key(str(phrases[i].get("text") or "")):
            dup_pairs.append(phrases[i].get("text"))
    bad_lyric_tokens = []
    for p in phrases:
        txt = str(p.get("text") or "")
        low = txt.lower()
        if "\ufffd" in txt or has_mojibake(txt):
            bad_lyric_tokens.append("mojibake")
        if any(h in low for h in ("thanks for watching", "subscribe", "amara.org", "subtitles by")):
            bad_lyric_tokens.append("hallucinated_boilerplate")
    if dup_pairs or bad_lyric_tokens or not phrases:
        msg = f"Lyric integrity issue (duplicates={dup_pairs}, bad_tokens={sorted(set(bad_lyric_tokens))}, count={len(phrases)})."
        hard_failures.append(msg)
        penalties.append("LYRIC_QUALITY_PENALTY (-2.0)")
        issues.append(msg)
        needs_code_edit = True
        target_files.append("agents/lyric_sync.py")
        code_edit_instructions += " Deduplicate consecutive lyrics and strip garbled/hallucinated Hindi/Punjabi tokens."

    mojibake_files = []
    for p in (caption_path, lyrics_json_path, props_path):
        if p.exists():
            try:
                if has_mojibake(read_utf8_text(p)):
                    mojibake_files.append(p.name)
            except UnicodeDecodeError:
                mojibake_files.append(f"{p.name}(invalid_utf8)")
    if mojibake_files:
        hard_failures.append(f"UTF-8 mojibake in {mojibake_files}.")
        penalties.append("UTF8_PENALTY (-1.5)")
        issues.append(f"Fix UTF-8 encoding in {mojibake_files}.")

    streams_ok = (
        video.get("width") == 1080
        and video.get("height") == 1920
        and video.get("video_codec") == "h264"
        and video.get("audio_codec") == "aac"
        and int(video.get("size_bytes") or 0) > 50_000
    )
    if not streams_ok:
        hard_failures.append(f"Invalid MP4 streams/resolution: {video}")
        penalties.append("STREAMS_PENALTY (-3.0)")

    dur_delta = abs(actual_dur - expected_dur)
    if actual_dur <= 0 or expected_dur <= 0 or dur_delta > 0.35:
        hard_failures.append(f"Duration mismatch: video={actual_dur:.2f}s vs expected={expected_dur:.2f}s.")
        penalties.append("DURATION_PENALTY (-1.5)")

    cross_sec = float(props.get("crossDissolveSec") or 0.0)
    scenes = props.get("scenes") or []
    if cross_sec <= 0.0 or len(scenes) < 2:
        hard_failures.append(f"Missing smooth cross-dissolve transitions ({cross_sec}s across {len(scenes)} scene(s)).")
        penalties.append("TRANSITION_PENALTY (-1.0)")
        config_patch["cross_dissolve_sec"] = 0.65

    ref_avg_cut = float(((master_playbook.get("technical_stats") or {}).get("avg_cut_length_sec")) or 2.4)
    static_penalty = 0.0
    if motion_delta < 0.018 and ref_avg_cut <= 3.0:
        static_penalty = 1.2
        penalties.append(f"LOW_MOTION_PENALTY (-1.2, delta={motion_delta})")
        issues.append("Rendered frames look too static compared to dynamic reference pacing.")
        config_patch["ken_burns_zoom"] = 1.19
        config_patch["particle_count"] = 24
        config_patch["light_leak_opacity"] = 0.2

    # Baseline deterministic scores (offline ceiling stays < 9.3 because Blind Parity Check requires Gemini Vision)
    det_dims = {
        "framing_full_9_16": 9.2 if (aspect_mode == "full_9_16" and not lb_detected) else 5.5,
        "lyric_accuracy_clarity": 8.9 if (not dup_pairs and not bad_lyric_tokens and phrases) else 5.5,
        "motion_pacing_energy": round(clamp(8.9 - static_penalty, 4.0, 9.5), 1),
        "typography_hierarchy_legibility": 8.8,
        "active_word_highlight_timing": 8.7 if str(lyrics_meta.get("source") or "").startswith("faster-whisper") else 7.8,
        "color_grading_and_outro_polish": 8.8 if float(props.get("outroDurationSec") or 0.0) >= 1.2 else 7.5,
        "benchmark_blended_polish": 8.7 if (cross_sec > 0 and len(scenes) >= 2) else 6.0,
    }
    score = round(sum(det_dims.values()) / len(det_dims), 1)
    indistinguishable_from_reference = False
    blind_parity_checked = False
    summary = "Deterministic vision & integrity checks completed (Blind Parity Check not run)."
    source = "deterministic_vision_critic"

    # 2. Gemini Multimodal Vision inspection + Blind Parity Check vs reference keyframes & master_playbook
    valid_ref_paths = [Path(p) for p in reference_keyframes if Path(p).exists()][:4]
    if gemini_api_key and reel_frames:
        try:
            client = make_gemini_client(gemini_api_key)
            rendered_imgs = [Image.open(p).convert("RGB") for p in reel_frames]
            ref_imgs = [Image.open(p).convert("RGB") for p in valid_ref_paths]
            lyric_texts = [str(p.get("text") or "") for p in phrases]
            prompt = (
                "You are a ruthless senior Creative Director & Blind Parity Vision Critic for @lyrisongs.\n"
                f"The FIRST {len(rendered_imgs)} images are keyframes sampled chronologically from OUR rendered 9:16 Reel.\n"
                + (
                    f"The NEXT {len(ref_imgs)} images are top benchmark keyframes sampled across our REFERENCE SET.\n"
                    if ref_imgs
                    else "No reference images were attached; compare strictly against master_playbook traits below.\n"
                )
                + f"Synthesized master_playbook traits: {master_playbook.get('synthesized_traits')}\n"
                f"Current render_config.json: {render_config}\n"
                f"On-screen lyrics (from {lyrics_meta.get('source', 'unknown')}): {lyric_texts}\n"
                f"Measured specs: aspect_mode={aspect_mode}, duration={actual_dur:.2f}s, frame_motion_delta={motion_delta}, letterbox_detected={lb_detected}\n"
                f"Deterministic hard failures so far: {hard_failures}\n\n"
                f"BLIND PARITY & ZERO-TOLERANCE RULES (approval requires score >= {target_score}/10 AND indistinguishable_from_reference == true AND zero blocking failures):\n"
                "- Perform a BLIND PARITY CHECK: side-by-side with the reference keyframes, could a discerning Instagram Reels editor tell ours apart as lower craft? Only set `indistinguishable_from_reference: true` if ours genuinely matches viral reference quality.\n"
                "- ZERO TOLERANCE for letterboxing / unused black bars (must be full_9_16).\n"
                "- ZERO TOLERANCE for garbled, repeated, or hallucinated Hindi/Punjabi/English lyrics.\n"
                "- ZERO TOLERANCE for clipped, overlapping, crowded, or unreadable typography.\n"
                "- Strictly grade motion/pacing energy, typography hierarchy, active-word highlight timing, color grading, and outro polish against `master_playbook`.\n"
                f"- If `indistinguishable_from_reference` is false or score is below {target_score}, explain the exact visual gap and set `needs_code_edit: true` with concrete, surgical `code_edit_instructions` and allowlisted `target_files`.\n"
                "- Suggest concrete safe JSON keys in `config_patch` (allowed keys ONLY: aspect_ratio_mode, cross_dissolve_sec, grain_strength, vignette_strength, glow_intensity, light_leak_opacity, scrim_opacity, font_size_scale, word_gap_em, active_word_scale, ken_burns_zoom, particle_count, outro_duration_sec, phrase_max_words, hook_micro_duration_sec).\n"
                "- Allowed `target_files` ONLY: agents/lyric_sync.py, agents/renderer.py, agents/creative_director.py, agents/hook_specialist.py, agents/metaphor_analyst.py, remotion/src/LyricReel.tsx, remotion/src/Root.tsx, remotion/src/types.ts.\n\n"
                "Return ONLY valid JSON:\n"
                "{\n"
                '  "score": 8.9,\n'
                '  "indistinguishable_from_reference": false,\n'
                '  "blind_parity_notes": "honest side-by-side reason why ours passes or fails blind parity",\n'
                '  "dimension_scores": {\n'
                '    "framing_full_9_16": 9.5,\n'
                '    "lyric_accuracy_clarity": 9.2,\n'
                '    "motion_pacing_energy": 8.8,\n'
                '    "typography_hierarchy_legibility": 9.0,\n'
                '    "active_word_highlight_timing": 8.7,\n'
                '    "color_grading_and_outro_polish": 8.9,\n'
                '    "benchmark_blended_polish": 8.6\n'
                "  },\n"
                '  "clipped_or_overlapping_text": false,\n'
                '  "letterbox_visible": false,\n'
                '  "garbled_or_repeated_lyrics": false,\n'
                '  "penalties": [],\n'
                '  "issues": [],\n'
                '  "summary": "2-sentence brutally honest visual critique comparing against benchmarks",\n'
                '  "config_patch": {},\n'
                '  "needs_code_edit": true,\n'
                '  "target_files": ["remotion/src/LyricReel.tsx"],\n'
                f'  "code_edit_instructions": "exact visual/timing/layout changes needed to reach >= {target_score}/10 blind parity"\n'
                "}"
            )
            contents = [prompt, *rendered_imgs, *ref_imgs]
            for model in gemini_model_candidates():
                try:
                    resp = client.models.generate_content(model=model, contents=contents)
                    parsed = extract_json_object(getattr(resp, "text", "") or "")
                    llm_dims = parsed.get("dimension_scores") or {}
                    for k in det_dims:
                        if k in llm_dims:
                            # Use Gemini Vision score directly so true >= 9.3 parity is reachable when zero-tolerance checks pass
                            det_dims[k] = round(clamp(float(llm_dims[k]), 0.0, 10.0), 1)
                    score = round(sum(det_dims.values()) / len(det_dims), 1)
                    if target_score >= 10.0 and any(v < 10.0 for v in det_dims.values()):
                        score = min(score, 9.9)
                    blind_parity_checked = True
                    indistinguishable_from_reference = parsed.get("indistinguishable_from_reference") is True

                    if parsed.get("clipped_or_overlapping_text") is True:
                        hard_failures.append("Vision Critic detected clipped or overlapping typography.")
                        penalties.append("TEXT_CLIP_OVERLAP_PENALTY (-2.0)")
                        indistinguishable_from_reference = False
                    if parsed.get("letterbox_visible") is True and "letterbox" not in " ".join(hard_failures).lower():
                        hard_failures.append("Vision Critic detected visible letterboxing/black bars.")
                        penalties.append("LETTERBOX_VISIBLE_PENALTY (-2.5)")
                        config_patch["aspect_ratio_mode"] = "full_9_16"
                        indistinguishable_from_reference = False
                    if parsed.get("garbled_or_repeated_lyrics") is True:
                        hard_failures.append("Vision Critic flagged garbled/repeated/hallucinated lyrics.")
                        penalties.append("GARBLED_LYRICS_PENALTY (-2.0)")
                        indistinguishable_from_reference = False

                    penalties.extend(str(x) for x in (parsed.get("penalties") or []) if x)
                    issues.extend(str(x) for x in (parsed.get("issues") or []) if x)
                    llm_patch = sanitize_config_patch(parsed.get("config_patch"))
                    config_patch = {**llm_patch, **config_patch}
                    if parsed.get("needs_code_edit") is True:
                        needs_code_edit = True
                    for tf in (parsed.get("target_files") or []):
                        if tf not in target_files:
                            target_files.append(str(tf))
                    code_edit_instructions = " ".join(
                        x for x in (code_edit_instructions, str(parsed.get("code_edit_instructions") or "")) if x.strip()
                    ).strip()

                    parity_notes = str(parsed.get("blind_parity_notes") or "").strip()
                    if not indistinguishable_from_reference:
                        msg = f"Blind Parity Check FAILED: {parity_notes or 'Rendered Reel is distinguishable from reference benchmarks.'}"
                        hard_failures.append(msg)
                        penalties.append("BLIND_PARITY_FAILED")
                        issues.append(msg)
                        needs_code_edit = True
                        if not target_files:
                            target_files = ["remotion/src/LyricReel.tsx"]
                        if not code_edit_instructions:
                            code_edit_instructions = (
                                "Elevate Remotion motion pacing, typography hierarchy, active-word highlight glow/timing, "
                                "color grading, and outro polish to achieve indistinguishable viral reference parity."
                            )

                    summary = str(parsed.get("summary") or summary).strip()
                    source = f"gemini_vision:{model}"
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"[critic] Vision model '{model}' failed: {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"[critic] Gemini Vision critic skipped ({exc}); using deterministic checks.")

    ref_videos_synthesized = int((master_playbook or {}).get("source_count") or 0)
    if ref_videos_synthesized < 1:
        indistinguishable_from_reference = False
        msg = (
            f"No real reference videos synthesized (reference_videos_synthesized={ref_videos_synthesized}, need >= 1) "
            "— baseline mode cannot approve, finalize, or publish."
        )
        hard_failures.append(msg)
        penalties.append("NO_REAL_REFERENCES")
        issues.append(msg)

    if not blind_parity_checked:
        indistinguishable_from_reference = False
        msg = "Blind Parity Check did not run (Gemini Vision unavailable)."
        hard_failures.append(msg)
        penalties.append("BLIND_PARITY_UNAVAILABLE")
        issues.append(msg)

    if hard_failures:
        non_parity_failures = [
            f
            for f in hard_failures
            if not f.startswith(("Blind Parity Check", "No real reference videos"))
        ]
        if non_parity_failures:
            score = min(score, 8.1)
            indistinguishable_from_reference = False
        elif not indistinguishable_from_reference:
            score = min(score, round(max(0.0, target_score - 0.1), 1))

    all_dims_ok = (target_score < 10.0) or all(v >= 10.0 for v in det_dims.values())
    approved = (
        (ref_videos_synthesized >= 1)
        and (score >= target_score)
        and all_dims_ok
        and (not hard_failures)
        and (indistinguishable_from_reference is True)
    )

    # Backfill post-render checks dict for crisp report display
    post_checks = {
        "real_references_synthesized": {
            "passed": ref_videos_synthesized >= 1,
            "detail": f"reference_videos_synthesized={ref_videos_synthesized} (need >= 1)",
        },
        "full_9_16_no_letterbox": {
            "passed": aspect_mode == "full_9_16" and not lb_detected,
            "detail": f"mode={aspect_mode}, black_bar_fraction={lb_frac}",
        },
        "no_duplicate_consecutive_lyrics": {
            "passed": len(phrases) > 0 and not dup_pairs and not bad_lyric_tokens,
            "detail": f"{len(phrases)} phrase(s), dups={len(dup_pairs)}, bad={bad_lyric_tokens}",
        },
        "utf8_clean": {
            "passed": not mojibake_files,
            "detail": "Clean UTF-8 (no mojibake)" if not mojibake_files else f"Issues in {mojibake_files}",
        },
        "transitions_present": {
            "passed": cross_sec > 0.0 and len(scenes) >= 2,
            "detail": f"cross_dissolve={cross_sec:.2f}s across {len(scenes)} scene(s)",
        },
        "motion_pacing": {
            "passed": motion_delta >= 0.018 or ref_avg_cut > 3.0,
            "detail": f"frame_motion_delta={motion_delta} (ref_avg_cut={ref_avg_cut}s)",
        },
        "duration_matches_audio": {
            "passed": actual_dur > 0 and expected_dur > 0 and dur_delta <= 0.35,
            "detail": f"video={actual_dur:.2f}s vs expected={expected_dur:.2f}s (delta={dur_delta:.2f}s)",
        },
        "streams_valid": {
            "passed": streams_ok,
            "detail": f"{video.get('width')}x{video.get('height')} {video.get('video_codec')}/{video.get('audio_codec')} ({int(video.get('size_bytes') or 0)} bytes)",
        },
        "blind_parity_check": {
            "passed": indistinguishable_from_reference is True,
            "detail": (
                "indistinguishable_from_reference=True"
                if indistinguishable_from_reference
                else (
                    "blocked (0 real reference videos synthesized)"
                    if ref_videos_synthesized < 1
                    else ("not run (Gemini unavailable)" if not blind_parity_checked else "indistinguishable_from_reference=False")
                )
            ),
        },
        "word_sync_source": {
            "passed": str(lyrics_meta.get("source") or "").startswith("faster-whisper"),
            "detail": f"source={lyrics_meta.get('source', 'unknown')} ({lyrics_meta.get('word_count', 0)} words)",
            "advisory": True,
        },
    }

    print(
        f"[critic] Vision attempt {attempt}: score={score}/10 (target>={target_score}) "
        f"refs={ref_videos_synthesized} blind_parity={indistinguishable_from_reference} approved={approved} "
        f"failures={len(hard_failures)} needs_code_edit={needs_code_edit} source={source}"
    )
    return {
        "attempt": attempt,
        "score": score,
        "target_score": target_score,
        "approved": approved,
        "reference_videos_synthesized": ref_videos_synthesized,
        "indistinguishable_from_reference": indistinguishable_from_reference,
        "blind_parity_checked": blind_parity_checked,
        "dimension_scores": det_dims,
        "penalties": list(dict.fromkeys(penalties)),
        "issues": list(dict.fromkeys(issues)),
        "hard_failures": hard_failures,
        "config_patch": config_patch,
        "needs_code_edit": needs_code_edit,
        "target_files": target_files,
        "code_edit_instructions": code_edit_instructions,
        "summary": summary,
        "source": source,
        "reel_keyframes": [str(p) for p in reel_frames],
        "checks": post_checks,
        "failures": hard_failures,
        "passed": approved,
    }


def generate_comparison_sheet(
    reel_keyframes: list[str],
    reference_keyframes: list[str],
    out_path: Path,
    meta: dict,
) -> Path:
    """Build output/comparison_sheet.jpg comparing our Reel keyframes against reference keyframes."""
    from PIL import Image, ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas_w, canvas_h = 1680, 1080
    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 14, 18))
    draw = ImageDraw.Draw(sheet)

    def _font(size: int, bold: bool = False):
        cands = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        for c in cands:
            if Path(c).exists():
                return ImageFont.truetype(c, size=size)
        return ImageFont.load_default()

    title_f = _font(28, bold=True)
    sub_f = _font(19, bold=False)
    label_f = _font(20, bold=True)
    small_f = _font(16, bold=False)

    approved = bool(meta.get("approved"))
    finalized = bool(meta.get("finalized"))
    badge_color = (34, 197, 94) if (approved or finalized) else (239, 68, 68)
    if finalized:
        status_text = f"FINALIZED — Parity ({meta.get('score')}/10)"
    elif approved:
        status_text = f"APPROVED ({meta.get('score')}/10)"
    else:
        status_text = f"NEEDS_REVIEW — Blocked ({meta.get('score')}/10)"

    draw.text((40, 26), "@lyrisongs Benchmark Comparison Sheet", font=title_f, fill=(248, 245, 238))
    draw.text(
        (40, 64),
        f"{meta.get('song_title', '')} — {meta.get('artist', '')} | aspect={meta.get('aspect_ratio_mode', 'full_9_16')} | refs={meta.get('ref_count', 0)}",
        font=sub_f,
        fill=(180, 182, 190),
    )
    bx0, by0, bx1, by1 = canvas_w - 490, 28, canvas_w - 40, 76
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=10, fill=badge_color)
    draw.text(((bx0 + bx1) // 2, (by0 + by1) // 2), status_text, font=label_f, fill=(10, 10, 14), anchor="mm")

    def _fit_tile(img_path: Path, tw: int, th: int) -> Image.Image:
        img = Image.open(img_path).convert("RGB")
        sw, sh = img.size
        scale = min(tw / max(1, sw), th / max(1, sh))
        nw, nh = max(1, int(sw * scale)), max(1, int(sh * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tw, th), (24, 24, 30))
        tile.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
        return tile

    tile_w, tile_h = 290, 415
    gap = 28
    start_x = 58

    # Top row: OUR RENDERED REEL
    draw.text((start_x, 104), "OUR RENDERED REEL (0% -> Outro)", font=label_f, fill=(232, 196, 112))
    r_paths = [Path(p) for p in reel_keyframes if Path(p).exists()][:5]
    for i in range(5):
        x = start_x + i * (tile_w + gap)
        y = 136
        if i < len(r_paths):
            sheet.paste(_fit_tile(r_paths[i], tile_w, tile_h), (x, y))
        else:
            draw.rounded_rectangle((x, y, x + tile_w, y + tile_h), radius=8, fill=(24, 24, 30), outline=(55, 55, 65), width=2)
            draw.text((x + tile_w // 2, y + tile_h // 2), "no frame", font=small_f, fill=(120, 120, 130), anchor="mm")
        draw.rectangle((x, y, x + tile_w, y + tile_h), outline=(90, 82, 62), width=2)

    # Bottom row: REFERENCE SET BENCHMARKS
    draw.text((start_x, 578), "REFERENCE SET BENCHMARKS (Multi-Reference Synthesis)", font=label_f, fill=(147, 197, 253))
    ref_paths = [Path(p) for p in reference_keyframes if Path(p).exists()][:5]
    if ref_paths:
        for i in range(5):
            x = start_x + i * (tile_w + gap)
            y = 610
            if i < len(ref_paths):
                sheet.paste(_fit_tile(ref_paths[i], tile_w, tile_h), (x, y))
            else:
                draw.rounded_rectangle((x, y, x + tile_w, y + tile_h), radius=8, fill=(24, 24, 30), outline=(55, 55, 65), width=2)
            draw.rectangle((x, y, x + tile_w, y + tile_h), outline=(65, 85, 110), width=2)
    else:
        draw.rounded_rectangle((start_x, 610, canvas_w - start_x, 1025), radius=12, fill=(22, 24, 32), outline=(60, 68, 86), width=2)
        draw.text(
            (canvas_w // 2, 795),
            "No reference .mp4 files in assets/references/ (or REF_DRIVE_FOLDER_URL) — using baseline data/master_playbook.json",
            font=sub_f,
            fill=(170, 178, 195),
            anchor="mm",
        )
        draw.text(
            (canvas_w // 2, 838),
            "Add viral .mp4 benchmarks to assets/references/ to compare side-by-side here.",
            font=small_f,
            fill=(130, 138, 155),
            anchor="mm",
        )

    sheet.save(out_path, format="JPEG", quality=90)
    print(f"[critic] Saved comparison sheet -> {out_path}")
    return out_path


def run_post_render_checks(
    render_result: dict,
    caption_path: Path,
    lyrics_json_path: Path,
    props_path: Path,
) -> dict:
    """Backward-compatible helper delegating deterministic checks when called standalone."""
    return run_vision_critic(
        video_path=Path(((render_result or {}).get("video") or {}).get("path") or "output/reel.mp4"),
        render_result=render_result,
        caption_path=caption_path,
        lyrics_json_path=lyrics_json_path,
        props_path=props_path,
        master_playbook={},
        render_config={},
        reference_keyframes=[],
        out_frames_dir=Path("output/.tmp/reel_frames"),
        gemini_api_key="",
        attempt=1,
        target_score=9.3,
    )


def format_critic_report(
    track_info: dict,
    creative_plan: dict,
    critic_history: list[dict],
    dry_run: bool,
    instagram_uploaded: bool,
    post_render: dict | None = None,
    vision_history: list[dict] | None = None,
    self_code_log: list[str] | None = None,
) -> str:
    """Render a clean UTF-8 Critic report separating pre-render score, vision score, blind parity, retries, and gate status."""
    final = critic_history[-1] if critic_history else {}
    dims = final.get("dimension_scores") or {}
    gate_label = (
        "PUBLISHED"
        if instagram_uploaded
        else (
            "APPROVED — Reference Parity (dry_run/no creds)"
            if (post_render or {}).get("approved")
            else "NEEDS_REVIEW — Upload Blocked"
        )
    )
    lines = [
        "@lyrisongs Critic Review Report",
        "=" * 32,
        f"Track: {track_info.get('title')} — {track_info.get('artist')} ({track_info.get('language')})",
        f"Benchmark ID: {creative_plan.get('archetype_id')}",
        f"Original Concept: {creative_plan.get('original_concept', '')}",
        f"Aspect Mode: {creative_plan.get('aspect_ratio_mode')} | Audio: {creative_plan.get('audio_mode')} | Branding: {creative_plan.get('branding_mode')}",
        f"Palette: {creative_plan.get('color_palette')}",
        f"DRY_RUN: {dry_run} | Instagram Uploaded: {instagram_uploaded} | Gate: {gate_label}",
        "",
        "=== PRE-RENDER PLAN SCORE ===",
        f"Plan Score: {final.get('score')}/10 (threshold >= 8.0)",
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

    lines.append("")
    lines.append("=== VISION CRITIC & BLIND PARITY GATE (TARGET >= 9.3/10) ===")
    if not post_render:
        lines.append("Status: PENDING (not rendered yet)")
    else:
        lines.append(f"Final Vision Score: {post_render.get('score')}/10 ({post_render.get('source')})")
        lines.append(f"Reference Videos Synthesized: {post_render.get('reference_videos_synthesized', 'n/a')} (need >= 1)")
        lines.append(f"Blind Parity (indistinguishable_from_reference): {post_render.get('indistinguishable_from_reference')}")
        lines.append(f"Final Approved: {post_render.get('approved')}")
        vdims = post_render.get("dimension_scores") or {}
        if vdims:
            for k, v in vdims.items():
                lines.append(f"  - {k}: {v}/10")
        if post_render.get("penalties"):
            lines.append(f"Penalties: {post_render['penalties']}")
        lines.append("Checks:")
        for name, info in (post_render.get("checks") or {}).items():
            tag = "INFO" if info.get("advisory") and not info.get("passed") else ("PASS" if info.get("passed") else "FAIL")
            lines.append(f"  [{tag}] {name}: {info.get('detail')}")
        if post_render.get("summary"):
            lines.append(f"Vision Summary: {post_render['summary']}")
        if post_render.get("failures"):
            lines.append("Blocking Failures:")
            for pf in post_render["failures"]:
                lines.append(f"  - {pf}")

    if vision_history and len(vision_history) > 1:
        lines.append("")
        lines.append("Vision Retry History (Before / After):")
        for vh in vision_history:
            lines.append(
                f"  - Render Attempt {vh.get('attempt')}: {vh.get('score')}/10 "
                f"blind_parity={vh.get('indistinguishable_from_reference')} "
                f"approved={vh.get('approved')} ({vh.get('source')})"
            )

    if self_code_log:
        lines.append("")
        lines.append("Self-Coding & Config Auto-Tune Log:")
        for entry in self_code_log:
            lines.append(f"  - {entry}")

    return "\n".join(lines) + "\n"
