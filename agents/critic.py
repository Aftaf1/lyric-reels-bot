"""Agent 6: Critic (Quality-Control & Originality Gatekeeper).

Scores the complete creative plan out of 10 on:
  1. Metaphor depth (non-cliché human-relatable visuals)
  2. 0–2s hook strength (scroll-stop power + caption/pinned comment)
  3. Visual variety & strict originality vs. `history.json` and reference videos
  4. Alignment with `viral_playbook.json` quality benchmarks (never direct cloning)

If score < 8.5 or any hard failure occurs, outputs targeted feedback for
`metaphor_analyst`, `hook_specialist`, and `creative_director` so `main.py` triggers
a revision loop (up to 2 retries).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from agents.metaphor_analyst import BANNED_CLICHE_TERMS
from agents.utils import clamp, gemini_generate_json

# Locked non-relaxable quality thresholds
PLAN_MIN_SCORE = 8.5
VISION_TARGET_SCORE = 9.3
STYLE_PARITY_MIN_SCORE = 9.2
VIRAL_PARITY_MIN_SCORE = 9.0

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
    hook_duration = float(track_info.get("hook_duration_sec") or 43.6)
    if hook_duration < 8.5:
        min_phrases, max_phrases = 3, 4
    elif hook_duration < 12.0:
        min_phrases, max_phrases = 4, 5
    elif hook_duration < 22.0:
        min_phrases, max_phrases = 5, 6
    elif hook_duration < 35.0:
        min_phrases, max_phrases = 8, 12
    else:
        min_phrases, max_phrases = 12, 18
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
            f"Score this complete lyric Reel plan strictly from 0 to 10 (only approve >= {PLAN_MIN_SCORE}).\n"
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
    if hard_failures and avg_score >= PLAN_MIN_SCORE:
        avg_score = 7.5

    approved = (avg_score >= PLAN_MIN_SCORE) and not hard_failures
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

# Cosmetic CSS-style knobs stripped when structural blueprint diff fails so tweaks cannot fake parity.
COSMETIC_ONLY_CONFIG_KEYS = frozenset({"grain_strength", "vignette_strength", "ken_burns_zoom"})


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


def _select_diverse_keyframes(paths: list[str], max_count: int = 3) -> list[Path]:
    """Select up to max_count real keyframes prioritizing distinct reference videos."""
    existing = [Path(p) for p in paths if p and Path(p).exists()]
    if not existing:
        return []
    picked: list[Path] = []
    seen_parents: set[str] = set()
    for fp in existing:
        parent_key = str(fp.parent.resolve())
        if parent_key not in seen_parents:
            picked.append(fp)
            seen_parents.add(parent_key)
            if len(picked) >= max_count:
                return picked
    for fp in existing:
        if fp not in picked:
            picked.append(fp)
            if len(picked) >= max_count:
                break
    return picked


def _select_interior_rendered_keyframes(reel_frames: list[Path], max_count: int = 3) -> list[Path]:
    """Select 2-3 interior rendered keyframes avoiding frame-0 fade-in and the final white outro card."""
    valid = [Path(p) for p in reel_frames if Path(p).exists()]
    if len(valid) <= max_count:
        return valid
    if len(valid) >= 5 and max_count == 3:
        # reel_frames are sampled at [0.06, 0.25, 0.48, 0.72, 0.94] -> pick the 3 active lyric frames.
        return [valid[1], valid[2], valid[3]]
    step = (len(valid) - 1) / max(1, max_count - 1)
    idxs = sorted({min(len(valid) - 1, int(round(i * step))) for i in range(max_count)})
    return [valid[i] for i in idxs]


def _extract_audio_for_verification(video_path: Path, out_wav: Path) -> bool:
    """Extract 16kHz mono PCM WAV directly from the rendered MP4 for lyric verification."""
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists():
        return False
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 16_000
    except Exception:  # noqa: BLE001
        return False


def _transcribe_audio_with_whisper(wav_path: Path, language_code: str | None) -> tuple[str, str, str]:
    """Transcribe extracted rendered audio with faster-whisper. Returns (transcript, detected_lang, error)."""
    import os

    model_size = os.getenv("WHISPER_MODEL", "base").strip() or "base"
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = model.transcribe(
            str(wav_path),
            language=language_code,
            task="transcribe",
            vad_filter=False,
            beam_size=5,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.2,
        )
        texts: list[str] = []
        for seg in segments:
            t = str(getattr(seg, "text", "") or "").strip()
            if t and float(getattr(seg, "no_speech_prob", 0.0) or 0.0) <= 0.78:
                texts.append(t)
        return " ".join(texts).strip(), str(getattr(info, "language", "") or language_code or "unknown"), ""
    except Exception as exc:  # noqa: BLE001
        return "", str(language_code or "unknown"), f"{type(exc).__name__}: {exc}"


def _ascii_token_overlap(transcript: str, on_screen_text: str) -> float:
    from agents.utils import normalize_key

    tx_toks = {t for t in normalize_key(transcript).split() if len(t) >= 2}
    os_toks = {t for t in normalize_key(on_screen_text).split() if len(t) >= 2}
    if not tx_toks or not os_toks:
        return 0.0
    shared = len(tx_toks & os_toks)
    recall = shared / len(tx_toks)
    precision = shared / len(os_toks)
    return round((2 * recall * precision) / max(1e-6, recall + precision), 3)


def verify_rendered_audio_lyrics(
    *,
    video_path: Path,
    phrases: list[dict],
    track_info: dict | None,
    lyrics_meta: dict,
    out_dir: Path,
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """Extract/transcribe rendered MP4 audio and verify on-screen lyrics match sung words & song mood/hook."""
    from agents.lyric_sync import resolve_whisper_language
    from agents.utils import extract_json_object, gemini_model_candidates, has_mojibake, make_gemini_client

    tinfo = track_info or {}
    lang_hint = str(tinfo.get("language") or lyrics_meta.get("detected_language") or "").strip()
    whisper_lang = resolve_whisper_language(lang_hint)
    lyric_texts = [str(p.get("text") or "").strip() for p in phrases if str(p.get("text") or "").strip()]
    on_screen_text = " ".join(lyric_texts).strip()

    result: dict[str, Any] = {
        "checked": False,
        "verified": False,
        "failed": False,
        "garbled": False,
        "matches_audio": False,
        "matches_mood_and_hook": False,
        "language_hint": lang_hint or "auto",
        "whisper_lang_code": whisper_lang or "auto",
        "detected_audio_language": str(lyrics_meta.get("detected_language") or "unknown"),
        "rendered_transcript": "",
        "match_confidence": 0.0,
        "reason": "",
        "source": "unverified",
        "score_cap": 7.0,
    }

    if not on_screen_text:
        result.update({"checked": True, "failed": True, "garbled": True, "reason": "No on-screen lyrics found to verify against rendered audio.", "source": "deterministic"})
        return result
    if "\ufffd" in on_screen_text or has_mojibake(on_screen_text):
        result.update({"checked": True, "failed": True, "garbled": True, "reason": "On-screen lyrics contain UTF-8 mojibake/replacement characters.", "source": "deterministic"})
        return result

    wav_path = out_dir / "rendered_audio_check.wav"
    try:
        if not _extract_audio_for_verification(video_path, wav_path):
            result.update(
                {
                    "checked": True,
                    "failed": True,
                    "reason": f"Could not extract rendered audio stream from {video_path.name} for lyric verification.",
                    "source": "ffmpeg_extract_failed",
                }
            )
            return result

        transcript, detected_lang, whisper_err = _transcribe_audio_with_whisper(wav_path, whisper_lang)
        result["rendered_transcript"] = transcript[:500]
        if detected_lang:
            result["detected_audio_language"] = detected_lang

        # 1. Preferred: Gemini multimodal audio verification (handles Gurmukhi/Devanagari <-> Romanized Punjabi/Hinglish).
        if gemini_api_key and wav_path.exists():
            wav_bytes = wav_path.read_bytes()
            if 16_000 < len(wav_bytes) <= 10 * 1024 * 1024:
                try:
                    from google.genai import types as genai_types

                    client = make_gemini_client(gemini_api_key)
                    audio_part = genai_types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
                    prompt = (
                        "You are a strict bilingual/multilingual audio-to-caption QA critic for @lyrisongs lyric Reels.\n"
                        "LISTEN CAREFULLY to the attached audio extracted directly from the FINAL RENDERED MP4.\n"
                        f"Track metadata: title='{tinfo.get('title', 'unknown')}', artist='{tinfo.get('artist', 'unknown')}', "
                        f"expected_language='{lang_hint or 'auto'}', mood='{tinfo.get('mood_hint', '')}', "
                        f"hook_hint='{tinfo.get('hook_lyrics_hint', '')}'.\n"
                        f"Whisper transcript ({detected_lang}, lang_code={whisper_lang or 'auto'}): \"{transcript}\"\n"
                        f"On-screen rendered lyrics shown to viewers: {lyric_texts}\n\n"
                        "STRICT VERIFICATION RULES:\n"
                        "- Natural Romanization matches (e.g., Punjabi Gurmukhi/Hindi Devanagari sung audio vs clean Roman Punjabi/Hinglish text) ARE VALID.\n"
                        "- Mark `lyrics_match_audio: false` if the on-screen lyrics say materially different words than what is sung/spoken, drop major phrases, or belong to another section/song.\n"
                        "- Mark `lyrics_garbled: true` if the lyrics contain Whisper nonsense, broken phonetic gibberish (especially garbled Punjabi/Hindi), repeated hallucination loops, or unreadable transliteration.\n"
                        "- Mark `matches_song_mood_and_hook: false` if the lyrics contradict the song's actual hook/mood or look like generic/placeholder text.\n"
                        "Return ONLY valid JSON:\n"
                        "{\n"
                        '  "lyrics_match_audio": true,\n'
                        '  "lyrics_garbled": false,\n'
                        '  "matches_song_mood_and_hook": true,\n'
                        '  "detected_audio_language": "pa",\n'
                        '  "heard_lyrics_excerpt": "brief exact words heard in the audio",\n'
                        '  "match_confidence": 0.9,\n'
                        '  "mismatch_reason": ""\n'
                        "}"
                    )
                    for model in gemini_model_candidates():
                        try:
                            resp = client.models.generate_content(model=model, contents=[prompt, audio_part])
                            parsed = extract_json_object(getattr(resp, "text", "") or "")
                            match_audio = parsed.get("lyrics_match_audio") is True
                            garbled = parsed.get("lyrics_garbled") is True
                            match_hook = parsed.get("matches_song_mood_and_hook") is True
                            conf = float(parsed.get("match_confidence") if parsed.get("match_confidence") is not None else 0.0)
                            excerpt = str(parsed.get("heard_lyrics_excerpt") or "").strip()
                            reason = str(parsed.get("mismatch_reason") or "").strip()
                            ok = match_audio and (not garbled) and match_hook and conf >= 0.6
                            if not ok and not reason:
                                parts = []
                                if not match_audio:
                                    parts.append("on-screen lyrics do not match rendered audio")
                                if garbled:
                                    parts.append("on-screen lyrics appear garbled/nonsensical")
                                if not match_hook:
                                    parts.append("lyrics mismatch song hook/mood")
                                if conf < 0.6:
                                    parts.append(f"low verification confidence ({conf:.2f})")
                                reason = "; ".join(parts)
                            result.update(
                                {
                                    "checked": True,
                                    "verified": ok,
                                    "failed": not ok,
                                    "garbled": garbled,
                                    "matches_audio": match_audio,
                                    "matches_mood_and_hook": match_hook,
                                    "detected_audio_language": str(parsed.get("detected_audio_language") or detected_lang),
                                    "heard_lyrics_excerpt": excerpt[:220],
                                    "match_confidence": round(clamp(conf, 0.0, 1.0), 2),
                                    "reason": reason,
                                    "source": f"gemini_audio_verify:{model}",
                                }
                            )
                            return result
                        except Exception as exc:  # noqa: BLE001
                            print(f"[critic] Audio lyric verification model '{model}' failed: {exc}")
                except Exception as exc:  # noqa: BLE001
                    print(f"[critic] Gemini audio lyric verification skipped: {exc}")

        # 2. Offline fallback using Whisper transcript when both sides are predominantly Latin/ASCII.
        if transcript:
            tx_non_ascii = sum(1 for ch in transcript if ord(ch) > 127) / max(1, len(transcript))
            os_non_ascii = sum(1 for ch in on_screen_text if ord(ch) > 127) / max(1, len(on_screen_text))
            if (tx_non_ascii < 0.15) == (os_non_ascii < 0.15):
                overlap = _ascii_token_overlap(transcript, on_screen_text)
                ok = overlap >= 0.35
                result.update(
                    {
                        "checked": True,
                        "verified": ok,
                        "failed": not ok,
                        "matches_audio": ok,
                        "matches_mood_and_hook": ok,
                        "match_confidence": overlap,
                        "reason": "" if ok else f"Rendered audio transcript mismatch (overlap={overlap:.2f}, transcript='{transcript[:140]}').",
                        "source": "whisper_transcript_overlap",
                    }
                )
                return result
            result.update(
                {
                    "checked": False,
                    "verified": False,
                    "failed": False,
                    "reason": f"Cross-script verification requires Gemini audio (transcript lang={detected_lang}, on-screen script differs).",
                    "source": "whisper_cross_script_unverified",
                }
            )
            return result

        result.update(
            {
                "checked": False,
                "verified": False,
                "failed": False,
                "reason": f"Audio lyric verification unavailable ({whisper_err or 'empty transcript and no Gemini audio verdict'}).",
                "source": "audio_verify_unavailable",
            }
        )
        return result
    finally:
        wav_path.unlink(missing_ok=True)


MAX_GEMINI_VIDEO_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_VIDEO_POLL_TIMEOUT_SEC = 90
REF_VIDEO_SLICE_MAX_SEC = 20.0
DENSE_FALLBACK_KEYFRAME_COUNT = 10


def _estimate_video_cut_count(video_path: Path, duration_sec: float) -> tuple[int, float]:
    """Estimate scene cuts and average shot duration via FFmpeg scene score."""
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists() or duration_sec <= 0.5:
        return 0, round(max(0.0, duration_sec), 2)
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostats",
                "-i",
                str(video_path),
                "-vf",
                "select='gt(scene,0.25)',showinfo",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
        )
        pts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr or "")]
        cuts: list[float] = []
        for t in pts:
            if not cuts or (t - cuts[-1]) >= 0.4:
                cuts.append(t)
        shot_count = max(1, len(cuts) + 1)
        return len(cuts), round(duration_sec / shot_count, 2)
    except Exception:  # noqa: BLE001
        return 0, round(max(0.0, duration_sec), 2)


def _prepare_reference_video_slice(
    reference_videos: list[str] | None,
    out_dir: Path,
    max_sec: float = REF_VIDEO_SLICE_MAX_SEC,
    max_bytes: int = MAX_GEMINI_VIDEO_UPLOAD_BYTES,
    dest_name: str = "ref_slice_20s.mp4",
) -> tuple[Path | None, float, str]:
    """Trim and transcode a reference/trending clip to a compact <=20s MP4 slice for File API upload."""
    import shutil
    import subprocess

    candidates = [Path(p) for p in (reference_videos or []) if p and Path(p).exists() and Path(p).stat().st_size > 20_000]
    if not candidates:
        return None, 0.0, "no real reference MP4 path available"

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None, 0.0, "ffmpeg not found for trimming reference slice"

    src = candidates[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / dest_name
    dest.unlink(missing_ok=True)
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-i",
                str(src),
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
                str(dest),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 20_000:
            dest.unlink(missing_ok=True)
            err = (proc.stderr or "").strip()[:180]
            return None, 0.0, f"ffmpeg trim failed for {src.name}: {err or 'empty output'}"
        if dest.stat().st_size > max_bytes:
            sz_mb = dest.stat().st_size / (1024 * 1024)
            dest.unlink(missing_ok=True)
            return None, 0.0, f"trimmed video slice exceeds size limit ({sz_mb:.1f} MB > {max_bytes / (1024 * 1024):.1f} MB)"
        return dest, max_sec, ""
    except Exception as exc:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        return None, 0.0, f"video slice error ({type(exc).__name__}: {exc})"


def _delete_gemini_file_safely(client: Any, uploaded: Any) -> None:
    if client is None or uploaded is None:
        return
    try:
        client.files.delete(name=uploaded.name)
    except Exception:  # noqa: BLE001
        pass


def _build_viral_retention_prompt(
    *,
    mode_header: str,
    track_info: dict | None,
    trending_meta: dict,
    actual_dur: float,
    motion_delta: float,
    cut_count: int,
    avg_shot_sec: float,
    lyric_texts: list[str],
    audio_lyric_check: dict,
    target_score: float,
    viral_blueprint: dict | None = None,
) -> str:
    tinfo = track_info or {}
    bp_block = ""
    if isinstance(viral_blueprint, dict) and viral_blueprint:
        pal_raw = viral_blueprint.get("dominant_palette")
        raw_colors = pal_raw.get("hex_colors") if isinstance(pal_raw, dict) else (pal_raw if isinstance(pal_raw, list) else [])
        pal_hex = [
            str(c.get("hex") if isinstance(c, dict) else c).strip()
            for c in (raw_colors or [])
            if c and str(c.get("hex") if isinstance(c, dict) else c).strip()
        ][:5]
        mc_mean = float(viral_blueprint.get("avg_motion_energy") or 0.0)
        if mc_mean <= 0.0:
            nums = [float(x) for x in (viral_blueprint.get("motion_energy_curve") or []) if isinstance(x, (int, float))]
            mc_mean = round(sum(nums) / len(nums), 4) if nums else 0.0
        bp_block = (
            "Measured 7-aspect trending `viral_blueprint.json` benchmark: "
            f"duration={viral_blueprint.get('duration_sec')}s, "
            f"cuts_per_min={viral_blueprint.get('cuts_per_min')}, "
            f"avg_shot_duration_sec={viral_blueprint.get('avg_shot_duration_sec')}s, "
            f"dominant_palette={pal_hex}, "
            f"text_zone_ratio={viral_blueprint.get('text_zone_ratio')}, "
            f"motion_energy_mean={round(mc_mean, 4)}, "
            f"transitions={list(viral_blueprint.get('transition_types') or [])[:6]}, "
            f"sfx_peaks={len(viral_blueprint.get('sfx_timestamps') or [])}\n"
        )
    return (
        "You are a ruthless short-form Viral Retention & Reels Growth Critic for @lyrisongs.\n"
        f"{mode_header}\n\n"
        "BENCHMARK PURPOSE: Score ONLY Viral/Retention Parity against the trending Reel — DO NOT grade Google Drive collage style here.\n"
        f"Trending Reel metadata: url={trending_meta.get('url', 'unknown')}, likes={trending_meta.get('likes')}, views={trending_meta.get('views')}\n"
        f"{bp_block}"
        f"Our Track: '{tinfo.get('title', 'unknown')}' by {tinfo.get('artist', 'unknown')} ({tinfo.get('language', 'unknown')}, energy={tinfo.get('energy_level', 'mid')})\n"
        f"Planned retention duration: target_total={tinfo.get('target_total_duration_sec', actual_dur)}s "
        f"(extended={tinfo.get('payoff_requires_extension', False)}, rationale='{tinfo.get('duration_rationale', '')}')\n"
        f"Measured rendered specs: duration={actual_dur:.2f}s, motion_delta={motion_delta}, scene_cuts={cut_count}, avg_shot_sec={avg_shot_sec:.2f}s\n"
        f"On-screen lyrics: {lyric_texts}\n"
        f"Audio-to-Lyric QA: verified={audio_lyric_check.get('verified')}, failed={audio_lyric_check.get('failed')}, note='{audio_lyric_check.get('reason', '')}'\n\n"
        "Score EACH retention dimension ruthlessly from 0.0 to 10.0:\n"
        "1. `first_2s_hook_strength`: Does frame 0–2s stop the scroll immediately like the trending Reel?\n"
        "2. `cut_and_lyric_pacing`: Do cuts and lyric phrase turnovers match viral short-form tempo (no sluggish holds or cramped flashes)?\n"
        "3. `beat_sync_and_audio_mix`: Do visual emphasis and active words lock cleanly to beats with clear, balanced vocals?\n"
        "4. `replay_loopability`: Does the ending loop/resolve cleanly enough to drive rewatches (not abruptly stalling)?\n"
        "5. `optimal_trending_duration`: Is total duration squarely in the high-retention 7–15s sweet spot (or genuinely justified if extended for lyric payoff)?\n"
        f"Set `matches_viral_benchmark: true` ONLY if our Reel genuinely rivals the trending Reel on retention (avg >= {target_score}/10).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "matches_viral_benchmark": false,\n'
        '  "viral_parity_notes": "direct comparison of first-2s hook, pacing, beat sync, loopability, and duration vs trending Reel",\n'
        '  "dimension_scores": {\n'
        '    "first_2s_hook_strength": 6.8,\n'
        '    "cut_and_lyric_pacing": 6.5,\n'
        '    "beat_sync_and_audio_mix": 7.0,\n'
        '    "replay_loopability": 6.4,\n'
        '    "optimal_trending_duration": 8.0\n'
        "  },\n"
        '  "issues": [],\n'
        '  "code_edit_instructions": "concrete pacing/hook/loop/sync improvements needed"\n'
        "}"
    )


def _evaluate_viral_retention_parity(
    *,
    trending_video_path: Path | str | None,
    trending_video_meta: dict | None,
    video_path: Path,
    client_video: Any,
    uploaded_reel: Any,
    rendered_fallback_paths: list[Path],
    out_frames_dir: Path,
    gemini_api_key: str,
    track_info: dict | None,
    actual_dur: float,
    motion_delta: float,
    cut_count: int,
    avg_shot_sec: float,
    lyric_texts: list[str],
    audio_lyric_check: dict,
    target_score: float,
    max_upload_bytes: int,
    poll_timeout_sec: int,
    viral_keyframes: list[str] | None = None,
    viral_blueprint: dict | None = None,
) -> dict[str, Any]:
    """Independently score Viral/Retention Parity against a cached/trimmed <=20s trending Reel."""
    from PIL import Image
    from agents.utils import extract_json_object, gemini_model_candidates, make_gemini_client, upload_and_wait_gemini_file

    target_score = max(VIRAL_PARITY_MIN_SCORE, float(target_score))
    t_meta = dict(trending_video_meta or {})
    t_path = Path(trending_video_path) if trending_video_path else None
    base: dict[str, Any] = {
        "checked": False,
        "available": bool(t_path and t_path.exists() and t_path.stat().st_size > 20_000),
        "evaluation_mode": "unavailable",
        "source_url": str(t_meta.get("url") or ""),
        "source_slice_sec": 0.0,
        "score": None,
        "passed": False,
        "matches_viral_benchmark": False,
        "dimension_scores": {},
        "notes": "",
        "issues": [],
        "code_edit_instructions": "",
        "fallback_reason": "",
        "source": "unavailable",
    }
    if not base["available"] or t_path is None:
        base["notes"] = str(
            t_meta.get("missing_reason")
            or "No cached/trimmed trending Reel slice available yet (run daily viral_scout or add a <=20s .mp4 to assets/trending_ref/)."
        )
        return base
    if not gemini_api_key:
        base["notes"] = "GEMINI_API_KEY unset; viral/retention parity comparison skipped."
        return base

    parsed: dict[str, Any] | None = None
    eval_mode = "unavailable"
    eval_source = "unavailable"
    slice_sec_used = 0.0
    fallback_reason = ""
    trending_slice_path: Path | None = None
    uploaded_trending = None

    # 1. Preferred: File API video-to-video (reusing uploaded_reel when already active).
    if client_video is not None and uploaded_reel is not None:
        trending_slice_path, t_slice_sec, t_slice_err = _prepare_reference_video_slice(
            [str(t_path)],
            out_frames_dir,
            max_sec=REF_VIDEO_SLICE_MAX_SEC,
            max_bytes=max_upload_bytes,
            dest_name="trending_slice_20s.mp4",
        )
        if t_slice_err or trending_slice_path is None:
            fallback_reason = f"trending_slice_unavailable: {t_slice_err}"
        else:
            try:
                slice_sec_used = t_slice_sec
                print(
                    f"[critic] Uploading trending Reel slice to Gemini File API "
                    f"({trending_slice_path.name} {trending_slice_path.stat().st_size / (1024 * 1024):.2f}MB)..."
                )
                uploaded_trending = upload_and_wait_gemini_file(
                    client_video, trending_slice_path, poll_timeout_sec=poll_timeout_sec
                )
                prompt = _build_viral_retention_prompt(
                    mode_header=(
                        f"Watch BOTH videos end-to-end:\n"
                        f"- TRENDING VIRAL REEL SLICE (<= {t_slice_sec:.0f}s benchmark found by viral_scout)\n"
                        "- FULL RENDERED REEL (our output MP4 with audio)."
                    ),
                    track_info=track_info,
                    trending_meta=t_meta,
                    actual_dur=actual_dur,
                    motion_delta=motion_delta,
                    cut_count=cut_count,
                    avg_shot_sec=avg_shot_sec,
                    lyric_texts=lyric_texts,
                    audio_lyric_check=audio_lyric_check,
                    target_score=target_score,
                    viral_blueprint=viral_blueprint,
                )
                contents: list[Any] = [
                    prompt,
                    f"TRENDING VIRAL REEL SLICE (<= {t_slice_sec:.0f}s retention benchmark):",
                    uploaded_trending,
                    "FULL RENDERED REEL (our complete output video with audio):",
                    uploaded_reel,
                ]
                last_err: Exception | None = None
                for model in gemini_model_candidates():
                    try:
                        resp = client_video.models.generate_content(model=model, contents=contents)
                        parsed = extract_json_object(getattr(resp, "text", "") or "")
                        eval_mode = "video_file_api"
                        eval_source = f"gemini_video_retention:{model}"
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        print(f"[critic] Viral retention video model '{model}' failed: {exc}")
                if parsed is None and last_err is not None:
                    fallback_reason = f"{_is_retryable_or_fallback_upload_error(last_err)}: {last_err}"
            except Exception as exc:  # noqa: BLE001
                fallback_reason = f"{_is_retryable_or_fallback_upload_error(exc)}: {exc}"
                print(f"[critic] Trending clip File API failed ({fallback_reason}); falling back to keyframes.")
            finally:
                _delete_gemini_file_safely(client_video, uploaded_trending)
                if trending_slice_path is not None:
                    trending_slice_path.unlink(missing_ok=True)
    else:
        fallback_reason = "no_active_reel_upload"

    # 2. Fallback: Trending keyframes (hook/mid/loop) vs rendered keyframes + motion/cut/duration metrics.
    if parsed is None:
        t_dur = min(REF_VIDEO_SLICE_MAX_SEC, max(actual_dur, 12.0))
        cached_kfs = [Path(p) for p in (viral_keyframes or t_meta.get("viral_keyframes") or []) if p and Path(p).exists()][:4]
        t_kfs = cached_kfs or extract_rendered_keyframes(t_path, out_frames_dir / "trending_kfs", t_dur, count=3)
        r_kfs = [Path(p) for p in rendered_fallback_paths if Path(p).exists()][:10]
        if t_kfs and r_kfs:
            try:
                client_kf = make_gemini_client(gemini_api_key)
                t_imgs = [Image.open(p).convert("RGB") for p in t_kfs]
                r_imgs = [Image.open(p).convert("RGB") for p in r_kfs]
                prompt = _build_viral_retention_prompt(
                    mode_header=(
                        f"Compare {len(t_imgs)} TRENDING REEL KEYFRAMES (hook/mid/loop) against "
                        f"{len(r_imgs)} RENDERED KEYFRAMES across start/middle/end "
                        f"(motion_delta={motion_delta}, scene_cuts={cut_count}, avg_shot_sec={avg_shot_sec:.2f}s)."
                        + (f"\n(Trending File API fallback reason: {fallback_reason})" if fallback_reason else "")
                    ),
                    track_info=track_info,
                    trending_meta=t_meta,
                    actual_dur=actual_dur,
                    motion_delta=motion_delta,
                    cut_count=cut_count,
                    avg_shot_sec=avg_shot_sec,
                    lyric_texts=lyric_texts,
                    audio_lyric_check=audio_lyric_check,
                    target_score=target_score,
                    viral_blueprint=viral_blueprint,
                )
                contents = [prompt]
                for i, img in enumerate(t_imgs, start=1):
                    contents.append(f"TRENDING REEL KEYFRAME {i}/{len(t_imgs)} (viral/retention benchmark):")
                    contents.append(img)
                for i, img in enumerate(r_imgs, start=1):
                    contents.append(f"RENDERED KEYFRAME {i}/{len(r_imgs)} (our generated Reel):")
                    contents.append(img)
                for model in gemini_model_candidates():
                    try:
                        resp = client_kf.models.generate_content(model=model, contents=contents)
                        parsed = extract_json_object(getattr(resp, "text", "") or "")
                        eval_mode = "dense_keyframes_fallback"
                        eval_source = f"gemini_vision_retention:{model}"
                        break
                    except Exception as exc:  # noqa: BLE001
                        print(f"[critic] Viral retention keyframe model '{model}' failed: {exc}")
            except Exception as exc:  # noqa: BLE001
                print(f"[critic] Viral retention keyframe fallback skipped: {exc}")

    if parsed is None:
        base["fallback_reason"] = fallback_reason or "retention_eval_failed"
        base["notes"] = f"Viral/retention comparison could not complete ({base['fallback_reason']})."
        return base

    expected_keys = (
        "first_2s_hook_strength",
        "cut_and_lyric_pacing",
        "beat_sync_and_audio_mix",
        "replay_loopability",
        "optimal_trending_duration",
    )
    raw_dims = parsed.get("dimension_scores") or {}
    vdims: dict[str, float] = {}
    for k in expected_keys:
        if k in raw_dims:
            vdims[k] = round(clamp(float(raw_dims[k]), 0.0, 10.0), 1)
    v_score = round(sum(vdims.values()) / len(vdims), 1) if vdims else 0.0
    if audio_lyric_check.get("failed"):
        v_score = min(v_score, float(audio_lyric_check.get("score_cap") or 7.0))
    matches = (parsed.get("matches_viral_benchmark") is True) and (not audio_lyric_check.get("failed"))
    effective_viral_target = max(VIRAL_PARITY_MIN_SCORE, float(target_score))
    passed = matches and v_score >= effective_viral_target
    return {
        "checked": True,
        "available": True,
        "evaluation_mode": eval_mode,
        "source_url": str(t_meta.get("url") or ""),
        "source_slice_sec": slice_sec_used if eval_mode == "video_file_api" else 0.0,
        "score": v_score,
        "target_score": effective_viral_target,
        "passed": passed,
        "matches_viral_benchmark": matches,
        "dimension_scores": vdims,
        "notes": str(parsed.get("viral_parity_notes") or "").strip(),
        "issues": [str(x) for x in (parsed.get("issues") or []) if x],
        "code_edit_instructions": str(parsed.get("code_edit_instructions") or "").strip(),
        "fallback_reason": fallback_reason,
        "source": eval_source,
    }


def _is_retryable_or_fallback_upload_error(exc: Exception) -> str:
    low = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timed out" in low or "timeout" in low:
        return "timeout"
    if any(k in low for k in ("429", "resource_exhausted", "rate limit", "quota", "too many requests")):
        return "rate_limit"
    if any(k in low for k in ("too large", "payload", "size limit", "413")):
        return "size_limit"
    return "upload_error"


def _build_rubric_prompt(
    *,
    mode_header: str,
    master_playbook: dict,
    track_info: dict | None,
    lyrics_meta: dict,
    lyric_texts: list[str],
    audio_lyric_check: dict,
    aspect_mode: str,
    actual_dur: float,
    motion_delta: float,
    cut_count: int,
    avg_shot_sec: float,
    lb_detected: bool,
    hard_failures: list[str],
    target_score: float,
) -> str:
    return (
        "You are a ruthless senior Creative Director & Blind Parity Video Critic for @lyrisongs.\n"
        f"{mode_header}\n\n"
        "Ignore phone status bars or Instagram UI chrome on reference screen recordings.\n"
        f"Synthesized master_playbook traits (reference only): {master_playbook.get('synthesized_traits')}\n"
        f"Track: {(track_info or {}).get('title', 'unknown')} — {(track_info or {}).get('artist', 'unknown')} ({(track_info or {}).get('language', 'unknown')})\n"
        f"On-screen lyrics (from {lyrics_meta.get('source', 'unknown')}): {lyric_texts}\n"
        f"Audio-to-Lyric QA result: verified={audio_lyric_check.get('verified')}, failed={audio_lyric_check.get('failed')}, "
        f"reason='{audio_lyric_check.get('reason', '')}'\n"
        f"Measured specs: aspect_mode={aspect_mode}, duration={actual_dur:.2f}s, "
        f"frame_motion_delta={motion_delta}, scene_cuts={cut_count}, avg_shot_sec={avg_shot_sec:.2f}s, "
        f"letterbox_detected={lb_detected}\n"
        f"Deterministic hard failures so far: {hard_failures}\n\n"
        "CRITICAL VIDEO PARITY & HARD-FAIL RULES "
        f"(approval requires overall score >= {target_score}/10, style parity >= {STYLE_PARITY_MIN_SCORE}/10, "
        f"viral/retention parity >= {VIRAL_PARITY_MIN_SCORE}/10 when evaluated, AND indistinguishable_from_reference == true AND zero blocking failures):\n"
        "1. OVERALL VIDEO STYLE PARITY: Compare our RENDERED Reel directly against the REFERENCE for:\n"
        "   - actual motion fluidity, transitions, and cut pacing (smooth beat-synced energy vs static slides)\n"
        "   - kinetic typography timing and active-word highlight rhythm\n"
        "   - beat/lyric sync and audio mix (vocal clarity, music balance, clean fades — zero garbled Punjabi/Hindi/English lyrics)\n"
        "   - collage/art layering (multi-plane cutouts, illustrated/editorial elements, framed compositions — NOT raw plain backgrounds)\n"
        "   - textured overlays (paper grain, halftone, film burns, dust, tactile analog overlays)\n"
        "   - editorial mixed-font script+serif typography (intentional hierarchy combining script/italic accent words + serif/sans display — NOT plain centered subtitle captions)\n"
        "   - visual depth (foreground/midground/background separation, atmospheric lighting, shadows)\n"
        "   - final white fade-out outro polish (ensure NO persistent bottom @lyrisongs watermark bleeds through the white outro card).\n"
        "2. HARD FAIL — FLAT STOCK B-ROLL: If our render looks like generic stock B-roll/plain AI scenery with centered static subtitle-style text "
        "instead of layered editorial/collage motion graphics like the reference, set `looks_like_flat_stock_broll: true`, "
        "`indistinguishable_from_reference: false`, and score `editorial_collage_layering` <= 5.5.\n"
        "3. HARD FAIL — STATIC SUBTITLES: If our typography looks like flat centered subtitle text rather than expressive mixed-font editorial typography, "
        "set `flat_static_subtitles: true`, `indistinguishable_from_reference: false`, and score `mixed_font_typography_and_depth` <= 5.8.\n"
        "4. ZERO TOLERANCE for letterboxing/black bars, clipped/overlapping text, or garbled/repeated/mismatched Hindi/Punjabi/English lyrics.\n"
        "5. Do NOT inflate scores! If a viewer could immediately tell ours is a lower-craft automated render vs the reference, "
        "score honestly (typically 5–7.5 for flat stock B-roll) and set `indistinguishable_from_reference: false`.\n"
        "- Suggest concrete safe JSON keys in `config_patch` (allowed keys ONLY: aspect_ratio_mode, cross_dissolve_sec, grain_strength, vignette_strength, glow_intensity, light_leak_opacity, scrim_opacity, font_size_scale, word_gap_em, active_word_scale, ken_burns_zoom, particle_count, outro_duration_sec, phrase_max_words, hook_micro_duration_sec).\n"
        "- Allowed `target_files` ONLY: agents/lyric_sync.py, agents/renderer.py, agents/creative_director.py, agents/hook_specialist.py, agents/metaphor_analyst.py, remotion/src/LyricReel.tsx, remotion/src/Root.tsx, remotion/src/types.ts.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "score": 6.2,\n'
        '  "indistinguishable_from_reference": false,\n'
        '  "looks_like_flat_stock_broll": true,\n'
        '  "flat_static_subtitles": true,\n'
        '  "has_editorial_collage_layering": false,\n'
        '  "has_mixed_font_script_serif": false,\n'
        '  "outro_watermark_clean": true,\n'
        '  "blind_parity_notes": "direct comparison of REFERENCE vs RENDERED motion, transitions, typography timing, beat/lyric sync, audio mix, and vibe",\n'
        '  "dimension_scores": {\n'
        '    "framing_full_9_16": 9.0,\n'
        '    "lyric_accuracy_clarity": 7.0,\n'
        '    "motion_pacing_energy": 6.5,\n'
        '    "editorial_collage_layering": 4.5,\n'
        '    "mixed_font_typography_and_depth": 5.0,\n'
        '    "active_word_highlight_timing": 6.5,\n'
        '    "color_grading_and_outro_polish": 7.0\n'
        "  },\n"
        '  "clipped_or_overlapping_text": false,\n'
        '  "letterbox_visible": false,\n'
        '  "garbled_or_repeated_lyrics": false,\n'
        '  "penalties": [],\n'
        '  "issues": [],\n'
        '  "summary": "2-sentence brutally honest overall critique",\n'
        '  "config_patch": {},\n'
        '  "needs_code_edit": true,\n'
        '  "target_files": ["remotion/src/LyricReel.tsx"],\n'
        f'  "code_edit_instructions": "exact layering/typography/motion/sync changes needed to reach >= {target_score}/10 true visual parity"\n'
        "}"
    )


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
    target_score: float = VISION_TARGET_SCORE,
    track_info: dict | None = None,
    reference_videos: list[str] | None = None,
    trending_video_path: Path | str | None = None,
    trending_video_meta: dict | None = None,
    style_target_score: float = STYLE_PARITY_MIN_SCORE,
    viral_target_score: float = VIRAL_PARITY_MIN_SCORE,
    drive_blueprint: dict | None = None,
    viral_blueprint: dict | None = None,
    viral_keyframes: list[str] | None = None,
) -> dict:
    """Real multimodal Video & Vision Critic evaluating overall video via Gemini File API (with dense 8-12 keyframe fallback)."""
    # Lock thresholds so callers can never relax them below the configured floor.
    target_score = max(VISION_TARGET_SCORE, float(target_score))
    style_target_score = max(STYLE_PARITY_MIN_SCORE, float(style_target_score))
    viral_target_score = max(VIRAL_PARITY_MIN_SCORE, float(viral_target_score))
    import os
    from PIL import Image
    import reference_blueprint
    from agents.utils import (
        extract_json_object,
        gemini_model_candidates,
        has_mojibake,
        load_json,
        make_gemini_client,
        normalize_key,
        read_utf8_text,
        upload_and_wait_gemini_file,
    )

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
    cut_count, avg_shot_sec = _estimate_video_cut_count(video_path, actual_dur)

    hard_failures: list[str] = []
    penalties: list[str] = []
    issues: list[str] = []
    config_patch: dict = {}
    needs_code_edit = False
    target_files: list[str] = []
    code_edit_instructions = ""
    score_caps: list[float] = []

    # 0. Programmatic Side-by-Side Reference Blueprint Diff Gate (runs BEFORE Vision Critic)
    active_drive_bp = drive_blueprint
    active_viral_bp = viral_blueprint
    if active_drive_bp is None and reference_videos:
        for ref_p in reference_videos:
            cand_p = Path(ref_p)
            if cand_p.exists() and cand_p.stat().st_size > 20_000:
                try:
                    extracted = reference_blueprint.extract_blueprint(
                        cand_p,
                        out_json=out_frames_dir / "drive_blueprint.json",
                        role="drive",
                    )
                    if int(extracted.get("frames_sampled") or 0) > 0:
                        active_drive_bp = extracted
                        break
                except Exception as exc:  # noqa: BLE001
                    print(f"[critic] Drive blueprint extraction skipped ({exc}).")
    if active_viral_bp is None and trending_video_path:
        t_cand = Path(trending_video_path)
        if t_cand.exists() and t_cand.stat().st_size > 20_000:
            try:
                extracted = reference_blueprint.extract_blueprint(
                    t_cand,
                    out_json=out_frames_dir / "viral_blueprint.json",
                    role="viral",
                )
                if int(extracted.get("frames_sampled") or 0) > 0:
                    active_viral_bp = extracted
            except Exception as exc:  # noqa: BLE001
                print(f"[critic] Viral blueprint extraction skipped ({exc}).")

    if active_drive_bp is not None or active_viral_bp is not None:
        blueprint_diff = reference_blueprint.evaluate_blueprint_diff_gate(
            video_path,
            active_drive_bp,
            active_viral_bp,
            out_dir=out_frames_dir,
        )
    else:
        bp_warnings = []
        if not active_viral_bp:
            bp_warnings.append("viral_blueprint.json missing — viral parity cannot pass silently (cache empty/missing).")
        blueprint_diff = {
            "checked": False,
            "gate_passed": False,
            "structural_failed": False,
            "block_blind_parity": False,
            "score_cap": None,
            "drive_available": False,
            "viral_available": False,
            "drive_diff": {"label": "drive", "available": False, "passed": False, "metrics": {}, "failures": [], "structural_similarity": 0.0},
            "viral_diff": {"label": "viral", "available": False, "passed": False, "metrics": {}, "failures": [], "structural_similarity": 0.0},
            "failures": [],
            "warnings": bp_warnings,
        }

    drive_bp_diff = blueprint_diff.get("drive_diff") or {}
    viral_bp_diff = blueprint_diff.get("viral_diff") or {}
    if blueprint_diff.get("structural_failed"):
        if drive_bp_diff.get("available") and not drive_bp_diff.get("passed"):
            penalties.append("BLUEPRINT_DRIVE_DIFF_FAILED")
        if viral_bp_diff.get("available") and not viral_bp_diff.get("passed"):
            penalties.append("BLUEPRINT_VIRAL_DIFF_FAILED")
        for bf in (blueprint_diff.get("failures") or []):
            hard_failures.append(f"Blueprint Diff FAILED: {bf}")
            issues.append(f"Blueprint Diff FAILED: {bf}")
        if blueprint_diff.get("score_cap") is not None:
            score_caps.append(float(blueprint_diff["score_cap"]))
        needs_code_edit = True
        for tf in ("remotion/src/LyricReel.tsx", "agents/renderer.py"):
            if tf not in target_files:
                target_files.append(tf)
        code_edit_instructions += (
            " Fix structural blueprint mismatch (cut_timestamps/cuts_per_min, avg_shot_duration_sec, "
            "motion_energy_curve, dominant palette luminance/contrast, or text_zone_ratio) in renderer/Remotion — "
            "do NOT rely on cosmetic grain_strength, vignette_strength, or ken_burns_zoom tweaks."
        )
    elif blueprint_diff.get("checked") and blueprint_diff.get("score_cap") is not None:
        score_caps.append(float(blueprint_diff["score_cap"]))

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
        score_caps.append(7.0)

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
        score_caps.append(7.0)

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
    if len(scenes) < 2 or (cross_sec <= 0.0 and len(scenes) < 6):
        hard_failures.append(f"Missing smooth transitions/hard cuts ({cross_sec}s across {len(scenes)} scene(s)).")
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

    # 1b. Rendered Audio-to-On-Screen Lyric Verification (blocks score > 7.0 & publishing on mismatch/garble)
    audio_lyric_check = verify_rendered_audio_lyrics(
        video_path=video_path,
        phrases=phrases,
        track_info=track_info,
        lyrics_meta=lyrics_meta,
        out_dir=out_frames_dir,
        gemini_api_key=gemini_api_key,
    )
    if audio_lyric_check.get("failed"):
        msg = f"Audio-to-Lyric Verification FAILED ({audio_lyric_check.get('source')}): {audio_lyric_check.get('reason')}"
        hard_failures.append(msg)
        penalties.append("LYRIC_AUDIO_MISMATCH_CAP (<=7.0)")
        issues.append(msg)
        needs_code_edit = True
        if "agents/lyric_sync.py" not in target_files:
            target_files.append("agents/lyric_sync.py")
        code_edit_instructions += " Fix audio transcription language/romanization so on-screen lyrics match the actual sung/spoken rendered audio without garbled words."
        score_caps.append(float(audio_lyric_check.get("score_cap") or 7.0))

    # Baseline deterministic scores (offline ceiling stays < 9.3 because true parity requires Gemini multimodal review)
    det_dims = {
        "framing_full_9_16": 9.2 if (aspect_mode == "full_9_16" and not lb_detected) else 5.5,
        "lyric_accuracy_clarity": 8.9 if (not dup_pairs and not bad_lyric_tokens and phrases and not audio_lyric_check.get("failed")) else 5.0,
        "motion_pacing_energy": round(clamp(8.9 - static_penalty, 4.0, 9.5), 1),
        "editorial_collage_layering": 6.5,
        "mixed_font_typography_and_depth": 6.8,
        "active_word_highlight_timing": 8.4 if str(lyrics_meta.get("source") or "").startswith("faster-whisper") else 7.4,
        "color_grading_and_outro_polish": 8.6 if float(props.get("outroDurationSec") or 0.0) >= 1.2 else 7.4,
    }
    score = round(sum(det_dims.values()) / len(det_dims), 1)
    indistinguishable_from_reference = False
    blind_parity_checked = False
    video_evaluation_used = False
    image_to_image_used = False
    evaluation_mode = "deterministic_only"
    video_fallback_reason = ""
    ref_slice_sec = 0.0
    flat_broll_flagged = False
    static_subtitles_flagged = False
    has_collage_layering: bool | None = None
    has_mixed_font_typo: bool | None = None
    summary = "Deterministic vision, layering, and audio-lyric checks completed (multimodal parity check not run)."
    source = "deterministic_vision_critic"

    lyric_texts = [str(p.get("text") or "") for p in phrases]
    max_upload_mb = max(5, int(os.getenv("CRITIC_MAX_VIDEO_MB", "25") or 25))
    max_upload_bytes = max_upload_mb * 1024 * 1024
    poll_timeout_sec = max(20, int(os.getenv("CRITIC_VIDEO_TIMEOUT_SEC", str(DEFAULT_VIDEO_POLL_TIMEOUT_SEC)) or DEFAULT_VIDEO_POLL_TIMEOUT_SEC))

    parsed_verdict: dict[str, Any] | None = None
    verdict_source = ""
    selected_ref_paths: list[Path] = []
    selected_render_paths: list[Path] = []
    viral_retention_parity: dict[str, Any] | None = None

    # 2a. Primary: Overall Video Evaluation via Gemini File API (full rendered reel.mp4 + <=20s trimmed reference MP4 slice)
    if gemini_api_key and video_path.exists() and reference_videos:
        ref_slice_path, slice_sec, slice_err = _prepare_reference_video_slice(
            reference_videos,
            out_frames_dir,
            max_sec=REF_VIDEO_SLICE_MAX_SEC,
            max_bytes=max_upload_bytes,
        )
        reel_size = video_path.stat().st_size
        if slice_err or ref_slice_path is None:
            video_fallback_reason = f"reference_slice_unavailable: {slice_err}"
            print(f"[critic] Video File API skipped ({video_fallback_reason}); falling back to denser keyframes + motion metrics.")
        elif reel_size > max_upload_bytes:
            video_fallback_reason = f"size_limit: reel.mp4 is {reel_size / (1024 * 1024):.1f} MB > {max_upload_mb} MB"
            print(f"[critic] Video File API skipped ({video_fallback_reason}); falling back to denser keyframes + motion metrics.")
        else:
            ref_slice_sec = slice_sec
            try:
                client = make_gemini_client(gemini_api_key, api_version="v1beta")
                uploaded_ref = None
                uploaded_reel = None
                try:
                    print(
                        f"[critic] Uploading videos to Gemini File API "
                        f"(ref_slice={ref_slice_path.name} {ref_slice_path.stat().st_size / (1024 * 1024):.2f}MB, "
                        f"reel={video_path.name} {reel_size / (1024 * 1024):.2f}MB, timeout={poll_timeout_sec}s)..."
                    )
                    uploaded_ref = upload_and_wait_gemini_file(client, ref_slice_path, poll_timeout_sec=poll_timeout_sec)
                    uploaded_reel = upload_and_wait_gemini_file(client, video_path, poll_timeout_sec=poll_timeout_sec)

                    video_header = (
                        "Below you are given TWO FULL VIDEOS uploaded via Gemini File API:\n"
                        f"- REFERENCE VIDEO SLICE (<= {slice_sec:.0f}s from our downloaded Google Drive viral benchmark video).\n"
                        "- FULL RENDERED REEL (our complete generated 9:16 MP4 WITH AUDIO).\n"
                        "WATCH BOTH VIDEOS END-TO-END and judge actual motion, transitions, kinetic typography timing, "
                        "beat/lyric sync, audio mix, outro watermark cleanliness, and overall editorial vibe — not just still frames."
                    )
                    prompt = _build_rubric_prompt(
                        mode_header=video_header,
                        master_playbook=master_playbook,
                        track_info=track_info,
                        lyrics_meta=lyrics_meta,
                        lyric_texts=lyric_texts,
                        audio_lyric_check=audio_lyric_check,
                        aspect_mode=aspect_mode,
                        actual_dur=actual_dur,
                        motion_delta=motion_delta,
                        cut_count=cut_count,
                        avg_shot_sec=avg_shot_sec,
                        lb_detected=lb_detected,
                        hard_failures=hard_failures,
                        target_score=target_score,
                    )
                    contents: list[Any] = [
                        prompt,
                        f"REFERENCE VIDEO SLICE (real Google Drive benchmark, <= {slice_sec:.0f}s):",
                        uploaded_ref,
                        "FULL RENDERED REEL (our complete output video with audio — grade ruthlessly):",
                        uploaded_reel,
                    ]
                    last_model_err: Exception | None = None
                    for model in gemini_model_candidates():
                        try:
                            resp = client.models.generate_content(model=model, contents=contents)
                            parsed_verdict = extract_json_object(getattr(resp, "text", "") or "")
                            verdict_source = f"gemini_video:{model}"
                            video_evaluation_used = True
                            evaluation_mode = "video_file_api"
                            break
                        except Exception as exc:  # noqa: BLE001
                            last_model_err = exc
                            print(f"[critic] Video model '{model}' failed: {exc}")
                    if parsed_verdict is None and last_model_err is not None:
                        video_fallback_reason = f"{_is_retryable_or_fallback_upload_error(last_model_err)}: {last_model_err}"

                    # Separate Viral/Retention Parity call reusing uploaded_reel so Style & Viral never overwrite each other.
                    if trending_video_path:
                        viral_retention_parity = _evaluate_viral_retention_parity(
                            trending_video_path=trending_video_path,
                            trending_video_meta=trending_video_meta,
                            video_path=video_path,
                            client_video=client,
                            uploaded_reel=uploaded_reel,
                            rendered_fallback_paths=reel_frames,
                            out_frames_dir=out_frames_dir,
                            gemini_api_key=gemini_api_key,
                            track_info=track_info,
                            actual_dur=actual_dur,
                            motion_delta=motion_delta,
                            cut_count=cut_count,
                            avg_shot_sec=avg_shot_sec,
                            lyric_texts=lyric_texts,
                            audio_lyric_check=audio_lyric_check,
                            target_score=viral_target_score,
                            max_upload_bytes=max_upload_bytes,
                            poll_timeout_sec=poll_timeout_sec,
                            viral_keyframes=viral_keyframes,
                            viral_blueprint=active_viral_bp,
                        )
                except Exception as exc:  # noqa: BLE001
                    video_fallback_reason = f"{_is_retryable_or_fallback_upload_error(exc)}: {exc}"
                    print(f"[critic] Video File API upload/processing failed ({video_fallback_reason}); falling back to denser keyframes + motion metrics.")
                finally:
                    _delete_gemini_file_safely(client, uploaded_ref)
                    _delete_gemini_file_safely(client, uploaded_reel)
            except Exception as exc:  # noqa: BLE001
                video_fallback_reason = f"client_error: {exc}"
                print(f"[critic] Video File API client error ({video_fallback_reason}); falling back to denser keyframes + motion metrics.")
            finally:
                if ref_slice_path is not None:
                    ref_slice_path.unlink(missing_ok=True)
    elif gemini_api_key and not reference_videos:
        video_fallback_reason = "no_reference_video_paths"

    # 2b. Fallback: Denser Keyframe Sample (8–12 frames spanning start/middle/end) + deterministic motion/cut metrics
    if parsed_verdict is None:
        selected_ref_paths = _select_diverse_keyframes(reference_keyframes, max_count=3)
        if video_fallback_reason and video_fallback_reason != "no_reference_video_paths":
            dense_frames = extract_rendered_keyframes(
                video_path,
                out_frames_dir / "dense_fallback",
                actual_dur,
                count=DENSE_FALLBACK_KEYFRAME_COUNT,
            )
            if dense_frames:
                selected_render_paths = dense_frames[:12]
                motion_delta = _measure_frame_motion(selected_render_paths, check_count=len(selected_render_paths))
            else:
                selected_render_paths = _select_interior_rendered_keyframes(reel_frames, max_count=3)
            evaluation_mode = "dense_keyframes_fallback"
        else:
            selected_render_paths = _select_interior_rendered_keyframes(reel_frames, max_count=3)
            evaluation_mode = "image_to_image_keyframes"

        if gemini_api_key and selected_render_paths and not selected_ref_paths:
            msg = "No real Google Drive reference keyframes available on disk for true image-to-image side-by-side comparison."
            hard_failures.append(msg)
            penalties.append("MISSING_REF_KEYFRAMES")
            issues.append(msg)
            score_caps.append(7.5)
        elif gemini_api_key and selected_render_paths and selected_ref_paths:
            try:
                client = make_gemini_client(gemini_api_key)
                rendered_imgs = [Image.open(p).convert("RGB") for p in selected_render_paths]
                ref_imgs = [Image.open(p).convert("RGB") for p in selected_ref_paths]
                image_to_image_used = True
                kf_header = (
                    "Below you are given REAL side-by-side images labeled individually:\n"
                    f"- {len(ref_imgs)} REFERENCE KEYFRAME(S) extracted directly from our downloaded Google Drive viral benchmark videos.\n"
                    f"- {len(rendered_imgs)} RENDERED KEYFRAME(S) extracted across start/middle/end of OUR generated 9:16 Reel "
                    f"(deterministic motion_delta={motion_delta}, scene_cuts={cut_count}, avg_shot_sec={avg_shot_sec:.2f}s)."
                    + (f"\n(Video File API fallback reason: {video_fallback_reason})" if video_fallback_reason and video_fallback_reason != "no_reference_video_paths" else "")
                )
                prompt = _build_rubric_prompt(
                    mode_header=kf_header,
                    master_playbook=master_playbook,
                    track_info=track_info,
                    lyrics_meta=lyrics_meta,
                    lyric_texts=lyric_texts,
                    audio_lyric_check=audio_lyric_check,
                    aspect_mode=aspect_mode,
                    actual_dur=actual_dur,
                    motion_delta=motion_delta,
                    cut_count=cut_count,
                    avg_shot_sec=avg_shot_sec,
                    lb_detected=lb_detected,
                    hard_failures=hard_failures,
                    target_score=target_score,
                )
                contents = [prompt]
                for i, img in enumerate(ref_imgs, start=1):
                    contents.append(f"REFERENCE KEYFRAME {i}/{len(ref_imgs)} (real Google Drive viral benchmark):")
                    contents.append(img)
                for i, img in enumerate(rendered_imgs, start=1):
                    contents.append(f"RENDERED KEYFRAME {i}/{len(rendered_imgs)} (our generated Reel to grade ruthlessly):")
                    contents.append(img)

                for model in gemini_model_candidates():
                    try:
                        resp = client.models.generate_content(model=model, contents=contents)
                        parsed_verdict = extract_json_object(getattr(resp, "text", "") or "")
                        verdict_source = f"gemini_vision:{model}"
                        break
                    except Exception as exc:  # noqa: BLE001
                        print(f"[critic] Vision model '{model}' failed: {exc}")
            except Exception as exc:  # noqa: BLE001
                print(f"[critic] Gemini Vision critic skipped ({exc}); using deterministic checks.")

    # 2c. Ensure separate Viral/Retention Parity runs (keyframe fallback if File API session didn't cover it)
    if viral_retention_parity is None:
        viral_retention_parity = _evaluate_viral_retention_parity(
            trending_video_path=trending_video_path,
            trending_video_meta=trending_video_meta,
            video_path=video_path,
            client_video=None,
            uploaded_reel=None,
            rendered_fallback_paths=selected_render_paths or reel_frames,
            out_frames_dir=out_frames_dir,
            gemini_api_key=gemini_api_key,
            track_info=track_info,
            actual_dur=actual_dur,
            motion_delta=motion_delta,
            cut_count=cut_count,
            avg_shot_sec=avg_shot_sec,
            lyric_texts=lyric_texts,
            audio_lyric_check=audio_lyric_check,
            target_score=viral_target_score,
            max_upload_bytes=max_upload_bytes,
            poll_timeout_sec=poll_timeout_sec,
            viral_keyframes=viral_keyframes,
            viral_blueprint=active_viral_bp,
        )

    # 3. Unified verdict scoring & hard-fail enforcement (applies identically to video mode & dense fallback)
    if parsed_verdict is not None:
        llm_dims = parsed_verdict.get("dimension_scores") or {}
        for k in det_dims:
            if k in llm_dims:
                det_dims[k] = round(clamp(float(llm_dims[k]), 0.0, 10.0), 1)
        score = round(sum(det_dims.values()) / len(det_dims), 1)
        if target_score >= 10.0 and any(v < 10.0 for v in det_dims.values()):
            score = min(score, 9.9)
        blind_parity_checked = True
        indistinguishable_from_reference = parsed_verdict.get("indistinguishable_from_reference") is True

        flat_broll_flagged = parsed_verdict.get("looks_like_flat_stock_broll") is True
        static_subtitles_flagged = parsed_verdict.get("flat_static_subtitles") is True
        has_collage_layering = parsed_verdict.get("has_editorial_collage_layering") is True
        has_mixed_font_typo = parsed_verdict.get("has_mixed_font_script_serif") is True

        if flat_broll_flagged:
            hard_failures.append(
                "Flat stock B-roll hard fail: render lacks layered editorial/collage motion graphics shown in reference."
            )
            penalties.append("FLAT_STOCK_BROLL_PENALTY (-2.5)")
            issues.append("Replace generic stock B-roll scenes with layered editorial/collage compositions and textured depth overlays.")
            score = round(max(0.0, score - 2.5), 1)
            score_caps.append(6.5)
            indistinguishable_from_reference = False
            needs_code_edit = True
            for tf in ("remotion/src/LyricReel.tsx", "agents/creative_director.py"):
                if tf not in target_files:
                    target_files.append(tf)

        if static_subtitles_flagged:
            hard_failures.append(
                "Static subtitle hard fail: typography reads like plain centered subtitles instead of expressive mixed-font script+serif editorial design."
            )
            penalties.append("STATIC_SUBTITLES_PENALTY (-2.0)")
            issues.append("Upgrade typography to layered mixed-font script+serif editorial styling with kinetic staggered entrances.")
            score = round(max(0.0, score - 2.0), 1)
            score_caps.append(6.8)
            indistinguishable_from_reference = False
            needs_code_edit = True
            if "remotion/src/LyricReel.tsx" not in target_files:
                target_files.append("remotion/src/LyricReel.tsx")

        if (not has_collage_layering or not has_mixed_font_typo) and not (flat_broll_flagged or static_subtitles_flagged):
            missing_traits = []
            if not has_collage_layering:
                missing_traits.append("collage/art layering + textured overlays")
            if not has_mixed_font_typo:
                missing_traits.append("editorial mixed-font script+serif typography")
            hard_failures.append(f"Reference style layering gap: missing {', '.join(missing_traits)}.")
            penalties.append("STYLE_LAYERING_GAP_PENALTY (-1.5)")
            score = round(max(0.0, score - 1.5), 1)
            score_caps.append(7.5)
            indistinguishable_from_reference = False
            needs_code_edit = True
            if "remotion/src/LyricReel.tsx" not in target_files:
                target_files.append("remotion/src/LyricReel.tsx")

        if parsed_verdict.get("outro_watermark_clean") is False:
            hard_failures.append("Outro watermark check FAILED: persistent bottom @lyrisongs watermark visible on final white outro card.")
            penalties.append("OUTRO_WATERMARK_PENALTY (-1.5)")
            issues.append("Hide persistent bottom @lyrisongs watermark cleanly before final white fade-out card.")
            indistinguishable_from_reference = False
            needs_code_edit = True
            if "remotion/src/LyricReel.tsx" not in target_files:
                target_files.append("remotion/src/LyricReel.tsx")

        if parsed_verdict.get("clipped_or_overlapping_text") is True:
            hard_failures.append("Vision Critic detected clipped or overlapping typography.")
            penalties.append("TEXT_CLIP_OVERLAP_PENALTY (-2.0)")
            indistinguishable_from_reference = False
        if parsed_verdict.get("letterbox_visible") is True and "letterbox" not in " ".join(hard_failures).lower():
            hard_failures.append("Vision Critic detected visible letterboxing/black bars.")
            penalties.append("LETTERBOX_VISIBLE_PENALTY (-2.5)")
            config_patch["aspect_ratio_mode"] = "full_9_16"
            indistinguishable_from_reference = False
        if parsed_verdict.get("garbled_or_repeated_lyrics") is True:
            hard_failures.append("Vision Critic flagged garbled/repeated/hallucinated lyrics.")
            penalties.append("GARBLED_LYRICS_PENALTY (-2.0)")
            score_caps.append(7.0)
            indistinguishable_from_reference = False

        penalties.extend(str(x) for x in (parsed_verdict.get("penalties") or []) if x)
        issues.extend(str(x) for x in (parsed_verdict.get("issues") or []) if x)
        llm_patch = sanitize_config_patch(parsed_verdict.get("config_patch"))
        config_patch = {**llm_patch, **config_patch}
        if parsed_verdict.get("needs_code_edit") is True:
            needs_code_edit = True
        for tf in (parsed_verdict.get("target_files") or []):
            if tf not in target_files:
                target_files.append(str(tf))
        code_edit_instructions = " ".join(
            x for x in (code_edit_instructions, str(parsed_verdict.get("code_edit_instructions") or "")) if x.strip()
        ).strip()

        parity_notes = str(parsed_verdict.get("blind_parity_notes") or "").strip()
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
                    "Replace plain backgrounds/subtitles with layered collage/editorial art direction, textured overlays, "
                    "mixed-font script+serif typography, depth, and kinetic motion matching the reference."
                )

        summary = str(parsed_verdict.get("summary") or summary).strip()
        source = verdict_source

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
        msg = "Blind Parity Check did not run (Gemini Vision or real reference media unavailable)."
        hard_failures.append(msg)
        penalties.append("BLIND_PARITY_UNAVAILABLE")
        issues.append(msg)

    # Keep Style Parity (vs. Drive reference) and Viral/Retention Parity (vs. trending Reel) strictly separate
    # so neither score overwrites the other.
    style_dims = {
        "framing_full_9_16": det_dims["framing_full_9_16"],
        "editorial_collage_layering": det_dims["editorial_collage_layering"],
        "mixed_font_typography_and_depth": det_dims["mixed_font_typography_and_depth"],
        "color_grading_and_outro_polish": det_dims["color_grading_and_outro_polish"],
    }
    style_parity_score = score
    style_caps: list[float] = []
    if flat_broll_flagged:
        style_caps.append(6.5)
    if static_subtitles_flagged:
        style_caps.append(6.8)
    if (has_collage_layering is False or has_mixed_font_typo is False) and not (flat_broll_flagged or static_subtitles_flagged):
        style_caps.append(7.5)
    if drive_bp_diff.get("available") and not drive_bp_diff.get("passed"):
        style_caps.append(float(drive_bp_diff.get("score_cap") or 6.2))
    if not selected_ref_paths and not video_evaluation_used and gemini_api_key:
        style_caps.append(7.5)
    if style_caps:
        style_parity_score = min(style_parity_score, min(style_caps))

    if blueprint_diff.get("structural_failed"):
        # Strip cosmetic CSS knobs so grain/vignette/ken_burns tweaks cannot fake parity.
        for cosmetic_key in COSMETIC_ONLY_CONFIG_KEYS:
            config_patch.pop(cosmetic_key, None)
        indistinguishable_from_reference = False
    elif blueprint_diff.get("checked") and blueprint_diff.get("block_blind_parity"):
        indistinguishable_from_reference = False

    drive_bp_failed = bool(drive_bp_diff.get("available") and not drive_bp_diff.get("passed"))
    viral_bp_failed = bool(viral_bp_diff.get("available") and not viral_bp_diff.get("passed"))

    reference_parity_used = video_evaluation_used or image_to_image_used
    style_parity_passed = (
        (ref_videos_synthesized >= 1)
        and reference_parity_used
        and blind_parity_checked
        and (not flat_broll_flagged)
        and (not static_subtitles_flagged)
        and (not drive_bp_failed)
        and (has_collage_layering is not False)
        and (has_mixed_font_typo is not False)
        and (style_parity_score >= style_target_score)
        and (indistinguishable_from_reference is True)
    )
    if blind_parity_checked and style_parity_score < style_target_score:
        s_msg = (
            f"Style Parity FAILED: style_score={style_parity_score}/10 < {style_target_score}/10 "
            "(viral/retention score cannot rescue style)."
        )
        hard_failures.append(s_msg)
        penalties.append("STYLE_PARITY_FAILED")
        issues.append(s_msg)
        indistinguishable_from_reference = False
    style_parity = {
        "checked": bool(blind_parity_checked),
        "evaluation_mode": evaluation_mode,
        "source_slice_sec": ref_slice_sec if video_evaluation_used else 0.0,
        "score": style_parity_score,
        "target_score": style_target_score,
        "passed": style_parity_passed,
        "indistinguishable_from_reference": bool(indistinguishable_from_reference and style_parity_passed),
        "dimension_scores": style_dims,
        "notes": str((parsed_verdict or {}).get("blind_parity_notes") or summary).strip(),
        "source": source,
    }

    viral_checked = bool(viral_retention_parity.get("checked"))
    viral_score: float | None = viral_retention_parity.get("score")
    if viral_bp_failed and viral_score is not None:
        viral_score = min(float(viral_score), float(viral_bp_diff.get("score_cap") or 6.2))
        viral_retention_parity["score"] = viral_score
    viral_passed = bool(
        viral_retention_parity.get("passed")
        and (not viral_bp_failed)
        and (viral_score is not None and float(viral_score) >= viral_target_score)
    )
    viral_retention_parity["passed"] = viral_passed
    viral_retention_parity["target_score"] = viral_target_score
    if viral_checked and not viral_passed:
        v_note = str(viral_retention_parity.get("notes") or f"viral_retention_score={viral_score}/10 < {viral_target_score}").strip()
        msg = f"Viral/Retention Parity FAILED: {v_note} (style score cannot rescue viral retention)."
        hard_failures.append(msg)
        penalties.append("VIRAL_RETENTION_PARITY_FAILED")
        issues.append(msg)
        issues.extend(str(x) for x in (viral_retention_parity.get("issues") or []) if x)
        if viral_retention_parity.get("code_edit_instructions"):
            code_edit_instructions = " ".join(
                x for x in (code_edit_instructions, str(viral_retention_parity["code_edit_instructions"])) if x.strip()
            ).strip()
        needs_code_edit = True
        for tf in ("remotion/src/LyricReel.tsx", "agents/trend_scout.py"):
            if tf not in target_files:
                target_files.append(tf)
        indistinguishable_from_reference = False
    elif not viral_checked:
        v_note = str(viral_retention_parity.get("notes") or "no cached trending Reel slice available").strip()
        msg = f"Viral/Retention Parity unavailable: {v_note} (cannot pass silently)."
        hard_failures.append(msg)
        penalties.append("VIRAL_PARITY_UNAVAILABLE")
        issues.append(msg)
        indistinguishable_from_reference = False

    # Composite gate score balances both when both were evaluated; never mutates style_parity["score"] or viral_retention_parity["score"].
    if viral_checked and viral_score is not None:
        score = round(0.5 * style_parity_score + 0.5 * float(viral_score), 1)
    else:
        score = style_parity_score

    if hard_failures:
        non_parity_failures = [
            f
            for f in hard_failures
            if not f.startswith(("Blind Parity Check", "Style Parity FAILED", "Viral/Retention Parity", "No real reference videos"))
        ]
        if non_parity_failures:
            score = min(score, 8.1)
            indistinguishable_from_reference = False
        elif not indistinguishable_from_reference:
            score = min(score, round(max(0.0, target_score - 0.1), 1))

    # Apply strict hard-cap ceilings (<= 6.2 blueprint diff fail, <= 7.0 lyric mismatch/garble, <= 6.5 flat B-roll, <= 6.8 static subtitles, <= 7.5 missing refs/layering).
    if score_caps:
        score = min(score, min(score_caps))
        indistinguishable_from_reference = False

    all_dims_ok = (target_score < 10.0) or (
        all(v >= 10.0 for v in det_dims.values())
        and viral_checked
        and all(v >= 10.0 for v in (viral_retention_parity.get("dimension_scores") or {}).values())
    )
    approved = (
        (ref_videos_synthesized >= 1)
        and reference_parity_used
        and style_parity_passed
        and (style_parity_score >= style_target_score)
        and viral_checked
        and viral_passed
        and (viral_score is not None and float(viral_score) >= viral_target_score)
        and (not blueprint_diff.get("structural_failed"))
        and (not (blueprint_diff.get("checked") and blueprint_diff.get("block_blind_parity")))
        and (not audio_lyric_check.get("failed"))
        and (not flat_broll_flagged)
        and (not static_subtitles_flagged)
        and (score >= target_score)
        and all_dims_ok
        and (not hard_failures)
        and (indistinguishable_from_reference is True)
    )

    post_checks = {
        "real_references_synthesized": {
            "passed": ref_videos_synthesized >= 1,
            "detail": f"reference_videos_synthesized={ref_videos_synthesized} (need >= 1)",
        },
        "drive_blueprint_diff": {
            "passed": bool(drive_bp_diff.get("available") and drive_bp_diff.get("passed")),
            "detail": (
                f"sim={drive_bp_diff.get('structural_similarity')}, "
                f"cpm={((drive_bp_diff.get('metrics') or {}).get('rendered_cuts_per_min'))} vs "
                f"{((drive_bp_diff.get('metrics') or {}).get('ref_cuts_per_min'))}, "
                f"motion_corr={((drive_bp_diff.get('metrics') or {}).get('motion_curve_corr'))}"
                if drive_bp_diff.get("available")
                else "drive_blueprint.json unavailable (not run on dummy/missing ref)"
            ),
            "advisory": (not drive_bp_diff.get("available")) and (not blueprint_diff.get("checked")),
        },
        "viral_blueprint_diff": {
            "passed": bool(viral_bp_diff.get("available") and viral_bp_diff.get("passed")),
            "detail": (
                f"sim={viral_bp_diff.get('structural_similarity')}, "
                f"cpm={((viral_bp_diff.get('metrics') or {}).get('rendered_cuts_per_min'))} vs "
                f"{((viral_bp_diff.get('metrics') or {}).get('ref_cuts_per_min'))}, "
                f"motion_corr={((viral_bp_diff.get('metrics') or {}).get('motion_curve_corr'))}"
                if viral_bp_diff.get("available")
                else "viral_blueprint.json missing — viral parity cannot pass silently"
            ),
            "advisory": False,
        },
        "style_parity": {
            "passed": style_parity_passed,
            "detail": (
                f"score={style_parity_score}/10, mode={evaluation_mode}, "
                f"flat_broll={flat_broll_flagged}, static_subtitles={static_subtitles_flagged}"
            ),
        },
        "viral_retention_parity": {
            "passed": viral_passed,
            "detail": (
                f"score={viral_score}/10, mode={viral_retention_parity.get('evaluation_mode')}, "
                f"matches={viral_retention_parity.get('matches_viral_benchmark')}, "
                f"url={viral_retention_parity.get('source_url') or 'cached'}"
                if viral_checked
                else str(viral_retention_parity.get("notes") or "no cached trending Reel slice")
            ),
            "advisory": False,
        },
        "video_evaluation_mode": {
            "passed": video_evaluation_used or image_to_image_used,
            "detail": (
                f"mode={evaluation_mode}, ref_slice_sec={ref_slice_sec:.0f}s, "
                f"motion_delta={motion_delta}, cuts={cut_count}, avg_shot={avg_shot_sec:.2f}s"
                + (f", fallback='{video_fallback_reason}'" if video_fallback_reason else "")
            ),
        },
        "image_to_image_reference_parity": {
            "passed": reference_parity_used and blind_parity_checked,
            "detail": (
                f"mode={evaluation_mode}, ref_frames={len(selected_ref_paths)}, "
                f"rendered_frames={len(selected_render_paths)}, video_upload={video_evaluation_used}"
            ),
        },
        "no_flat_stock_broll": {
            "passed": (not flat_broll_flagged) and (not static_subtitles_flagged) and (has_collage_layering is not False) and (has_mixed_font_typo is not False),
            "detail": (
                f"flat_broll={flat_broll_flagged}, static_subtitles={static_subtitles_flagged}, "
                f"collage_layering={has_collage_layering}, mixed_font_script_serif={has_mixed_font_typo}"
            ),
        },
        "audio_lyric_verification": {
            "passed": bool(audio_lyric_check.get("verified")) and not audio_lyric_check.get("failed"),
            "detail": (
                f"source={audio_lyric_check.get('source')}, lang={audio_lyric_check.get('detected_audio_language')}, "
                f"conf={audio_lyric_check.get('match_confidence')}, "
                f"note={audio_lyric_check.get('reason') or 'matched rendered audio'}"
            ),
            "advisory": (not audio_lyric_check.get("checked")) and (not audio_lyric_check.get("failed")),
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
            "detail": f"frame_motion_delta={motion_delta}, cuts={cut_count}, avg_shot={avg_shot_sec:.2f}s (ref_avg_cut={ref_avg_cut}s)",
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
                    else (
                        "blocked (missing real reference keyframes/video)"
                        if not reference_parity_used
                        else ("not run (Gemini unavailable)" if not blind_parity_checked else "indistinguishable_from_reference=False")
                    )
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
        f"[critic] Vision attempt {attempt}: score={score}/10 (style={style_parity_score}/10>={style_target_score}, "
        f"viral={f'{viral_score}/10' if viral_score is not None else 'n/a'}>={viral_target_score}, target>={target_score}) "
        f"mode={evaluation_mode} refs={ref_videos_synthesized} video_eval={video_evaluation_used} i2i={image_to_image_used} "
        f"flat_broll={flat_broll_flagged} audio_lyric_ok={audio_lyric_check.get('verified')} "
        f"blind_parity={indistinguishable_from_reference} approved={approved} failures={len(hard_failures)} source={source}"
    )
    return {
        "attempt": attempt,
        "score": score,
        "style_parity_score": style_parity_score,
        "viral_retention_score": viral_score,
        "style_parity": style_parity,
        "viral_retention_parity": viral_retention_parity,
        "blueprint_diff": blueprint_diff,
        "target_score": target_score,
        "style_target_score": style_target_score,
        "viral_target_score": viral_target_score,
        "approved": approved,
        "evaluation_mode": evaluation_mode,
        "video_evaluation_used": video_evaluation_used,
        "video_fallback_reason": video_fallback_reason,
        "reference_video_slice_sec": ref_slice_sec if video_evaluation_used else 0.0,
        "scene_cut_count": cut_count,
        "avg_shot_sec": avg_shot_sec,
        "motion_delta": motion_delta,
        "reference_videos_synthesized": ref_videos_synthesized,
        "image_to_image_used": image_to_image_used,
        "ref_keyframes_compared": len(selected_ref_paths),
        "rendered_keyframes_compared": len(selected_render_paths),
        "flat_stock_broll_detected": flat_broll_flagged,
        "static_subtitles_detected": static_subtitles_flagged,
        "audio_lyric_verification": audio_lyric_check,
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
        f"Plan Score: {final.get('score')}/10 (threshold >= {PLAN_MIN_SCORE})",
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
    lines.append(
        f"=== VISION CRITIC & BLIND PARITY GATE (OVERALL >= {VISION_TARGET_SCORE}, "
        f"STYLE >= {STYLE_PARITY_MIN_SCORE}, VIRAL >= {VIRAL_PARITY_MIN_SCORE}) ==="
    )
    if not post_render:
        lines.append("Status: PENDING (not rendered yet)")
    else:
        lines.append(f"Final Vision Score: {post_render.get('score')}/10 ({post_render.get('source')})")
        sp = post_render.get("style_parity") or {}
        vp = post_render.get("viral_retention_parity") or {}
        lines.append(
            f"Style Parity (vs. Drive reference slice): {sp.get('score', post_render.get('style_parity_score', 'n/a'))}/10 "
            f"(need >= {STYLE_PARITY_MIN_SCORE}, passed={sp.get('passed')}, mode={sp.get('evaluation_mode', post_render.get('evaluation_mode'))})"
        )
        if vp.get("checked"):
            lines.append(
                f"Viral/Retention Parity (vs. trending Reel slice): {vp.get('score')}/10 "
                f"(need >= {VIRAL_PARITY_MIN_SCORE}, passed={vp.get('passed')}, mode={vp.get('evaluation_mode')}, url={vp.get('source_url') or 'cached'})"
            )
            for vk, vv in (vp.get("dimension_scores") or {}).items():
                lines.append(f"  - [viral] {vk}: {vv}/10")
        else:
            lines.append(f"Viral/Retention Parity (vs. trending Reel slice): n/a ({vp.get('notes') or 'no cached trending Reel slice'})")
        bp_diff = post_render.get("blueprint_diff") or {}
        if bp_diff:
            d_diff = bp_diff.get("drive_diff") or {}
            v_diff = bp_diff.get("viral_diff") or {}
            dm = d_diff.get("metrics") or {}
            vm = v_diff.get("metrics") or {}
            lines.append(
                f"Blueprint Diff Gate: checked={bp_diff.get('checked')} gate_passed={bp_diff.get('gate_passed')} "
                f"structural_failed={bp_diff.get('structural_failed')} score_cap={bp_diff.get('score_cap')}"
            )
            if d_diff.get("available"):
                lines.append(
                    f"  - [blueprint:drive] passed={d_diff.get('passed')} sim={d_diff.get('structural_similarity')} "
                    f"cpm={dm.get('rendered_cuts_per_min')} vs {dm.get('ref_cuts_per_min')} "
                    f"avg_shot={dm.get('rendered_avg_shot_sec')}s vs {dm.get('ref_avg_shot_sec')}s "
                    f"motion_corr={dm.get('motion_curve_corr')}"
                )
            else:
                lines.append("  - [blueprint:drive] unavailable")
            if v_diff.get("available"):
                lines.append(
                    f"  - [blueprint:viral] passed={v_diff.get('passed')} sim={v_diff.get('structural_similarity')} "
                    f"cpm={vm.get('rendered_cuts_per_min')} vs {vm.get('ref_cuts_per_min')} "
                    f"avg_shot={vm.get('rendered_avg_shot_sec')}s vs {vm.get('ref_avg_shot_sec')}s "
                    f"motion_corr={vm.get('motion_curve_corr')}"
                )
            else:
                lines.append("  - [blueprint:viral] unavailable (viral parity cannot pass silently)")
            for bw in (bp_diff.get("warnings") or []):
                lines.append(f"  - [blueprint:warning] {bw}")
        lines.append(f"Reference Videos Synthesized: {post_render.get('reference_videos_synthesized', 'n/a')} (need >= 1)")
        lines.append(f"Blind Parity (indistinguishable_from_reference): {post_render.get('indistinguishable_from_reference')}")
        lines.append(f"Final Approved: {post_render.get('approved')}")
        vdims = post_render.get("dimension_scores") or {}
        if vdims:
            for k, v in vdims.items():
                lines.append(f"  - [style] {k}: {v}/10")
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
