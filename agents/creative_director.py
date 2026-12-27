"""Agent 5: Creative Director.

Combines `viral_playbook.json` (QUALITY BENCHMARKS ONLY — never templates to clone),
`history.json`, the metaphor plan, and the hook plan into a bespoke, original shot list:
  - Invents a fresh, song-specific `original_concept`, custom art direction, and
    tailored hex `color_palette` instead of copying reference scenes or looks.
  - Selects a distinct benchmark archetype ID, aspect ratio mode (`full_9_16`,
    `letterbox_16_9`, or `rotated_16_9`), avoiding consecutive repeats vs `history.json`.
  - Varies camera perspectives across shots (never repeating consecutively).
  - Selects a 2-font Google Font pairing.
  - Selects audio mode (`slowed_reverb` for emotional/moody tracks, `original` or
    `sped_up` for upbeat/hype tracks).
  - Selects branding mode (`minimal_watermark` for moody cinema edits,
    `watermark_plus_credit` for upbeat/trending tracks).
"""

from __future__ import annotations

import os
import re
from typing import Any

from agents.utils import gemini_generate_json

VALID_ASPECT_MODES = ["full_9_16", "letterbox_16_9", "rotated_16_9"]
CAMERA_PERSPECTIVES = [
    "extreme_close_up",
    "wide_silhouette",
    "pov",
    "overhead",
    "low_angle_tracking",
    "over_the_shoulder",
    "reflection_frame",
]
CAMERA_MOTIONS = ["zoom_in", "pan_right", "zoom_out", "pan_left", "tilt_up", "drift_diagonal"]
TRANSITIONS = ["flash_white", "flash_accent", "film_burn", "whip_blur", "hard_cut"]

CAMERA_PROMPT_MAP = {
    "extreme_close_up": "macro extreme close-up composition, razor-shallow depth of field",
    "wide_silhouette": "wide cinematic establishing shot featuring a distant solitary silhouette",
    "pov": "intimate first-person POV framing looking forward into the scene",
    "overhead": "top-down overhead flat-lay cinematic angle",
    "low_angle_tracking": "dramatic low-angle perspective looking slightly upward",
    "over_the_shoulder": "quiet over-the-shoulder cinema framing",
    "reflection_frame": "artistic framed reflection through wet glass or mirror surface",
}


def _is_valid_hex(val: Any) -> bool:
    return bool(isinstance(val, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", val.strip()))


def _recent_history_constraints(history: dict) -> tuple[list[str], str, list[str], list[str]]:
    reels = history.get("reels") or []
    recent_archetypes = [str(r.get("archetype_id") or "") for r in reels[-3:] if r.get("archetype_id")]
    last_aspect = str(reels[-1].get("aspect_ratio_mode") or "") if reels else ""
    recent_aspects = [str(r.get("aspect_ratio_mode") or "") for r in reels[-2:] if r.get("aspect_ratio_mode")]
    recent_concepts = [str(r.get("original_concept") or "") for r in reels[-4:] if r.get("original_concept")]
    return recent_archetypes, last_aspect, recent_aspects, recent_concepts


def _choose_fresh_archetype(playbook: dict, track_info: dict, recent_archetypes: list[str]) -> dict:
    archetypes = playbook.get("archetypes") or []
    if not archetypes:
        raise RuntimeError("viral_playbook.json contains no visual archetypes.")

    mood_tokens = set(
        f"{track_info.get('mood_hint', '')} {track_info.get('energy_level', '')} {track_info.get('language', '')}"
        .lower()
        .split()
    )
    last_id = recent_archetypes[-1] if recent_archetypes else ""

    pool = [a for a in archetypes if a.get("id") != last_id] or archetypes
    non_recent = [a for a in pool if a.get("id") not in recent_archetypes]
    if non_recent:
        pool = non_recent

    def score_arch(arch: dict) -> tuple[int, int]:
        tags = {str(t).lower() for t in (arch.get("mood_tags") or [])}
        overlap = len(tags & mood_tokens)
        return (overlap, 1 if arch.get("id") not in recent_archetypes else 0)

    return max(pool, key=score_arch)


def _choose_aspect_mode(archetype: dict, last_aspect: str, recent_aspects: list[str]) -> str:
    forced = os.getenv("ASPECT_RATIO_MODE", "").strip()
    if forced in VALID_ASPECT_MODES:
        return forced

    preferred = [m for m in (archetype.get("preferred_aspect_modes") or []) if m in VALID_ASPECT_MODES]
    for mode in preferred:
        if mode != last_aspect:
            return mode
    for mode in VALID_ASPECT_MODES:
        if mode not in recent_aspects:
            return mode
    for mode in VALID_ASPECT_MODES:
        if mode != last_aspect:
            return mode
    return VALID_ASPECT_MODES[0]


def _choose_audio_mode(track_info: dict) -> str:
    energy = str(track_info.get("energy_level") or "mid").lower()
    mood = str(track_info.get("mood_hint") or "").lower()
    moody_words = {"moody", "sad", "longing", "heartbreak", "nostalgia", "rain", "lonely", "raw", "slow", "quiet"}
    if energy == "moody" or any(w in mood for w in moody_words):
        return "slowed_reverb"
    if energy == "upbeat" or any(w in mood for w in {"hype", "energetic", "anthem", "dance"}):
        return "sped_up" if "drive" in mood or "hype" in mood else "original"
    return "original"


def _choose_branding_mode(archetype: dict, audio_mode: str, track_info: dict) -> str:
    energy = str(track_info.get("energy_level") or "mid").lower()
    if audio_mode == "slowed_reverb" or energy == "moody":
        return "minimal_watermark"
    if energy == "upbeat":
        return "watermark_plus_credit"
    return str(archetype.get("branding_affinity") or "minimal_watermark")


def _build_shots(
    phrases: list[dict],
    archetype: dict,
    art_style_summary: str,
    palette: dict,
    hook_plan: dict,
    requested_cameras: list[str] | None = None,
) -> list[dict]:
    default_tr = str((archetype.get("pacing") or {}).get("transition_style") or "flash_white")
    palette_desc = (
        f"bespoke color palette with {palette.get('bg', '#101014')} shadows, "
        f"{palette.get('primary', '#888888')} primary tones, and {palette.get('accent', '#ffffff')} highlights"
    )

    shots: list[dict] = []
    prev_cam = ""
    for idx, phrase in enumerate(phrases):
        if requested_cameras and idx < len(requested_cameras) and requested_cameras[idx] in CAMERA_PERSPECTIVES:
            cam = requested_cameras[idx]
        else:
            cam = CAMERA_PERSPECTIVES[idx % len(CAMERA_PERSPECTIVES)]
        if cam == prev_cam:
            cam = CAMERA_PERSPECTIVES[(CAMERA_PERSPECTIVES.index(cam) + 1) % len(CAMERA_PERSPECTIVES)]
        prev_cam = cam

        motion = CAMERA_MOTIONS[idx % len(CAMERA_MOTIONS)]
        transition = hook_plan.get("opening_transition", "flash_white") if idx == 0 else (
            TRANSITIONS[idx % len(TRANSITIONS)] if idx % 2 == 1 else default_tr
        )
        cam_hint = CAMERA_PROMPT_MAP[cam]
        base_prompt = str(phrase.get("image_prompt") or phrase.get("metaphor_concept") or "").strip()
        final_prompt = (
            f"{cam_hint}. {base_prompt}. Original visual direction: {art_style_summary}. {palette_desc}. "
            "No text, no typography, no words, no letters, no logo, no watermark."
        )

        shots.append(
            {
                "index": idx + 1,
                "start_sec": phrase["start_sec"],
                "end_sec": phrase["end_sec"],
                "duration_sec": phrase["duration_sec"],
                "lyric": phrase["lyric"],
                "metaphor_concept": phrase["metaphor_concept"],
                "camera_perspective": cam,
                "camera_motion": motion,
                "transition_in": transition,
                "emotion_intensity": phrase.get("emotion_intensity", 0.75),
                "kinetic_cue": phrase.get("kinetic_cue", "fade_rise"),
                "flux_prompt": final_prompt,
            }
        )
    return shots


def run(
    track_info: dict,
    metaphor_plan: dict,
    hook_plan: dict,
    playbook: dict,
    history: dict,
    gemini_api_key: str = "",
    critic_feedback: str = "",
    attempt: int = 1,
) -> dict:
    """Invent a fresh, song-specific visual concept and shot list benchmarked against viral_playbook.json."""
    recent_archetypes, last_aspect, recent_aspects, recent_concepts = _recent_history_constraints(history)
    archetypes = playbook.get("archetypes") or []
    phrases = metaphor_plan.get("phrases") or []
    benchmark_mechanics = playbook.get("benchmark_mechanics") or []

    chosen_arch = _choose_fresh_archetype(playbook, track_info, recent_archetypes)
    chosen_aspect = _choose_aspect_mode(chosen_arch, last_aspect, recent_aspects)
    chosen_audio = _choose_audio_mode(track_info)
    chosen_branding = _choose_branding_mode(chosen_arch, chosen_audio, track_info)
    chosen_palette = dict(chosen_arch["color_palette"])
    custom_art_style = str(chosen_arch["art_direction_prompt"])
    original_concept = (
        f"Original visual essay for '{track_info.get('title')}' anchored in {metaphor_plan.get('emotional_arc') or 'quiet emotional tension'}, "
        f"tailored beyond the '{chosen_arch['name']}' craft benchmark."
    )
    requested_cameras: list[str] | None = None
    rationale = "Selected freshest mood-matched quality benchmark and tailored visual direction to this song."
    source = "playbook_director"

    if gemini_api_key and archetypes:
        arch_summary = [
            {
                "id": a["id"],
                "name": a["name"],
                "mood_tags": a.get("mood_tags", []),
                "pacing": a.get("pacing", {}),
            }
            for a in archetypes
        ]
        ref_summaries = [
            str(r.get("summary") or "") for r in (playbook.get("reference_patterns") or [])[-5:] if r.get("summary")
        ]
        feedback_block = (
            f"\nREVISION FEEDBACK FROM CRITIC (FIX ON ATTEMPT {attempt}):\n{critic_feedback}\n"
            if critic_feedback
            else ""
        )
        prompt = (
            "You are the Creative Director for @lyrisongs lyric Reels.\n\n"
            "STRICT ORIGINALITY POLICY (CRITICAL):\n"
            "- The archetypes and reference summaries below are QUALITY BENCHMARKS ONLY (cut rhythm, visual storytelling depth, contrast polish, typography discipline).\n"
            "- NEVER clone, recreate, or copy any reference video, exact prop combo, scene layout, or archetype template.\n"
            "- ALWAYS invent a brand-new, song-specific `original_concept`, a bespoke `custom_art_style_prompt`, and a FRESH `custom_color_palette` tailored specifically to THIS song's lyrics and emotional arc.\n\n"
            f"Track: '{track_info.get('title')}' by {track_info.get('artist')} (mood: {track_info.get('mood_hint')}, energy: {track_info.get('energy_level')}, language: {track_info.get('language')}).\n"
            f"Phrases count: {len(phrases)}. Arc: {metaphor_plan.get('emotional_arc')}.\n"
            f"Quality benchmark mechanics: {benchmark_mechanics}\n"
            f"Recent reference summaries (DO NOT COPY scenes/looks): {ref_summaries}\n"
            f"Available quality benchmark IDs: {arch_summary}\n"
            f"DO NOT pick these recent benchmark IDs (strictly avoid last 1): {recent_archetypes}\n"
            f"DO NOT repeat these recent Reel concepts: {recent_concepts}\n"
            f"Avoid repeating previous aspect_ratio_mode: '{last_aspect}'.\n"
            f"Valid aspect_ratio_mode values: {VALID_ASPECT_MODES}\n"
            f"Valid camera_perspectives: {CAMERA_PERSPECTIVES}\n"
            f"{feedback_block}"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "archetype_id": "closest quality benchmark id from available list",\n'
            '  "original_concept": "1-2 sentences describing a completely original, song-specific visual concept",\n'
            '  "custom_art_style_prompt": "fresh bespoke lighting/texture/medium prompt tailored to these lyrics, no text, no letters, no watermark",\n'
            '  "custom_color_palette": {"bg": "#RRGGBB", "primary": "#RRGGBB", "secondary": "#RRGGBB", "text": "#RRGGBB", "accent": "#RRGGBB"},\n'
            '  "aspect_ratio_mode": "full_9_16 | letterbox_16_9 | rotated_16_9",\n'
            '  "audio_mode": "slowed_reverb | original | sped_up",\n'
            '  "branding_mode": "minimal_watermark | watermark_plus_credit",\n'
            '  "camera_sequence": ["extreme_close_up", "wide_silhouette", "pov", "overhead", "reflection_frame"],\n'
            '  "rationale": "1 crisp sentence explaining why this original visual direction fits the song"\n'
            "}"
        )
        try:
            data, model = gemini_generate_json(gemini_api_key, prompt)
            cand_id = str(data.get("archetype_id") or "")
            cand_arch = next((a for a in archetypes if a.get("id") == cand_id), None)
            last_id = recent_archetypes[-1] if recent_archetypes else ""
            if cand_arch and cand_id != last_id:
                chosen_arch = cand_arch

            cand_concept = str(data.get("original_concept") or "").strip()
            if cand_concept:
                original_concept = cand_concept[:320]

            cand_style = str(data.get("custom_art_style_prompt") or "").strip()
            if cand_style:
                if "no text" not in cand_style.lower():
                    cand_style = f"{cand_style}, no text, no letters, no watermark"
                custom_art_style = cand_style

            cand_pal = data.get("custom_color_palette")
            if isinstance(cand_pal, dict):
                for key in ("bg", "primary", "secondary", "text", "accent"):
                    if _is_valid_hex(cand_pal.get(key)):
                        chosen_palette[key] = cand_pal[key].strip().upper()

            cand_aspect = str(data.get("aspect_ratio_mode") or "")
            if cand_aspect in VALID_ASPECT_MODES and cand_aspect != last_aspect:
                chosen_aspect = cand_aspect
            cand_audio = str(data.get("audio_mode") or "")
            if cand_audio in {"slowed_reverb", "original", "sped_up"}:
                chosen_audio = cand_audio
            cand_brand = str(data.get("branding_mode") or "")
            if cand_brand in {"minimal_watermark", "watermark_plus_credit"}:
                chosen_branding = cand_brand
            cams = data.get("camera_sequence")
            if isinstance(cams, list) and len(cams) >= 4:
                requested_cameras = [str(c) for c in cams]
            rationale = str(data.get("rationale") or rationale).strip()
            source = f"gemini:{model}"
        except Exception as exc:  # noqa: BLE001
            print(f"[creative_director] Gemini direction failed ({exc}); using deterministic benchmark selection.")

    shots = _build_shots(
        phrases,
        chosen_arch,
        art_style_summary=custom_art_style,
        palette=chosen_palette,
        hook_plan=hook_plan,
        requested_cameras=requested_cameras,
    )
    font_pair = dict(chosen_arch.get("typography_pair") or {})
    if metaphor_plan.get("script_mode") == "native" and metaphor_plan.get("script_font_hint"):
        font_pair["native_script_font"] = metaphor_plan["script_font_hint"]

    plan: dict[str, Any] = {
        "archetype_id": chosen_arch["id"],
        "archetype_name": chosen_arch["name"],
        "original_concept": original_concept,
        "art_style_summary": custom_art_style,
        "color_palette": chosen_palette,
        "originality_mode": "custom_song_tailored_from_benchmark",
        "aspect_ratio_mode": chosen_aspect,
        "show_rotate_icon": chosen_aspect == "rotated_16_9",
        "rotate_icon_sec": 1.0 if chosen_aspect == "rotated_16_9" else 0.0,
        "font_pairing": font_pair,
        "audio_mode": chosen_audio,
        "branding_mode": chosen_branding,
        "brand_handle": str(playbook.get("brand_handle") or "lyrisongs"),
        "grain_strength": float(chosen_arch.get("grain_strength") or 0.09),
        "vignette_strength": float(chosen_arch.get("vignette_strength") or 0.42),
        "outro_duration_sec": 1.2,
        "outro_style": str(chosen_arch.get("outro_style") or "white_flash_lyrisongs"),
        "rationale": rationale,
        "shots": shots,
        "source": source,
    }

    unique_cams = len({s["camera_perspective"] for s in shots})
    print(
        f"[creative_director] Benchmark='{plan['archetype_id']}' aspect={chosen_aspect} "
        f"audio={chosen_audio} branding={chosen_branding} palette={chosen_palette.get('primary')} shots={len(shots)} unique_cams={unique_cams}"
    )
    return plan
