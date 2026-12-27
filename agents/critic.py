"""Agent 6: Critic (Quality-Control Gatekeeper).

Scores the complete creative plan out of 10 on:
  1. Metaphor depth (non-cliché human-relatable visuals)
  2. 0–2s hook strength (scroll-stop power + caption/pinned comment)
  3. Visual variety vs. `history.json` (song, archetype, aspect mode, camera perspectives)
  4. Alignment with `viral_playbook.json` (prompt hygiene, pacing, aspect mode, branding/audio match)

If score < 8.0, outputs targeted feedback for `metaphor_analyst`, `hook_specialist`,
and `creative_director` so `main.py` triggers a revision loop (up to 2 retries).
"""

from __future__ import annotations

from agents.metaphor_analyst import BANNED_CLICHE_TERMS
from agents.utils import clamp, gemini_generate_json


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

    # 3. Visual variety vs history
    variety_score = 9.0
    if last_reel and last_reel.get("song_key") and last_reel.get("song_key") == track_info.get("song_key"):
        hard_failures.append("Song repeats the immediately preceding Reel in history.json.")
        variety_score -= 4.0
    if last_reel and last_reel.get("archetype_id") == creative_plan.get("archetype_id"):
        hard_failures.append(f"Visual archetype '{creative_plan.get('archetype_id')}' repeats the previous Reel.")
        variety_score -= 3.0
        agent_feedback["creative_director"] = (
            f"Pick a completely different archetype than '{last_reel.get('archetype_id')}'."
        )
    if last_reel and last_reel.get("aspect_ratio_mode") == creative_plan.get("aspect_ratio_mode"):
        variety_score -= 1.0
        agent_feedback["creative_director"] += (
            f" Consider switching aspect_ratio_mode away from '{last_reel.get('aspect_ratio_mode')}'."
        )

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

    # 4. Playbook alignment
    align_score = 8.7
    valid_arch_ids = {a.get("id") for a in (playbook.get("archetypes") or [])}
    if creative_plan.get("archetype_id") not in valid_arch_ids:
        align_score -= 1.2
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
    summary = "Passed deterministic playbook & history checks."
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
        prompt = (
            "You are a ruthless viral Reels quality-control Critic for @lyrisongs.\n"
            "Score this complete lyric Reel plan strictly from 0 to 10 (only approve >= 8.0 if genuinely scroll-stopping and non-cliché).\n"
            f"Track: '{track_info.get('title')}' by {track_info.get('artist')} ({track_info.get('language')}).\n"
            f"Hook plan: {hook_plan}\n"
            f"Style: {creative_plan.get('archetype_id')} | Aspect: {creative_plan.get('aspect_ratio_mode')} | Audio: {creative_plan.get('audio_mode')} | Branding: {creative_plan.get('branding_mode')}\n"
            f"Fonts: {creative_plan.get('font_pairing')}\n"
            f"Shots: {compact_shots}\n"
            f"Hard failures detected: {hard_failures}\n"
            f"Deterministic baseline scores: {det_scores}\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "metaphor_depth": 8.5,\n'
            '  "hook_strength": 8.2,\n'
            '  "visual_variety": 9.0,\n'
            '  "playbook_alignment": 8.6,\n'
            '  "summary": "1-2 sentence critique",\n'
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
                    # Blend conservatively with deterministic check so hard rules are never bypassed
                    final_scores[key] = round((llm_val * 0.65 + det_scores[key] * 0.35), 1)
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
