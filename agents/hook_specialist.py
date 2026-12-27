"""Agent 4: Hook Specialist.

Engineers the first 0–2 seconds using `viral_playbook.json` for maximum scroll-stop
retention (high-impact opening visual cue, beat-drop entry, optional ultra-short
relatable micro-hook) and writes a trendy 1-line caption + pinned comment question
to `output/caption.txt`.
"""

from __future__ import annotations

from pathlib import Path

from agents.utils import gemini_generate_json


def _write_caption_file(hook_plan: dict, caption_path: Path) -> None:
    caption_path.parent.mkdir(parents=True, exist_ok=True)
    hashtags = " ".join(hook_plan.get("hashtags") or [])
    body = (
        f"{hook_plan['caption']}\n"
        f"{hashtags}\n\n"
        f"Pinned Comment:\n"
        f"{hook_plan['pinned_comment']}\n"
    )
    caption_path.write_text(body, encoding="utf-8")
    print(f"[hook_specialist] Saved caption & pinned comment -> {caption_path}")


def run(
    track_info: dict,
    metaphor_plan: dict,
    playbook: dict,
    caption_path: Path = Path("output/caption.txt"),
    gemini_api_key: str = "",
    critic_feedback: str = "",
    attempt: int = 1,
) -> dict:
    """Design the 0–2s scroll-stop hook and save output/caption.txt."""
    hook_patterns = (playbook.get("hook_patterns") or [])[:8]
    first_phrase = (metaphor_plan.get("phrases") or [{}])[0]

    feedback_block = (
        f"\nREVISION FEEDBACK FROM CRITIC (FIX ON ATTEMPT {attempt}):\n{critic_feedback}\n"
        if critic_feedback
        else ""
    )

    if gemini_api_key:
        prompt = (
            "You are a viral Instagram Reels hook strategist for @lyrisongs.\n"
            f"Song: '{track_info.get('title')}' by {track_info.get('artist')} ({track_info.get('language')}, energy: {track_info.get('energy_level')}).\n"
            f"Emotional arc: {metaphor_plan.get('emotional_arc')}.\n"
            f"Opening lyric phrase: \"{first_phrase.get('lyric', '')}\" — metaphor: {first_phrase.get('metaphor_concept', '')}.\n"
            f"Winning playbook hook patterns: {hook_patterns}\n"
            f"{feedback_block}"
            "Engineer the first 0–2 seconds for peak scroll-stop retention and write a shareable 1-line caption + pinned comment question.\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "opening_visual_directive": "high-impact frame-0 lighting/framing/cut punch",\n'
            '  "opening_transition": "flash_white | flash_accent | hard_cut",\n'
            '  "beat_drop_entry_sec": 0.0,\n'
            '  "micro_hook_text": "optional 3-6 word relatable micro-hook (lowercase aesthetic) or empty string",\n'
            '  "micro_hook_duration_sec": 1.8,\n'
            '  "retention_mechanism": "why viewers stop scrolling and replay",\n'
            '  "caption": "1 short, trendy, shareable line (no hashtags here)",\n'
            '  "pinned_comment": "1 high-reply emotional question for the pinned comment",\n'
            '  "hashtags": ["#lyrisongs", "#tag2", "#tag3", "#tag4", "#tag5"]\n'
            "}"
        )
        try:
            data, model = gemini_generate_json(gemini_api_key, prompt)
            hashtags = [
                t if str(t).startswith("#") else f"#{t}"
                for t in (data.get("hashtags") or ["#lyrisongs", "#lyricsreels", "#aestheticreels"])
                if str(t).strip()
            ][:6]
            if "#lyrisongs" not in [h.lower() for h in hashtags]:
                hashtags.insert(0, "#lyrisongs")
            hook_plan = {
                "opening_visual_directive": str(
                    data.get("opening_visual_directive") or "High-contrast peak emotion frame 0 with crisp zoom punch."
                ).strip(),
                "opening_transition": str(data.get("opening_transition") or "flash_white").strip(),
                "beat_drop_entry_sec": max(0.0, min(1.5, float(data.get("beat_drop_entry_sec") or 0.0))),
                "micro_hook_text": str(data.get("micro_hook_text") or "").strip()[:48],
                "micro_hook_duration_sec": max(1.0, min(2.2, float(data.get("micro_hook_duration_sec") or 1.8))),
                "retention_mechanism": str(data.get("retention_mechanism") or "Immediate emotional recognition at frame 0.").strip(),
                "caption": str(data.get("caption") or f"some songs hit quieter after midnight — {track_info.get('title')}").strip(),
                "pinned_comment": str(
                    data.get("pinned_comment") or "who came to your mind in the first 3 seconds?"
                ).strip(),
                "hashtags": hashtags[:6],
                "source": f"gemini:{model}",
            }
            _write_caption_file(hook_plan, caption_path)
            return hook_plan
        except Exception as exc:  # noqa: BLE001
            print(f"[hook_specialist] Gemini hook generation failed ({exc}); using playbook fallback.")

    mood = str(track_info.get("mood_hint") or "late night").split()[0].lower()
    hook_plan = {
        "opening_visual_directive": "Instant high-contrast opening frame with subtle 1.06x punch zoom on syllable 1.",
        "opening_transition": "flash_white",
        "beat_drop_entry_sec": 0.0,
        "micro_hook_text": "pov: you still remember that night",
        "micro_hook_duration_sec": 1.8,
        "retention_mechanism": "Pattern-interrupt white flash + relatable lowercase POV hook synced to beat 1.",
        "caption": f"that one {mood} line that hits way too close — {track_info.get('title')} ({track_info.get('artist')})",
        "pinned_comment": "be honest — did a specific person pop up during that chorus?",
        "hashtags": ["#lyrisongs", "#lyricsreels", "#aestheticreels", "#musicreels", "#relatable"],
        "source": "fallback_playbook",
    }
    _write_caption_file(hook_plan, caption_path)
    return hook_plan
