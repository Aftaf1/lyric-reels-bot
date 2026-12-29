"""Agent 3: Metaphor Analyst.

Breaks the retention-planned audio hook into 3–6 tightly timed lyric phrases
(scaled to the chosen hook length, defaulting to the 7–15s Reel sweet spot),
defaulting to Romanized lyrics (e.g., Hinglish) for non-English songs (using native
script only when it genuinely elevates visual aesthetics), and translates every
phrase into a grounded, human-relatable visual metaphor with zero literal clichés
and zero text inside generated images.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Optional

from agents.utils import (
    clamp,
    extract_json_object,
    gemini_generate_json,
    gemini_model_candidates,
    make_gemini_client,
    upload_and_wait_gemini_file,
)

BANNED_CLICHE_TERMS = [
    "broken heart",
    "floating heart",
    "musical note",
    "music notes",
    "crying eye",
    "teardrop close up",
    "couple kissing",
    "neon text",
    "lyrics written",
    "glowing words",
]


def target_phrase_count_bounds(hook_duration: float) -> tuple[int, int]:
    """Return appropriate (min, max) lyric phrase count for the target hook duration."""
    if hook_duration < 8.5:
        return (3, 4)
    if hook_duration < 12.0:
        return (4, 5)
    if hook_duration < 22.0:
        return (5, 6)
    if hook_duration < 35.0:
        return (8, 12)
    return (12, 18)


def _normalize_phrases(raw_phrases: list[dict], hook_duration: float) -> list[dict]:
    min_phrases, max_phrases = target_phrase_count_bounds(hook_duration)
    cleaned: list[dict] = []
    for item in raw_phrases:
        if not isinstance(item, dict):
            continue
        lyric = re.sub(r"\s+", " ", str(item.get("lyric") or "")).strip()
        metaphor = re.sub(r"\s+", " ", str(item.get("metaphor_concept") or "")).strip()
        img_prompt = re.sub(r"\s+", " ", str(item.get("image_prompt") or "")).strip()
        if not lyric or not metaphor:
            continue
        if not img_prompt:
            img_prompt = f"cinematic human moment capturing {metaphor}, moody natural light, atmospheric film photography"
        if "no text" not in img_prompt.lower():
            img_prompt = f"{img_prompt}, no text, no letters, no words, no watermark"
        cleaned.append(
            {
                "lyric": lyric,
                "english_meaning": str(item.get("english_meaning") or lyric).strip(),
                "metaphor_concept": metaphor,
                "image_prompt": img_prompt,
                "emotion_intensity": round(clamp(float(item.get("emotion_intensity") or 0.7), 0.2, 1.0), 2),
                "kinetic_cue": str(item.get("kinetic_cue") or "fade_rise").strip(),
            }
        )

    cleaned = cleaned[:max_phrases]
    if len(cleaned) < min_phrases:
        raise ValueError(f"Need at least {min_phrases} lyric phrases for a {hook_duration:.1f}s hook.")

    # Evenly distribute tightly timed phrase windows across the exact hook duration
    n = len(cleaned)
    seg = hook_duration / n
    result = []
    cursor = 0.0
    for idx, p in enumerate(cleaned):
        start = round(cursor, 2)
        end = round(hook_duration if idx == n - 1 else cursor + seg, 2)
        cursor = end
        result.append(
            {
                "index": idx + 1,
                "start_sec": start,
                "end_sec": end,
                "duration_sec": round(end - start, 2),
                **p,
            }
        )
    return result


def _fallback_metaphor_plan(track_info: dict, critic_feedback: str = "") -> dict:
    hook_duration = float(track_info.get("hook_duration_sec") or 43.6)
    hint = str(track_info.get("hook_lyrics_hint") or "").strip()
    title = str(track_info.get("title") or "Untitled").strip()
    lang = str(track_info.get("language") or "Hindi").strip()

    seed_words = [seg.strip() for seg in re.split(r"[,;/\n]+", hint) if seg.strip()]
    base_phrases = [
        {
            "lyric": seed_words[0] if len(seed_words) > 0 else f"Raat phir se le aayi naam — {title}",
            "english_meaning": "The quiet night brings the memory back immediately.",
            "metaphor_concept": "An unplayed vinyl record resting beside a cold half-empty mug on a rain-lit desk.",
            "image_prompt": "unplayed vinyl record next to a cooling ceramic mug on a wooden desk beside a rain-streaked window, deep shadows, atmospheric cinema photography, no text, no letters, no watermark",
            "emotion_intensity": 0.78,
            "kinetic_cue": "pop_scale",
        },
        {
            "lyric": seed_words[1] if len(seed_words) > 1 else "Bheed mein bhi dil akela reh gaya",
            "english_meaning": "Even surrounded by people, the silence feels loud.",
            "metaphor_concept": "A single commuter standing completely still while motion-blurred crowds stream past under fluorescent subway lights.",
            "image_prompt": "single person standing still in a crowded train station while commuters blur past in long exposure, cinematic solitude, shallow depth of field, no text, no signs, no watermark",
            "emotion_intensity": 0.85,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Har chuppi mein teri aawaaz si lagti",
            "english_meaning": "Every pause still carries an echo of your voice.",
            "metaphor_concept": "Dust motes suspended in a narrow doorway beam over an untouched chair in a quiet apartment.",
            "image_prompt": "dust motes drifting in a single shaft of evening sunlight across an empty wooden chair inside a quiet apartment, poetic minimalism, analog film texture, no text, no watermark",
            "emotion_intensity": 0.80,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Waqt aage chala, yaadein wahin ruki",
            "english_meaning": "Time moved forward while memory stayed frozen in place.",
            "metaphor_concept": "A fogged rear car window watching golden streetlights shrink into distant rain bokeh.",
            "image_prompt": "view through a fogged car rear window at night with glowing amber streetlights fading into wet road bokeh, nostalgic long exposure, moody cinema still, no text, no watermark",
            "emotion_intensity": 0.88,
            "kinetic_cue": "pop_scale",
        },
        {
            "lyric": "Bas ek jhalak ko phir dil maanta hai",
            "english_meaning": "A quiet longing for just one more fleeting glance.",
            "metaphor_concept": "A hand reaching slightly toward warm dusk light through sheer fluttering linen curtains.",
            "image_prompt": "silhouette of a hand brushing sheer fluttering linen curtains against warm twilight sky, tender restraint, tactile fine art film frame, no text, no letters, no watermark",
            "emotion_intensity": 0.92,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Phir se chal pade bina kahe",
            "english_meaning": "Walking forward gently even with things left unsaid.",
            "metaphor_concept": "Wet footsteps stretching down an empty midnight footpath fading into silver mist.",
            "image_prompt": "empty wet city footpath after rain illuminated by a distant pale streetlamp vanishing into mist, quiet resolve, cinematic film frame, no text, no watermark",
            "emotion_intensity": 0.72,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Darwaaze pe ruk kar mud jaana",
            "english_meaning": "Pausing at the threshold before leaving everything behind.",
            "metaphor_concept": "A brass pocket watch resting open on a worn stone windowsill overlooking twilight clouds.",
            "image_prompt": "open antique brass pocket watch on a weathered stone windowsill with amber dusk clouds behind, archival editorial photography, no text, no numbers, no watermark",
            "emotion_intensity": 0.79,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Kaagaz pe likha woh adhoora khat",
            "english_meaning": "An unfinished letter holding everything never spoken aloud.",
            "metaphor_concept": "Folded cotton parchment sealed with crimson wax beneath a slant of candlelight on dark walnut.",
            "image_prompt": "folded cream cotton letter sealed with deep crimson wax beside a warm candle flame on dark walnut wood, chiaroscuro museum mood, no text, no writing, no watermark",
            "emotion_intensity": 0.84,
            "kinetic_cue": "pop_scale",
        },
        {
            "lyric": "Bheegi sadak pe chamakti shaam",
            "english_meaning": "Evening lights fractured into reflections after the rain.",
            "metaphor_concept": "Amber lantern glow rippling across a dark cobblestone puddle beside fallen olive leaves.",
            "image_prompt": "warm golden lantern reflection trembling across a dark rain puddle on cobblestones with olive leaves, shallow depth, 35mm cinema still, no text, no watermark",
            "emotion_intensity": 0.76,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Khamosh kamre mein sur ab bhi hain",
            "english_meaning": "Even after the song ends, its stillness fills the room.",
            "metaphor_concept": "Untouched ivory piano keys bathed in a diagonal sliver of silver moonlight.",
            "image_prompt": "close-up of vintage piano keys illuminated by a single sharp beam of moonlight through blinds, dust in air, moody editorial frame, no text, no watermark",
            "emotion_intensity": 0.82,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Hawa ne phir se chhoo liya chehra",
            "english_meaning": "A cool breeze bringing back a distant season.",
            "metaphor_concept": "Rain-beaded wrought iron balcony railing facing deep indigo mountain fog at dawn.",
            "image_prompt": "raindrops glistening along a vintage iron balcony railing with misty indigo hills emerging at dawn, poetic fine art frame, no text, no watermark",
            "emotion_intensity": 0.74,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Woh train ab bhi chhoot jaati hai",
            "english_meaning": "A missed moment still echoes in memory.",
            "metaphor_concept": "An empty velvet window seat on a night train passing blurred golden bridge cables.",
            "image_prompt": "empty vintage train seat by a rain-streaked window with blurred golden bridge lights outside, warm film grain, cinematic loneliness, no text, no watermark",
            "emotion_intensity": 0.86,
            "kinetic_cue": "pop_scale",
        },
        {
            "lyric": "Dhoop dhal gayi, aas baaki hai",
            "english_meaning": "Daylight fades while quiet hope refuses to leave.",
            "metaphor_concept": "Thin tea steam rising beside a lone silhouetted bird perched on a twilight rooftop parapet.",
            "image_prompt": "delicate curls of steam rising beside a rooftop stone parapet at sunset with distant golden haze, calm nostalgia, analog film frame, no text, no watermark",
            "emotion_intensity": 0.77,
            "kinetic_cue": "fade_rise",
        },
        {
            "lyric": "Samundar ke paar ek roshni hai",
            "english_meaning": "A steady distant light holding watch across the dark.",
            "metaphor_concept": "A pale lighthouse beam slicing across silver harbor mist and calm night water.",
            "image_prompt": "distant lighthouse light beam cutting diagonally through soft silver sea mist over dark calm water, archival fine art atmosphere, no text, no watermark",
            "emotion_intensity": 0.90,
            "kinetic_cue": "pop_scale",
        },
    ]

    if hook_duration < 8.5:
        base_phrases = base_phrases[:3]
    elif hook_duration < 10.5:
        base_phrases = base_phrases[:4]
    elif hook_duration < 16.5:
        base_phrases = base_phrases[:5]
    elif hook_duration < 22.0:
        base_phrases = base_phrases[:6]
    elif hook_duration < 35.0:
        base_phrases = base_phrases[:10]
    else:
        base_phrases = base_phrases[:14]

    return {
        "language": lang,
        "script_mode": "romanized",
        "script_font_hint": "",
        "emotional_arc": "quiet recognition -> crowded loneliness -> aching pause -> release",
        "phrases": _normalize_phrases(base_phrases, hook_duration),
        "source": "fallback_metaphors" + ("_revised" if critic_feedback else ""),
    }


def _analyze_audio_phrases_multimodal(
    raw_audio_path: Path,
    prompt: str,
    gemini_api_key: str,
) -> tuple[dict, str]:
    last_err: Optional[Exception] = None
    for api_ver in ("v1beta", None):
        client = make_gemini_client(gemini_api_key, api_version=api_ver)
        uploaded = None
        try:
            uploaded = upload_and_wait_gemini_file(client, raw_audio_path)
            for model in gemini_model_candidates():
                try:
                    resp = client.models.generate_content(model=model, contents=[uploaded, prompt])
                    parsed = extract_json_object(getattr(resp, "text", "") or "")
                    return parsed, f"gemini_audio:{model}"
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:  # noqa: BLE001
                    pass
    raise RuntimeError(f"Gemini audio phrase analysis failed: {last_err}")


def run(
    track_info: dict,
    gemini_api_key: str = "",
    critic_feedback: str = "",
    attempt: int = 1,
) -> dict:
    """Produce tightly timed Romanized phrases scaled to the retention-planned hook duration."""
    hook_duration = float(track_info.get("hook_duration_sec") or 12.0)
    min_phrases, max_phrases = target_phrase_count_bounds(hook_duration)
    raw_audio_path = Path(track_info["raw_audio_path"]) if track_info.get("raw_audio_path") else None
    language = str(track_info.get("language") or "Auto")

    feedback_block = (
        f"\nREVISION FEEDBACK FROM CRITIC (MUST FIX ON ATTEMPT {attempt}):\n{critic_feedback}\n"
        if critic_feedback
        else ""
    )

    prompt = (
        "You are a poetic music-video metaphor analyst for @lyrisongs.\n"
        f"Track: '{track_info.get('title')}' by {track_info.get('artist')} ({language}, mood: {track_info.get('mood_hint')}).\n"
        f"Hook duration: {hook_duration:.2f}s. Hint: {track_info.get('hook_lyrics_hint', '')}.\n"
        f"Break this {hook_duration:.1f}s hook into {min_phrases} or {max_phrases} tightly timed short caption phrases (about 1.6–3.2s each).\n"
        "LANGUAGE & SCRIPT RULE:\n"
        "- Default strictly to ROMANIZED lyrics (e.g., Hinglish, romanized Punjabi/Tamil) for ALL non-English songs.\n"
        "- Use native script ONLY if it truly elevates the Reel's visual artistry (otherwise set script_mode='romanized').\n"
        "METAPHOR RULE:\n"
        "- Turn EVERY phrase into a specific, grounded, human-relatable visual metaphor (objects, light, distance, hands, windows, solitude, weather, everyday cinema).\n"
        "- Ban literal clichés (no broken hearts, no floating hearts, no crying eye close-ups, no musical notes, no couples kissing generically).\n"
        "- Every image_prompt MUST forbid text/letters/words/watermarks inside the image.\n"
        f"{feedback_block}"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "language": "...",\n'
        '  "script_mode": "romanized | native",\n'
        '  "script_font_hint": "" or "Noto Sans Devanagari | Noto Sans Tamil | ...",\n'
        '  "emotional_arc": "concise progression across the planned shots",\n'
        '  "phrases": [\n'
        "    {\n"
        '      "start_sec": 0.0,\n'
        '      "end_sec": 2.8,\n'
        '      "lyric": "short romanized phrase (3-8 words)",\n'
        '      "english_meaning": "plain emotional meaning",\n'
        '      "metaphor_concept": "specific human-relatable cinematic metaphor (no clichés)",\n'
        '      "image_prompt": "detailed scene description evoking the metaphor, no text, no letters, no watermark",\n'
        '      "emotion_intensity": 0.8,\n'
        '      "kinetic_cue": "fade_rise | pop_scale | type_reveal"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    if gemini_api_key:
        # Try multimodal audio upload first so phrases match the real audio hook!
        if raw_audio_path and raw_audio_path.exists():
            try:
                data, source = _analyze_audio_phrases_multimodal(raw_audio_path, prompt, gemini_api_key)
                phrases = _normalize_phrases(data.get("phrases") or [], hook_duration)
                result = {
                    "language": str(data.get("language") or language),
                    "script_mode": "native" if data.get("script_mode") == "native" else "romanized",
                    "script_font_hint": str(data.get("script_font_hint") or "").strip(),
                    "emotional_arc": str(data.get("emotional_arc") or "").strip(),
                    "phrases": phrases,
                    "source": source,
                }
                print(f"[metaphor_analyst] Built {len(phrases)} metaphor phrases from audio ({source}, script={result['script_mode']}).")
                return result
            except Exception as exc:  # noqa: BLE001
                print(f"[metaphor_analyst] Multimodal audio path failed ({exc}); retrying text-based Gemini planning.")

        try:
            data, model = gemini_generate_json(gemini_api_key, prompt)
            phrases = _normalize_phrases(data.get("phrases") or [], hook_duration)
            result = {
                "language": str(data.get("language") or language),
                "script_mode": "native" if data.get("script_mode") == "native" else "romanized",
                "script_font_hint": str(data.get("script_font_hint") or "").strip(),
                "emotional_arc": str(data.get("emotional_arc") or "").strip(),
                "phrases": phrases,
                "source": f"gemini_text:{model}",
            }
            print(f"[metaphor_analyst] Built {len(phrases)} metaphor phrases via text ({model}, script={result['script_mode']}).")
            return result
        except Exception as exc:  # noqa: BLE001
            print(f"[metaphor_analyst] Gemini text planning failed ({exc}); using curated fallback metaphors.")

    return _fallback_metaphor_plan(track_info, critic_feedback=critic_feedback)
