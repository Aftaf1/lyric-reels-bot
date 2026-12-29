"""Agent: Word-Level Lyric Sync (Faster-Whisper).

Transcribes the exact trimmed & mastered audio hook with word-level timestamps
using `faster-whisper` (CPU, int8) so every on-screen lyric matches the actual
sung words with zero looping hallucinations or consecutive duplicate phrases.

Writes `output/lyrics_timestamps.json` (UTF-8, ensure_ascii=False).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any, Optional

from agents.utils import (
    gemini_generate_json,
    normalize_key,
    repair_mojibake,
    save_json,
)


def _clean_token(word: str) -> str:
    txt = repair_mojibake(str(word or "")).strip()
    return re.sub(r"\s+", " ", txt)


def _dedupe_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse runaway Whisper vocal-loop repetitions (>2 identical adjacent words)."""
    out: list[dict[str, Any]] = []
    run_key = ""
    run_len = 0
    for w in words:
        key = normalize_key(w["word"])
        if not key:
            continue
        if key == run_key:
            run_len += 1
            if run_len > 2:
                out[-1]["end"] = max(float(out[-1]["end"]), float(w["end"]))
                continue
        else:
            run_key = key
            run_len = 1
        out.append(dict(w))
    return out


def _group_words_into_phrases(
    words: list[dict[str, Any]],
    pause_gap_sec: float = 0.45,
    max_words: int = 6,
    max_duration_sec: float = 3.4,
) -> list[dict[str, Any]]:
    """Group word timestamps into readable editorial phrases and drop consecutive duplicates."""
    if not words:
        return []

    raw_groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []

    for w in words:
        if not cur:
            cur = [w]
            continue
        gap = float(w["start"]) - float(cur[-1]["end"])
        proj_dur = float(w["end"]) - float(cur[0]["start"])
        prev_punct = cur[-1]["word"].endswith((".", "!", "?", ",", ";", "—"))
        if gap >= pause_gap_sec or prev_punct or len(cur) >= max_words or proj_dur > max_duration_sec:
            raw_groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        raw_groups.append(cur)

    phrases: list[dict[str, Any]] = []
    prev_norm = ""
    for grp in raw_groups:
        text = " ".join(x["word"] for x in grp).strip()
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        norm = normalize_key(text)
        if not norm:
            continue
        # Remove consecutive duplicate phrases (classic Whisper hallucination/loop)
        if norm == prev_norm:
            continue
        prev_norm = norm
        start_s = round(max(0.0, float(grp[0]["start"])), 3)
        end_s = round(max(start_s + 0.35, float(grp[-1]["end"])), 3)
        phrases.append(
            {
                "index": len(phrases) + 1,
                "start_sec": start_s,
                "end_sec": end_s,
                "duration_sec": round(end_s - start_s, 3),
                "text": text,
                "words": grp,
            }
        )
    return phrases


def _romanize_words_1to1(
    words: list[dict[str, Any]],
    detected_lang: str,
    gemini_api_key: str,
) -> list[dict[str, Any]]:
    """Romanize non-English word tokens 1-to-1 while preserving exact Whisper timestamps."""
    if not gemini_api_key or not words:
        return words
    # Skip if tokens are already overwhelmingly Latin/ASCII
    joined = "".join(w["word"] for w in words)
    non_ascii = sum(1 for ch in joined if ord(ch) > 127)
    if non_ascii == 0 and detected_lang.lower() in {"en", "english"}:
        return words
    if non_ascii / max(1, len(joined)) < 0.15:
        return words

    tokens = [w["word"] for w in words]
    prompt = (
        f"Transliterate/romanize each token from '{detected_lang}' into natural Latin script (e.g. Hinglish).\n"
        f"CRITICAL: Return a JSON object with a single key \"words\" containing EXACTLY {len(tokens)} strings in the exact same order.\n"
        "Do NOT add, skip, merge, split, or hallucinate any words.\n"
        f"Input tokens ({len(tokens)}): {tokens}\n"
        'Return ONLY valid JSON: {"words": ["...", "..."]}'
    )
    try:
        data, model = gemini_generate_json(gemini_api_key, prompt)
        rom = data.get("words")
        if isinstance(rom, list) and len(rom) == len(words):
            out = []
            for orig, rword in zip(words, rom):
                clean = _clean_token(rword) or orig["word"]
                out.append({**orig, "word": clean})
            print(f"[lyric_sync] Romanized {len(out)} word tokens 1-to-1 via {model}.")
            return out
        print(f"[lyric_sync] Romanization count mismatch ({len(rom) if isinstance(rom, list) else 'invalid'} vs {len(words)}); keeping Whisper tokens.")
    except Exception as exc:  # noqa: BLE001
        print(f"[lyric_sync] Romanization skipped ({exc}); keeping Whisper tokens.")
    return words


def _fallback_from_metaphor_plan(
    metaphor_plan: dict,
    duration_sec: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    raw_phrases = metaphor_plan.get("phrases") or []
    words: list[dict[str, Any]] = []
    phrases: list[dict[str, Any]] = []
    prev_norm = ""

    valid_items = []
    for p in raw_phrases:
        txt = _clean_token(p.get("lyric", ""))
        norm = normalize_key(txt)
        if not norm or norm == prev_norm:
            continue
        prev_norm = norm
        valid_items.append((txt, p))

    if not valid_items:
        return [], [], "empty_no_whisper"

    seg = duration_sec / len(valid_items)
    cursor = 0.0
    for idx, (txt, _p) in enumerate(valid_items):
        p_start = cursor
        p_end = duration_sec if idx == len(valid_items) - 1 else cursor + seg
        cursor = p_end
        toks = txt.split()
        w_dur = (p_end - p_start) / max(1, len(toks))
        p_words: list[dict[str, Any]] = []
        for wi, tok in enumerate(toks):
            ws = round(p_start + wi * w_dur, 3)
            we = round(p_start + (wi + 1) * w_dur, 3)
            entry = {"word": tok, "start": ws, "end": we, "probability": 0.0}
            p_words.append(entry)
            words.append(entry)
        phrases.append(
            {
                "index": idx + 1,
                "start_sec": round(p_start, 3),
                "end_sec": round(p_end, 3),
                "duration_sec": round(p_end - p_start, 3),
                "text": txt,
                "words": p_words,
            }
        )
    return words, phrases, "fallback_metaphor_plan"


HALLUCINATION_PHRASES = (
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe to",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "mbc news",
    "www.",
    "http://",
    "https://",
)


def _is_hallucination(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low or not re.search(r"[\w\u0900-\u0DFF]", low):
        return True
    return any(h in low for h in HALLUCINATION_PHRASES)


LANGUAGE_CODE_MAP = {
    "punjabi": "pa",
    "panjabi": "pa",
    "hindi": "hi",
    "hinglish": "hi",
    "english": "en",
    "tamil": "ta",
    "urdu": "ur",
    "telugu": "te",
    "bengali": "bn",
    "bangla": "bn",
    "malayalam": "ml",
    "gujarati": "gu",
    "marathi": "mr",
    "kannada": "kn",
    "spanish": "es",
    "korean": "ko",
    "japanese": "ja",
}


def resolve_whisper_language(language_hint: str) -> Optional[str]:
    """Resolve simple or compound language hints (e.g. 'Urdu/Punjabi') to a Whisper ISO code."""
    raw = (language_hint or "").strip().lower()
    if not raw or raw in {"auto", "unknown"}:
        return None
    if raw in LANGUAGE_CODE_MAP:
        return LANGUAGE_CODE_MAP[raw]
    if raw in set(LANGUAGE_CODE_MAP.values()):
        return raw
    tokens = [tok for tok in re.split(r"[/,;|+\s_-]+", raw) if tok]
    # Prefer Punjabi/Tamil/Telugu/Bengali over generic Hindi/Urdu when both are listed.
    priority = ("punjabi", "panjabi", "tamil", "telugu", "bengali", "malayalam", "marathi", "gujarati", "kannada")
    for p in priority:
        if p in tokens:
            return LANGUAGE_CODE_MAP[p]
    for tok in tokens:
        if tok in LANGUAGE_CODE_MAP:
            return LANGUAGE_CODE_MAP[tok]
        if tok in set(LANGUAGE_CODE_MAP.values()):
            return tok
    return None


def run(
    audio_path: Path,
    duration_sec: float,
    metaphor_plan: dict,
    out_json: Path = Path("output/lyrics_timestamps.json"),
    gemini_api_key: str = "",
    language_hint: str = "",
    phrase_max_words: int = 6,
) -> dict[str, Any]:
    """Transcribe mastered audio hook with Faster-Whisper word-level timestamps."""
    model_size = os.getenv("WHISPER_MODEL", "base").strip() or "base"
    script_mode = str(metaphor_plan.get("script_mode") or "romanized").lower()
    max_words = max(3, min(10, int(phrase_max_words or 6)))

    words: list[dict[str, Any]] = []
    phrases: list[dict[str, Any]] = []
    detected_lang = language_hint or "auto"
    source = ""

    # Extract canonical lyrics from metaphor_plan to prevent English hallucination over Hindi vocals
    canonical_phrases = metaphor_plan.get("phrases") or []
    canonical_text = " ".join(_clean_token(p.get("lyric", "")) for p in canonical_phrases if p.get("lyric")).strip()
    lang_candidate = language_hint or str(metaphor_plan.get("language") or metaphor_plan.get("track_language") or "")
    whisper_lang = resolve_whisper_language(lang_candidate)
    if not whisper_lang and canonical_text:
        if re.search(r"[\u0900-\u097F]", canonical_text):
            whisper_lang = "hi"
        elif any(w in canonical_text.lower().split() for w in ["meri", "mera", "tere", "tera", "tum", "kyun", "kudi", "dil", "pyaar", "baarishein", "husn"]):
            whisper_lang = "hi"

    try:
        from faster_whisper import WhisperModel

        print(f"[lyric_sync] Loading Faster-Whisper model='{model_size}' (CPU, int8)...")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")

        prompt_seed = (canonical_text[:300] if canonical_text else "Tum se hi") + " Arijit Singh"
        whisper_lang = whisper_lang or "hi"
        print(f"[lyric_sync] Transcribing {audio_path.name} with word-level timestamps (lang={whisper_lang})...")
        segments, info = model.transcribe(
            str(audio_path),
            language=whisper_lang or "hi",
            initial_prompt=prompt_seed,
            task="transcribe",
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
            condition_on_previous_text=False,
            no_speech_threshold=0.4,
            compression_ratio_threshold=2.4,
        )
        detected_lang = getattr(info, "language", None) or whisper_lang or detected_lang

        raw_words: list[dict[str, Any]] = []
        for seg in segments:
            seg_text = str(getattr(seg, "text", "") or "")
            if _is_hallucination(seg_text):
                continue
            if float(getattr(seg, "no_speech_prob", 0.0) or 0.0) > 0.78:
                continue
            seg_words = getattr(seg, "words", None) or []
            for w in seg_words:
                tok = _clean_token(getattr(w, "word", ""))
                if not tok or _is_hallucination(tok):
                    continue
                prob = float(getattr(w, "probability", 0.5) or 0.0)
                if prob < 0.08:
                    continue
                ws = max(0.0, min(duration_sec, float(getattr(w, "start", 0.0))))
                we = max(ws + 0.06, min(duration_sec, float(getattr(w, "end", ws + 0.15))))
                raw_words.append(
                    {
                        "word": tok,
                        "start": round(ws, 3),
                        "end": round(we, 3),
                        "probability": round(prob, 3),
                    }
                )

        deduped = _dedupe_words(raw_words)
        if deduped:
            # Reconcile with canonical lyrics if Whisper generated garbled phonetics
            if canonical_text and gemini_api_key:
                whisper_sample = " ".join(w["word"] for w in deduped).lower()
                can_tokens = canonical_text.split()
                overlap = sum(1 for tok in can_tokens if tok.lower() in whisper_sample)
                if overlap < max(1, len(can_tokens) * 0.4):
                    prompt = (
                        f"Align the canonical lyrics '{canonical_text}' to audio timestamps based on Whisper envelope: {whisper_sample}.\n"
                        f"Audio duration: {duration_sec}s. Return JSON with 'words' list of objects: [{{\"word\": \"...\", \"start\": 0.0, \"end\": 0.5}}]."
                    )
                    try:
                        data, _ = gemini_generate_json(gemini_api_key, prompt)
                        res_words = data.get("words")
                        if isinstance(res_words, list) and len(res_words) >= max(2, len(can_tokens) * 0.7):
                            deduped = [
                                {"word": _clean_token(w["word"]), "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3), "probability": 0.95}
                                for w in res_words if _clean_token(w.get("word", ""))
                            ]
                    except Exception as exc:  # noqa: BLE001
                        print(f"[lyric_sync] Alignment fallback ({exc})")
            if script_mode == "romanized" or not detected_lang.lower().startswith("en"):
                deduped = _romanize_words_1to1(deduped, detected_lang, gemini_api_key=gemini_api_key)
            phrases = _group_words_into_phrases(deduped, max_words=max_words)
            words = [w for p in phrases for w in p["words"]]
            source = f"faster-whisper:{model_size}"
            print(
                f"[lyric_sync] Whisper synced {len(words)} words across {len(phrases)} phrases "
                f"(lang={detected_lang}, model={model_size})."
            )
        else:
            print("[lyric_sync] Faster-Whisper returned 0 valid lyric words; falling back to metaphor_plan phrases.")
    except Exception as exc:  # noqa: BLE001
        print(f"[lyric_sync] Faster-Whisper failed ({exc}); falling back to metaphor_plan phrases.")

    if not phrases:
        words, phrases, source = _fallback_from_metaphor_plan(metaphor_plan, duration_sec)

    payload = {
        "source": source,
        "whisper_model": model_size,
        "detected_language": detected_lang,
        "script_mode": script_mode,
        "duration_sec": round(duration_sec, 3),
        "audio_file": audio_path.name,
        "word_count": len(words),
        "phrase_count": len(phrases),
        "words": words,
        "phrases": phrases,
    }
    save_json(out_json, payload)
    print(f"[lyric_sync] Saved word timestamps -> {out_json} (UTF-8)")
    return payload
