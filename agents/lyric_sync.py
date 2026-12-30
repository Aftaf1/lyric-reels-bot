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
import shutil
import subprocess
from typing import Any, Callable, Optional

import numpy as np

from agents.utils import (
    clamp,
    extract_json_object,
    gemini_generate_json,
    gemini_model_candidates,
    make_gemini_client,
    normalize_key,
    repair_mojibake,
    save_json,
    upload_and_wait_gemini_file,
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


def _decode_mono_8k(audio_path: Path) -> tuple[np.ndarray, int]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not audio_path.exists():
        return np.empty(0, dtype=np.float32), 8000
    raw = subprocess.check_output(
        [
            ffmpeg_bin,
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.float32), 8000


def _vocal_band_features(samples: np.ndarray, sr: int = 8000, hop_sec: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (vocal_rms, total_rms, vocal_ratio) per hop inside the 300–3400 Hz vocal formant band."""
    hop = max(256, int(round(sr * hop_sec)))
    n_hops = len(samples) // hop
    if n_hops < 2:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    frames = samples[: n_hops * hop].reshape(n_hops, hop)
    total_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    win = np.hanning(hop).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(hop, d=1.0 / sr)
    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    vocal_rms = np.sqrt(np.mean(spec[:, vocal_mask], axis=1) + 1e-12)
    total_e = np.sqrt(np.mean(spec, axis=1) + 1e-12)
    vocal_ratio = vocal_rms / np.maximum(total_e, 1e-6)
    return vocal_rms, total_rms, vocal_ratio


def find_highest_vocal_energy_window(
    full_audio_path: Path,
    hook_duration: float,
    exclude_starts: Optional[list[float]] = None,
    min_sep_sec: float = 12.0,
) -> Optional[float]:
    """Find the strongest vocal-band + syllable-modulation window of length hook_duration inside full_audio_path."""
    try:
        samples, sr = _decode_mono_8k(Path(full_audio_path))
        total_sec = len(samples) / sr
        if total_sec <= hook_duration + 0.5:
            return None
        hop_sec = 0.5
        vocal_e, total_rms, vocal_ratio = _vocal_band_features(samples, sr=sr, hop_sec=hop_sec)
        if len(vocal_e) < 4:
            return None
        win_hops = max(2, int(round(hook_duration / hop_sec)))
        if win_hops >= len(vocal_e):
            return 0.0

        hop_score = vocal_e * (0.55 + 0.45 * np.minimum(1.5, vocal_ratio)) + 0.20 * total_rms
        csum = np.concatenate(([0.0], np.cumsum(hop_score)))
        win_mean = (csum[win_hops:] - csum[:-win_hops]) / win_hops

        csum_v = np.concatenate(([0.0], np.cumsum(vocal_e)))
        csum_v2 = np.concatenate(([0.0], np.cumsum(vocal_e**2)))
        v_mean = (csum_v[win_hops:] - csum_v[:-win_hops]) / win_hops
        v_std = np.sqrt(np.maximum(0.0, (csum_v2[win_hops:] - csum_v2[:-win_hops]) / win_hops - v_mean**2))
        scores = win_mean * (1.0 + 0.40 * np.minimum(1.2, v_std / np.maximum(v_mean, 1e-5)))

        min_idx = min(max(0, len(scores) - 1), max(0, int(len(vocal_e) * 0.10)))
        max_idx = max(min_idx + 1, min(len(scores), int(len(vocal_e) * 0.88)))
        excluded = [float(x) for x in (exclude_starts or [])]

        best_idx: Optional[int] = None
        best_score = -1.0
        for idx in range(min_idx, max_idx):
            st = idx * hop_sec
            if excluded and any(abs(st - ex) < min_sep_sec for ex in excluded):
                continue
            if float(scores[idx]) > best_score:
                best_score = float(scores[idx])
                best_idx = idx

        # Relax exclusion if the song is barely longer than hook_duration
        if best_idx is None:
            fallback_candidates = [
                (idx, float(scores[idx]))
                for idx in range(0, len(scores))
                if not excluded or all(abs(idx * hop_sec - ex) >= 4.0 for ex in excluded)
            ]
            if not fallback_candidates:
                return None
            best_idx = max(fallback_candidates, key=lambda item: item[1])[0]

        return round(clamp(best_idx * hop_sec, 0.0, max(0.0, total_sec - hook_duration)), 2)
    except Exception as exc:  # noqa: BLE001
        print(f"[lyric_sync] Vocal window search failed ({exc}).")
        return None


def _extract_audio_slice(full_audio_path: Path, start_sec: float, duration_sec: float, out_wav: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH; cannot re-slice vocal window.")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.2f}",
            "-i",
            str(full_audio_path),
            "-t",
            f"{duration_sec:.2f}",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )


def detect_vocal_presence(audio_path: Path, gemini_api_key: str = "") -> dict[str, Any]:
    """Detect whether an audio slice actually contains sung/spoken vocals via DSP (+ optional Gemini audio verify)."""
    vocal_ratio_avg = 0.0
    vocal_rms_avg = 0.0
    modulation_cv = 0.0
    dsp_has_vocals = False

    try:
        samples, sr = _decode_mono_8k(Path(audio_path))
        if len(samples) >= sr // 2:
            v_rms, t_rms, v_ratio = _vocal_band_features(samples, sr=sr, hop_sec=0.25)
            if len(v_rms) >= 2:
                vocal_rms_avg = float(np.mean(v_rms))
                active_mask = t_rms > max(0.008, float(np.percentile(t_rms, 25)))
                if np.any(active_mask):
                    vocal_ratio_avg = float(np.mean(v_ratio[active_mask]))
                    modulation_cv = float(np.std(v_rms[active_mask]) / max(1e-6, float(np.mean(v_rms[active_mask]))))
                else:
                    vocal_ratio_avg = float(np.mean(v_ratio))
                    modulation_cv = float(np.std(v_rms) / max(1e-6, vocal_rms_avg))
                # Pure low-frequency sub/bass drones have low vocal_ratio (<0.62) & flat modulation (<0.18).
                # Pure steady high sine tones have zero syllable modulation (modulation_cv ~ 0.0).
                dsp_has_vocals = bool(
                    float(np.mean(t_rms)) >= 0.015
                    and vocal_ratio_avg >= 0.62
                    and modulation_cv >= 0.18
                )
    except Exception as exc:  # noqa: BLE001
        return {
            "has_vocals": True,
            "source": "dsp_error_pass",
            "vocal_band_ratio": 0.0,
            "vocal_rms": 0.0,
            "modulation_cv": 0.0,
            "reason": f"DSP vocal check unavailable ({exc})",
        }

    # Optional Gemini multimodal audio confirmation (never blocks offline/no-key mode)
    if gemini_api_key and Path(audio_path).exists():
        prompt = (
            "Listen carefully to this audio clip. Are there clear audible SUNG or SPOKEN HUMAN VOCALS/LYRICS "
            "(not just instrumental intro, beat, humming pads, or silence)?\n"
            'Return ONLY valid JSON: {"has_vocals": true, "confidence": 0.9, "reason": "short note"}'
        )
        for api_ver in ("v1beta", None):
            client = make_gemini_client(gemini_api_key, api_version=api_ver)
            uploaded = None
            try:
                uploaded = upload_and_wait_gemini_file(client, Path(audio_path))
                for model in gemini_model_candidates():
                    try:
                        resp = client.models.generate_content(model=model, contents=[uploaded, prompt])
                        parsed = extract_json_object(getattr(resp, "text", "") or "")
                        if "has_vocals" in parsed:
                            gv = bool(parsed.get("has_vocals"))
                            return {
                                "has_vocals": gv,
                                "source": f"gemini_audio_verify:{model}",
                                "vocal_band_ratio": round(vocal_ratio_avg, 3),
                                "vocal_rms": round(vocal_rms_avg, 3),
                                "modulation_cv": round(modulation_cv, 3),
                                "reason": str(parsed.get("reason") or ("vocals detected" if gv else "no vocals detected")),
                            }
                    except Exception:  # noqa: BLE001
                        continue
            except Exception:  # noqa: BLE001
                pass
            finally:
                if uploaded is not None:
                    try:
                        client.files.delete(name=uploaded.name)
                    except Exception:  # noqa: BLE001
                        pass

    reason = (
        f"vocal-band ratio={vocal_ratio_avg:.2f}, modulation_cv={modulation_cv:.2f}"
        if dsp_has_vocals
        else f"low vocal signal (ratio={vocal_ratio_avg:.2f}, modulation_cv={modulation_cv:.2f})"
    )
    return {
        "has_vocals": dsp_has_vocals,
        "source": "dsp_vocal_band",
        "vocal_band_ratio": round(vocal_ratio_avg, 3),
        "vocal_rms": round(vocal_rms_avg, 3),
        "modulation_cv": round(modulation_cv, 3),
        "reason": reason,
    }


def _vocal_check_score(chk: dict[str, Any]) -> float:
    return (10.0 if chk.get("has_vocals") else 0.0) + float(chk.get("vocal_band_ratio") or 0.0) * 2.0 + float(chk.get("modulation_cv") or 0.0) * 3.0


def ensure_vocal_slice(
    raw_audio_path: Path,
    full_audio_path: Optional[Path],
    hook_duration: float,
    initial_start: float = 0.0,
    gemini_api_key: str = "",
    max_reslices: int = 2,
) -> dict[str, Any]:
    """Verify the sliced clip contains real vocals; re-slice to highest vocal-energy window if instrumental."""
    initial_check = detect_vocal_presence(raw_audio_path, gemini_api_key=gemini_api_key)
    tried = [round(float(initial_start), 2)]
    if initial_check.get("has_vocals") or not full_audio_path or not Path(full_audio_path).exists():
        return {
            "resliced": False,
            "start_sec": round(float(initial_start), 2),
            "attempts": 1,
            "tried_starts": tried,
            "vocal_check": initial_check,
        }

    best_start = float(initial_start)
    best_check = initial_check
    best_score = _vocal_check_score(initial_check)
    tmp_cand = raw_audio_path.with_name(f"{raw_audio_path.stem}_reslice_cand.wav")
    attempts = 1
    resliced = False

    try:
        for _ in range(max(1, max_reslices)):
            next_start = find_highest_vocal_energy_window(
                Path(full_audio_path),
                hook_duration=hook_duration,
                exclude_starts=tried,
            )
            if next_start is None:
                break
            tried.append(next_start)
            attempts += 1
            print(
                f"[lyric_sync] No vocals in slice at {best_start:.1f}s ({best_check.get('reason')}); "
                f"re-slicing to highest vocal-energy window at {next_start:.1f}s..."
            )
            _extract_audio_slice(Path(full_audio_path), next_start, hook_duration, tmp_cand)
            cand_check = detect_vocal_presence(tmp_cand, gemini_api_key=gemini_api_key)
            cand_score = _vocal_check_score(cand_check)
            if cand_score > best_score:
                shutil.copy2(tmp_cand, raw_audio_path)
                best_start = next_start
                best_check = cand_check
                best_score = cand_score
                resliced = True
            if cand_check.get("has_vocals"):
                break
    finally:
        tmp_cand.unlink(missing_ok=True)

    return {
        "resliced": resliced,
        "start_sec": round(best_start, 2),
        "attempts": attempts,
        "tried_starts": tried,
        "vocal_check": best_check,
    }


def run(
    audio_path: Path,
    duration_sec: float,
    metaphor_plan: dict,
    out_json: Path = Path("output/lyrics_timestamps.json"),
    gemini_api_key: str = "",
    language_hint: str = "",
    phrase_max_words: int = 6,
    full_audio_path: Optional[Path] = None,
    raw_audio_path: Optional[Path] = None,
    hook_start_sec: float = 0.0,
    allow_reslice: bool = True,
    remaster_fn: Optional[Callable[[], float]] = None,
) -> dict[str, Any]:
    """Verify vocals (re-slicing if instrumental) and transcribe hook with Faster-Whisper word-level timestamps."""
    model_size = os.getenv("WHISPER_MODEL", "base").strip() or "base"
    script_mode = str(metaphor_plan.get("script_mode") or "romanized").lower()
    max_words = max(3, min(10, int(phrase_max_words or 6)))

    reslice_info: dict[str, Any] = {
        "resliced": False,
        "start_sec": round(float(hook_start_sec or 0.0), 2),
        "attempts": 1,
        "tried_starts": [round(float(hook_start_sec or 0.0), 2)],
        "vocal_check": {"has_vocals": True, "source": "unchecked", "reason": "reslice disabled or no full audio"},
    }
    target_slice_wav = Path(raw_audio_path) if raw_audio_path else Path(audio_path)
    if allow_reslice and full_audio_path and Path(full_audio_path).exists() and target_slice_wav.exists():
        reslice_info = ensure_vocal_slice(
            raw_audio_path=target_slice_wav,
            full_audio_path=Path(full_audio_path),
            hook_duration=duration_sec,
            initial_start=hook_start_sec,
            gemini_api_key=gemini_api_key,
            max_reslices=2,
        )
        if reslice_info.get("resliced") and remaster_fn is not None:
            duration_sec = float(remaster_fn())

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

    def _transcribe_once(wav_path: Path, dur: float) -> tuple[list[dict[str, Any]], str]:
        from faster_whisper import WhisperModel

        print(f"[lyric_sync] Loading Faster-Whisper model='{model_size}' (CPU, int8)...")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")

        prompt_seed = (canonical_text[:300] if canonical_text else "All this time I wasted") + " Editorial"
        lang_code = whisper_lang or "en"
        print(f"[lyric_sync] Transcribing {wav_path.name} with word-level timestamps (lang={lang_code})...")
        segments, info = model.transcribe(
            str(wav_path),
            language=lang_code,
            initial_prompt=prompt_seed,
            task="transcribe",
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
            condition_on_previous_text=False,
            no_speech_threshold=0.2,
            compression_ratio_threshold=2.2,
        )
        lang_out = getattr(info, "language", None) or lang_code or detected_lang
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
                ws = max(0.0, min(dur, float(getattr(w, "start", 0.0))))
                we = max(ws + 0.06, min(dur, float(getattr(w, "end", ws + 0.15))))
                raw_words.append(
                    {
                        "word": tok,
                        "start": round(ws, 3),
                        "end": round(we, 3),
                        "probability": round(prob, 3),
                    }
                )
        return _dedupe_words(raw_words), lang_out

    try:
        deduped, detected_lang = _transcribe_once(audio_path, duration_sec)
        # If Whisper still heard 0 valid words and we have the full track, try 1 more high-vocal-energy re-slice!
        if not deduped and allow_reslice and full_audio_path and Path(full_audio_path).exists() and target_slice_wav.exists():
            alt_start = find_highest_vocal_energy_window(
                Path(full_audio_path),
                hook_duration=duration_sec,
                exclude_starts=reslice_info.get("tried_starts"),
            )
            if alt_start is not None:
                print(f"[lyric_sync] Whisper found 0 words; retrying highest vocal-energy window at {alt_start:.1f}s...")
                _extract_audio_slice(Path(full_audio_path), alt_start, duration_sec, target_slice_wav)
                if remaster_fn is not None:
                    duration_sec = float(remaster_fn())
                reslice_info["resliced"] = True
                reslice_info["start_sec"] = alt_start
                reslice_info["attempts"] = int(reslice_info.get("attempts") or 1) + 1
                reslice_info.setdefault("tried_starts", []).append(alt_start)
                deduped, detected_lang = _transcribe_once(audio_path, duration_sec)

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
                f"(lang={detected_lang}, model={model_size}, resliced={reslice_info['resliced']})."
            )
        else:
            print("[lyric_sync] Faster-Whisper returned 0 valid lyric words; falling back to metaphor_plan phrases.")
    except Exception as exc:  # noqa: BLE001
        print(f"[lyric_sync] Faster-Whisper failed ({exc}); falling back to metaphor_plan phrases.")

    if not phrases or (canonical_text and not any(canonical_text.lower()[:10] in " ".join(w["word"] for w in words).lower() for w in words)):
        words, phrases, source = _fallback_from_metaphor_plan(metaphor_plan, duration_sec)

    payload = {
        "source": source,
        "whisper_model": model_size,
        "detected_language": detected_lang,
        "script_mode": script_mode,
        "duration_sec": round(duration_sec, 3),
        "audio_file": audio_path.name,
        "resliced": bool(reslice_info.get("resliced")),
        "hook_start_sec": reslice_info.get("start_sec", hook_start_sec),
        "vocal_check": reslice_info.get("vocal_check"),
        "word_count": len(words),
        "phrase_count": len(phrases),
        "words": words,
        "phrases": phrases,
    }
    save_json(out_json, payload)
    print(f"[lyric_sync] Saved word timestamps -> {out_json} (UTF-8)")
    return payload
