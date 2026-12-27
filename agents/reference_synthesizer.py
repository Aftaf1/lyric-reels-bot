"""Multi-Reference Ingestion & Master Playbook Synthesizer.

Reads ALL reference `.mp4` files from `assets/references/` (plus an optional
public Google Drive folder via `REF_DRIVE_FOLDER_URL`). Extracts keyframes and
technical specs (aspect ratio, avg cut length, brightness, contrast, dominant
palette, and black-bar fraction) from every clip, then synthesizes the strongest
shared traits across the entire set into `data/master_playbook.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Optional

import numpy as np
from PIL import Image

from agents.utils import (
    clamp,
    extract_json_object,
    gemini_model_candidates,
    load_json,
    make_gemini_client,
    safe_slug,
    save_json,
)


def _download_drive_folder(drive_url: str, target_dir: Path) -> list[Path]:
    url = (drive_url or "").strip()
    if not url:
        return []
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        import gdown

        print(f"[ref_synth] Downloading public Google Drive reference folder -> {target_dir}...")
        gdown.download_folder(url=url, output=str(target_dir), quiet=True, remaining_ok=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[ref_synth] Drive folder download skipped/failed: {exc}")
    return sorted(p for p in target_dir.rglob("*.mp4") if p.is_file() and p.stat().st_size > 20_000)


def _probe_video_specs(video_path: Path) -> dict[str, Any]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {"width": 0, "height": 0, "duration_sec": 0.0, "fps": 30.0, "aspect_ratio": "unknown"}
    raw = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ],
        text=True,
        encoding="utf-8",
    )
    data = json.loads(raw)
    vs = next((s for s in (data.get("streams") or []) if s.get("codec_type") == "video"), {})
    w = int(vs.get("width") or 0)
    h = int(vs.get("height") or 0)
    dur = float((data.get("format") or {}).get("duration") or vs.get("duration") or 0.0)
    fps_str = str(vs.get("r_frame_rate") or "30/1")
    try:
        num, den = fps_str.split("/")
        fps = float(num) / max(1.0, float(den))
    except Exception:  # noqa: BLE001
        fps = 30.0

    ratio = (w / h) if h > 0 else 0.0
    if 0.50 <= ratio <= 0.62:
        aspect_label = "9:16"
    elif 1.65 <= ratio <= 1.90:
        aspect_label = "16:9"
    elif 0.90 <= ratio <= 1.12:
        aspect_label = "1:1"
    else:
        aspect_label = f"{w}x{h}"
    return {
        "width": w,
        "height": h,
        "duration_sec": round(dur, 2),
        "fps": round(fps, 2),
        "aspect_ratio": aspect_label,
    }


def _estimate_avg_cut_length(video_path: Path, duration_sec: float) -> tuple[float, int]:
    """Estimate scene cut count and average shot duration via FFmpeg scene score."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or duration_sec <= 0.5:
        return 2.4, 0
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostats",
                "-i",
                str(video_path),
                "-vf",
                "select='gt(scene,0.28)',showinfo",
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
        # Debounce rapid flash frames (< 0.4s apart)
        cuts: list[float] = []
        for t in pts:
            if not cuts or (t - cuts[-1]) >= 0.4:
                cuts.append(t)
        shot_count = max(1, len(cuts) + 1)
        avg_cut = clamp(duration_sec / shot_count, 0.8, 8.0)
        return round(avg_cut, 2), len(cuts)
    except Exception:  # noqa: BLE001
        return 2.4, 0


def _extract_keyframes(video_path: Path, out_dir: Path, duration_sec: float, count: int = 4) -> list[Path]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or duration_sec <= 0.2:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    # Avoid black frame 0 and final fade frame
    fracs = np.linspace(0.10, 0.88, count)
    for idx, frac in enumerate(fracs):
        ts = max(0.1, duration_sec * float(frac))
        dest = out_dir / f"kf_{idx}.jpg"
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


def _analyze_frame_stats(frame_paths: list[Path]) -> dict[str, Any]:
    if not frame_paths:
        return {"brightness": 0.35, "contrast": 0.22, "letterbox_fraction": 0.0, "dominant_hex": []}

    lumas: list[float] = []
    stds: list[float] = []
    lb_hits = 0
    rgb_samples: list[np.ndarray] = []

    for fp in frame_paths:
        arr = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        lumas.append(float(np.mean(luma)))
        stds.append(float(np.std(luma)))

        h = luma.shape[0]
        band = max(4, int(h * 0.11))
        top_bar = luma[:band, :]
        bot_bar = luma[-band:, :]
        if (float(np.mean(top_bar)) < 0.055 and float(np.std(top_bar)) < 0.03) and (
            float(np.mean(bot_bar)) < 0.055 and float(np.std(bot_bar)) < 0.03
        ):
            lb_hits += 1

        small = arr[::6, ::6, :].reshape(-1, 3)
        rgb_samples.append(small)

    # Fast coarse color quantization for dominant palette
    dom_hex: list[str] = []
    if rgb_samples:
        stacked = np.concatenate(rgb_samples, axis=0)
        bins = (np.clip(stacked * 7.99, 0, 7).astype(np.int32))
        keys = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
        uniq, counts = np.unique(keys, return_counts=True)
        top_idx = np.argsort(counts)[::-1][:4]
        for ti in top_idx:
            mask = keys == uniq[ti]
            mean_rgb = np.clip(np.mean(stacked[mask], axis=0) * 255.0, 0, 255).astype(np.uint8)
            dom_hex.append(f"#{int(mean_rgb[0]):02X}{int(mean_rgb[1]):02X}{int(mean_rgb[2]):02X}")

    return {
        "brightness": round(float(np.mean(lumas)), 3),
        "contrast": round(float(np.mean(stds)), 3),
        "letterbox_fraction": round(lb_hits / max(1, len(frame_paths)), 2),
        "dominant_hex": dom_hex,
    }


def _select_top_reference_keyframes(ref_entries: list[dict[str, Any]], max_total: int = 6) -> list[Path]:
    """Sample evenly across distinct reference videos (prioritizing contrast/sharp visual frames)."""
    picked: list[Path] = []
    if not ref_entries:
        return picked
    round_idx = 0
    while len(picked) < max_total:
        added = False
        for entry in ref_entries:
            kfs = [Path(p) for p in (entry.get("keyframes") or []) if Path(p).exists()]
            if round_idx < len(kfs):
                picked.append(kfs[round_idx])
                added = True
                if len(picked) >= max_total:
                    break
        if not added:
            break
        round_idx += 1
    return picked


def _synthesize_with_gemini(
    ref_entries: list[dict[str, Any]],
    sample_frames: list[Path],
    tech_stats: dict[str, Any],
    base_playbook: dict[str, Any],
    gemini_api_key: str,
) -> Optional[dict[str, Any]]:
    if not gemini_api_key or not sample_frames:
        return None
    try:
        client = make_gemini_client(gemini_api_key)
        pil_images = [Image.open(p).convert("RGB") for p in sample_frames[:6]]
        compact_refs = [
            {
                "file": r["filename"],
                "aspect": r["specs"]["aspect_ratio"],
                "duration_sec": r["specs"]["duration_sec"],
                "avg_cut_sec": r["avg_cut_length_sec"],
                "brightness": r["brightness"],
                "contrast": r["contrast"],
                "palette": r["dominant_hex"],
            }
            for r in ref_entries
        ]
        prompt = (
            "You are synthesizing a unified `master_playbook` across MULTIPLE viral lyric Reel reference videos.\n"
            "Ignore any mobile screen-recording UI (status bars, Like/Comment/Share buttons, handles, captions, nav bars).\n"
            "Do NOT clone any single video—synthesize the BEST shared qualities across ALL references into one cohesive quality bar.\n"
            f"Reference technical stats across {len(ref_entries)} clip(s): {compact_refs}\n"
            f"Aggregate averages: {tech_stats}\n"
            "Default framing MUST remain full-bleed `full_9_16` (zero black-bar letterboxing).\n"
            "Return ONLY valid JSON with these exact keys:\n"
            "{\n"
            '  "synthesized_traits": {\n'
            '    "framing": "...",\n'
            '    "pacing": {"target_avg_cut_sec": 2.4, "cross_dissolve_sec": 0.6, "energy": "...", "rule": "..."},\n'
            '    "typography_hierarchy": {"display_style": "...", "secondary_style": "...", "placement": "...", "rule": "..."},\n'
            '    "active_word_highlight": {"style": "..."},\n'
            '    "color_grading": {"contrast_target": "...", "brightness_range": [0.22, 0.56], "saturation_style": "..."},\n'
            '    "film_texture": {"grain_strength": 0.06, "light_leak_opacity": 0.14, "vignette_strength": 0.42},\n'
            '    "hook_treatment": {"window_sec": 1.8, "rule": "..."},\n'
            '    "outro_polish": {"duration_sec": 1.4, "style": "..."}\n'
            "  },\n"
            '  "recommended_render_defaults": {\n'
            '    "aspect_ratio_mode": "full_9_16",\n'
            '    "cross_dissolve_sec": 0.6,\n'
            '    "grain_strength": 0.06,\n'
            '    "vignette_strength": 0.42,\n'
            '    "glow_intensity": 0.16,\n'
            '    "light_leak_opacity": 0.14,\n'
            '    "ken_burns_zoom": 1.13\n'
            "  }\n"
            "}"
        )
        contents: list[Any] = [prompt, *pil_images]
        for model in gemini_model_candidates():
            try:
                resp = client.models.generate_content(model=model, contents=contents)
                parsed = extract_json_object(getattr(resp, "text", "") or "")
                parsed["_synthesized_with_model"] = model
                return parsed
            except Exception as exc:  # noqa: BLE001
                print(f"[ref_synth] Gemini synthesis failed on '{model}': {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"[ref_synth] Multimodal synthesis skipped: {exc}")
    return None


def run(
    references_dir: Path = Path("assets/references"),
    playbook_out_path: Path = Path("data/master_playbook.json"),
    cache_dir: Path = Path(".cache/ref_frames"),
    drive_cache_dir: Path = Path(".cache/drive_refs"),
    drive_folder_url: str = "",
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """Ingest all references from assets/references/ (+ optional Drive folder) and synthesize master_playbook.json."""
    existing_playbook = load_json(playbook_out_path, default={}) or {}
    drive_url = (drive_folder_url or os.getenv("REF_DRIVE_FOLDER_URL", "")).strip()

    local_refs = sorted(
        p for p in references_dir.glob("*.mp4") if p.is_file() and p.stat().st_size > 20_000
    ) if references_dir.exists() else []
    drive_refs = _download_drive_folder(drive_url, drive_cache_dir) if drive_url else []

    all_videos = list(dict.fromkeys([*local_refs, *drive_refs]))
    if not all_videos:
        print("[ref_synth] No .mp4 files in assets/references/ (or Drive); keeping baseline data/master_playbook.json.")
        return {
            "source_count": 0,
            "playbook_path": str(playbook_out_path),
            "master_playbook": existing_playbook,
            "reference_keyframes": [],
        }

    print(f"[ref_synth] Ingesting {len(all_videos)} reference video(s) from {references_dir} + Drive...")
    ref_entries: list[dict[str, Any]] = []
    for vp in all_videos:
        stem = safe_slug(vp.stem)
        kf_dir = cache_dir / stem
        specs = _probe_video_specs(vp)
        avg_cut, cut_count = _estimate_avg_cut_length(vp, specs["duration_sec"])
        kfs = _extract_keyframes(vp, kf_dir, specs["duration_sec"], count=4)
        stats = _analyze_frame_stats(kfs)
        ref_entries.append(
            {
                "filename": vp.name,
                "stem": stem,
                "size_bytes": vp.stat().st_size,
                "specs": specs,
                "avg_cut_length_sec": avg_cut,
                "cut_count": cut_count,
                "brightness": stats["brightness"],
                "contrast": stats["contrast"],
                "letterbox_fraction": stats["letterbox_fraction"],
                "dominant_hex": stats["dominant_hex"],
                "keyframes": [str(p) for p in kfs],
            }
        )

    tech_stats = {
        "avg_cut_length_sec": round(float(np.mean([r["avg_cut_length_sec"] for r in ref_entries])), 2),
        "avg_brightness": round(float(np.mean([r["brightness"] for r in ref_entries])), 3),
        "avg_contrast": round(float(np.mean([r["contrast"] for r in ref_entries])), 3),
        "letterbox_fraction": round(float(np.mean([r["letterbox_fraction"] for r in ref_entries])), 2),
    }

    top_kfs = _select_top_reference_keyframes(ref_entries, max_total=6)
    synth = _synthesize_with_gemini(ref_entries, top_kfs, tech_stats, existing_playbook, gemini_api_key)

    playbook = dict(existing_playbook)
    playbook["version"] = int(playbook.get("version") or 1)
    playbook["synthesized_at_utc"] = datetime.now(timezone.utc).isoformat()
    playbook["source_count"] = len(ref_entries)
    playbook["default_aspect_ratio_mode"] = "full_9_16"
    playbook["target_score_threshold"] = 10.0
    playbook["technical_stats"] = tech_stats
    playbook["references_analyzed"] = [
        {k: v for k, v in r.items() if k != "keyframes"} for r in ref_entries
    ]

    if synth and isinstance(synth.get("synthesized_traits"), dict):
        playbook["synthesized_traits"] = synth["synthesized_traits"]
        rec = synth.get("recommended_render_defaults") or {}
        playbook["recommended_render_defaults"] = {
            "aspect_ratio_mode": "full_9_16",  # Hard policy: never default to letterbox
            "cross_dissolve_sec": round(clamp(float(rec.get("cross_dissolve_sec") or 0.6), 0.35, 1.0), 2),
            "grain_strength": round(clamp(float(rec.get("grain_strength") or 0.06), 0.02, 0.12), 3),
            "vignette_strength": round(clamp(float(rec.get("vignette_strength") or 0.42), 0.22, 0.65), 2),
            "glow_intensity": round(clamp(float(rec.get("glow_intensity") or 0.16), 0.05, 0.35), 2),
            "light_leak_opacity": round(clamp(float(rec.get("light_leak_opacity") or 0.14), 0.0, 0.30), 2),
            "ken_burns_zoom": round(clamp(float(rec.get("ken_burns_zoom") or 1.13), 1.06, 1.24), 2),
        }
        playbook["synthesis_source"] = f"gemini:{synth.get('_synthesized_with_model', 'unknown')}"
    else:
        # Statistical synthesis from real measured stats across all references
        traits = dict(playbook.get("synthesized_traits") or {})
        pacing = dict(traits.get("pacing") or {})
        pacing["target_avg_cut_sec"] = round(clamp(tech_stats["avg_cut_length_sec"], 1.5, 3.5), 2)
        traits["pacing"] = pacing
        playbook["synthesized_traits"] = traits
        playbook["recommended_render_defaults"] = {
            **dict(playbook.get("recommended_render_defaults") or {}),
            "aspect_ratio_mode": "full_9_16",
            "grain_strength": 0.06,
            "vignette_strength": round(clamp(0.32 + (0.45 - tech_stats["avg_brightness"]) * 0.4, 0.25, 0.58), 2),
            "cross_dissolve_sec": 0.55 if tech_stats["avg_cut_length_sec"] < 2.2 else 0.65,
        }
        playbook["synthesis_source"] = "stats_synthesis"

    save_json(playbook_out_path, playbook)
    print(
        f"[ref_synth] Synthesized {len(ref_entries)} reference(s) -> {playbook_out_path} "
        f"(avg_cut={tech_stats['avg_cut_length_sec']}s, brightness={tech_stats['avg_brightness']}, "
        f"contrast={tech_stats['avg_contrast']}, source={playbook['synthesis_source']})"
    )
    return {
        "source_count": len(ref_entries),
        "playbook_path": str(playbook_out_path),
        "master_playbook": playbook,
        "reference_keyframes": [str(p) for p in top_kfs],
    }
