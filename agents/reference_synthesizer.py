"""Multi-Reference Ingestion & Master Playbook Synthesizer.

Reads ALL reference `.mp4` files from `assets/references/` (plus an optional
public Google Drive folder via `REF_DRIVE_FOLDER_URL`). Extracts keyframes and
technical specs (aspect ratio, avg cut length, brightness, contrast, dominant
palette, and black-bar fraction) from every clip, then synthesizes the strongest
shared traits across the entire set into `data/master_playbook.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import inspect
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

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm"}
MIN_VIDEO_BYTES = 20_000
_IGNORED_REF_FILES = {".gitkeep", "readme.md"}


def _supported_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by the installed callable signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(candidates)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in sig.parameters}


def _normalize_drive_folder_url(drive_url: str) -> str:
    """Normalize common Google Drive folder URL forms into canonical /drive/folders/<id>."""
    url = (drive_url or "").strip()
    if not url:
        return ""
    m = re.search(r"/folders/([a-zA-Z0-9_-]{10,})", url)
    if m:
        return f"https://drive.google.com/drive/folders/{m.group(1)}"
    m_id = re.search(r"[?&]id=([a-zA-Z0-9_-]{10,})", url)
    if m_id and "drive.google.com" in url.lower():
        return f"https://drive.google.com/drive/folders/{m_id.group(1)}"
    if re.fullmatch(r"[a-zA-Z0-9_-]{20,}", url):
        return f"https://drive.google.com/drive/folders/{url}"
    return url


def _is_html_payload(path: Path) -> bool:
    """Detect HTML error/quota/login pages accidentally saved with a video extension."""
    try:
        with path.open("rb") as fh:
            head = fh.read(256).lstrip().lower()
        return head.startswith((b"<!doctype html", b"<html", b"<head", b"<?xml"))
    except OSError:
        return False


def _safe_dest_path(target_dir: Path, entry_path: str, file_id: str) -> Path:
    root = target_dir.resolve()
    raw_rel = (entry_path or "").replace("\\", "/").strip("/")
    parts = [p for p in raw_rel.split("/") if p and p not in {".", ".."}]
    if not parts:
        return root / f"{safe_slug(file_id or 'drive_ref', 48)}.mp4"
    dest = (root / Path(*parts)).resolve()
    try:
        dest.relative_to(root)
    except ValueError:
        return root / f"{safe_slug(file_id or 'drive_ref', 48)}.mp4"
    return dest


def _collect_video_files(directory: Path, *, recursive: bool, source_label: str) -> list[Path]:
    """Collect valid video files case-insensitively and log clear reasons for skipped files."""
    if not directory.exists():
        return []
    iterator = directory.rglob("*") if recursive else directory.glob("*")
    valid: list[Path] = []
    for p in sorted(iterator):
        if not p.is_file():
            continue
        if p.name.lower() in _IGNORED_REF_FILES:
            continue
        suffix = p.suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            print(
                f"[ref_synth] {source_label} SKIPPED '{p.name}': "
                f"unsupported extension '{suffix or '<none>'}' (allowed: {sorted(VIDEO_EXTENSIONS)})"
            )
            continue
        size = p.stat().st_size
        if size <= MIN_VIDEO_BYTES:
            print(
                f"[ref_synth] {source_label} SKIPPED '{p.name}': "
                f"file too small ({size} bytes <= {MIN_VIDEO_BYTES} bytes)"
            )
            continue
        if _is_html_payload(p):
            print(
                f"[ref_synth] {source_label} SKIPPED '{p.name}': "
                "file contains HTML instead of video data (possible Drive quota/permission block)"
            )
            continue
        valid.append(p)
    return valid


def _download_single_drive_file(
    gdown_mod: Any,
    *,
    file_id: str,
    entry_path: str,
    dest: Path,
) -> tuple[bool, str]:
    """Download one Google Drive file by ID with cookie/no-cookie fallback and payload validation."""
    if dest.exists() and dest.stat().st_size > MIN_VIDEO_BYTES and not _is_html_payload(dest):
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[ref_synth] Drive CACHED '{entry_path}' ({size_mb:.2f} MB)")
        return True, "cached"

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_reason = "unknown download error"
    for use_cookies in (True, False):
        if dest.exists():
            dest.unlink(missing_ok=True)
        kwargs = _supported_kwargs(
            gdown_mod.download,
            {
                "id": file_id,
                "output": str(dest),
                "quiet": True,
                "resume": False,
                "use_cookies": use_cookies,
                "timeout": 90,
                "retries": 2,
            },
        )
        try:
            out = gdown_mod.download(**kwargs)
            if not out and not dest.exists():
                last_reason = f"gdown.download returned empty output (use_cookies={use_cookies})"
                continue
            if not dest.exists():
                last_reason = f"output file missing after download (use_cookies={use_cookies})"
                continue
            size = dest.stat().st_size
            if size <= MIN_VIDEO_BYTES:
                dest.unlink(missing_ok=True)
                last_reason = f"downloaded file too small ({size} bytes <= {MIN_VIDEO_BYTES}, use_cookies={use_cookies})"
                continue
            if _is_html_payload(dest):
                dest.unlink(missing_ok=True)
                last_reason = (
                    f"Google Drive returned HTML instead of video (quota/permission/virus-scan block, "
                    f"use_cookies={use_cookies})"
                )
                continue
            size_mb = size / (1024 * 1024)
            print(f"[ref_synth] Drive OK '{entry_path}' ({size_mb:.2f} MB)")
            return True, "downloaded"
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            last_reason = f"{type(exc).__name__}: {exc} (use_cookies={use_cookies})"
    return False, last_reason


def _download_drive_folder(drive_url: str, target_dir: Path) -> list[Path]:
    url = _normalize_drive_folder_url(drive_url)
    if not url:
        print("[ref_synth] REF_DRIVE_FOLDER_URL is empty; skipping Google Drive download.")
        return []
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        import gdown
    except Exception as exc:  # noqa: BLE001
        print(f"[ref_synth] Drive folder download skipped/failed: could not import gdown ({type(exc).__name__}: {exc})")
        return _collect_video_files(target_dir, recursive=True, source_label="Drive")

    gdown_ver = getattr(gdown, "__version__", "unknown")
    print(f"[ref_synth] Syncing public Google Drive reference folder -> {target_dir} (gdown={gdown_ver})...")

    # Phase 1: list folder contents first (skip_download=True) so we can log and isolate per-file failures.
    used_per_file = False
    try:
        list_kwargs = _supported_kwargs(
            gdown.download_folder,
            {
                "url": url,
                "output": str(target_dir),
                "quiet": True,
                "skip_download": True,
                "remaining_ok": True,  # Automatically omitted on gdown >= 7.0 where it was removed.
                "timeout": 60,
                "retries": 2,
            },
        )
        entries = gdown.download_folder(**list_kwargs)
        if isinstance(entries, list) and (
            len(entries) == 0 or all(hasattr(e, "id") and (hasattr(e, "path") or hasattr(e, "local_path")) for e in entries)
        ):
            used_per_file = True
            print(f"[ref_synth] Drive folder listing found {len(entries)} file(s).")
            if not entries:
                print(
                    "[ref_synth] Drive folder returned 0 files — verify sharing is "
                    "'Anyone with the link (Viewer)' and the folder contains video files."
                )
            ok_count = 0
            cached_count = 0
            skipped_count = 0
            failed_count = 0
            for entry in entries:
                file_id = str(getattr(entry, "id", "") or "").strip()
                entry_path = str(getattr(entry, "path", "") or Path(str(getattr(entry, "local_path", ""))).name)
                suffix = Path(entry_path).suffix.lower()
                if suffix not in VIDEO_EXTENSIONS:
                    skipped_count += 1
                    print(
                        f"[ref_synth] Drive SKIPPED '{entry_path}' (id={file_id}): "
                        f"unsupported extension '{suffix or '<none>'}' (allowed: {sorted(VIDEO_EXTENSIONS)})"
                    )
                    continue
                if not file_id:
                    failed_count += 1
                    print(f"[ref_synth] Drive FAILED '{entry_path}': missing Google Drive file id")
                    continue
                dest = _safe_dest_path(target_dir, entry_path, file_id)
                ok, reason = _download_single_drive_file(
                    gdown,
                    file_id=file_id,
                    entry_path=entry_path,
                    dest=dest,
                )
                if ok:
                    if reason == "cached":
                        cached_count += 1
                    else:
                        ok_count += 1
                else:
                    failed_count += 1
                    print(f"[ref_synth] Drive FAILED '{entry_path}' (id={file_id}): {reason}")
            print(
                f"[ref_synth] Drive download summary: ok={ok_count}, cached={cached_count}, "
                f"skipped={skipped_count}, failed={failed_count} (listed={len(entries)})."
            )
        else:
            print(
                f"[ref_synth] Drive listing returned unexpected type ({type(entries).__name__}); "
                "falling back to bulk download_folder."
            )
    except Exception as exc:  # noqa: BLE001
        print(
            f"[ref_synth] Drive listing via skip_download=True failed ({type(exc).__name__}: {exc}); "
            "falling back to bulk download_folder."
        )

    # Phase 2: fallback bulk download if listing mode was unavailable or failed.
    if not used_per_file:
        try:
            bulk_kwargs = _supported_kwargs(
                gdown.download_folder,
                {
                    "url": url,
                    "output": str(target_dir),
                    "quiet": False,
                    "remaining_ok": True,  # Automatically omitted on gdown >= 7.0 where it was removed.
                    "timeout": 90,
                    "retries": 2,
                },
            )
            gdown.download_folder(**bulk_kwargs)
        except Exception as exc:  # noqa: BLE001
            print(f"[ref_synth] Drive bulk download_folder failed: {type(exc).__name__}: {exc}")

    videos = _collect_video_files(target_dir, recursive=True, source_label="Drive")
    if not videos:
        print(
            "[ref_synth] Drive folder yielded 0 usable video files after download attempt "
            "(check folder permissions, file extensions, size threshold, or quota errors above)."
        )
    return videos


def _parse_fps(rate_str: str) -> float:
    raw = str(rate_str or "").strip()
    if not raw:
        return 0.0
    try:
        if "/" in raw:
            num, den = raw.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 0.0
        return float(raw)
    except Exception:  # noqa: BLE001
        return 0.0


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
    r_fps = _parse_fps(vs.get("r_frame_rate"))
    avg_fps = _parse_fps(vs.get("avg_frame_rate"))
    # Android VFR screen recordings often report timebase ticks (e.g. 90000/1) in r_frame_rate.
    if 0.0 < r_fps <= 240.0:
        fps = r_fps
    elif 0.0 < avg_fps <= 240.0:
        fps = avg_fps
    else:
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
            "STRICT STYLE-ONLY RULE: Use these references strictly for visual style (framing, typography, color grading, "
            "grain, vignette, transitions, cut pacing). Do NOT copy, estimate, or mirror their total video duration.\n"
            f"Reference visual/pacing stats across {len(ref_entries)} clip(s): {compact_refs}\n"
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

    local_refs = _collect_video_files(references_dir, recursive=False, source_label="local")
    drive_refs = _download_drive_folder(drive_url, drive_cache_dir) if drive_url else []

    all_videos = list(dict.fromkeys([*local_refs, *drive_refs]))
    if not all_videos:
        print(
            "[ref_synth] No usable video files in assets/references/ (or Drive); "
            "keeping baseline data/master_playbook.json."
        )
        return {
            "source_count": 0,
            "playbook_path": str(playbook_out_path),
            "master_playbook": existing_playbook,
            "reference_keyframes": [],
            "reference_videos": [],
        }

    print(f"[ref_synth] Ingesting {len(all_videos)} reference video(s) from {references_dir} + Drive...")
    ref_entries: list[dict[str, Any]] = []
    for vp in all_videos:
        try:
            stem = safe_slug(vp.stem)
            kf_dir = cache_dir / stem
            specs = _probe_video_specs(vp)
            if shutil.which("ffprobe") and (specs["width"] <= 0 or specs["height"] <= 0 or specs["duration_sec"] <= 0.2):
                print(
                    f"[ref_synth] SKIPPED '{vp.name}': invalid video stream "
                    f"(width={specs['width']}, height={specs['height']}, duration_sec={specs['duration_sec']})"
                )
                continue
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
                    "video_path": str(vp),
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[ref_synth] SKIPPED '{vp.name}': failed to probe/analyze ({type(exc).__name__}: {exc})")

    if not ref_entries:
        print(
            "[ref_synth] All candidate reference video(s) failed validation; "
            "keeping baseline data/master_playbook.json."
        )
        return {
            "source_count": 0,
            "playbook_path": str(playbook_out_path),
            "master_playbook": existing_playbook,
            "reference_keyframes": [],
            "reference_videos": [],
        }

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
    playbook["target_score_threshold"] = 9.3
    playbook["duration_policy"] = "style_only_ignore_reference_total_duration"
    playbook["technical_stats"] = tech_stats
    # Strip total video duration and local paths so reference clip length is never mirrored downstream;
    # cut pacing is preserved via avg_cut_length_sec.
    playbook["references_analyzed"] = [
        {
            **{k: v for k, v in r.items() if k not in {"keyframes", "specs", "video_path"}},
            "specs": {sk: sv for sk, sv in (r.get("specs") or {}).items() if sk != "duration_sec"},
        }
        for r in ref_entries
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
    # Order reference videos so the critic's ~20s slice picks a clean, dynamic clip first.
    ranked_videos = [
        str(r["video_path"])
        for r in sorted(
            ref_entries,
            key=lambda x: (
                float(x.get("letterbox_fraction") or 0.0),
                abs(float(x.get("avg_cut_length_sec") or 2.4) - 2.4),
                -min(float((x.get("specs") or {}).get("duration_sec") or 0.0), 20.0),
            ),
        )
        if r.get("video_path") and Path(str(r["video_path"])).exists()
    ]
    return {
        "source_count": len(ref_entries),
        "playbook_path": str(playbook_out_path),
        "master_playbook": playbook,
        "reference_keyframes": [str(p) for p in top_kfs],
        "reference_videos": ranked_videos,
    }
