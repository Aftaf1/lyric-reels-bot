"""Programmatic Reference Blueprint Extractor & Side-by-Side Diff Gate (zero paid APIs).

Uses `ffmpeg` / `ffprobe` + Pillow + NumPy (and OpenCV `cv2` opportunistically when installed)
to replace text-only reference summaries with measurable visual/pacing blueprints for:
  - Drive style reference MP4 -> `drive_blueprint.json`
  - Viral/trending Reel MP4 -> `viral_blueprint.json`
  - Rendered output MP4 -> `rendered_blueprint.json`

Extracted metrics:
  a) `cut_timestamps` & `cuts_per_min` (scene-change detection)
  b) `avg_shot_duration_sec`
  c) `dominant_palette` (exact hex codes + per-second luminance/contrast curves)
  d) `motion_energy_curve` (per-second frame-to-frame optical/pixel diff)
  e) `text_zone_ratio` & `layout_safe_zones`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except Exception:  # noqa: BLE001
    cv2 = None

from agents.utils import clamp, load_json, parse_hex_color, save_json

DEFAULT_DRIVE_BLUEPRINT_PATH = Path("output/drive_blueprint.json")
DEFAULT_VIRAL_BLUEPRINT_PATH = Path("output/viral_blueprint.json")
DEFAULT_RENDERED_BLUEPRINT_PATH = Path("output/rendered_blueprint.json")
DEFAULT_BLUEPRINT_DIFF_PATH = Path("output/blueprint_diff.json")

SAMPLE_W = 160
SAMPLE_H = 284
MAX_ANALYSIS_SEC = 50.0
SCENE_THRESHOLD = 0.28
MIN_CUT_GAP_SEC = 0.35

# Hard cap applied whenever rendered MP4 fails structural diff vs Drive or viral blueprint.
BLUEPRINT_DIFF_SCORE_CAP = 6.2
MISSING_DRIVE_BLUEPRINT_CAP = 6.5


def _rgb_to_hex(rgb: tuple[int, int, int] | list[int] | np.ndarray) -> str:
    r = int(clamp(float(rgb[0]), 0, 255))
    g = int(clamp(float(rgb[1]), 0, 255))
    b = int(clamp(float(rgb[2]), 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


def _rel_luminance(rgb: tuple[int, int, int] | list[int] | np.ndarray) -> float:
    return float((0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])) / 255.0)


def _saturation(rgb: tuple[int, int, int] | list[int] | np.ndarray) -> float:
    r, g, b = float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    if mx <= 1e-6:
        return 0.0
    return (mx - mn) / mx


def _contrast_ratio(hex_a: str, hex_b: str) -> float:
    la = _rel_luminance(parse_hex_color(hex_a))
    lb = _rel_luminance(parse_hex_color(hex_b))
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _probe_video_specs(video_path: Path) -> dict[str, Any]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {"duration_sec": 0.0, "width": 0, "height": 0, "fps": 30.0}
    try:
        out = subprocess.check_output(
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
            stderr=subprocess.DEVNULL,
            timeout=25,
        )
        data = json.loads(out or "{}")
        streams = data.get("streams") or []
        vs = next((s for s in streams if s.get("codec_type") == "video"), {}) or {}
        dur = float((data.get("format") or {}).get("duration") or vs.get("duration") or 0.0)
        width = int(vs.get("width") or 0)
        height = int(vs.get("height") or 0)
        fps = 30.0
        for key in ("r_frame_rate", "avg_frame_rate"):
            raw = str(vs.get(key) or "").strip()
            if "/" in raw:
                num, den = raw.split("/", 1)
                if float(den or 0) > 0:
                    cand = float(num) / float(den)
                    if 1.0 <= cand <= 240.0:
                        fps = cand
                        break
        return {
            "duration_sec": round(max(0.0, dur), 3),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
        }
    except Exception:  # noqa: BLE001
        return {"duration_sec": 0.0, "width": 0, "height": 0, "fps": 30.0}


def _detect_scene_cuts_ffmpeg(
    video_path: Path,
    max_sec: float,
    threshold: float = SCENE_THRESHOLD,
) -> list[float]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return []
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostats",
                "-hide_banner",
                "-t",
                f"{max_sec:.3f}",
                "-i",
                str(video_path),
                "-vf",
                f"select='gt(scene,{threshold:.2f})',showinfo",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        raw_times = [
            float(m.group(1))
            for m in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr or "")
        ]
        return _dedup_cut_times(raw_times, max_sec)
    except Exception:  # noqa: BLE001
        return []


def _dedup_cut_times(times: list[float], max_sec: float, min_gap: float = MIN_CUT_GAP_SEC) -> list[float]:
    cleaned: list[float] = []
    for t in sorted(times):
        if t < 0.25 or t > max_sec - 0.15:
            continue
        if not cleaned or (t - cleaned[-1]) >= min_gap:
            cleaned.append(round(float(t), 3))
    return cleaned


def _sample_rgb_frames_ffmpeg(
    video_path: Path,
    sample_fps: float,
    max_sec: float,
    w: int = SAMPLE_W,
    h: int = SAMPLE_H,
) -> np.ndarray:
    """Decode compact raw RGB24 frames via ffmpeg pipe into shape (N, h, w, 3)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return np.empty((0, h, w, 3), dtype=np.uint8)
    try:
        cmd = [
            ffmpeg_bin,
            "-nostats",
            "-loglevel",
            "error",
            "-t",
            f"{max_sec:.3f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps:.3f},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=60)
        frame_bytes = w * h * 3
        n = len(raw) // frame_bytes
        if n <= 0:
            return np.empty((0, h, w, 3), dtype=np.uint8)
        arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8)
        return arr.reshape((n, h, w, 3))
    except Exception:  # noqa: BLE001
        return np.empty((0, h, w, 3), dtype=np.uint8)


def _detect_cuts_from_frames(frames: np.ndarray, sample_fps: float, max_sec: float) -> list[float]:
    """Fallback cut detection using frame-to-frame L1/histogram spike detection."""
    n = len(frames)
    if n < 3 or sample_fps <= 0:
        return []
    diffs: list[float] = []
    for i in range(1, n):
        prev = frames[i - 1].astype(np.float32)
        curr = frames[i].astype(np.float32)
        l1 = float(np.mean(np.abs(curr - prev)) / 255.0)
        # Coarse 8-bin RGB histogram diff catches hard color/scene switches even at low resolution
        hist_diff = 0.0
        for ch in range(3):
            hp, _ = np.histogram(prev[:, :, ch], bins=8, range=(0, 255), density=True)
            hc, _ = np.histogram(curr[:, :, ch], bins=8, range=(0, 255), density=True)
            hist_diff += float(np.sum(np.abs(hc - hp)))
        hist_diff /= 6.0
        diffs.append(0.55 * l1 + 0.45 * hist_diff)

    arr = np.asarray(diffs, dtype=np.float32)
    thresh = max(0.24, float(np.mean(arr) + 2.0 * np.std(arr)))
    peaks = [
        (i + 1) / sample_fps
        for i in range(len(arr))
        if arr[i] >= thresh
        and (i == 0 or arr[i] >= arr[i - 1])
        and (i == len(arr) - 1 or arr[i] >= arr[i + 1])
    ]
    return _dedup_cut_times(peaks, max_sec)


def _lift_hex_min_luma(hex_color: str, min_luma: float, sat_boost: float = 1.24) -> str:
    """Lift a dark color toward min_luma while preserving hue direction for readable editorial contrast."""
    r, g, b = [float(v) for v in parse_hex_color(hex_color)]
    cur = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    if cur >= min_luma:
        return _rgb_to_hex((r, g, b))
    # Preserve chromatic ratios while pushing away from pure black so hue stays faithful.
    mean_rgb = (r + g + b) / 3.0
    r = mean_rgb + (r - mean_rgb) * sat_boost
    g = mean_rgb + (g - mean_rgb) * sat_boost
    b = mean_rgb + (b - mean_rgb) * sat_boost
    r, g, b = max(0.0, r), max(0.0, g), max(0.0, b)
    cur2 = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    if cur2 < 0.03:
        # Neutral charcoal with no hue: lift warmly toward antique parchment-gold.
        return _rgb_to_hex((int(min_luma * 255 * 1.12), int(min_luma * 255 * 0.96), int(min_luma * 255 * 0.74)))
    gain = min_luma / max(cur2, 1e-4)
    return _rgb_to_hex((min(255, int(round(r * gain))), min(255, int(round(g * gain))), min(255, int(round(b * gain)))))


def _map_palette_slots(rgb_candidates: list[tuple[tuple[int, int, int], float]]) -> dict[str, str]:
    """Map quantized RGB clusters to bg/primary/secondary/text/accent without crushing dark refs to black."""
    by_lum = sorted(rgb_candidates, key=lambda item: _rel_luminance(item[0]))
    bg_hex = _rgb_to_hex(by_lum[0][0])
    bg_is_dark = _rel_luminance(parse_hex_color(bg_hex)) < 0.35

    brightest_hex = _rgb_to_hex(by_lum[-1][0])
    text_hex = brightest_hex if _contrast_ratio(bg_hex, brightest_hex) >= 4.5 else "#F8F3EA"
    if _rel_luminance(parse_hex_color(bg_hex)) > 0.72 and _contrast_ratio(bg_hex, "#141216") >= 4.5:
        text_hex = "#141216"

    # Prefer saturated colors that are actually visible against dark backgrounds before falling back to lifting.
    visible_pool = [item for item in rgb_candidates if _rel_luminance(item[0]) >= (0.18 if bg_is_dark else 0.0)]
    rank_pool = visible_pool if visible_pool else rgb_candidates
    by_sat = sorted(rank_pool, key=lambda item: _saturation(item[0]) * 0.75 + _rel_luminance(item[0]) * 0.25, reverse=True)
    primary_hex = _rgb_to_hex(by_sat[0][0])
    secondary_hex = _rgb_to_hex(by_sat[1][0]) if len(by_sat) > 1 else _rgb_to_hex(by_lum[min(1, len(by_lum) - 1)][0])
    accent_hex = _rgb_to_hex(by_sat[0][0])

    if bg_is_dark:
        primary_hex = _lift_hex_min_luma(primary_hex, 0.44, sat_boost=1.28)
        secondary_hex = _lift_hex_min_luma(secondary_hex, 0.30, sat_boost=1.18)
        accent_hex = _lift_hex_min_luma(accent_hex, 0.50, sat_boost=1.32)
        if _contrast_ratio(bg_hex, text_hex) < 4.5:
            text_hex = "#F8F3EA"
    return {
        "bg": bg_hex,
        "primary": primary_hex,
        "secondary": secondary_hex,
        "text": text_hex,
        "accent": accent_hex,
    }


def _extract_dominant_palette(frames: np.ndarray, sample_fps: float) -> dict[str, Any]:
    """Extract top exact hex colors, contrast-safe mapped palette, and per-second luminance/contrast curves."""
    if len(frames) == 0:
        return {
            "hex_colors": [],
            "mapped_palette": {
                "bg": "#0D0B0E",
                "primary": "#B8944A",
                "secondary": "#5B212A",
                "text": "#F8F3EA",
                "accent": "#E3C070",
            },
            "luminance_curve": [],
            "contrast_curve": [],
            "avg_luminance": 0.0,
            "avg_contrast": 0.0,
        }

    # Subsample up to 16 frames across the video into a mosaic for fast Pillow MEDIANCUT quantization
    step = max(1, len(frames) // 16)
    chosen = frames[::step][:16]
    # Flatten to (N_pixels, 3) then shape into a compact square-ish RGB image for Pillow quantize
    pixels = chosen.reshape(-1, 3)
    px_step = max(1, len(pixels) // 16000)
    compact = pixels[::px_step]
    side = int(np.floor(np.sqrt(len(compact))))
    side = max(16, side)
    mosaic = Image.fromarray(compact[: side * side].reshape(side, side, 3), mode="RGB")
    quant = mosaic.quantize(colors=6, method=Image.Quantize.MEDIANCUT)
    pal_raw = quant.getpalette() or []
    counts = sorted(quant.getcolors(maxcolors=256) or [], reverse=True)
    total_px = float(sum(c for c, _ in counts) or 1.0)

    hex_entries: list[dict[str, Any]] = []
    rgb_candidates: list[tuple[tuple[int, int, int], float]] = []
    for cnt, idx in counts[:5]:
        base = idx * 3
        if base + 2 >= len(pal_raw):
            continue
        rgb = (int(pal_raw[base]), int(pal_raw[base + 1]), int(pal_raw[base + 2]))
        hex_code = _rgb_to_hex(rgb)
        share = round(float(cnt) / total_px, 3)
        hex_entries.append({"hex": hex_code, "share": share})
        rgb_candidates.append((rgb, share))

    if not rgb_candidates:
        rgb_candidates = [((13, 11, 14), 0.5), ((184, 148, 74), 0.25), ((248, 243, 234), 0.25)]
        hex_entries = [{"hex": _rgb_to_hex(r), "share": s} for r, s in rgb_candidates]

    mapped_palette = _map_palette_slots(rgb_candidates)

    # Per-second luminance & RMS contrast curves
    gray = 0.2126 * frames[:, :, :, 0].astype(np.float32) + 0.7152 * frames[:, :, :, 1].astype(np.float32) + 0.0722 * frames[:, :, :, 2].astype(np.float32)
    gray /= 255.0
    per_frame_luma = np.mean(gray, axis=(1, 2))
    per_frame_contrast = np.std(gray, axis=(1, 2))

    sec_bins = max(1, int(np.ceil(len(frames) / max(0.5, sample_fps))))
    luma_curve: list[float] = []
    contrast_curve: list[float] = []
    for s in range(sec_bins):
        lo = int(round(s * sample_fps))
        hi = int(round((s + 1) * sample_fps))
        hi = max(lo + 1, min(len(frames), hi))
        if lo >= len(frames):
            break
        luma_curve.append(round(float(np.mean(per_frame_luma[lo:hi])), 3))
        contrast_curve.append(round(float(np.mean(per_frame_contrast[lo:hi])), 3))

    return {
        "hex_colors": hex_entries,
        "mapped_palette": mapped_palette,
        "luminance_curve": luma_curve,
        "contrast_curve": contrast_curve,
        "avg_luminance": round(float(np.mean(per_frame_luma)), 3),
        "avg_contrast": round(float(np.mean(per_frame_contrast)), 3),
    }


def _extract_motion_energy_curve(frames: np.ndarray, sample_fps: float) -> dict[str, Any]:
    """Compute per-second frame-to-frame optical flow (when OpenCV present) or pixel diff."""
    n = len(frames)
    if n < 2:
        return {
            "motion_energy_curve": [],
            "avg_motion_energy": 0.0,
            "peak_motion_energy": 0.0,
            "first_2s_motion_energy": 0.0,
            "method": "none",
        }

    gray_u8 = (
        0.2126 * frames[:, :, :, 0].astype(np.float32)
        + 0.7152 * frames[:, :, :, 1].astype(np.float32)
        + 0.0722 * frames[:, :, :, 2].astype(np.float32)
    ).astype(np.uint8)

    use_cv2 = cv2 is not None
    per_step: list[float] = []
    for i in range(1, n):
        prev = gray_u8[i - 1]
        curr = gray_u8[i]
        pixel_diff = float(np.mean(np.abs(curr.astype(np.float32) - prev.astype(np.float32))) / 255.0)
        if use_cv2:
            try:
                flow = cv2.calcOpticalFlowFarneback(
                    prev, curr, None, 0.5, 2, 11, 2, 5, 1.1, 0
                )
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                opt_energy = float(clamp(np.mean(mag) / 14.0, 0.0, 1.0))
                per_step.append(0.55 * pixel_diff + 0.45 * opt_energy)
                continue
            except Exception:  # noqa: BLE001
                use_cv2 = False
        per_step.append(pixel_diff)

    step_arr = np.asarray(per_step, dtype=np.float32)
    sec_bins = max(1, int(np.ceil(n / max(0.5, sample_fps))))
    curve: list[float] = []
    for s in range(sec_bins):
        lo = max(0, int(round(s * sample_fps)) - (0 if s == 0 else 1))
        hi = min(len(step_arr), max(lo + 1, int(round((s + 1) * sample_fps)) - 1))
        if lo >= len(step_arr):
            break
        curve.append(round(float(np.mean(step_arr[lo:hi])), 4))

    first_2s = float(np.mean(curve[:2])) if curve else 0.0
    return {
        "motion_energy_curve": curve,
        "avg_motion_energy": round(float(np.mean(step_arr)), 4),
        "peak_motion_energy": round(float(np.max(step_arr)), 4),
        "first_2s_motion_energy": round(first_2s, 4),
        "method": "opencv_farneback+pixel_diff" if use_cv2 else "pixel_diff",
    }


def _extract_text_zone_and_safe_zones(frames: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Estimate overlaid lyric/text zone ratio & layout safe zones from crisp edge density bands."""
    if len(frames) == 0:
        return 0.22, {
            "top_pct": 16,
            "bottom_pct": 18,
            "left_pct": 10,
            "right_pct": 10,
            "primary_text_band": "center",
            "vertical_center_pct": 50,
            "band_edge_density": {},
        }

    step = max(1, len(frames) // 12)
    sample = frames[::step][:12].astype(np.float32)
    gray = 0.2126 * sample[:, :, :, 0] + 0.7152 * sample[:, :, :, 1] + 0.0722 * sample[:, :, :, 2]

    # Sharp horizontal & vertical edges approximate crisp rendered typography regions
    gx = np.abs(np.diff(gray, axis=2, prepend=gray[:, :, :1]))
    gy = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1, :]))
    edge_map = np.mean((gx + gy) / 510.0, axis=0)  # (H, W)
    strong_thresh = max(0.08, float(np.mean(edge_map) + 0.85 * np.std(edge_map)))
    strong_mask = (edge_map >= strong_thresh).astype(np.float32)

    h, w = edge_map.shape
    bands = [
        ("top", 0.0, 0.22),
        ("upper_mid", 0.22, 0.42),
        ("center", 0.42, 0.62),
        ("lower_mid", 0.62, 0.78),
        ("bottom", 0.78, 1.0),
    ]
    band_scores: dict[str, float] = {}
    for name, y0, y1 in bands:
        r0, r1 = int(h * y0), max(int(h * y0) + 1, int(h * y1))
        band_scores[name] = round(float(np.mean(edge_map[r0:r1, int(w * 0.08) : int(w * 0.92)])), 4)

    # Prefer interior vertical bands (exclude top/bottom phone UI chrome)
    interior = {k: band_scores[k] for k in ("upper_mid", "center", "lower_mid")}
    primary_band = max(interior, key=lambda k: interior[k])
    band_center_map = {"upper_mid": 36, "center": 50, "lower_mid": 66}

    # Text zone ratio = fraction of interior frame carrying concentrated strong edges
    interior_mask = strong_mask[int(h * 0.14) : int(h * 0.84), int(w * 0.08) : int(w * 0.92)]
    text_zone_ratio = round(clamp(float(np.mean(interior_mask)), 0.05, 0.85), 3)

    # Safe horizontal margins from columns with non-trivial activity
    col_density = np.mean(strong_mask[int(h * 0.18) : int(h * 0.82), :], axis=0)
    active_cols = np.where(col_density >= max(0.05, float(np.max(col_density) * 0.35)))[0]
    if len(active_cols) >= 4:
        left_pct = int(clamp((active_cols[0] / w) * 100.0, 7, 18))
        right_pct = int(clamp(((w - 1 - active_cols[-1]) / w) * 100.0, 7, 18))
    else:
        left_pct, right_pct = 10, 10

    safe_zones = {
        "top_pct": 16,
        "bottom_pct": 18,
        "left_pct": left_pct,
        "right_pct": right_pct,
        "primary_text_band": primary_band,
        "vertical_center_pct": band_center_map[primary_band],
        "band_edge_density": band_scores,
    }
    return text_zone_ratio, safe_zones


def _extract_visual_density(frames: np.ndarray) -> dict[str, Any]:
    """Aspect 2: Estimate visual subject/asset density, foreground coverage, and texture variance."""
    if len(frames) == 0:
        return {
            "foreground_coverage_ratio": 0.0,
            "subject_density_score": 0.0,
            "avg_texture_variance": 0.0,
            "density_band": "minimal",
        }
    step = max(1, len(frames) // 12)
    sample = frames[::step][:12].astype(np.float32) / 255.0
    coverages: list[float] = []
    tex_vars: list[float] = []
    for frm in sample:
        # Frame border median approximates background plate color.
        border = np.concatenate(
            [frm[:8, :, :].reshape(-1, 3), frm[-8:, :, :].reshape(-1, 3), frm[:, :8, :].reshape(-1, 3), frm[:, -8:, :].reshape(-1, 3)],
            axis=0,
        )
        bg_med = np.median(border, axis=0)
        dist = np.sqrt(np.sum((frm - bg_med) ** 2, axis=2))
        gray = 0.2126 * frm[:, :, 0] + 0.7152 * frm[:, :, 1] + 0.0722 * frm[:, :, 2]
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge = gx + gy
        fg_mask = (dist > 0.14) | (edge > 0.12)
        coverages.append(float(np.mean(fg_mask)))
        tex_vars.append(float(np.var(gray) + np.mean(edge) * 0.5))

    cov = round(clamp(float(np.mean(coverages)), 0.0, 1.0), 3)
    tvar = round(clamp(float(np.mean(tex_vars)), 0.0, 1.0), 4)
    score = round(clamp(0.62 * cov + 0.38 * clamp(tvar / 0.16, 0.0, 1.0), 0.0, 1.0), 3)
    band = "layered_collage" if score >= 0.58 else ("balanced" if score >= 0.30 else "minimal")
    return {
        "foreground_coverage_ratio": cov,
        "subject_density_score": score,
        "avg_texture_variance": tvar,
        "density_band": band,
    }


def _extract_depth_motion_profile(frames: np.ndarray, sample_fps: float) -> dict[str, Any]:
    """Aspect 3: Estimate parallax speed (center vs border motion) and per-second scale-breathing curve."""
    n = len(frames)
    if n < 2:
        return {
            "parallax_speed": 0.0,
            "center_vs_border_ratio": 1.0,
            "scale_breathing_curve": [],
            "has_parallax_depth": False,
        }
    gray = (
        0.2126 * frames[:, :, :, 0].astype(np.float32)
        + 0.7152 * frames[:, :, :, 1].astype(np.float32)
        + 0.0722 * frames[:, :, :, 2].astype(np.float32)
    ) / 255.0
    h, w = gray.shape[1], gray.shape[2]
    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.20), int(w * 0.80)
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[y0:y1, x0:x1] = True
    border_mask = ~center_mask

    c_diffs: list[float] = []
    b_diffs: list[float] = []
    breath_steps: list[float] = []
    for i in range(1, n):
        diff = np.abs(gray[i] - gray[i - 1])
        c_m = float(np.mean(diff[center_mask]))
        b_m = float(np.mean(diff[border_mask]))
        c_diffs.append(c_m)
        b_diffs.append(b_m)
        # Signed zoom-breathing proxy: change in radial center-edge energy contrast.
        e_prev = float(np.std(gray[i - 1, y0:y1, x0:x1]))
        e_curr = float(np.std(gray[i, y0:y1, x0:x1]))
        breath_steps.append(round(clamp((e_curr - e_prev) * 4.0 + c_m * 2.5, -1.0, 1.0), 4))

    c_avg = float(np.mean(c_diffs))
    b_avg = float(np.mean(b_diffs))
    ratio = round(clamp(c_avg / max(1e-4, b_avg) if b_avg > 1e-4 else (1.0 if c_avg <= 1e-4 else 2.5), 0.0, 4.0), 3)
    parallax_speed = round(clamp(abs(c_avg - b_avg) * 6.0 + max(c_avg, b_avg) * 2.0, 0.0, 1.0), 4)
    has_depth = bool(c_avg >= 0.008 and (ratio >= 1.18 or abs(c_avg - b_avg) >= 0.004))

    sec_bins = max(1, int(np.ceil(n / max(0.5, sample_fps))))
    curve: list[float] = []
    for s in range(sec_bins):
        lo = max(0, int(round(s * sample_fps)) - (0 if s == 0 else 1))
        hi = min(len(breath_steps), max(lo + 1, int(round((s + 1) * sample_fps)) - 1))
        if lo >= len(breath_steps):
            break
        curve.append(round(float(np.mean(breath_steps[lo:hi])), 4))

    return {
        "parallax_speed": parallax_speed,
        "center_vs_border_ratio": ratio,
        "scale_breathing_curve": curve,
        "has_parallax_depth": has_depth,
    }


def _classify_transitions(
    frames: np.ndarray,
    cut_timestamps: list[float],
    sample_fps: float,
) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    """Aspect 4: Classify each detected cut into hard_cut, whip_pan, flash, or zoom_punch."""
    counts = {"hard_cut": 0, "whip_pan": 0, "flash": 0, "zoom_punch": 0}
    if len(frames) < 3 or not cut_timestamps or sample_fps <= 0:
        return [], counts, "hard_cut"

    gray = (
        0.2126 * frames[:, :, :, 0].astype(np.float32)
        + 0.7152 * frames[:, :, :, 1].astype(np.float32)
        + 0.0722 * frames[:, :, :, 2].astype(np.float32)
    ) / 255.0
    h, w = gray.shape[1], gray.shape[2]
    transitions: list[dict[str, Any]] = []
    for t_c in cut_timestamps:
        idx = int(clamp(round(t_c * sample_fps), 1, len(frames) - 1))
        lo = max(0, idx - 1)
        hi = min(len(frames) - 1, idx + 1)
        win_luma = [float(np.mean(gray[k])) for k in range(lo, hi + 1)]
        adj_luma = 0.5 * (win_luma[0] + win_luma[-1])
        peak_luma = max(win_luma)

        prev_f = gray[max(0, idx - 1)]
        curr_f = gray[idx]
        diff_f = np.abs(curr_f - prev_f)
        intensity = round(clamp(float(np.mean(diff_f)) * 2.5, 0.0, 1.0), 3)

        # Horizontal vs vertical gradient energy difference detects whip-pan motion blur.
        gx = float(np.mean(np.abs(np.diff(curr_f, axis=1))))
        gy = float(np.mean(np.abs(np.diff(curr_f, axis=0))))
        center_diff = float(np.mean(diff_f[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)]))
        outer_diff = max(1e-4, float(np.mean(diff_f)))

        # OpenCV directional flow boost when available
        horiz_flow_ratio = 0.0
        if cv2 is not None:
            try:
                p_u8 = (prev_f * 255.0).astype(np.uint8)
                c_u8 = (curr_f * 255.0).astype(np.uint8)
                flow = cv2.calcOpticalFlowFarneback(p_u8, c_u8, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                fx = float(np.mean(np.abs(flow[..., 0])))
                fy = float(np.mean(np.abs(flow[..., 1])))
                horiz_flow_ratio = fx / max(1e-4, fy)
            except Exception:  # noqa: BLE001
                horiz_flow_ratio = 0.0

        if (peak_luma - adj_luma) >= 0.16 or peak_luma >= 0.80:
            t_type = "flash"
        elif horiz_flow_ratio >= 1.55 or (gy > 1e-4 and (gx / gy) >= 1.45 and intensity >= 0.22):
            t_type = "whip_pan"
        elif (center_diff / outer_diff) >= 1.28 and intensity >= 0.18:
            t_type = "zoom_punch"
        else:
            t_type = "hard_cut"
        counts[t_type] += 1
        transitions.append({"time_sec": round(float(t_c), 3), "type": t_type, "intensity": intensity})

    dominant = max(counts, key=lambda k: counts[k]) if any(counts.values()) else "hard_cut"
    return transitions, counts, dominant


def _extract_audio_transients(video_path: Path, max_sec: float) -> tuple[list[dict[str, Any]], list[float]]:
    """Aspect 7: Detect audio transient peaks & classify starter SFX cues via ffmpeg PCM extraction."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return [], []
    sr = 11025
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostats",
                "-loglevel",
                "error",
                "-t",
                f"{max_sec:.3f}",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        raw = proc.stdout or b""
        if proc.returncode != 0 or len(raw) < sr * 4 // 4:
            return [], []
        samples = np.frombuffer(raw, dtype=np.float32)
        hop = int(sr * 0.04)  # 40ms frames
        n_frames = len(samples) // hop
        if n_frames < 8:
            return [], []
        frames = samples[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
        thresh = float(np.mean(flux) + 1.35 * np.std(flux))
        if thresh <= 1e-4:
            return [], []

        peaks_idx: list[int] = []
        min_gap_frames = max(1, int(round(0.35 / 0.04)))
        for i in range(1, n_frames - 1):
            if flux[i] > thresh and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
                if not peaks_idx or (i - peaks_idx[-1]) >= min_gap_frames:
                    peaks_idx.append(i)
        max_flux = float(np.max(flux) or 1.0)
        freqs = np.fft.rfftfreq(hop, d=1.0 / sr)
        low_mask = freqs <= 180.0
        high_mask = freqs >= 2200.0

        sfx_events: list[dict[str, Any]] = []
        peak_times: list[float] = []
        for idx in peaks_idx[:24]:
            ts = round(idx * 0.04, 3)
            if ts > max_sec:
                break
            strength = round(clamp(float(flux[idx]) / max_flux, 0.1, 1.0), 3)
            spec = np.abs(np.fft.rfft(frames[idx] * np.hanning(hop)))
            tot_e = float(np.sum(spec) + 1e-8)
            low_ratio = float(np.sum(spec[low_mask]) / tot_e)
            high_ratio = float(np.sum(spec[high_mask]) / tot_e)
            pre_slope = float(rms[idx] - float(np.mean(rms[max(0, idx - 6) : idx]))) if idx >= 2 else 0.0

            if low_ratio >= 0.42:
                kind = "sub_hit"
            elif high_ratio >= 0.30:
                kind = "paper_flip"
            elif pre_slope >= thresh * 1.1:
                kind = "riser"
            else:
                kind = "whoosh"
            peak_times.append(ts)
            sfx_events.append({"time_sec": ts, "strength": strength, "sfx_kind": kind})
        return sfx_events, peak_times
    except Exception:  # noqa: BLE001
        return [], []


def extract_blueprint(
    video_path: Path,
    out_json: Optional[Path] = None,
    *,
    role: str = "reference",
    sample_fps: float = 4.0,
    max_sec: float = MAX_ANALYSIS_SEC,
    scene_threshold: float = SCENE_THRESHOLD,
) -> dict[str, Any]:
    """Extract measurable 7-aspect editing, depth, transition, color, motion, layout, and SFX blueprint from an MP4."""
    vpath = Path(video_path)
    if not vpath.exists() or not vpath.is_file():
        raise FileNotFoundError(f"Video file not found for blueprint extraction: {vpath}")

    specs = _probe_video_specs(vpath)
    total_dur = float(specs.get("duration_sec") or 0.0)
    analyzed_dur = min(total_dur, max_sec) if total_dur > 0 else max_sec

    frames = _sample_rgb_frames_ffmpeg(vpath, sample_fps=sample_fps, max_sec=analyzed_dur)
    if total_dur <= 0.0 and len(frames) > 0:
        analyzed_dur = round(len(frames) / max(0.5, sample_fps), 3)
        specs["duration_sec"] = analyzed_dur

    cuts_ffmpeg = _detect_scene_cuts_ffmpeg(vpath, max_sec=analyzed_dur, threshold=scene_threshold)
    cuts_frames = _detect_cuts_from_frames(frames, sample_fps=sample_fps, max_sec=analyzed_dur)
    # Use ffmpeg scene detector when it detects cuts; fall back to frame L1/histogram spikes when needed
    cut_timestamps = cuts_ffmpeg if len(cuts_ffmpeg) >= len(cuts_frames) else cuts_frames
    cut_method = "ffmpeg_scene" if len(cuts_ffmpeg) >= len(cuts_frames) and cuts_ffmpeg else (
        "frame_hist_l1" if cuts_frames else "ffmpeg_scene"
    )

    cuts_per_min = round((len(cut_timestamps) / max(1.0, analyzed_dur)) * 60.0, 2)
    boundaries = [0.0, *cut_timestamps, analyzed_dur]
    shot_durs = [max(0.1, boundaries[i + 1] - boundaries[i]) for i in range(len(boundaries) - 1)]
    avg_shot_duration_sec = round(float(sum(shot_durs) / max(1, len(shot_durs))), 2)

    visual_density = _extract_visual_density(frames)
    depth_motion_profile = _extract_depth_motion_profile(frames, sample_fps=sample_fps)
    transition_types, transition_counts, dominant_transition = _classify_transitions(frames, cut_timestamps, sample_fps=sample_fps)
    dominant_palette = _extract_dominant_palette(frames, sample_fps=sample_fps)
    motion = _extract_motion_energy_curve(frames, sample_fps=sample_fps)
    text_zone_ratio, layout_safe_zones = _extract_text_zone_and_safe_zones(frames)
    sfx_timestamps, audio_transient_peaks = _extract_audio_transients(vpath, max_sec=analyzed_dur)

    blueprint: dict[str, Any] = {
        "version": 2,
        "role": role,
        "source_video": vpath.name,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "extractor_engine": "ffmpeg+opencv+pillow" if cv2 is not None else "ffmpeg+numpy+pillow",
        "duration_sec": round(total_dur if total_dur > 0 else analyzed_dur, 3),
        "analyzed_duration_sec": round(analyzed_dur, 3),
        "width": specs.get("width", 0),
        "height": specs.get("height", 0),
        "fps": specs.get("fps", 30.0),
        "frames_sampled": int(len(frames)),
        # Aspect 1: Cut cadence
        "cut_detection_method": cut_method,
        "cut_timestamps": cut_timestamps,
        "cuts_per_min": cuts_per_min,
        "avg_shot_duration_sec": avg_shot_duration_sec,
        # Aspect 2: Visual density & coverage
        "visual_density": visual_density,
        # Aspect 3: Depth motion / parallax profile
        "depth_motion_profile": depth_motion_profile,
        # Aspect 4: Transitions & motion energy curve
        "transition_types": transition_types,
        "transition_counts": transition_counts,
        "dominant_transition": dominant_transition,
        "motion_energy_curve": motion["motion_energy_curve"],
        "avg_motion_energy": motion["avg_motion_energy"],
        "peak_motion_energy": motion["peak_motion_energy"],
        "first_2s_motion_energy": motion["first_2s_motion_energy"],
        "motion_method": motion["method"],
        # Aspect 5: Typography safe zones
        "text_zone_ratio": text_zone_ratio,
        "layout_safe_zones": layout_safe_zones,
        # Aspect 6: Dominant palette + luma/contrast curves
        "dominant_palette": dominant_palette,
        # Aspect 7: Audio transient peaks & SFX timestamps
        "sfx_timestamps": sfx_timestamps,
        "audio_transient_peaks": audio_transient_peaks,
        "has_audio_transients": bool(sfx_timestamps),
    }
    if out_json is not None:
        save_json(Path(out_json), blueprint)
        print(
            f"[blueprint] Extracted {role} 7-aspect blueprint -> {out_json} "
            f"(cuts={len(cut_timestamps)}, cpm={cuts_per_min}, avg_shot={avg_shot_duration_sec}s, "
            f"density={visual_density['density_band']}, parallax={depth_motion_profile['parallax_speed']}, "
            f"dom_tx={dominant_transition}, sfx_peaks={len(sfx_timestamps)}, "
            f"motion={motion['avg_motion_energy']}, text_zone={text_zone_ratio}, engine={blueprint['extractor_engine']})"
        )
    return blueprint


def _resample_curve(curve: list[float], points: int = 10) -> np.ndarray:
    if not curve:
        return np.zeros(points, dtype=np.float32)
    arr = np.asarray([float(v) for v in curve], dtype=np.float32)
    if len(arr) == 1:
        return np.full(points, arr[0], dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, points)
    return np.interp(x_new, x_old, arr)


def _motion_curve_correlation(a: list[float], b: list[float]) -> float:
    ra = _resample_curve(a, points=10)
    rb = _resample_curve(b, points=10)
    sa, sb = float(np.std(ra)), float(np.std(rb))
    if sa < 1e-4 or sb < 1e-4:
        return 0.0
    corr = float(np.corrcoef(ra, rb)[0, 1])
    if np.isnan(corr):
        return 0.0
    return round(corr, 3)


def compare_blueprints(
    rendered_bp: dict[str, Any],
    reference_bp: Optional[dict[str, Any]],
    *,
    label: str = "drive",
    max_cpm_ratio_delta: float = 0.55,
    max_shot_delta_sec: float = 1.8,
    min_motion_corr: float = 0.15,
    max_motion_ratio_delta: float = 0.60,
    max_luma_delta: float = 0.32,
    max_contrast_delta: float = 0.22,
    max_text_zone_delta: float = 0.32,
) -> dict[str, Any]:
    """Deterministically compare rendered blueprint against a reference blueprint."""
    if not reference_bp or not isinstance(reference_bp, dict):
        return {
            "label": label,
            "available": False,
            "passed": False,
            "score_cap": MISSING_DRIVE_BLUEPRINT_CAP if label == "drive" else None,
            "metrics": {},
            "failures": [f"{label}_blueprint.json unavailable for deterministic side-by-side diff."],
            "structural_similarity": 0.0,
        }

    failures: list[str] = []

    r_cpm = float(rendered_bp.get("cuts_per_min") or 0.0)
    ref_cpm = float(reference_bp.get("cuts_per_min") or 0.0)
    cpm_abs_delta = abs(r_cpm - ref_cpm)
    cpm_ratio_delta = cpm_abs_delta / max(ref_cpm, 6.0)
    if ref_cpm >= 6.0 and cpm_ratio_delta > max_cpm_ratio_delta and cpm_abs_delta > 8.0:
        failures.append(
            f"{label} cuts_per_min mismatch: rendered={r_cpm:.1f} vs ref={ref_cpm:.1f} "
            f"(delta={cpm_abs_delta:.1f}, ratio={cpm_ratio_delta:.2f} > {max_cpm_ratio_delta:.2f})"
        )

    r_shot = float(rendered_bp.get("avg_shot_duration_sec") or 0.0)
    ref_shot = float(reference_bp.get("avg_shot_duration_sec") or 0.0)
    shot_abs_delta = abs(r_shot - ref_shot)
    shot_ratio_delta = shot_abs_delta / max(ref_shot, 0.8)
    if ref_shot > 0.0 and shot_abs_delta > max_shot_delta_sec and shot_ratio_delta > 0.50:
        failures.append(
            f"{label} avg_shot_duration_sec mismatch: rendered={r_shot:.2f}s vs ref={ref_shot:.2f}s "
            f"(delta={shot_abs_delta:.2f}s > {max_shot_delta_sec:.2f}s)"
        )

    r_curve = list(rendered_bp.get("motion_energy_curve") or [])
    ref_curve = list(reference_bp.get("motion_energy_curve") or [])
    r_motion = float(rendered_bp.get("avg_motion_energy") or 0.0)
    ref_motion = float(reference_bp.get("avg_motion_energy") or 0.0)
    motion_abs_delta = abs(r_motion - ref_motion)
    motion_ratio_delta = motion_abs_delta / max(ref_motion, 0.02)
    motion_corr = _motion_curve_correlation(r_curve, ref_curve)
    ref_curve_std = float(np.std(ref_curve)) if len(ref_curve) >= 3 else 0.0

    if ref_motion >= 0.015 and motion_ratio_delta > max_motion_ratio_delta and motion_abs_delta > 0.025:
        failures.append(
            f"{label} motion energy level mismatch: rendered={r_motion:.4f} vs ref={ref_motion:.4f} "
            f"(ratio={motion_ratio_delta:.2f} > {max_motion_ratio_delta:.2f})"
        )
    if len(ref_curve) >= 3 and len(r_curve) >= 3 and ref_curve_std >= 0.008 and motion_corr < min_motion_corr:
        failures.append(
            f"{label} motion_energy_curve mismatch: correlation={motion_corr:.3f} < {min_motion_corr:.2f}"
        )

    r_pal = rendered_bp.get("dominant_palette") or {}
    ref_pal = reference_bp.get("dominant_palette") or {}
    r_luma = float(r_pal.get("avg_luminance") or 0.0)
    ref_luma = float(ref_pal.get("avg_luminance") or 0.0)
    luma_delta = abs(r_luma - ref_luma)
    r_cont = float(r_pal.get("avg_contrast") or 0.0)
    ref_cont = float(ref_pal.get("avg_contrast") or 0.0)
    contrast_delta = abs(r_cont - ref_cont)

    if label == "drive":
        if luma_delta > max_luma_delta:
            failures.append(
                f"drive palette luminance mismatch: rendered={r_luma:.3f} vs ref={ref_luma:.3f} "
                f"(delta={luma_delta:.3f} > {max_luma_delta:.2f})"
            )
        if contrast_delta > max_contrast_delta:
            failures.append(
                f"drive palette contrast mismatch: rendered={r_cont:.3f} vs ref={ref_cont:.3f} "
                f"(delta={contrast_delta:.3f} > {max_contrast_delta:.2f})"
            )

    r_tz = float(rendered_bp.get("text_zone_ratio") or 0.0)
    ref_tz = float(reference_bp.get("text_zone_ratio") or 0.0)
    tz_delta = abs(r_tz - ref_tz)
    if ref_tz > 0.0 and tz_delta > max_text_zone_delta:
        failures.append(
            f"{label} text_zone_ratio mismatch: rendered={r_tz:.3f} vs ref={ref_tz:.3f} "
            f"(delta={tz_delta:.3f} > {max_text_zone_delta:.2f})"
        )

    # Aspect 2: Visual subject density / coverage check (Drive style benchmark)
    r_dens = float(((rendered_bp.get("visual_density") or {}).get("subject_density_score")) or 0.0)
    ref_dens = float(((reference_bp.get("visual_density") or {}).get("subject_density_score")) or 0.0)
    density_delta = abs(r_dens - ref_dens)
    if label == "drive" and ref_dens >= 0.35 and density_delta > 0.36:
        failures.append(
            f"drive visual density mismatch: rendered={r_dens:.3f} vs ref={ref_dens:.3f} "
            f"(delta={density_delta:.3f} > 0.36)"
        )

    # Aspect 3: Depth motion / parallax profile check
    r_depth = rendered_bp.get("depth_motion_profile") or {}
    ref_depth = reference_bp.get("depth_motion_profile") or {}
    r_par = float(r_depth.get("parallax_speed") or 0.0)
    ref_par = float(ref_depth.get("parallax_speed") or 0.0)
    parallax_delta = abs(r_par - ref_par)
    if bool(ref_depth.get("has_parallax_depth")) and ref_par >= 0.08 and r_par < ref_par * 0.45:
        failures.append(
            f"{label} depth parallax mismatch: rendered={r_par:.4f} vs ref={ref_par:.4f} "
            "(< 45% of reference parallax speed)"
        )

    # Aspect 4 & 7 telemetry metrics (non-destructive if video has no audio track)
    r_dom_tx = str(rendered_bp.get("dominant_transition") or "hard_cut")
    ref_dom_tx = str(reference_bp.get("dominant_transition") or "hard_cut")
    r_sfx_cnt = len(rendered_bp.get("sfx_timestamps") or [])
    ref_sfx_cnt = len(reference_bp.get("sfx_timestamps") or [])
    sfx_delta = abs(r_sfx_cnt - ref_sfx_cnt)

    # Aggregate bounded structural similarity metric [0.0..1.0]
    penalties = [
        clamp(cpm_ratio_delta, 0.0, 1.0) * 0.24,
        clamp(shot_ratio_delta, 0.0, 1.0) * 0.16,
        clamp(motion_ratio_delta, 0.0, 1.0) * 0.18,
        clamp((1.0 - clamp(motion_corr, -1.0, 1.0)) * 0.5, 0.0, 1.0) * 0.12 if ref_curve_std >= 0.008 else 0.0,
        clamp(luma_delta / max(0.01, max_luma_delta), 0.0, 1.0) * 0.08,
        clamp(tz_delta / max(0.01, max_text_zone_delta), 0.0, 1.0) * 0.07,
        clamp(density_delta / 0.45, 0.0, 1.0) * 0.08 if ref_dens > 0 else 0.0,
        clamp(parallax_delta / max(0.05, ref_par), 0.0, 1.0) * 0.07 if ref_par > 0 else 0.0,
    ]
    similarity = round(clamp(1.0 - sum(penalties), 0.0, 1.0), 3)
    passed = not failures

    return {
        "label": label,
        "available": True,
        "passed": passed,
        "score_cap": None if passed else BLUEPRINT_DIFF_SCORE_CAP,
        "structural_similarity": similarity,
        "metrics": {
            "rendered_cuts_per_min": round(r_cpm, 2),
            "ref_cuts_per_min": round(ref_cpm, 2),
            "cpm_ratio_delta": round(cpm_ratio_delta, 3),
            "rendered_avg_shot_sec": round(r_shot, 2),
            "ref_avg_shot_sec": round(ref_shot, 2),
            "rendered_avg_motion": round(r_motion, 4),
            "ref_avg_motion": round(ref_motion, 4),
            "motion_ratio_delta": round(motion_ratio_delta, 3),
            "motion_curve_corr": motion_corr,
            "luma_delta": round(luma_delta, 3),
            "contrast_delta": round(contrast_delta, 3),
            "text_zone_delta": round(tz_delta, 3),
            "density_delta": round(density_delta, 3),
            "parallax_delta": round(parallax_delta, 4),
            "rendered_dominant_transition": r_dom_tx,
            "ref_dominant_transition": ref_dom_tx,
            "rendered_sfx_peaks": r_sfx_cnt,
            "ref_sfx_peaks": ref_sfx_cnt,
            "sfx_peak_count_delta": sfx_delta,
        },
        "failures": failures,
    }


def evaluate_blueprint_diff_gate(
    rendered_video_path: Path,
    drive_blueprint: Optional[dict[str, Any]],
    viral_blueprint: Optional[dict[str, Any]],
    *,
    out_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run extractor on rendered MP4 and diff against BOTH drive_blueprint and viral_blueprint."""
    rendered_out = (out_dir / "rendered_blueprint.json") if out_dir else None
    rendered_bp = extract_blueprint(rendered_video_path, out_json=rendered_out, role="rendered")

    drive_diff = compare_blueprints(rendered_bp, drive_blueprint, label="drive")
    viral_diff = compare_blueprints(rendered_bp, viral_blueprint, label="viral")

    warnings: list[str] = []
    caps: list[float] = []
    failures: list[str] = []

    if drive_diff["available"]:
        if not drive_diff["passed"]:
            failures.extend(drive_diff["failures"])
            if drive_diff["score_cap"] is not None:
                caps.append(float(drive_diff["score_cap"]))
    else:
        warnings.append("drive_blueprint.json missing — cannot verify Drive structural parity.")
        caps.append(MISSING_DRIVE_BLUEPRINT_CAP)

    if viral_diff["available"]:
        if not viral_diff["passed"]:
            failures.extend(viral_diff["failures"])
            if viral_diff["score_cap"] is not None:
                caps.append(float(viral_diff["score_cap"]))
    else:
        warnings.append("viral_blueprint.json missing — viral parity cannot pass silently (cache empty/missing).")

    structural_failed = bool(
        (drive_diff["available"] and not drive_diff["passed"])
        or (viral_diff["available"] and not viral_diff["passed"])
    )
    gate_passed = bool(
        drive_diff["available"]
        and drive_diff["passed"]
        and ((not viral_diff["available"]) or viral_diff["passed"])
    )
    result: dict[str, Any] = {
        "checked": True,
        "gate_passed": gate_passed,
        "structural_failed": structural_failed,
        "block_blind_parity": not gate_passed,
        "score_cap": min(caps) if caps else None,
        "drive_diff": drive_diff,
        "viral_diff": viral_diff,
        "viral_available": bool(viral_diff["available"]),
        "drive_available": bool(drive_diff["available"]),
        "failures": failures,
        "warnings": warnings,
        "rendered_blueprint": rendered_bp,
    }
    if out_dir is not None:
        save_json(out_dir / "blueprint_diff.json", result)
    print(
        f"[blueprint_diff] drive={'PASS' if drive_diff['passed'] else ('MISS' if not drive_diff['available'] else 'FAIL')} "
        f"(sim={drive_diff['structural_similarity']}) | "
        f"viral={'PASS' if viral_diff['passed'] else ('MISS' if not viral_diff['available'] else 'FAIL')} "
        f"(sim={viral_diff['structural_similarity']}) | "
        f"score_cap={result['score_cap']} block_blind_parity={result['block_blind_parity']}"
    )
    return result


def load_blueprint(path: Path) -> Optional[dict[str, Any]]:
    data = load_json(path, default=None)
    return data if isinstance(data, dict) else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract measurable editing/style blueprint JSON from an MP4 video.")
    parser.add_argument("video", type=Path, help="Path to input MP4 video")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--role", default="reference", help="Blueprint role label (drive/viral/rendered)")
    parser.add_argument("--sample-fps", type=float, default=4.0, help="Frame sampling FPS")
    parser.add_argument("--max-sec", type=float, default=MAX_ANALYSIS_SEC, help="Max analyzed seconds")
    args = parser.parse_args()
    bp = extract_blueprint(args.video, out_json=args.out, role=args.role, sample_fps=args.sample_fps, max_sec=args.max_sec)
    if args.out is None:
        print(json.dumps(bp, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
