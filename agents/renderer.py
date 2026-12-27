"""Agent 7: Renderer.

Performs:
  1. FFmpeg audio mastering (`loudnorm`, 0.2s fade-in/out, chosen `audio_mode`).
  2. Beat detection with `librosa` (plus FFmpeg PCM onset fallback) to snap shot
     cuts, micro-zoom pulses, and kinetic typography to the beat.
  3. 5–6 cohesive visual generations via Cloudflare Workers AI FLUX
     (`CF_ACCOUNT_ID`, `CF_API_TOKEN`) with palette-matched procedural fallback
     if unconfigured (unless `STRICT_VISUALS=true`).
  4. Full compositing across 3 aspect ratio modes (`full_9_16`, `letterbox_16_9`,
     and `rotated_16_9` with a 1.0s animated rotate-phone icon), Google Font
     pairing, Ken Burns zoom/pan, animated film grain, flash transitions,
     branding mode (`minimal_watermark` / `watermark_plus_credit`), and a 1.2s
     white-flash `lyrisongs` outro.
  5. Encodes `output/reel.mp4` (1080x1920, 30fps, H.264 yuv420p, AAC 44.1kHz, +faststart).
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests

from agents.utils import clamp, env_bool, parse_hex_color, resolve_font_path

OUT_W = 1080
OUT_H = 1920
LETTERBOX_W = 1080
LETTERBOX_H = 608  # 16:9 inside 1080x1920
ROTATED_W = 1920
ROTATED_H = 1080
BG_HEADROOM = 1.12


def _probe_duration(media_path: Path) -> float:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 17.0
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return max(1.0, float(out or 17.0))


def master_audio(raw_audio_path: Path, audio_mode: str, out_wav: Path) -> float:
    """Apply audio mode (slowed+reverb / sped_up / original), loudnorm, and 0.2s fades."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: tempo/effect shaping + loudness normalization to intermediate WAV
    shaped_wav = out_wav.with_name("hook_shaped.wav")
    fx_filters: list[str] = []
    if audio_mode == "slowed_reverb":
        # Subtle warm 0.92x pitch-coupled slowdown + gentle spacious echo reverb
        fx_filters.extend(
            [
                "asetrate=44100*0.92",
                "aresample=44100",
                "aecho=0.8:0.85:60|95:0.22|0.14",
                "lowpass=f=11500",
            ]
        )
    elif audio_mode == "sped_up":
        fx_filters.append("atempo=1.05")
    else:
        fx_filters.append("aresample=44100")

    fx_filters.extend(["aformat=channel_layouts=stereo", "loudnorm=I=-14:TP=-1.5:LRA=11"])
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(raw_audio_path),
            "-af",
            ",".join(fx_filters),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(shaped_wav),
        ],
        check=True,
    )

    shaped_dur = _probe_duration(shaped_wav)
    # Keep mastered hook tight (max 19.5s even after subtle slowed+reverb)
    final_hook_dur = min(shaped_dur, 19.5)
    fade_out_st = max(0.25, final_hook_dur - 0.2)

    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(shaped_wav),
            "-t",
            f"{final_hook_dur:.3f}",
            "-af",
            f"afade=t=in:st=0:d=0.2,afade=t=out:st={fade_out_st:.3f}:d=0.2",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    shaped_wav.unlink(missing_ok=True)
    dur = _probe_duration(out_wav)
    print(f"[renderer] Audio mastered (mode={audio_mode}, loudnorm=-14 LUFS, fades=0.2s): {dur:.2f}s")
    return dur


def detect_beats(audio_wav: Path, duration_sec: float) -> tuple[list[float], str]:
    """Detect beat timestamps via librosa with FFmpeg PCM onset fallback."""
    try:
        import librosa

        y, sr = librosa.load(str(audio_wav), sr=22050, mono=True)
        _, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
        if len(beat_times) < 4:
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=False)
            beat_times = librosa.frames_to_time(onset_frames, sr=sr).tolist()
        clean = sorted(round(float(t), 3) for t in beat_times if 0.0 <= t <= duration_sec)
        if clean:
            print(f"[renderer] Detected {len(clean)} beats via librosa.")
            return clean, "librosa"
    except Exception as exc:  # noqa: BLE001
        print(f"[renderer] librosa beat detection unavailable ({exc}); using FFmpeg onset detection.")

    # FFmpeg PCM onset flux fallback
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            raw = subprocess.check_output(
                [ffmpeg_bin, "-nostats", "-loglevel", "error", "-i", str(audio_wav), "-ac", "1", "-ar", "11025", "-f", "f32le", "pipe:1"]
            )
            samples = np.frombuffer(raw, dtype=np.float32)
            hop = 551  # ~50ms
            n = len(samples) // hop
            if n > 8:
                rms = np.sqrt(np.mean(samples[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
                flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
                thresh = float(np.mean(flux) + 1.15 * np.std(flux))
                peaks = [i * 0.05 for i in range(1, len(flux) - 1) if flux[i] > thresh and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
                # Enforce minimum 0.35s spacing
                spaced: list[float] = []
                for p in peaks:
                    if not spaced or p - spaced[-1] >= 0.35:
                        spaced.append(round(p, 3))
                if spaced:
                    print(f"[renderer] Detected {len(spaced)} onsets via FFmpeg PCM flux.")
                    return spaced, "ffmpeg_onset"
        except Exception as exc:  # noqa: BLE001
            print(f"[renderer] FFmpeg onset fallback failed: {exc}")

    # Uniform 120 BPM grid fallback if audio had near-silent dynamics
    grid = [round(t, 3) for t in np.arange(0.0, duration_sec, 0.5)]
    return grid, "uniform_grid"


def snap_shots_to_beats(shots: list[dict], beats: list[float], hook_duration: float) -> list[dict]:
    """Scale shot boundaries to mastered hook length and snap cuts to nearest beat."""
    if not shots:
        return []
    n = len(shots)
    raw_end = max(0.1, float(shots[-1].get("end_sec") or hook_duration))
    scale = hook_duration / raw_end

    snapped_starts = [0.0]
    for i in range(1, n):
        ideal = float(shots[i]["start_sec"]) * scale
        min_t = snapped_starts[-1] + 1.4
        max_t = hook_duration - (n - i) * 1.4
        ideal = clamp(ideal, min_t, max(min_t, max_t))
        near = [b for b in beats if abs(b - ideal) <= 0.35 and min_t <= b <= max_t]
        if near:
            chosen = min(near, key=lambda b: abs(b - ideal))
        else:
            chosen = ideal
        snapped_starts.append(round(chosen, 3))

    out = []
    for i, shot in enumerate(shots):
        start = snapped_starts[i]
        end = hook_duration if i == n - 1 else snapped_starts[i + 1]
        out.append({**shot, "start_sec": round(start, 3), "end_sec": round(end, 3), "duration_sec": round(end - start, 3)})
    return out


def _cover_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    rgb = img.convert("RGB")
    sw, sh = rgb.size
    tr = target_w / target_h
    sr = sw / sh
    if sr > tr:
        nw = int(sh * tr)
        rgb = rgb.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
    elif sr < tr:
        nh = int(sw / tr)
        rgb = rgb.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _procedural_scene(palette: dict, shot_idx: int, perspective: str, w: int, h: int) -> Image.Image:
    bg = np.array(parse_hex_color(palette.get("bg", "#101018")), dtype=np.float32)
    pri = np.array(parse_hex_color(palette.get("primary", "#6366F1")), dtype=np.float32)
    sec = np.array(parse_hex_color(palette.get("secondary", "#F43F5E")), dtype=np.float32)
    acc = np.array(parse_hex_color(palette.get("accent", "#FBBF24")), dtype=np.float32)

    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = random.Random(101 + shot_idx * 37)

    # Diagonal atmospheric gradient varied per shot
    mix = np.clip(0.65 * y + 0.35 * (x if shot_idx % 2 == 0 else (1.0 - x)), 0.0, 1.0)[:, :, None]
    base = bg * (1.0 - mix * 0.65) + pri * (mix * 0.42)

    cx1, cy1 = rng.uniform(0.18, 0.82), rng.uniform(0.18, 0.65)
    cx2, cy2 = rng.uniform(0.18, 0.82), rng.uniform(0.45, 0.88)
    orb1 = np.exp(-(((x - cx1) / rng.uniform(0.28, 0.45)) ** 2 + ((y - cy1) / rng.uniform(0.24, 0.40)) ** 2))[:, :, None]
    orb2 = np.exp(-(((x - cx2) / rng.uniform(0.24, 0.40)) ** 2 + ((y - cy2) / rng.uniform(0.22, 0.36)) ** 2))[:, :, None]
    arr = np.clip(base + orb1 * sec * 0.36 + orb2 * acc * 0.25, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGBA")

    # Subtle compositional silhouette/geometry echoing camera perspective
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    acc_t = tuple(int(v) for v in acc)
    bg_t = tuple(int(v) for v in bg)

    if perspective == "overhead":
        for r in (0.18, 0.32, 0.48):
            rad = int(min(w, h) * r)
            d.ellipse((w // 2 - rad, h // 2 - rad, w // 2 + rad, h // 2 + rad), outline=(*acc_t, 52), width=3)
    elif perspective in {"wide_silhouette", "low_angle_tracking"}:
        horizon = int(h * rng.uniform(0.62, 0.74))
        d.rectangle((0, horizon, w, h), fill=(*bg_t, 175))
        d.ellipse((int(w * cx1) - 180, horizon - 180, int(w * cx1) + 180, horizon + 180), fill=(*acc_t, 60))
    elif perspective == "reflection_frame":
        for i in range(6):
            rx = int(w * (i + 0.5) / 6)
            d.rectangle((rx - 30, 0, rx + 30, h), fill=(*acc_t, rng.randint(12, 32)))
    else:
        for _ in range(22):
            bx = rng.randint(0, w)
            by = rng.randint(0, h)
            br = rng.randint(14, max(20, min(w, h) // 16))
            d.ellipse((bx - br, by - br, bx + br, by + br), fill=(*acc_t, rng.randint(16, 48)))

    ov = ov.filter(ImageFilter.GaussianBlur(radius=18))
    return Image.alpha_composite(img, ov).convert("RGB")


def generate_shot_visuals(
    shots: list[dict],
    creative_plan: dict,
    cf_account_id: str,
    cf_api_token: str,
) -> tuple[list[Image.Image], str]:
    aspect_mode = creative_plan["aspect_ratio_mode"]
    if aspect_mode == "full_9_16":
        vw, vh = OUT_W, OUT_H
        fw, fh = 576, 1024
    elif aspect_mode == "letterbox_16_9":
        vw, vh = LETTERBOX_W, LETTERBOX_H
        fw, fh = 1024, 576
    else:
        vw, vh = ROTATED_W, ROTATED_H
        fw, fh = 1024, 576

    target_w = int(round(vw * BG_HEADROOM))
    target_h = int(round(vh * BG_HEADROOM))
    target_w += target_w % 2
    target_h += target_h % 2

    model_name = os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip() or "@cf/black-forest-labs/flux-1-schnell"
    strict_visuals = env_bool("STRICT_VISUALS", default=False)
    palette = creative_plan.get("color_palette") or {}
    images: list[Image.Image] = []
    flux_ok = 0

    for shot in shots:
        img: Optional[Image.Image] = None
        if cf_account_id and cf_api_token:
            url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/ai/run/{model_name}"
            headers = {"Authorization": f"Bearer {cf_api_token}", "Content-Type": "application/json"}
            prompt_str = str(shot["flux_prompt"])[:2000]
            for attempt_idx, payload in enumerate(
                [{"prompt": prompt_str, "steps": 4, "width": fw, "height": fh}, {"prompt": prompt_str, "steps": 4}]
            ):
                try:
                    print(f"[renderer] FLUX shot {shot['index']}/{len(shots)} ({fw}x{fh}, try {attempt_idx + 1})...")
                    resp = requests.post(url, headers=headers, json=payload, timeout=120)
                    if resp.status_code == 400 and attempt_idx == 0:
                        continue
                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "").lower()
                    if ctype.startswith("image/"):
                        raw_bytes = resp.content
                    else:
                        data = resp.json()
                        if data.get("success") is False:
                            raise RuntimeError(f"Cloudflare error: {data.get('errors')}")
                        b64 = (data.get("result") or {}).get("image") or data.get("image")
                        if not b64:
                            raise RuntimeError("Missing result.image in Cloudflare response.")
                        if "," in b64 and b64.lstrip().startswith("data:"):
                            b64 = b64.split(",", 1)[1]
                        raw_bytes = base64.b64decode(b64)
                    decoded = Image.open(BytesIO(raw_bytes))
                    decoded.load()
                    img = _cover_crop(decoded, target_w, target_h)
                    flux_ok += 1
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt_idx == 1:
                        if strict_visuals:
                            raise RuntimeError(f"FLUX failed for shot {shot['index']}: {exc}") from exc
                        print(f"[renderer] FLUX shot {shot['index']} failed ({exc}); using procedural fallback.")
        elif strict_visuals:
            raise RuntimeError("CF_ACCOUNT_ID/CF_API_TOKEN missing and STRICT_VISUALS=true.")

        if img is None:
            img = _procedural_scene(palette, shot["index"], shot["camera_perspective"], target_w, target_h)
        images.append(img)

    source = f"cloudflare_flux:{flux_ok}/{len(shots)}" if flux_ok else "procedural_fallback"
    print(f"[renderer] Prepared {len(images)} visuals ({source}).")
    return images, source


def _load_pil_font(path: Optional[Path], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path and path.exists():
        try:
            return ImageFont.truetype(str(path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines = [words[0]]
    for w in words[1:]:
        trial = f"{lines[-1]} {w}"
        bb = draw.textbbox((0, 0), trial, font=font)
        if bb[2] - bb[0] <= max_w:
            lines[-1] = trial
        else:
            lines.append(w)
    return lines


def _build_vignette(w: int, h: int, strength: float) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    rad = np.sqrt(x * x + y * y) / math.sqrt(2.0)
    mask = np.clip(1.0 - strength * (rad**1.8), 0.25, 1.0)
    return mask[:, :, None]


def _blend_rgba(dst_rgb: np.ndarray, ov_rgba: np.ndarray, top: int = 0, left: int = 0, opacity: float = 1.0) -> None:
    if opacity <= 0.002:
        return
    oh, ow = ov_rgba.shape[:2]
    dh, dw = dst_rgb.shape[:2]
    dy0, dy1 = max(0, top), min(dh, top + oh)
    dx0, dx1 = max(0, left), min(dw, left + ow)
    if dy1 <= dy0 or dx1 <= dx0:
        return
    sy0, sx0 = dy0 - top, dx0 - left
    sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)
    ov = ov_rgba[sy0:sy1, sx0:sx1]
    a = (ov[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    rgb = ov[:, :, :3].astype(np.float32)
    dst = dst_rgb[dy0:dy1, dx0:dx1].astype(np.float32)
    dst_rgb[dy0:dy1, dx0:dx1] = np.clip(dst * (1.0 - a) + rgb * a, 0, 255).astype(np.uint8)


def _ken_burns_crop(img: Image.Image, target_w: int, target_h: int, progress: float, motion: str, beat_pulse: float = 0.0) -> np.ndarray:
    bw, bh = img.size
    zoom = 1.0 + 0.09 * progress + 0.025 * beat_pulse
    if motion == "zoom_out":
        zoom = 1.09 - 0.09 * progress + 0.025 * beat_pulse
    cw = int(round(bw / zoom))
    ch = int(round(cw * (target_h / target_w)))
    if ch > bh:
        ch = bh
        cw = int(round(ch * (target_w / target_h)))
    max_x = max(0, bw - cw)
    max_y = max(0, bh - ch)

    if motion == "pan_left":
        left, top = int(max_x * (1.0 - progress)), max_y // 2
    elif motion == "pan_right":
        left, top = int(max_x * progress), max_y // 2
    elif motion == "tilt_up":
        left, top = max_x // 2, int(max_y * (1.0 - progress))
    elif motion == "drift_diagonal":
        left, top = int(max_x * progress), int(max_y * progress)
    else:
        left, top = max_x // 2, max_y // 2

    cropped = img.crop((left, top, left + cw, top + ch)).resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.array(cropped, dtype=np.uint8)


def _render_lyric_overlay(text: str, font_path: Optional[Path], vw: int, vh: int, text_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int], font_size: int) -> np.ndarray:
    layer = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = _load_pil_font(font_path, font_size)
    max_w = int(vw * 0.80)
    lines = _wrap_lines(draw, text, font, max_w)[:3]
    step = int(font_size * 1.30)
    total_h = max(1, len(lines)) * step
    start_y = (vh - total_h) // 2 + step // 2

    # Soft shadow glow for effortless readability over any FLUX image
    glow = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rounded_rectangle(
        (int(vw * 0.10), max(0, start_y - font_size), int(vw * 0.90), min(vh, start_y + total_h - step // 2 + font_size // 2)),
        radius=36,
        fill=(0, 0, 0, 92),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=30))
    layer = Image.alpha_composite(layer, glow)
    draw = ImageDraw.Draw(layer)

    y = start_y
    for line in lines:
        draw.text((vw // 2 + 2, y + 3), line, font=font, fill=(0, 0, 0, 225), anchor="mm")
        draw.text((vw // 2, y), line, font=font, fill=(*text_rgb, 255), anchor="mm")
        y += step

    # Minimal accent underline tick
    uw = min(90, vw // 12)
    uy = min(vh - 20, y - step // 2 + 26)
    draw.rounded_rectangle((vw // 2 - uw // 2, uy, vw // 2 + uw // 2, uy + 3), radius=2, fill=(*accent_rgb, 200))
    return np.array(layer, dtype=np.uint8)


def _render_branding_overlay(
    creative_plan: dict,
    track_info: dict,
    body_font_path: Optional[Path],
    cw: int,
    ch: int,
    text_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
    is_letterbox: bool = False,
    is_rotated_landscape: bool = False,
) -> np.ndarray:
    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    handle = f"@{creative_plan.get('brand_handle', 'lyrisongs')}"
    bm = creative_plan.get("branding_mode", "minimal_watermark")

    if is_rotated_landscape:
        wm_font = _load_pil_font(body_font_path, 28)
        sub_font = _load_pil_font(body_font_path, 24)
        draw.text((cw - 70, ch - 52), handle, font=wm_font, fill=(*text_rgb, 155), anchor="rm")
        if bm == "watermark_plus_credit":
            credit = f"{track_info.get('title', '')} — {track_info.get('artist', '')}"
            draw.text((70, ch - 52), credit, font=sub_font, fill=(*accent_rgb, 185), anchor="lm")
    elif is_letterbox:
        wm_font = _load_pil_font(body_font_path, 28)
        sub_font = _load_pil_font(body_font_path, 26)
        draw.text((cw // 2, 1600), handle, font=wm_font, fill=(*text_rgb, 150), anchor="mm")
        if bm == "watermark_plus_credit":
            credit = f"{track_info.get('title', '')}  ·  {track_info.get('artist', '')}"
            draw.text((cw // 2, 1540), credit, font=sub_font, fill=(*accent_rgb, 195), anchor="mm")
    else:
        wm_font = _load_pil_font(body_font_path, 28)
        sub_font = _load_pil_font(body_font_path, 25)
        draw.text((cw // 2, ch - 210), handle, font=wm_font, fill=(*text_rgb, 155), anchor="mm")
        if bm == "watermark_plus_credit":
            credit = f"{track_info.get('title', '')}  ·  {track_info.get('artist', '')}"
            draw.text((cw // 2, 235), credit, font=sub_font, fill=(*accent_rgb, 210), anchor="mm")

    return np.array(layer, dtype=np.uint8)


def _render_micro_hook_overlay(text: str, body_font_path: Optional[Path], cw: int, ch: int, text_rgb: tuple[int, int, int], y_pos: int) -> np.ndarray:
    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if not text.strip():
        return np.array(layer, dtype=np.uint8)
    draw = ImageDraw.Draw(layer)
    font = _load_pil_font(body_font_path, 34)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 28, 14
    x0 = (cw - (tw + pad_x * 2)) // 2
    y0 = y_pos - th // 2 - pad_y
    draw.rounded_rectangle((x0, y0, x0 + tw + pad_x * 2, y0 + th + pad_y * 2), radius=28, fill=(0, 0, 0, 145))
    draw.text((cw // 2, y_pos), text, font=font, fill=(*text_rgb, 245), anchor="mm")
    return np.array(layer, dtype=np.uint8)


def _render_rotate_icon_frame(body_font_path: Optional[Path], angle_deg: float) -> np.ndarray:
    """Upright 1s rotate-phone icon overlay placed in final 1080x1920 portrait orientation."""
    size = 340
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2 - 20

    # Circular subtle translucent backdrop badge
    draw.ellipse((cx - 110, cy - 110, cx + 110, cy + 110), fill=(0, 0, 0, 168), outline=(255, 255, 255, 190), width=3)

    # Curved rotation arrow arc
    draw.arc((cx - 82, cy - 82, cx + 82, cy + 82), start=220, end=330, fill=(255, 255, 255, 230), width=4)
    # Arrowhead
    draw.polygon([(cx + 68, cy - 42), (cx + 84, cy - 30), (cx + 60, cy - 22)], fill=(255, 255, 255, 235))

    # Draw phone icon on temporary canvas and rotate slightly for animation
    phone = Image.new("RGBA", (140, 140), (0, 0, 0, 0))
    pd = ImageDraw.Draw(phone)
    pd.rounded_rectangle((46, 24, 94, 116), radius=10, outline=(255, 255, 255, 255), width=4)
    pd.line((62, 104, 78, 104), fill=(255, 255, 255, 255), width=4)
    rotated = phone.rotate(-angle_deg, resample=Image.Resampling.BICUBIC)
    layer.alpha_composite(rotated, (cx - 70, cy - 70))

    label_font = _load_pil_font(body_font_path, 26)
    lbb = draw.textbbox((0, 0), "tilt phone", font=label_font)
    lw, lh = lbb[2] - lbb[0], lbb[3] - lbb[1]
    ly = cy + 142
    draw.rounded_rectangle((cx - lw // 2 - 18, ly - lh // 2 - 10, cx + lw // 2 + 18, ly + lh // 2 + 10), radius=18, fill=(0, 0, 0, 175))
    draw.text((cx, ly), "tilt phone", font=label_font, fill=(255, 255, 255, 245), anchor="mm")
    return np.array(layer, dtype=np.uint8)


def _render_outro_card(brand_handle: str, display_font_path: Optional[Path], accent_rgb: tuple[int, int, int]) -> np.ndarray:
    card = Image.new("RGB", (OUT_W, OUT_H), (248, 248, 246))
    draw = ImageDraw.Draw(card)
    wm_font = _load_pil_font(display_font_path, 76)
    sub_font = _load_pil_font(display_font_path, 30)
    draw.text((OUT_W // 2, OUT_H // 2 - 20), brand_handle, font=wm_font, fill=(16, 16, 20), anchor="mm")
    draw.rounded_rectangle((OUT_W // 2 - 70, OUT_H // 2 + 42, OUT_W // 2 + 70, OUT_H // 2 + 47), radius=3, fill=accent_rgb)
    draw.text((OUT_W // 2, OUT_H // 2 + 95), f"@{brand_handle}", font=sub_font, fill=(95, 98, 108), anchor="mm")
    return np.array(card, dtype=np.uint8)


def _verify_video(video_path: Path) -> dict:
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Output video missing or empty: {video_path}")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {"path": str(video_path), "size_bytes": video_path.stat().st_size}
    probe = json.loads(
        subprocess.check_output(
            [ffprobe_bin, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video_path)],
            text=True,
        )
    )
    streams = probe.get("streams") or []
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vs or not aus:
        raise RuntimeError(f"Rendered video missing stream (video={bool(vs)}, audio={bool(aus)}).")
    summary = {
        "path": str(video_path),
        "size_bytes": video_path.stat().st_size,
        "duration_sec": round(float((probe.get("format") or {}).get("duration") or 0.0), 2),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "video_codec": vs.get("codec_name"),
        "audio_codec": aus.get("codec_name"),
    }
    print(f"[renderer] Verified MP4: {json.dumps(summary)}")
    return summary


def run(
    track_info: dict,
    metaphor_plan: dict,
    hook_plan: dict,
    creative_plan: dict,
    output_path: Path = Path("output/reel.mp4"),
    cf_account_id: str = "",
    cf_api_token: str = "",
    tmp_dir: Path = Path("output/.tmp"),
) -> dict:
    """Master audio, detect beats, generate FLUX visuals, and render output/reel.mp4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master real audio track
    raw_audio = Path(track_info["raw_audio_path"])
    mastered_wav = tmp_dir / "hook_mastered.wav"
    hook_duration = master_audio(raw_audio, creative_plan.get("audio_mode", "original"), mastered_wav)

    # 2. Beat detection & beat-snapped shot boundaries
    beats, beat_source = detect_beats(mastered_wav, hook_duration)
    shots = snap_shots_to_beats(creative_plan["shots"], beats, hook_duration)
    creative_plan["shots"] = shots

    # 3. Visual generation via Cloudflare Workers AI FLUX
    shot_images, visual_source = generate_shot_visuals(
        shots=shots,
        creative_plan=creative_plan,
        cf_account_id=cf_account_id,
        cf_api_token=cf_api_token,
    )

    # 4. Auto-download Google Fonts pairing
    fp = creative_plan.get("font_pairing") or {}
    native_hint = str(fp.get("native_script_font") or "")
    display_font_path = (
        resolve_font_path(native_hint, "600", "sans")
        if metaphor_plan.get("script_mode") == "native" and native_hint
        else resolve_font_path(str(fp.get("display_font") or "Playfair Display"), str(fp.get("display_weight") or "700"), "serif")
    )
    body_font_path = resolve_font_path(str(fp.get("body_font") or "Space Grotesk"), str(fp.get("body_weight") or "500"), "sans")
    print(f"[renderer] Fonts: display={display_font_path.name if display_font_path else 'default'} body={body_font_path.name if body_font_path else 'default'}")

    # 5. Prepare colors, masks, grain tile, overlays
    palette = creative_plan.get("color_palette") or {}
    bg_rgb = parse_hex_color(palette.get("bg", "#0E0E12"))
    text_rgb = parse_hex_color(palette.get("text", "#F8FAFC"))
    accent_rgb = parse_hex_color(palette.get("accent", "#FBBF24"))
    grain_strength = clamp(float(creative_plan.get("grain_strength") or 0.08), 0.0, 0.22)
    vignette_strength = clamp(float(creative_plan.get("vignette_strength") or 0.42), 0.0, 0.8)

    aspect_mode = creative_plan["aspect_ratio_mode"]
    outro_dur = float(creative_plan.get("outro_duration_sec") or 1.2)
    fps = max(24, min(60, int(os.getenv("REEL_FPS", "30") or 30)))
    total_hook_frames = int(round(hook_duration * fps))
    outro_frames = int(round(outro_dur * fps))
    total_dur = hook_duration + outro_dur

    if aspect_mode == "full_9_16":
        vw, vh, lyric_size = OUT_W, OUT_H, 68
    elif aspect_mode == "letterbox_16_9":
        vw, vh, lyric_size = LETTERBOX_W, LETTERBOX_H, 52
    else:
        vw, vh, lyric_size = ROTATED_W, ROTATED_H, 76

    vig_mask = _build_vignette(vw, vh, vignette_strength)
    rng_grain = np.random.default_rng(seed=2026)
    gh, gw = max(1, vh // 2), max(1, vw // 2)
    grain_small = rng_grain.normal(0.0, grain_strength * 255.0 * 0.14, size=(gh, gw)).astype(np.float32)
    grain_tile = np.array(
        Image.fromarray(np.clip(grain_small + 128.0, 0, 255).astype(np.uint8)).resize((vw, vh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) - 128.0
    grain_tile = grain_tile[:, :, None]

    lyric_overlays = [
        _render_lyric_overlay(s["lyric"], display_font_path, vw, vh, text_rgb, accent_rgb, lyric_size)
        for s in shots
    ]
    branding_ov = _render_branding_overlay(
        creative_plan,
        track_info,
        body_font_path,
        cw=(ROTATED_W if aspect_mode == "rotated_16_9" else OUT_W),
        ch=(ROTATED_H if aspect_mode == "rotated_16_9" else OUT_H),
        text_rgb=text_rgb,
        accent_rgb=accent_rgb,
        is_letterbox=(aspect_mode == "letterbox_16_9"),
        is_rotated_landscape=(aspect_mode == "rotated_16_9"),
    )
    micro_hook_text = str(hook_plan.get("micro_hook_text") or "").strip()
    micro_hook_dur = float(hook_plan.get("micro_hook_duration_sec") or 1.8)
    micro_hook_ov = _render_micro_hook_overlay(
        micro_hook_text,
        body_font_path,
        cw=(ROTATED_W if aspect_mode == "rotated_16_9" else OUT_W),
        ch=(ROTATED_H if aspect_mode == "rotated_16_9" else OUT_H),
        text_rgb=text_rgb,
        y_pos=(180 if aspect_mode == "rotated_16_9" else (560 if aspect_mode == "letterbox_16_9" else 420)),
    )
    outro_card = _render_outro_card(str(creative_plan.get("brand_handle") or "lyrisongs"), display_font_path, accent_rgb)
    bg_canvas_base = np.full((OUT_H, OUT_W, 3), bg_rgb, dtype=np.uint8)
    beats_arr = np.array(beats, dtype=np.float32) if beats else np.array([0.0], dtype=np.float32)

    # FFmpeg command: rawvideo stdin + mastered WAV padded cleanly across the 1.2s outro
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostats",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(mastered_wav),
        "-filter_complex",
        f"[1:a]apad=whole_dur={total_dur:.3f}[aout]",
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-t",
        f"{total_dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-maxrate",
        "6M",
        "-bufsize",
        "12M",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(fps * 2),
        "-keyint_min",
        str(fps * 2),
        "-sc_threshold",
        "0",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    print(
        f"[renderer] Rendering mode={aspect_mode} hook={hook_duration:.2f}s + outro={outro_dur:.1f}s "
        f"({total_hook_frames + outro_frames} frames @ {fps}fps) -> {output_path}"
    )

    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
        assert proc.stdin is not None
        try:
            shot_idx = 0
            for fidx in range(total_hook_frames):
                t = fidx / fps
                while shot_idx < len(shots) - 1 and t >= shots[shot_idx]["end_sec"]:
                    shot_idx += 1
                shot = shots[shot_idx]
                local_t = max(0.0, t - shot["start_sec"])
                seg_dur = max(0.2, shot["duration_sec"])
                seg_prog = clamp(local_t / seg_dur, 0.0, 1.0)

                # Beat proximity micro-pulse for kinetic snap
                dist = float(np.min(np.abs(beats_arr - t)))
                beat_pulse = max(0.0, 1.0 - dist / 0.14) ** 2

                # Ken Burns background
                vp = _ken_burns_crop(shot_images[shot_idx], vw, vh, seg_prog, shot.get("camera_motion", "zoom_in"), beat_pulse=beat_pulse)

                # Vignette + subtle organic film grain
                vp_f = vp.astype(np.float32) * vig_mask
                if grain_strength > 0.005:
                    shift = (fidx * 97) % vh
                    vp_f += np.roll(grain_tile, shift, axis=0)
                vp = np.clip(vp_f, 0, 255).astype(np.uint8)

                # Flash / film-burn transitions on cut entry (and white opening punch)
                tr = shot.get("transition_in", "flash_white")
                if local_t < 0.22 and tr in {"flash_white", "flash_accent", "film_burn"}:
                    fl = (1.0 - local_t / 0.22) ** 2
                    if tr == "flash_white":
                        vp = np.clip(vp.astype(np.float32) * (1.0 - fl * 0.72) + 255.0 * (fl * 0.72), 0, 255).astype(np.uint8)
                    elif tr == "flash_accent":
                        col = np.array(accent_rgb, dtype=np.float32)
                        vp = np.clip(vp.astype(np.float32) * (1.0 - fl * 0.55) + col * (fl * 0.55), 0, 255).astype(np.uint8)
                    else:
                        col = np.array([255.0, 140.0, 60.0], dtype=np.float32)
                        vp = np.clip(vp.astype(np.float32) * (1.0 - fl * 0.45) + col * (fl * 0.45), 0, 255).astype(np.uint8)

                # Kinetic typography snapped to phrase cut (delayed past 0.8s on rotated_16_9 shot 1 so rotate icon stays unobstructed)
                cue = shot.get("kinetic_cue", "fade_rise")
                lyric_local_t = max(0.0, local_t - 0.75) if (aspect_mode == "rotated_16_9" and shot_idx == 0 and creative_plan.get("show_rotate_icon")) else local_t
                fade_in = clamp(lyric_local_t / 0.28, 0.0, 1.0)
                fade_out = clamp((seg_dur - local_t) / 0.22, 0.0, 1.0)
                l_op = min(fade_in, fade_out)
                y_off = int((1.0 - (1.0 - (1.0 - fade_in) ** 3)) * (26 if cue == "fade_rise" else 10))
                if cue == "type_reveal" and lyric_local_t < seg_dur * 0.35:
                    l_op = clamp(lyric_local_t / max(0.08, seg_dur * 0.22), 0.0, 1.0) * fade_out
                _blend_rgba(vp, lyric_overlays[shot_idx], top=y_off, left=0, opacity=l_op)

                if aspect_mode == "full_9_16":
                    frame = vp
                    if micro_hook_text and t < micro_hook_dur:
                        mh_op = min(clamp(t / 0.2, 0.0, 1.0), clamp((micro_hook_dur - t) / 0.3, 0.0, 1.0))
                        _blend_rgba(frame, micro_hook_ov, opacity=mh_op)
                    _blend_rgba(frame, branding_ov, opacity=1.0)
                elif aspect_mode == "letterbox_16_9":
                    frame = bg_canvas_base.copy()
                    top_y = (OUT_H - LETTERBOX_H) // 2
                    frame[top_y : top_y + LETTERBOX_H, :] = vp
                    # Hairline cinema borders
                    frame[top_y - 2 : top_y, :] = np.array(accent_rgb, dtype=np.uint8)
                    frame[top_y + LETTERBOX_H : top_y + LETTERBOX_H + 2, :] = np.array(accent_rgb, dtype=np.uint8)
                    if micro_hook_text and t < micro_hook_dur:
                        mh_op = min(clamp(t / 0.2, 0.0, 1.0), clamp((micro_hook_dur - t) / 0.3, 0.0, 1.0))
                        _blend_rgba(frame, micro_hook_ov, opacity=mh_op)
                    _blend_rgba(frame, branding_ov, opacity=1.0)
                else:
                    # rotated_16_9: composite landscape 1920x1080 then rotate 90° clockwise -> 1080x1920
                    if micro_hook_text and t < micro_hook_dur:
                        mh_op = min(clamp(t / 0.2, 0.0, 1.0), clamp((micro_hook_dur - t) / 0.3, 0.0, 1.0))
                        _blend_rgba(vp, micro_hook_ov, opacity=mh_op)
                    _blend_rgba(vp, branding_ov, opacity=1.0)
                    frame = np.ascontiguousarray(np.rot90(vp, k=3))
                    # Upright 1.0s animated rotate-phone icon for the viewer
                    if creative_plan.get("show_rotate_icon") and t < 1.0:
                        angle = 90.0 * clamp((t - 0.15) / 0.55, 0.0, 1.0)
                        icon_ov = _render_rotate_icon_frame(body_font_path, angle_deg=angle)
                        ic_op = min(clamp(t / 0.15, 0.0, 1.0), clamp((1.0 - t) / 0.25, 0.0, 1.0))
                        _blend_rgba(frame, icon_ov, top=(OUT_H - icon_ov.shape[0]) // 2, left=(OUT_W - icon_ov.shape[1]) // 2, opacity=ic_op)

                proc.stdin.write(frame.tobytes())
                if fidx % (fps * 4) == 0:
                    print(f"[renderer] Hook frame {fidx + 1}/{total_hook_frames}")

            # 1.2s white-flash `lyrisongs` outro
            for oidx in range(outro_frames):
                ot = oidx / max(1, outro_frames - 1)
                if ot < 0.25:
                    # Peak white flash straight from last shot into outro card
                    wmix = clamp(1.0 - ot / 0.25, 0.0, 1.0)
                    outro_frame = np.clip(outro_card.astype(np.float32) * (1.0 - wmix * 0.85) + 255.0 * (wmix * 0.85), 0, 255).astype(np.uint8)
                else:
                    outro_frame = outro_card
                proc.stdin.write(outro_frame.tobytes())

            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                stderr_file.seek(0)
                err = stderr_file.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg failed (exit {rc}):\n{err[-1500:]}")
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()

    verified = _verify_video(output_path)
    return {
        "video": verified,
        "hook_duration_sec": round(hook_duration, 2),
        "outro_duration_sec": outro_dur,
        "total_duration_sec": round(total_dur, 2),
        "beat_source": beat_source,
        "beat_count": len(beats),
        "visual_source": visual_source,
    }
