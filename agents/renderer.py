"""Agent 7: Remotion Motion-Design Renderer (with drop-in video clip support).

Pipeline:
  1. Audio mastering via FFmpeg (`master_audio`: audio_mode + loudnorm + 0.2s fades).
  2. Beat detection via `librosa` (with FFmpeg PCM onset fallback).
  3. Background visuals preparation:
       - If `.mp4`/`.mov`/`.webm` clips exist in `assets/clips/`, auto-trim,
         scale/crop to the active aspect mode, palette-grade, and strip audio.
       - Otherwise generate 5–6 cohesive visuals via Cloudflare Workers AI FLUX
         (with palette-matched procedural fallback unless `STRICT_VISUALS=true`).
  4. Write `output/remotion_props.json` (UTF-8) using exact word-level timestamps
     from `agents/lyric_sync.py`.
  5. Render 9:16 `LyricReel` via `node remotion/render.mjs` -> `output/reel.mp4`.
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import requests

from agents.utils import clamp, env_bool, load_json, parse_hex_color, save_json

OUT_W = 1080
OUT_H = 1920
LETTERBOX_W = 1080
LETTERBOX_H = 608
ROTATED_W = 1920
ROTATED_H = 1080
BG_HEADROOM = 1.12
CROSS_DISSOLVE_SEC = 0.6


def probe_duration(media_path: Path) -> float:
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
        encoding="utf-8",
    ).strip()
    return max(0.5, float(out or 17.0))


def master_audio(raw_audio_path: Path, audio_mode: str, out_wav: Path) -> float:
    """Apply audio mode (slowed+reverb / sped_up / original), loudnorm, and 0.2s fades."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    shaped_wav = out_wav.with_name("hook_shaped.wav")
    fx_filters: list[str] = []
    if audio_mode == "slowed_reverb":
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

    shaped_dur = probe_duration(shaped_wav)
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
    dur = probe_duration(out_wav)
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

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            raw = subprocess.check_output(
                [ffmpeg_bin, "-nostats", "-loglevel", "error", "-i", str(audio_wav), "-ac", "1", "-ar", "11025", "-f", "f32le", "pipe:1"]
            )
            samples = np.frombuffer(raw, dtype=np.float32)
            hop = 551
            n = len(samples) // hop
            if n > 8:
                rms = np.sqrt(np.mean(samples[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
                flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
                thresh = float(np.mean(flux) + 1.15 * np.std(flux))
                peaks = [i * 0.05 for i in range(1, len(flux) - 1) if flux[i] > thresh and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
                spaced: list[float] = []
                for p in peaks:
                    if not spaced or p - spaced[-1] >= 0.35:
                        spaced.append(round(p, 3))
                if spaced:
                    print(f"[renderer] Detected {len(spaced)} onsets via FFmpeg PCM flux.")
                    return spaced, "ffmpeg_onset"
        except Exception as exc:  # noqa: BLE001
            print(f"[renderer] FFmpeg onset fallback failed: {exc}")

    return [round(float(t), 3) for t in np.arange(0.0, duration_sec, 0.5)], "uniform_grid"


def snap_shots_to_beats(shots: list[dict], beats: list[float], hook_duration: float) -> list[dict]:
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
        chosen = min(near, key=lambda b: abs(b - ideal)) if near else ideal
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
    pri = np.array(parse_hex_color(palette.get("primary", "#B8944A")), dtype=np.float32)
    sec = np.array(parse_hex_color(palette.get("secondary", "#5B212A")), dtype=np.float32)
    acc = np.array(parse_hex_color(palette.get("accent", "#E3C070")), dtype=np.float32)

    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = random.Random(101 + shot_idx * 41)

    mix = np.clip(0.62 * y + 0.38 * (x if shot_idx % 2 == 0 else (1.0 - x)), 0.0, 1.0)[:, :, None]
    base = bg * (1.0 - mix * 0.65) + pri * (mix * 0.42)

    cx1, cy1 = rng.uniform(0.18, 0.82), rng.uniform(0.20, 0.65)
    cx2, cy2 = rng.uniform(0.18, 0.82), rng.uniform(0.45, 0.86)
    orb1 = np.exp(-(((x - cx1) / rng.uniform(0.28, 0.46)) ** 2 + ((y - cy1) / rng.uniform(0.24, 0.40)) ** 2))[:, :, None]
    orb2 = np.exp(-(((x - cx2) / rng.uniform(0.24, 0.40)) ** 2 + ((y - cy2) / rng.uniform(0.22, 0.36)) ** 2))[:, :, None]
    arr = np.clip(base + orb1 * sec * 0.38 + orb2 * acc * 0.28, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGBA")

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    acc_t = tuple(int(v) for v in acc)
    bg_t = tuple(int(v) for v in bg)

    if perspective == "overhead":
        for r in (0.18, 0.32, 0.48):
            rad = int(min(w, h) * r)
            d.ellipse((w // 2 - rad, h // 2 - rad, w // 2 + rad, h // 2 + rad), outline=(*acc_t, 56), width=3)
    elif perspective in {"wide_silhouette", "low_angle_tracking"}:
        horizon = int(h * rng.uniform(0.60, 0.74))
        d.rectangle((0, horizon, w, h), fill=(*bg_t, 180))
        d.ellipse((int(w * cx1) - 210, horizon - 210, int(w * cx1) + 210, horizon + 210), fill=(*acc_t, 64))
    elif perspective == "reflection_frame":
        for i in range(6):
            rx = int(w * (i + 0.5) / 6)
            d.rectangle((rx - 30, 0, rx + 30, h), fill=(*acc_t, rng.randint(14, 34)))
    else:
        for _ in range(24):
            bx = rng.randint(0, w)
            by = rng.randint(0, h)
            br = rng.randint(18, max(24, min(w, h) // 14))
            d.ellipse((bx - br, by - br, bx + br, by + br), fill=(*acc_t, rng.randint(18, 52)))

    ov = ov.filter(ImageFilter.GaussianBlur(radius=22))
    return Image.alpha_composite(img, ov).convert("RGB")


def _prepare_dropin_video_clips(
    clips_dir: Path,
    shots: list[dict],
    palette: dict,
    vw: int,
    vh: int,
    fps: int,
    media_dir: Path,
    cross_dissolve_sec: float = CROSS_DISSOLVE_SEC,
) -> list[dict[str, Any]]:
    """Auto-trim, crop/scale, color-grade, and strip audio from drop-in clips in assets/clips/."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not clips_dir.exists():
        return []

    found = sorted(
        p for p in clips_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"} and p.stat().st_size > 20_000
    )
    if not found:
        return []

    acc_r, acc_g, acc_b = parse_hex_color(palette.get("accent", "#E3C070"))
    # Subtle palette shift toward Reel accent color
    rm = round(((acc_r / 255.0) - 0.5) * 0.14, 3)
    gm = round(((acc_g / 255.0) - 0.5) * 0.14, 3)
    bm = round(((acc_b / 255.0) - 0.5) * 0.14, 3)

    scenes: list[dict[str, Any]] = []
    for idx, shot in enumerate(shots):
        clip = found[idx % len(found)]
        clip_dur = max(0.5, float(shot["duration_sec"]) + cross_dissolve_sec + 0.25)
        out_name = f"clip_{idx}.mp4"
        out_file = media_dir / out_name
        vf = (
            f"scale={vw}:{vh}:force_original_aspect_ratio=increase,"
            f"crop={vw}:{vh},fps={fps},"
            f"eq=contrast=1.06:brightness=-0.04:saturation=0.90,"
            f"colorbalance=rm={rm}:gm={gm}:bm={bm}"
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                "-i",
                str(clip),
                "-t",
                f"{clip_dur:.3f}",
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                str(out_file),
            ],
            check=True,
        )
        scenes.append(
            {
                "index": shot["index"],
                "kind": "video",
                "src": f"media/{out_name}",
                "start_sec": shot["start_sec"],
                "end_sec": shot["end_sec"],
                "duration_sec": shot["duration_sec"],
                "camera_motion": shot.get("camera_motion", "zoom_in"),
            }
        )
    print(f"[renderer] Prepared {len(scenes)} graded video clip scene(s) from {clips_dir} ({len(found)} source clip(s)).")
    return scenes


def _prepare_artwork_scenes(
    shots: list[dict],
    creative_plan: dict,
    cf_account_id: str,
    cf_api_token: str,
    vw: int,
    vh: int,
    fw: int,
    fh: int,
    media_dir: Path,
) -> tuple[list[dict[str, Any]], str]:
    target_w = int(round(vw * BG_HEADROOM))
    target_h = int(round(vh * BG_HEADROOM))
    target_w += target_w % 2
    target_h += target_h % 2

    model_name = os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip() or "@cf/black-forest-labs/flux-1-schnell"
    strict_visuals = env_bool("STRICT_VISUALS", default=False)
    palette = creative_plan.get("color_palette") or {}
    scenes: list[dict[str, Any]] = []
    flux_ok = 0

    for idx, shot in enumerate(shots):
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
                        print(f"[renderer] FLUX shot {shot['index']} failed ({exc}); using procedural artwork fallback.")
        elif strict_visuals:
            raise RuntimeError("CF_ACCOUNT_ID/CF_API_TOKEN missing and STRICT_VISUALS=true.")

        if img is None:
            img = _procedural_scene(palette, shot["index"], shot["camera_perspective"], target_w, target_h)

        out_name = f"scene_{idx}.jpg"
        img.save(media_dir / out_name, format="JPEG", quality=92)
        scenes.append(
            {
                "index": shot["index"],
                "kind": "image",
                "src": f"media/{out_name}",
                "start_sec": shot["start_sec"],
                "end_sec": shot["end_sec"],
                "duration_sec": shot["duration_sec"],
                "camera_motion": shot.get("camera_motion", "zoom_in"),
            }
        )

    source = f"cloudflare_flux:{flux_ok}/{len(shots)}" if flux_ok else "procedural_fallback"
    print(f"[renderer] Prepared {len(scenes)} artwork scene(s) ({source}).")
    return scenes, source


def _encode_audio_for_remotion(mastered_wav: Path, total_dur: float, out_m4a: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH.")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(mastered_wav),
            "-filter_complex",
            f"[0:a]apad=whole_dur={total_dur:.3f}[aout]",
            "-map",
            "[aout]",
            "-t",
            f"{total_dur:.3f}",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out_m4a),
        ],
        check=True,
    )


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
            encoding="utf-8",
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
        "duration_sec": round(float((probe.get("format") or {}).get("duration") or 0.0), 3),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "video_codec": vs.get("codec_name"),
        "audio_codec": aus.get("codec_name"),
    }
    print(f"[renderer] Verified Remotion MP4: {json.dumps(summary)}")
    return summary


def _cfg_num(cfg: dict[str, Any], key: str, default: float) -> float:
    val = cfg.get(key)
    if val is None:
        return float(default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def run(
    track_info: dict,
    metaphor_plan: dict,
    hook_plan: dict,
    creative_plan: dict,
    output_path: Path = Path("output/reel.mp4"),
    cf_account_id: str = "",
    cf_api_token: str = "",
    tmp_dir: Path = Path("output/.tmp"),
    mastered_audio_path: Optional[Path] = None,
    lyrics_data: Optional[dict[str, Any]] = None,
    clips_dir: Path = Path("assets/clips"),
    remotion_dir: Path = Path("remotion"),
    props_out_path: Path = Path("output/remotion_props.json"),
    render_config: Optional[dict[str, Any]] = None,
    reuse_existing_media: bool = False,
) -> dict:
    """Prepare media assets & word-synced props and render output/reel.mp4 with Remotion."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rcfg = dict(render_config) if render_config is not None else (load_json(Path("data/render_config.json"), default={}) or {})
    cross_dissolve_sec = max(0.35, min(1.1, _cfg_num(rcfg, "cross_dissolve_sec", CROSS_DISSOLVE_SEC)))
    grain_strength = max(0.02, min(0.14, _cfg_num(rcfg, "grain_strength", float(creative_plan.get("grain_strength") if creative_plan.get("grain_strength") is not None else 0.06))))
    vignette_strength = max(0.2, min(0.75, _cfg_num(rcfg, "vignette_strength", float(creative_plan.get("vignette_strength") if creative_plan.get("vignette_strength") is not None else 0.42))))
    glow_intensity = max(0.02, min(0.4, _cfg_num(rcfg, "glow_intensity", 0.16)))
    light_leak_opacity = max(0.0, min(0.35, _cfg_num(rcfg, "light_leak_opacity", 0.14)))
    scrim_opacity = max(0.1, min(0.75, _cfg_num(rcfg, "scrim_opacity", 0.36)))
    font_size_scale = max(0.72, min(1.4, _cfg_num(rcfg, "font_size_scale", 1.0)))
    word_gap_em = max(0.24, min(0.7, _cfg_num(rcfg, "word_gap_em", 0.36)))
    active_word_scale = max(1.01, min(1.25, _cfg_num(rcfg, "active_word_scale", 1.08)))
    ken_burns_zoom = max(1.06, min(1.26, _cfg_num(rcfg, "ken_burns_zoom", 1.13)))
    particle_count = max(0, min(40, int(round(_cfg_num(rcfg, "particle_count", 18)))))
    micro_hook_dur = max(0.8, min(3.0, _cfg_num(rcfg, "hook_micro_duration_sec", float(hook_plan.get("micro_hook_duration_sec") or 1.8))))

    # 1. Master audio (reuse pre-mastered WAV if main.py already ran it before lyric_sync)
    if mastered_audio_path and mastered_audio_path.exists():
        mastered_wav = mastered_audio_path
        hook_duration = probe_duration(mastered_wav)
    else:
        raw_audio = Path(track_info["raw_audio_path"])
        mastered_wav = tmp_dir / "hook_mastered.wav"
        hook_duration = master_audio(raw_audio, creative_plan.get("audio_mode", "original"), mastered_wav)

    # 2. Detect beats & snap scene cuts
    beats, beat_source = detect_beats(mastered_wav, hook_duration)
    shots = snap_shots_to_beats(creative_plan["shots"], beats, hook_duration)
    creative_plan["shots"] = shots

    fps = max(24, min(60, int(os.getenv("REEL_FPS", "30") or 30)))
    outro_dur = max(1.0, min(2.4, _cfg_num(rcfg, "outro_duration_sec", float(creative_plan.get("outro_duration_sec") or 1.4))))
    total_dur = hook_duration + outro_dur

    aspect_mode = str(creative_plan.get("aspect_ratio_mode") or rcfg.get("aspect_ratio_mode") or "full_9_16")
    if aspect_mode not in {"full_9_16", "letterbox_16_9", "rotated_16_9"}:
        aspect_mode = "full_9_16"
    if aspect_mode == "full_9_16":
        vw, vh, fw, fh = OUT_W, OUT_H, 576, 1024
    elif aspect_mode == "letterbox_16_9":
        vw, vh, fw, fh = LETTERBOX_W, LETTERBOX_H, 1024, 576
    else:
        vw, vh, fw, fh = ROTATED_W, ROTATED_H, 1024, 576

    # 3. Clean & stage remotion/public/media/ (or reuse during retry loop for apples-to-apples tuning)
    media_dir = remotion_dir / "public" / "media"
    media_meta_path = media_dir / "media_meta.json"
    reused = False
    scenes: list[dict[str, Any]] = []
    visual_source = ""

    if reuse_existing_media and media_meta_path.exists():
        meta = load_json(media_meta_path, default={}) or {}
        cached_scenes = meta.get("scenes") or []
        audio_m4a = media_dir / "audio_mastered.m4a"
        files_ok = (
            meta.get("aspect_mode") == aspect_mode
            and len(cached_scenes) == len(shots)
            and audio_m4a.exists()
            and all((remotion_dir / "public" / str(sc.get("src") or "")).exists() for sc in cached_scenes)
            and abs(float(meta.get("total_dur") or 0.0) - total_dur) < 0.05
        )
        if files_ok:
            scenes = cached_scenes
            visual_source = f"{meta.get('visual_source', 'cached')}:reused"
            reused = True
            print(f"[renderer] Reusing staged media assets ({visual_source}, aspect={aspect_mode}).")

    if not reused:
        if media_dir.exists():
            shutil.rmtree(media_dir)
        media_dir.mkdir(parents=True, exist_ok=True)

        audio_m4a = media_dir / "audio_mastered.m4a"
        _encode_audio_for_remotion(mastered_wav, total_dur, audio_m4a)

        # Drop-in video clips take priority over generated artwork
        scenes = _prepare_dropin_video_clips(
            clips_dir,
            shots,
            creative_plan.get("color_palette") or {},
            vw,
            vh,
            fps,
            media_dir,
            cross_dissolve_sec=cross_dissolve_sec,
        )
        if scenes:
            visual_source = f"dropin_clips:{len(scenes)}"
        else:
            scenes, visual_source = _prepare_artwork_scenes(
                shots, creative_plan, cf_account_id, cf_api_token, vw, vh, fw, fh, media_dir
            )
        save_json(
            media_meta_path,
            {
                "aspect_mode": aspect_mode,
                "total_dur": round(total_dur, 3),
                "visual_source": visual_source,
                "scenes": scenes,
            },
        )

    # 4. Exact word-level synced phrases from lyric_sync (never hallucinated duplicates)
    phrases = (lyrics_data or {}).get("phrases") or []
    if not phrases:
        phrases = [
            {
                "index": s["index"],
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "duration_sec": s["duration_sec"],
                "text": s["lyric"],
                "words": [],
            }
            for s in shots
        ]

    remotion_props = {
        "fps": fps,
        "hookDurationSec": round(hook_duration, 3),
        "outroDurationSec": round(outro_dur, 3),
        "crossDissolveSec": round(cross_dissolve_sec, 3),
        "aspectRatioMode": aspect_mode,
        "showRotateIcon": bool(aspect_mode == "rotated_16_9" and creative_plan.get("show_rotate_icon")),
        "audioSrc": "media/audio_mastered.m4a",
        "songTitle": str(track_info.get("title") or ""),
        "artist": str(track_info.get("artist") or ""),
        "brandHandle": str(creative_plan.get("brand_handle") or "lyrisongs"),
        "brandingMode": str(creative_plan.get("branding_mode") or "minimal_watermark"),
        "microHookText": str(hook_plan.get("micro_hook_text") or ""),
        "microHookDurationSec": round(micro_hook_dur, 3),
        "palette": dict(creative_plan.get("color_palette") or {}),
        "fontPairing": dict(creative_plan.get("font_pairing") or {}),
        "grainStrength": round(grain_strength, 3),
        "vignetteStrength": round(vignette_strength, 3),
        "glowIntensity": round(glow_intensity, 3),
        "lightLeakOpacity": round(light_leak_opacity, 3),
        "scrimOpacity": round(scrim_opacity, 3),
        "fontSizeScale": round(font_size_scale, 3),
        "wordGapEm": round(word_gap_em, 3),
        "activeWordScale": round(active_word_scale, 3),
        "kenBurnsZoom": round(ken_burns_zoom, 3),
        "particleCount": particle_count,
        "beats": beats,
        "scenes": scenes,
        "phrases": phrases,
    }
    save_json(props_out_path, remotion_props)

    # 5. Ensure Remotion dependencies are present & render via node render.mjs
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("Node.js not found on PATH; required for Remotion rendering.")
    if not (remotion_dir / "node_modules" / "remotion").exists():
        print("[renderer] Installing Remotion dependencies...")
        subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=str(remotion_dir), check=True)

    render_script = remotion_dir / "render.mjs"
    print(f"[renderer] Rendering via Remotion LyricReel ({aspect_mode}, {total_dur:.2f}s @ {fps}fps) -> {output_path}")
    subprocess.run(
        [
            node_bin,
            str(render_script.resolve()),
            "--props",
            str(props_out_path.resolve()),
            "--output",
            str(output_path.resolve()),
        ],
        cwd=str(remotion_dir),
        check=True,
    )

    verified = _verify_video(output_path)
    return {
        "engine": "remotion",
        "video": verified,
        "aspect_ratio_mode": aspect_mode,
        "hook_duration_sec": round(hook_duration, 3),
        "outro_duration_sec": round(outro_dur, 3),
        "expected_total_duration_sec": round(total_dur, 3),
        "cross_dissolve_sec": round(cross_dissolve_sec, 3),
        "beat_source": beat_source,
        "beat_count": len(beats),
        "visual_source": visual_source,
        "props_path": str(props_out_path),
    }
