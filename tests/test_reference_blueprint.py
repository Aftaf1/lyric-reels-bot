"""Unit tests for dual Reference Blueprint extraction (Drive + viral), side-by-side diff gating, and renderer/Remotion wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import reference_blueprint
from agents import critic, renderer, self_coder
import main as bot_main


def _build_segmented_video(
    out_path: Path,
    segments: list[tuple[str, float, bool]],
    *,
    w: int = 320,
    h: int = 568,
    fps: int = 12,
    textured: bool = False,
) -> Path:
    """Create a real short MP4 with exact color-block scene cuts and optional moving box using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise unittest.SkipTest("ffmpeg unavailable")
    parts: list[str] = []
    labels: list[str] = []
    for idx, (hex_col, dur, moving) in enumerate(segments):
        c = hex_col.lstrip("#")
        base = f"color=c=0x{c}:s={w}x{h}:r={fps}:d={dur:.2f}"
        if textured:
            base += ",noise=alls=14:allf=u"
        if moving:
            # Moving bright horizontal stripe creates real frame-to-frame motion energy.
            base += f",drawbox=x='mod(t*180,{w - 60})':y='mod(t*90+{idx * 80},{h - 60})':w=60:h=60:color=white@0.92:t=fill"
        parts.append(f"{base}[v{idx}]")
        labels.append(f"[v{idx}]")
    fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(segments)}:v=1:a=0[outv]"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-filter_complex",
            fc,
            "-map",
            "[outv]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
        timeout=30,
    )
    return out_path


class ReferenceBlueprintTests(unittest.TestCase):
    def test_extract_dual_blueprints_drive_and_viral(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            drive_mp4 = _build_segmented_video(
                tdir / "drive_ref.mp4",
                [("#1A1216", 2.0, True), ("#A83232", 2.0, True), ("#D9B55C", 2.0, True)],
            )
            viral_mp4 = _build_segmented_video(
                tdir / "viral_ref.mp4",
                [
                    ("#142230", 1.2, True),
                    ("#E07A5F", 1.2, True),
                    ("#3D405B", 1.2, True),
                    ("#F2CC8F", 1.2, True),
                    ("#81B29A", 1.2, True),
                ],
            )
            drive_out = tdir / "drive_blueprint.json"
            viral_out = tdir / "viral_blueprint.json"

            drive_bp = reference_blueprint.extract_blueprint(drive_mp4, out_json=drive_out, role="drive")
            viral_bp = reference_blueprint.extract_blueprint(viral_mp4, out_json=viral_out, role="viral")

            self.assertTrue(drive_out.exists())
            self.assertTrue(viral_out.exists())

            for bp in (drive_bp, viral_bp):
                for key in (
                    "cut_timestamps",
                    "cuts_per_min",
                    "avg_shot_duration_sec",
                    "dominant_palette",
                    "motion_energy_curve",
                    "text_zone_ratio",
                    "layout_safe_zones",
                ):
                    self.assertIn(key, bp)
                self.assertGreater(bp["frames_sampled"], 0)
                pal = bp["dominant_palette"]
                self.assertTrue(pal["hex_colors"])
                for slot in ("bg", "primary", "secondary", "text", "accent"):
                    self.assertRegex(pal["mapped_palette"][slot], r"^#[0-9A-F]{6}$")
                self.assertTrue(pal["luminance_curve"])
                self.assertTrue(pal["contrast_curve"])
                self.assertTrue(bp["motion_energy_curve"])
                self.assertGreater(bp["avg_motion_energy"], 0.0)
                self.assertIn("vertical_center_pct", bp["layout_safe_zones"])

            self.assertGreaterEqual(len(drive_bp["cut_timestamps"]), 2)
            self.assertGreaterEqual(len(viral_bp["cut_timestamps"]), 3)
            self.assertGreater(viral_bp["cuts_per_min"], drive_bp["cuts_per_min"])

    def test_evaluate_blueprint_diff_gate_pass_fail_and_missing_viral(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            drive_mp4 = _build_segmented_video(
                tdir / "drive_ref.mp4",
                [("#1A1216", 2.0, True), ("#A83232", 2.0, True), ("#D9B55C", 2.0, True)],
            )
            viral_mp4 = _build_segmented_video(
                tdir / "viral_ref.mp4",
                [("#142230", 1.5, True), ("#E07A5F", 1.5, True), ("#3D405B", 1.5, True), ("#F2CC8F", 1.5, True)],
            )
            static_mp4 = _build_segmented_video(
                tdir / "static_mismatch.mp4",
                [("#0A0A0A", 6.0, False)],
            )

            drive_bp = reference_blueprint.extract_blueprint(drive_mp4, role="drive")
            viral_bp = reference_blueprint.extract_blueprint(viral_mp4, role="viral")

            # Matching rendered MP4 vs Drive passes; missing viral blueprint warns & never marks viral passed=True.
            match_no_viral = reference_blueprint.evaluate_blueprint_diff_gate(drive_mp4, drive_bp, None, out_dir=tdir / "diff_no_viral")
            self.assertTrue(match_no_viral["checked"])
            self.assertTrue(match_no_viral["drive_diff"]["passed"])
            self.assertFalse(match_no_viral["viral_diff"]["available"])
            self.assertFalse(match_no_viral["viral_diff"]["passed"])
            self.assertTrue(any("viral_blueprint.json missing" in w for w in match_no_viral["warnings"]))
            self.assertIsNone(match_no_viral["score_cap"])

            # Self-match against same blueprint passes strictly.
            self_match = reference_blueprint.evaluate_blueprint_diff_gate(drive_mp4, drive_bp, drive_bp, out_dir=tdir / "diff_match")
            self.assertTrue(self_match["gate_passed"])
            self.assertFalse(self_match["structural_failed"])
            self.assertFalse(self_match["block_blind_parity"])
            self.assertIsNone(self_match["score_cap"])

            # Static zero-cut render fails both Drive & Viral structural diff and caps at 6.2.
            mismatch = reference_blueprint.evaluate_blueprint_diff_gate(static_mp4, drive_bp, viral_bp, out_dir=tdir / "diff_fail")
            self.assertFalse(mismatch["gate_passed"])
            self.assertTrue(mismatch["structural_failed"])
            self.assertTrue(mismatch["block_blind_parity"])
            self.assertEqual(mismatch["score_cap"], reference_blueprint.BLUEPRINT_DIFF_SCORE_CAP)
            self.assertFalse(mismatch["drive_diff"]["passed"])
            self.assertFalse(mismatch["viral_diff"]["passed"])
            self.assertTrue(any("cuts_per_min" in f for f in mismatch["failures"]))

    def test_critic_hard_caps_and_strips_cosmetic_knobs_on_diff_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            drive_mp4 = _build_segmented_video(
                tdir / "drive_ref.mp4",
                [("#1A1216", 2.0, True), ("#A83232", 2.0, True), ("#D9B55C", 2.0, True)],
            )
            viral_mp4 = _build_segmented_video(
                tdir / "viral_ref.mp4",
                [("#142230", 1.5, True), ("#E07A5F", 1.5, True), ("#3D405B", 1.5, True), ("#F2CC8F", 1.5, True)],
                textured=True,
            )
            self.assertGreater(viral_mp4.stat().st_size, 20_000)
            static_mp4 = _build_segmented_video(tdir / "static_render.mp4", [("#0A0A0A", 6.0, False)])
            drive_bp = reference_blueprint.extract_blueprint(drive_mp4, role="drive")
            viral_bp = reference_blueprint.extract_blueprint(viral_mp4, role="viral")

            caption = tdir / "caption.txt"
            caption.write_text("caption line", encoding="utf-8")
            phrases = [
                {"index": 1, "start_sec": 0.0, "end_sec": 3.0, "text": "Tere bina raat"},
                {"index": 2, "start_sec": 3.0, "end_sec": 6.0, "text": "Khamosh si baat"},
            ]
            lyrics_json = tdir / "lyrics.json"
            lyrics_json.write_text(json.dumps({"source": "faster-whisper:base", "word_count": 6, "phrases": phrases}), encoding="utf-8")
            props = tdir / "props.json"
            props.write_text(
                json.dumps({"aspectRatioMode": "full_9_16", "crossDissolveSec": 0.4, "scenes": [{"index": 1}, {"index": 2}], "phrases": phrases}),
                encoding="utf-8",
            )
            fdir = tdir / "frames"
            fdir.mkdir(parents=True, exist_ok=True)
            kfs = []
            ref_kfs = []
            for i in range(5):
                p = fdir / f"r{i}.jpg"
                Image.new("RGB", (180, 320), (20 + i * 10, 30, 40)).save(p, format="JPEG")
                kfs.append(p)
            for i in range(3):
                p = fdir / f"ref{i}.jpg"
                Image.new("RGB", (180, 320), (90, 50, 40)).save(p, format="JPEG")
                ref_kfs.append(str(p))

            class FakeModels:
                def generate_content(self, model: str, contents: list):
                    joined = " ".join(str(x) for x in contents if isinstance(x, str))
                    if "TRENDING REEL KEYFRAME" in joined:
                        return SimpleNamespace(
                            text=json.dumps(
                                {
                                    "matches_viral_benchmark": True,
                                    "viral_parity_notes": "mock 9.8 viral",
                                    "dimension_scores": {
                                        "first_2s_hook_strength": 9.8,
                                        "cut_and_lyric_pacing": 9.8,
                                        "beat_sync_and_audio_mix": 9.8,
                                        "replay_loopability": 9.8,
                                        "optimal_trending_duration": 9.8,
                                    },
                                }
                            )
                        )
                    return SimpleNamespace(
                        text=json.dumps(
                            {
                                "score": 9.8,
                                "indistinguishable_from_reference": True,
                                "looks_like_flat_stock_broll": False,
                                "flat_static_subtitles": False,
                                "has_editorial_collage_layering": True,
                                "has_mixed_font_script_serif": True,
                                "outro_watermark_clean": True,
                                "blind_parity_notes": "mock 9.8 style",
                                "dimension_scores": {
                                    "framing_full_9_16": 9.8,
                                    "lyric_accuracy_clarity": 9.8,
                                    "motion_pacing_energy": 9.8,
                                    "editorial_collage_layering": 9.8,
                                    "mixed_font_typography_and_depth": 9.8,
                                    "active_word_highlight_timing": 9.8,
                                    "color_grading_and_outro_polish": 9.8,
                                },
                                "config_patch": {
                                    "grain_strength": 0.12,
                                    "vignette_strength": 0.55,
                                    "ken_burns_zoom": 1.22,
                                    "phrase_max_words": 4,
                                },
                                "summary": "mock high score",
                            }
                        )
                    )

            with (
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=kfs),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.06),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(4, 1.5)),
                mock.patch.object(
                    critic,
                    "verify_rendered_audio_lyrics",
                    return_value={"checked": True, "verified": True, "failed": False, "source": "mock", "score_cap": None},
                ),
                mock.patch("agents.utils.make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
            ):
                res = critic.run_vision_critic(
                    video_path=static_mp4,
                    render_result={
                        "video": {
                            "path": str(static_mp4),
                            "duration_sec": 6.0,
                            "width": 1080,
                            "height": 1920,
                            "video_codec": "h264",
                            "audio_codec": "aac",
                            "size_bytes": 100_000,
                        },
                        "expected_total_duration_sec": 6.0,
                        "cross_dissolve_sec": 0.4,
                    },
                    caption_path=caption,
                    lyrics_json_path=lyrics_json,
                    props_path=props,
                    master_playbook={"source_count": 3, "synthesized_traits": {}},
                    render_config={},
                    reference_keyframes=ref_kfs,
                    trending_video_path=viral_mp4,
                    trending_video_meta={"url": "https://www.instagram.com/reel/MOCK/"},
                    out_frames_dir=fdir,
                    gemini_api_key="test-key",
                    track_info={"title": "Test", "artist": "Artist", "language": "Hindi"},
                    drive_blueprint=drive_bp,
                    viral_blueprint=viral_bp,
                )

            self.assertLessEqual(res["score"], 6.2)
            self.assertLessEqual(res["style_parity"]["score"], 6.2)
            self.assertLessEqual(res["viral_retention_parity"]["score"], 6.2)
            self.assertFalse(res["indistinguishable_from_reference"])
            self.assertFalse(res["approved"])
            self.assertIn("BLUEPRINT_DRIVE_DIFF_FAILED", res["penalties"])
            self.assertIn("BLUEPRINT_VIRAL_DIFF_FAILED", res["penalties"])
            for cosmetic_key in ("grain_strength", "vignette_strength", "ken_burns_zoom"):
                self.assertNotIn(cosmetic_key, res["config_patch"])
            self.assertEqual(res["config_patch"].get("phrase_max_words"), 4)

            report = critic.format_critic_report(
                {"title": "Test", "artist": "Artist", "language": "Hindi"},
                {"archetype_id": "dark_academia"},
                [{"score": 9.0, "approved": True, "dimension_scores": {}}],
                dry_run=True,
                instagram_uploaded=False,
                post_render=res,
            )
            self.assertIn("Blueprint Diff Gate:", report)
            self.assertIn("[blueprint:drive]", report)
            self.assertIn("[blueprint:viral]", report)

    def test_renderer_adopts_palette_cuts_and_emits_blueprint_props(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            remotion_dir = tdir / "remotion"
            (remotion_dir / "node_modules" / "remotion").mkdir(parents=True, exist_ok=True)
            (remotion_dir / "render.mjs").write_text("// stub", encoding="utf-8")
            wav = tdir / "hook.wav"
            wav.write_bytes(b"RIFF")
            out_mp4 = tdir / "out.mp4"
            props_out = tdir / "remotion_props.json"

            drive_bp = {
                "source_video": "drive_ref.mp4",
                "cuts_per_min": 20.0,
                "cut_timestamps": [2.5, 5.0, 7.5],
                "avg_shot_duration_sec": 2.5,
                "analyzed_duration_sec": 10.0,
                "dominant_palette": {
                    "mapped_palette": {
                        "bg": "#120E18",
                        "primary": "#9E2A2B",
                        "secondary": "#335C67",
                        "text": "#FFF3B0",
                        "accent": "#E09F3E",
                    }
                },
                "motion_energy_curve": [0.05, 0.08, 0.06],
                "layout_safe_zones": {"left_pct": 12, "right_pct": 12, "vertical_center_pct": 48},
            }
            viral_bp = {
                "source_video": "viral_ref.mp4",
                "cuts_per_min": 36.0,
                "cut_timestamps": [1.4, 2.9, 4.4, 5.9, 7.4],
                "avg_shot_duration_sec": 1.5,
                "analyzed_duration_sec": 9.0,
                "motion_energy_curve": [0.09, 0.14, 0.11, 0.15, 0.10],
            }
            creative_plan = {
                "aspect_ratio_mode": "full_9_16",
                "asset_mode": "artwork",
                "color_palette": {"bg": "#000000", "primary": "#444444", "secondary": "#222222", "text": "#FFFFFF", "accent": "#888888"},
                "shots": [
                    {"index": 1, "start_sec": 0.0, "end_sec": 5.0, "lyric": "Line one", "flux_prompt": "wax seal, no text"},
                    {"index": 2, "start_sec": 5.0, "end_sec": 10.0, "lyric": "Line two", "flux_prompt": "compass, no text"},
                ],
            }

            with (
                mock.patch.object(renderer, "probe_duration", return_value=10.0),
                mock.patch.object(renderer, "detect_beats", return_value=([1.4, 2.9, 4.4, 5.9, 7.4], "mock")),
                mock.patch.object(renderer, "_encode_audio_for_remotion"),
                mock.patch.object(renderer, "_prepare_dropin_video_clips", return_value=[]),
                mock.patch.object(
                    renderer,
                    "_prepare_artwork_scenes",
                    side_effect=lambda shots, *a, **kw: (
                        [{"index": s["index"], "kind": "image", "src": f"media/scene_{i}.jpg", "start_sec": s["start_sec"], "end_sec": s["end_sec"], "duration_sec": s["duration_sec"], "camera_motion": "zoom_in"} for i, s in enumerate(shots)],
                        "mock_art",
                    ),
                ),
                mock.patch.object(renderer.subprocess, "run"),
                mock.patch.object(renderer.shutil, "which", return_value="/usr/bin/node"),
                mock.patch.object(
                    renderer,
                    "_verify_video",
                    return_value={"path": str(out_mp4), "size_bytes": 100_000, "duration_sec": 11.4, "width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac"},
                ),
            ):
                res = renderer.run(
                    track_info={"title": "Song", "artist": "Art"},
                    metaphor_plan={},
                    hook_plan={},
                    creative_plan=creative_plan,
                    output_path=out_mp4,
                    tmp_dir=tdir / "tmp",
                    mastered_audio_path=wav,
                    lyrics_data={"phrases": [{"index": 1, "start_sec": 0.0, "end_sec": 5.0, "duration_sec": 5.0, "text": "Line one", "words": []}]},
                    clips_dir=tdir / "no_clips",
                    remotion_dir=remotion_dir,
                    props_out_path=props_out,
                    render_config={},
                    drive_blueprint=drive_bp,
                    viral_blueprint=viral_bp,
                )

            props = json.loads(props_out.read_text(encoding="utf-8"))
            self.assertEqual(props["driveBlueprint"]["source_video"], "drive_ref.mp4")
            self.assertEqual(props["viralBlueprint"]["source_video"], "viral_ref.mp4")
            self.assertEqual(props["palette"]["bg"], "#120E18")
            self.assertEqual(props["palette"]["accent"], "#E09F3E")
            self.assertLessEqual(props["crossDissolveSec"], 0.22)
            # Hook duration stayed strictly 10.0s (not 9.0s viral duration), with extra blueprint-paced cuts scheduled.
            self.assertEqual(props["hookDurationSec"], 10.0)
            self.assertGreater(len(props["scenes"]), 2)
            self.assertTrue(res["drive_blueprint_used"])
            self.assertTrue(res["viral_blueprint_used"])
            self.assertTrue(res["blueprint_palette_adopted"])

    def test_step_summary_warns_when_viral_blueprint_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            summary_path = Path(td) / "summary.md"
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_path)}):
                bot_main._write_github_step_summary(
                    track_info={"title": "Track", "artist": "Artist", "language": "Hindi"},
                    master_playbook={"source_count": 2, "synthesized_traits": {}},
                    plan_score=8.7,
                    vision_history=[],
                    best_vision={
                        "score": 6.2,
                        "blueprint_diff": {
                            "checked": True,
                            "gate_passed": False,
                            "structural_failed": True,
                            "score_cap": 6.2,
                            "drive_diff": {
                                "available": True,
                                "passed": False,
                                "structural_similarity": 0.42,
                                "metrics": {"rendered_cuts_per_min": 0.0, "ref_cuts_per_min": 20.0, "rendered_avg_shot_sec": 6.0, "ref_avg_shot_sec": 2.0, "motion_curve_corr": 0.0},
                            },
                            "viral_diff": {"available": False, "passed": False, "metrics": {}},
                            "warnings": ["viral_blueprint.json missing — viral parity cannot pass silently (cache empty/missing)."],
                        },
                    },
                    self_code_log=[],
                    gate_status="NEEDS_REVIEW — Upload Blocked",
                    gate_reason="blueprint diff failed",
                    dry_run=True,
                    ig_uploaded=False,
                )
            text = summary_path.read_text(encoding="utf-8")
            self.assertIn("Reference Blueprint Diff Gate", text)
            self.assertIn("viral parity cannot pass silently", text)
            self.assertIn("`passed=False`", text)
            self.assertIn("`score_cap=6.2`", text)

    def test_lyric_reel_tsx_delimiter_balance_blueprints_and_outro_fix(self) -> None:
        tsx = (ROOT / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        types_ts = (ROOT / "remotion" / "src" / "types.ts").read_text(encoding="utf-8")
        self.assertEqual(self_coder._js_delimiter_balance(tsx), (0, 0, 0, 0))
        self.assertIn("driveBlueprint?: ReferenceBlueprint | null;", types_ts)
        self.assertIn("viralBlueprint?: ReferenceBlueprint | null;", types_ts)
        self.assertIn("props.driveBlueprint", tsx)
        self.assertIn("props.viralBlueprint", tsx)
        self.assertIn("zIndex: 50", tsx)
        self.assertIn("!hidePersistentChrome && outroOpacity <= 0.005", tsx)
        # Ensure no duplicate @{props.brandHandle} watermark remains on the white outro card.
        outro_section = tsx[tsx.rfind("outroOpacity > 0.005") :]
        self.assertNotIn("@{props.brandHandle}", outro_section)

    def test_all_7_blueprint_aspects_including_audio_sfx_transients(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise unittest.SkipTest("ffmpeg unavailable")
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Build a real 6s MP4 with scene cuts, parallax box motion, and pulsed audio beats.
            av_mp4 = tdir / "drive_7aspect.mp4"
            fc = (
                "color=c=0x161018:s=320x568:r=12:d=2.0,"
                "drawbox=x='mod(t*140,220)':y=200:w=70:h=160:color=white@0.9:t=fill[v0];"
                "color=c=0x9E2A2B:s=320x568:r=12:d=2.0,"
                "drawbox=x='mod(t*180,220)':y=160:w=80:h=180:color=gold@0.9:t=fill[v1];"
                "color=c=0xF5EFE2:s=320x568:r=12:d=2.0,"
                "drawbox=x='mod(t*120,220)':y=220:w=60:h=140:color=black@0.8:t=fill[v2];"
                "[v0][v1][v2]concat=n=3:v=1:a=0[outv];"
                "aevalsrc='0.8*sin(2*PI*80*t)*gt(mod(t,1.2),0.95)+0.05*sin(2*PI*440*t)':s=22050:d=6.0[outa]"
            )
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostats",
                    "-loglevel",
                    "error",
                    "-filter_complex",
                    fc,
                    "-map",
                    "[outv]",
                    "-map",
                    "[outa]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    str(av_mp4),
                ],
                check=True,
                timeout=30,
            )
            bp = reference_blueprint.extract_blueprint(av_mp4, role="drive")
            self.assertEqual(bp["version"], 2)
            # Aspect 1: cuts
            self.assertGreaterEqual(len(bp["cut_timestamps"]), 2)
            self.assertGreater(bp["cuts_per_min"], 10.0)
            # Aspect 2: visual density
            vd = bp["visual_density"]
            for k in ("foreground_coverage_ratio", "subject_density_score", "avg_texture_variance", "density_band"):
                self.assertIn(k, vd)
            # Aspect 3: depth motion profile
            dp = bp["depth_motion_profile"]
            for k in ("parallax_speed", "center_vs_border_ratio", "scale_breathing_curve", "has_parallax_depth"):
                self.assertIn(k, dp)
            self.assertTrue(dp["scale_breathing_curve"])
            # Aspect 4: transitions & motion curve
            self.assertTrue(bp["transition_types"])
            self.assertIn(bp["dominant_transition"], {"hard_cut", "whip_pan", "flash", "zoom_punch"})
            self.assertTrue(bp["motion_energy_curve"])
            # Aspect 5: safe zones & text zone ratio
            self.assertIn("text_zone_ratio", bp)
            self.assertIn("primary_text_band", bp["layout_safe_zones"])
            # Aspect 6: dominant palette
            self.assertTrue(bp["dominant_palette"]["hex_colors"])
            self.assertTrue(bp["dominant_palette"]["luminance_curve"])
            # Aspect 7: audio transient SFX peaks
            self.assertTrue(bp["has_audio_transients"])
            self.assertGreaterEqual(len(bp["sfx_timestamps"]), 1)
            self.assertIn(bp["sfx_timestamps"][0]["sfx_kind"], {"whoosh", "riser", "paper_flip", "sub_hit"})

    def test_compare_blueprints_flags_density_and_parallax_mismatch(self) -> None:
        ref_bp = {
            "cuts_per_min": 20.0,
            "avg_shot_duration_sec": 3.0,
            "avg_motion_energy": 0.05,
            "motion_energy_curve": [0.05, 0.05, 0.05],
            "dominant_palette": {"avg_luminance": 0.3, "avg_contrast": 0.2},
            "text_zone_ratio": 0.2,
            "visual_density": {"subject_density_score": 0.72},
            "depth_motion_profile": {"parallax_speed": 0.24, "has_parallax_depth": True},
            "dominant_transition": "whip_pan",
            "sfx_timestamps": [{"time_sec": 1.0}, {"time_sec": 2.5}],
        }
        flat_rendered = {
            **ref_bp,
            "visual_density": {"subject_density_score": 0.12},
            "depth_motion_profile": {"parallax_speed": 0.02, "has_parallax_depth": False},
            "dominant_transition": "hard_cut",
            "sfx_timestamps": [],
        }
        diff = reference_blueprint.compare_blueprints(flat_rendered, ref_bp, label="drive")
        self.assertFalse(diff["passed"])
        self.assertEqual(diff["score_cap"], reference_blueprint.BLUEPRINT_DIFF_SCORE_CAP)
        self.assertTrue(any("visual density mismatch" in f for f in diff["failures"]))
        self.assertTrue(any("depth parallax mismatch" in f for f in diff["failures"]))
        self.assertEqual(diff["metrics"]["sfx_peak_count_delta"], 2)

    def test_renderer_maps_scene_blocks_seeded_overlays_cutouts_and_sfx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            remotion_dir = tdir / "remotion"
            (remotion_dir / "node_modules" / "remotion").mkdir(parents=True, exist_ok=True)
            (remotion_dir / "render.mjs").write_text("// stub", encoding="utf-8")
            cutouts_dir = tdir / "cutouts"
            cutouts_dir.mkdir(parents=True, exist_ok=True)
            cut_img = Image.new("RGBA", (220, 280), (0, 0, 0, 0))
            px = cut_img.load()
            for cy in range(24, 256):
                for cx in range(24, 196):
                    px[cx, cy] = ((cx * 7 + cy * 3) % 256, (cx * 5 + cy * 11) % 256, (cx * 13 + cy) % 256, 215)
            cut_img.save(cutouts_dir / "rose_cutout.png", format="PNG")
            wav = tdir / "hook.wav"
            wav.write_bytes(b"RIFF")
            out_mp4 = tdir / "out.mp4"
            props_out = tdir / "remotion_props.json"

            viral_bp = {
                "source_video": "viral.mp4",
                "cuts_per_min": 24.0,
                "cut_timestamps": [2.2, 4.4, 6.6],
                "avg_shot_duration_sec": 2.2,
                "analyzed_duration_sec": 9.0,
                "first_2s_motion_energy": 0.09,
                "transition_types": [
                    {"time_sec": 2.2, "type": "whip_pan", "intensity": 0.8},
                    {"time_sec": 4.4, "type": "flash", "intensity": 0.9},
                    {"time_sec": 6.6, "type": "zoom_punch", "intensity": 0.7},
                ],
                "sfx_timestamps": [
                    {"time_sec": 1.1, "strength": 0.8, "sfx_kind": "whoosh"},
                    {"time_sec": 3.3, "strength": 0.9, "sfx_kind": "paper_flip"},
                    {"time_sec": 5.5, "strength": 0.85, "sfx_kind": "sub_hit"},
                ],
            }
            drive_bp = {
                "source_video": "drive.mp4",
                "visual_density": {"density_band": "layered_collage", "subject_density_score": 0.68},
                "depth_motion_profile": {"parallax_speed": 0.18, "scale_breathing_curve": [0.05, 0.12, 0.08], "has_parallax_depth": True},
                "dominant_palette": {"mapped_palette": {"bg": "#110D14", "primary": "#9E2A2B", "secondary": "#335C67", "text": "#F8F3EA", "accent": "#E09F3E"}},
            }
            creative_plan = {
                "aspect_ratio_mode": "full_9_16",
                "asset_mode": "collage_editorial",
                "color_palette": {"bg": "#000000", "primary": "#444444", "secondary": "#222222", "text": "#FFFFFF", "accent": "#888888"},
                "shots": [
                    {"index": 1, "start_sec": 0.0, "end_sec": 5.0, "lyric": "One", "flux_prompt": "wax seal, no text"},
                    {"index": 2, "start_sec": 5.0, "end_sec": 10.0, "lyric": "Two", "flux_prompt": "watch, no text"},
                ],
            }

            with (
                mock.patch.object(renderer, "probe_duration", return_value=10.0),
                mock.patch.object(renderer, "detect_beats", return_value=([2.2, 4.4, 6.6], "mock")),
                mock.patch.object(renderer, "_encode_audio_for_remotion"),
                mock.patch.object(renderer, "_prepare_dropin_video_clips", return_value=[]),
                mock.patch.object(
                    renderer,
                    "_prepare_artwork_scenes",
                    side_effect=lambda shots, *a, **kw: (
                        [{"index": s["index"], "kind": "image", "src": f"media/scene_{i}.jpg", "foregroundSrc": f"media/insert_{i}.jpg", "start_sec": s["start_sec"], "end_sec": s["end_sec"], "duration_sec": s["duration_sec"], "camera_motion": "zoom_in"} for i, s in enumerate(shots)],
                        "mock_collage",
                    ),
                ),
                mock.patch.object(renderer.subprocess, "run"),
                mock.patch.object(renderer.shutil, "which", return_value="/usr/bin/node"),
                mock.patch.object(
                    renderer,
                    "_verify_video",
                    return_value={"path": str(out_mp4), "size_bytes": 100_000, "duration_sec": 11.4, "width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac"},
                ),
            ):
                res = renderer.run(
                    track_info={"title": "Song", "artist": "Art"},
                    metaphor_plan={},
                    hook_plan={},
                    creative_plan=creative_plan,
                    output_path=out_mp4,
                    tmp_dir=tdir / "tmp",
                    mastered_audio_path=wav,
                    lyrics_data={"phrases": [{"index": 1, "start_sec": 0.0, "end_sec": 5.0, "duration_sec": 5.0, "text": "One", "words": []}]},
                    clips_dir=tdir / "no_clips",
                    remotion_dir=remotion_dir,
                    props_out_path=props_out,
                    render_config={},
                    drive_blueprint=drive_bp,
                    viral_blueprint=viral_bp,
                    cutouts_dir=cutouts_dir,
                    textures_dir=ROOT / "assets" / "textures",
                    sfx_dir=ROOT / "assets" / "sfx",
                )

            props = json.loads(props_out.read_text(encoding="utf-8"))
            self.assertEqual(props["grainOverlaySrc"], "media/textures/film_grain_overlay.png")
            self.assertEqual(props["lightLeakOverlaySrc"], "media/textures/warm_light_leak.png")
            self.assertEqual(props["vignetteOverlaySrc"], "media/textures/torn_edge_vignette.png")
            self.assertTrue((remotion_dir / "public" / "media" / "textures" / "film_grain_overlay.png").exists())
            self.assertTrue((remotion_dir / "public" / "media" / "cutouts" / "rose_cutout.png").exists())
            self.assertTrue(props["sfxEvents"])
            self.assertLessEqual(len(props["sfxEvents"]), 8)
            for ev in props["sfxEvents"]:
                self.assertTrue((remotion_dir / "public" / ev["src"]).exists())
                self.assertGreaterEqual(ev["volume"], 0.25)
                self.assertLessEqual(ev["volume"], 0.32)
            # Confirm scene cuts align cleanly (priority 0 cues not swallowed by nearby transients)
            event_times = [ev["time_sec"] for ev in props["sfxEvents"]]
            self.assertIn(2.2, event_times)
            blocks = set(res["scene_blocks"])
            self.assertIn("EditorialTitleSlam", blocks)
            self.assertIn("MultiPlaneCollageScene", blocks)
            self.assertIn("AtmosphericDepthScene", blocks)
            self.assertTrue(any(sc.get("cutoutSrc") == "media/cutouts/rose_cutout.png" for sc in props["scenes"]))
            self.assertTrue(any(sc.get("transitionIn") == "whip_pan" for sc in props["scenes"]))

            # Verify LyricReel.tsx declares all 3 scene blocks, overlays, ducking, and Sequence SFX audio
            tsx = (ROOT / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
            for token in (
                "const MultiPlaneCollageScene:",
                "const EditorialTitleSlam:",
                "const AtmosphericDepthScene:",
                "props.grainOverlaySrc",
                "props.lightLeakOverlaySrc",
                "props.vignetteOverlaySrc",
                "mainAudioVolume",
                "<Sequence ",
            ):
                self.assertIn(token, tsx)

    def test_seeded_cutouts_and_polished_sfx_specs(self) -> None:
        import wave
        cutouts = sorted((ROOT / "assets" / "cutouts").glob("*.png"))
        self.assertGreaterEqual(len(cutouts), 4)
        self.assertLessEqual(len(cutouts), 6)
        for p in cutouts:
            self.assertGreater(p.stat().st_size, 10_000, f"Cutout unexpectedly small: {p.name}")
            with Image.open(p) as im:
                self.assertEqual(im.mode, "RGBA", f"Cutout not RGBA: {p.name}")
                ext_a = im.getchannel("A").getextrema()
                self.assertEqual(ext_a[0], 0, f"Cutout missing transparent background pixels: {p.name}")
                self.assertGreater(ext_a[1], 180, f"Cutout missing opaque subject pixels: {p.name}")

        for name in ("whoosh.wav", "riser.wav", "paper_flip.wav", "sub_hit.wav"):
            wav_p = ROOT / "assets" / "sfx" / name
            self.assertTrue(wav_p.exists())
            with wave.open(str(wav_p), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 44100)
                self.assertGreater(wf.getnframes(), 10_000)


if __name__ == "__main__":
    unittest.main()
