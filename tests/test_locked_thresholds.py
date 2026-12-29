"""Unit tests verifying locked quality thresholds, independent parity gates, supervisor tamper checks, and Node 24 workflows."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import critic, supervisor


def _make_img(path: Path, color: tuple[int, int, int] = (40, 40, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (180, 320), color=color).save(path, format="JPEG")
    return path


def _make_dual_fixtures(td: Path) -> dict:
    reel = td / "reel.mp4"
    reel.write_bytes(b"\x00" * 100_000)
    trending = td / "trending.mp4"
    trending.write_bytes(b"\x00" * 80_000)
    caption = td / "caption.txt"
    caption.write_text("caption line", encoding="utf-8")
    lyrics_json = td / "lyrics_timestamps.json"
    phrases = [
        {"index": 1, "start_sec": 0.0, "end_sec": 3.0, "text": "Tere bina jeena kya"},
        {"index": 2, "start_sec": 3.0, "end_sec": 6.0, "text": "Raaton ka safar hai"},
    ]
    lyrics_json.write_text(json.dumps({"source": "faster-whisper:base", "word_count": 8, "phrases": phrases}), encoding="utf-8")
    props = td / "remotion_props.json"
    props.write_text(
        json.dumps({"aspectRatioMode": "full_9_16", "crossDissolveSec": 0.6, "scenes": [{"index": 1}, {"index": 2}], "phrases": phrases}),
        encoding="utf-8",
    )
    fdir = td / "frames"
    frames = [_make_img(fdir / f"r{i}.jpg", (30 + i * 10, 40, 60)) for i in range(5)]
    ref_kfs = [str(_make_img(fdir / f"ref{i}.jpg", (90, 70, 50))) for i in range(3)]
    return {
        "reel": reel,
        "trending": trending,
        "caption": caption,
        "lyrics_json": lyrics_json,
        "props": props,
        "fdir": fdir,
        "frames": frames,
        "ref_kfs": ref_kfs,
        "master_playbook": {"source_count": 3, "synthesized_traits": {}},
        "render_result": {
            "video": {"path": str(reel), "duration_sec": 10.0, "width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "size_bytes": 100_000},
            "expected_total_duration_sec": 10.0,
            "cross_dissolve_sec": 0.6,
        },
        "track_info": {"title": "Test", "artist": "Artist", "language": "Hindi"},
        "audio_ok": {"checked": True, "verified": True, "failed": False, "source": "mock", "score_cap": None},
    }


def _run_dual_mock(
    fx: dict,
    *,
    style_score: float,
    viral_score: float,
    blind_parity: bool = True,
    target_override: float = 9.3,
    style_target_override: float = 9.2,
    viral_target_override: float = 9.0,
) -> dict:
    class FakeModels:
        def generate_content(self, model: str, contents: list):
            joined = " ".join(str(x) for x in contents if isinstance(x, str))
            if "TRENDING REEL KEYFRAME" in joined:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "matches_viral_benchmark": viral_score >= 9.0,
                            "viral_parity_notes": "mock viral eval",
                            "dimension_scores": {
                                "first_2s_hook_strength": viral_score,
                                "cut_and_lyric_pacing": viral_score,
                                "beat_sync_and_audio_mix": viral_score,
                                "replay_loopability": viral_score,
                                "optimal_trending_duration": viral_score,
                            },
                        }
                    )
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "score": style_score,
                        "indistinguishable_from_reference": blind_parity,
                        "looks_like_flat_stock_broll": False,
                        "flat_static_subtitles": False,
                        "has_editorial_collage_layering": True,
                        "has_mixed_font_script_serif": True,
                        "outro_watermark_clean": True,
                        "blind_parity_notes": "mock style eval",
                        "dimension_scores": {
                            "framing_full_9_16": style_score,
                            "lyric_accuracy_clarity": style_score,
                            "motion_pacing_energy": style_score,
                            "editorial_collage_layering": style_score,
                            "mixed_font_typography_and_depth": style_score,
                            "active_word_highlight_timing": style_score,
                            "color_grading_and_outro_polish": style_score,
                        },
                        "clipped_or_overlapping_text": False,
                        "letterbox_visible": False,
                        "garbled_or_repeated_lyrics": False,
                        "summary": "mock summary",
                    }
                )
            )

    with (
        mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["frames"]),
        mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
        mock.patch.object(critic, "_measure_frame_motion", return_value=0.06),
        mock.patch.object(critic, "_estimate_video_cut_count", return_value=(4, 2.4)),
        mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fx["audio_ok"]),
        mock.patch("agents.utils.make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
    ):
        return critic.run_vision_critic(
            video_path=fx["reel"],
            render_result=fx["render_result"],
            caption_path=fx["caption"],
            lyrics_json_path=fx["lyrics_json"],
            props_path=fx["props"],
            master_playbook=fx["master_playbook"],
            render_config={},
            reference_keyframes=fx["ref_kfs"],
            trending_video_path=fx["trending"],
            trending_video_meta={"url": "https://www.instagram.com/reel/MOCK/"},
            out_frames_dir=fx["fdir"],
            gemini_api_key="test-key",
            target_score=target_override,
            style_target_score=style_target_override,
            viral_target_score=viral_target_override,
            track_info=fx["track_info"],
        )


class LockedThresholdsTests(unittest.TestCase):
    def test_pre_render_plan_threshold_raised_to_8_5(self) -> None:
        base_track = {"title": "Song", "artist": "Art", "song_key": "art::song", "hook_duration_sec": 12.0}
        phrases = [
            {"metaphor_concept": "antique brass compass drifting across velvet table at twilight", "image_prompt": "compass, no text"}
            for _ in range(5)
        ]
        shots = [
            {"camera_perspective": p, "flux_prompt": "cinematic object, no text"}
            for p in ["extreme_close_up", "wide_silhouette", "pov", "overhead", "reflection_frame"]
        ]
        creative = {
            "archetype_id": "dark_academia",
            "original_concept": "bespoke midnight candle study",
            "art_style_summary": "archival chiaroscuro",
            "aspect_ratio_mode": "full_9_16",
            "color_palette": {"primary": "#B8944A"},
            "font_pairing": {"display_font": "Cormorant Garamond", "body_font": "Plus Jakarta Sans"},
            "shots": shots,
        }
        playbook = {"archetypes": [{"id": "dark_academia"}], "reference_patterns": []}
        hook = {"opening_visual_directive": "macro flame", "caption": "late night echo", "pinned_comment": "which line?"}

        with mock.patch.object(
            critic,
            "gemini_generate_json",
            return_value=(
                {"metaphor_depth": 8.0, "hook_strength": 8.0, "visual_variety": 8.0, "playbook_alignment": 8.0, "cloning_risk_detected": False},
                "mock",
            ),
        ):
            low_res = critic.run(base_track, {"phrases": phrases}, hook, creative, playbook, {"reels": []}, gemini_api_key="k")
        self.assertLess(low_res["score"], 8.5)
        self.assertFalse(low_res["approved"])

        with mock.patch.object(
            critic,
            "gemini_generate_json",
            return_value=(
                {"metaphor_depth": 8.6, "hook_strength": 8.6, "visual_variety": 8.6, "playbook_alignment": 8.6, "cloning_risk_detected": False},
                "mock",
            ),
        ):
            ok_res = critic.run(base_track, {"phrases": phrases}, hook, creative, playbook, {"reels": []}, gemini_api_key="k")
        self.assertGreaterEqual(ok_res["score"], 8.5)
        self.assertTrue(ok_res["approved"])

    def test_independent_style_and_viral_gates_cannot_rescue_each_other(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = _make_dual_fixtures(Path(td))

            # Style 9.1 < 9.2 cannot be rescued by Viral 9.9 (even though avg 9.5 >= 9.3!)
            res_style_fail = _run_dual_mock(fx, style_score=9.1, viral_score=9.9, blind_parity=True)
            self.assertEqual(res_style_fail["style_parity"]["score"], 9.1)
            self.assertFalse(res_style_fail["style_parity"]["passed"])
            self.assertEqual(res_style_fail["viral_retention_parity"]["score"], 9.9)
            self.assertTrue(res_style_fail["viral_retention_parity"]["passed"])
            self.assertIn("STYLE_PARITY_FAILED", res_style_fail["penalties"])
            self.assertFalse(res_style_fail["indistinguishable_from_reference"])
            self.assertFalse(res_style_fail["approved"])

            # Viral 8.9 < 9.0 cannot be rescued by Style 9.9 (even though avg 9.4 >= 9.3!)
            res_viral_fail = _run_dual_mock(fx, style_score=9.9, viral_score=8.9, blind_parity=True)
            self.assertEqual(res_viral_fail["style_parity"]["score"], 9.9)
            self.assertEqual(res_viral_fail["viral_retention_parity"]["score"], 8.9)
            self.assertFalse(res_viral_fail["viral_retention_parity"]["passed"])
            self.assertIn("VIRAL_RETENTION_PARITY_FAILED", res_viral_fail["penalties"])
            self.assertFalse(res_viral_fail["indistinguishable_from_reference"])
            self.assertFalse(res_viral_fail["approved"])

            # Style 9.2 >= 9.2 and Viral 9.0 >= 9.0, BUT overall 9.1 < 9.3 -> BLOCKED!
            res_overall_fail = _run_dual_mock(fx, style_score=9.2, viral_score=9.0, blind_parity=True)
            self.assertTrue(res_overall_fail["style_parity"]["passed"])
            self.assertTrue(res_overall_fail["viral_retention_parity"]["passed"])
            self.assertEqual(res_overall_fail["score"], 9.1)
            self.assertFalse(res_overall_fail["approved"])

            # Passing boundary: Style 9.2, Viral 9.4 -> overall 9.3, blind_parity=True -> APPROVED!
            res_pass = _run_dual_mock(fx, style_score=9.2, viral_score=9.4, blind_parity=True)
            self.assertTrue(res_pass["style_parity"]["passed"])
            self.assertTrue(res_pass["viral_retention_parity"]["passed"])
            self.assertEqual(res_pass["score"], 9.3)
            self.assertTrue(res_pass["indistinguishable_from_reference"])
            self.assertTrue(res_pass["approved"])

            # blind_parity=False blocks even with 9.6 / 9.6
            res_bp_false = _run_dual_mock(fx, style_score=9.6, viral_score=9.6, blind_parity=False)
            self.assertFalse(res_bp_false["indistinguishable_from_reference"])
            self.assertFalse(res_bp_false["approved"])

            # Relaxed caller overrides are clamped up to locked floors (9.3 / 9.2 / 9.0)
            res_clamped = _run_dual_mock(
                fx,
                style_score=9.1,
                viral_score=8.9,
                blind_parity=True,
                target_override=7.0,
                style_target_override=7.0,
                viral_target_override=7.0,
            )
            self.assertEqual(res_clamped["target_score"], 9.3)
            self.assertEqual(res_clamped["style_target_score"], 9.2)
            self.assertEqual(res_clamped["viral_target_score"], 9.0)
            self.assertFalse(res_clamped["approved"])

    def test_supervisor_safety_validator_detects_tampered_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "agents").mkdir(parents=True)
            data_dir = root / "data"
            data_dir.mkdir(parents=True)
            mp = data_dir / "master_playbook.json"
            wl = data_dir / "watchlist.json"
            dec = data_dir / "supervisor_decisions.json"
            mp.write_text(json.dumps({"target_score_threshold": 9.3, "default_aspect_ratio_mode": "full_9_16", "source_count": 2}), encoding="utf-8")
            wl.write_text(json.dumps({"min_style_similarity": 8.8, "min_engagement": {}, "seen_urls": []}), encoding="utf-8")
            dec.write_text(json.dumps({"retry_limits": {"max_critic_retries": 2, "max_vision_retries": 2}}), encoding="utf-8")
            (root / "agents" / "critic.py").write_text(
                "ref_videos_synthesized < 1\nindistinguishable_from_reference\n"
                "PLAN_MIN_SCORE = 8.5\nVISION_TARGET_SCORE = 9.3\n"
                "STYLE_PARITY_MIN_SCORE = 9.0\nVIRAL_PARITY_MIN_SCORE = 9.0\n",
                encoding="utf-8",
            )
            (root / "main.py").write_text(
                "PLAN_MIN_SCORE = 8.5\nVISION_TARGET_SCORE = 9.3\n"
                "STYLE_PARITY_MIN_SCORE = 9.2\nVIRAL_PARITY_MIN_SCORE = 9.0\n"
                "ref_videos_synthesized >= 1\n",
                encoding="utf-8",
            )
            ok, msg = supervisor._validate_repository_safety(
                root,
                mp,
                wl,
                dec,
                {
                    "target_score_threshold": 9.3,
                    "default_aspect_ratio_mode": "full_9_16",
                    "source_count": 2,
                    "min_style_similarity": 8.8,
                    "min_engagement": {},
                    "seen_urls": [],
                },
            )
            self.assertFalse(ok)
            self.assertIn("STYLE_PARITY_MIN_SCORE = 9.2", msg)

    def test_workflows_use_node24_v7_actions_only(self) -> None:
        wf_dir = ROOT / ".github" / "workflows"
        files = sorted(wf_dir.glob("*.yml"))
        self.assertGreaterEqual(len(files), 2)
        for wf in files:
            text = wf.read_text(encoding="utf-8")
            uses = re.findall(r"uses:\s*(actions/[a-zA-Z0-9_-]+)@(v\d+)", text)
            self.assertTrue(uses, f"Expected GitHub actions in {wf.name}")
            for action, ver in uses:
                self.assertGreaterEqual(
                    int(ver[1:]),
                    7,
                    f"Deprecated Node 20 action found in {wf.name}: {action}@{ver}",
                )


if __name__ == "__main__":
    unittest.main()
