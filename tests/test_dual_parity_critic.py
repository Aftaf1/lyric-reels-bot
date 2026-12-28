"""Unit tests for dual-benchmark scoring: Style Parity (Drive ref) vs Viral/Retention Parity (trending Reel)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

from agents import critic, viral_scout


class DualParityCriticTests(unittest.TestCase):
    def _make_fixtures(self, root: Path) -> dict:
        reel = root / "reel.mp4"
        reel.write_bytes(b"\x00" * 120_000)
        ref_mp4 = root / "drive_ref.mp4"
        ref_mp4.write_bytes(b"\x00" * 140_000)
        trending_mp4 = root / "trending_ref_20s.mp4"
        trending_mp4.write_bytes(b"\x00" * 130_000)

        caption = root / "caption.txt"
        caption.write_text("Late night hook", encoding="utf-8")
        lyrics_json = root / "lyrics.json"
        phrases = [
            {"index": 1, "start_sec": 0.0, "end_sec": 3.0, "text": "Jo tum mere ho"},
            {"index": 2, "start_sec": 3.0, "end_sec": 6.0, "text": "Toh main kuch nahi maangoon"},
            {"index": 3, "start_sec": 6.0, "end_sec": 9.0, "text": "Duniya ki koi khwahish nahi"},
        ]
        lyrics_json.write_text(
            json.dumps({"source": "faster-whisper:base", "detected_language": "hi", "word_count": 14, "phrases": phrases}),
            encoding="utf-8",
        )
        props = root / "props.json"
        props.write_text(
            json.dumps(
                {
                    "aspectRatioMode": "full_9_16",
                    "crossDissolveSec": 0.6,
                    "outroDurationSec": 1.4,
                    "scenes": [{"index": 1, "start_sec": 0.0}, {"index": 2, "start_sec": 4.5}],
                    "phrases": phrases,
                }
            ),
            encoding="utf-8",
        )

        ref_kfs: list[str] = []
        for idx in range(3):
            d = root / "refs" / f"ref_{idx}"
            d.mkdir(parents=True)
            p = d / "kf_0.jpg"
            Image.new("RGB", (64, 112), (40 + idx * 25, 30, 50)).save(p)
            ref_kfs.append(str(p))

        fdir = root / "frames"
        fdir.mkdir(parents=True)
        frames_5 = []
        for i in range(5):
            p = fdir / f"reel_kf_{i}.jpg"
            Image.new("RGB", (64, 112), (20 + i * 25, 25 + i * 15, 45)).save(p)
            frames_5.append(p)

        frames_3 = frames_5[:3]
        audio_ok = {
            "checked": True,
            "verified": True,
            "failed": False,
            "garbled": False,
            "matches_audio": True,
            "matches_mood_and_hook": True,
            "detected_audio_language": "hi",
            "match_confidence": 0.94,
            "reason": "",
            "source": "gemini_audio_verify:mock",
            "score_cap": 7.0,
        }
        return {
            "reel": reel,
            "ref_mp4": ref_mp4,
            "trending_mp4": trending_mp4,
            "caption": caption,
            "lyrics_json": lyrics_json,
            "props": props,
            "ref_kfs": ref_kfs,
            "fdir": fdir,
            "frames_5": frames_5,
            "frames_3": frames_3,
            "audio_ok": audio_ok,
            "render_result": {
                "video": {"width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "duration_sec": 10.4, "size_bytes": 400_000},
                "expected_total_duration_sec": 10.4,
            },
            "master_playbook": {"source_count": 11, "technical_stats": {"avg_cut_length_sec": 2.4}, "synthesized_traits": {"framing": "full_9_16"}},
            "track_info": {
                "title": "Jo Tum Mere Ho",
                "artist": "Anuv Jain",
                "language": "Hindi",
                "target_total_duration_sec": 10.4,
                "payoff_requires_extension": False,
            },
        }

    def test_style_and_viral_scored_separately_without_overwriting(self) -> None:
        deleted_names: list[str] = []
        call_labels: list[str] = []

        class FakeFiles:
            def delete(self, name: str) -> None:
                deleted_names.append(name)

        class FakeModels:
            def generate_content(self, model: str, contents: list):
                joined = " ".join(str(x) for x in contents if isinstance(x, str))
                if "TRENDING VIRAL REEL SLICE" in joined:
                    call_labels.append("viral")
                    return SimpleNamespace(
                        text=json.dumps(
                            {
                                "matches_viral_benchmark": False,
                                "viral_parity_notes": "Slow 0-2s opening and flat replay loop compared to trending clip.",
                                "dimension_scores": {
                                    "first_2s_hook_strength": 5.5,
                                    "cut_and_lyric_pacing": 6.0,
                                    "beat_sync_and_audio_mix": 6.5,
                                    "replay_loopability": 5.0,
                                    "optimal_trending_duration": 8.0,
                                },
                                "issues": ["Weak frame 0-2s hook."],
                                "code_edit_instructions": "Tighten frame 0-2s hook and loop ending.",
                            }
                        )
                    )
                call_labels.append("style")
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "score": 9.5,
                            "indistinguishable_from_reference": True,
                            "looks_like_flat_stock_broll": False,
                            "flat_static_subtitles": False,
                            "has_editorial_collage_layering": True,
                            "has_mixed_font_script_serif": True,
                            "outro_watermark_clean": True,
                            "blind_parity_notes": "Strong editorial collage layering and mixed-font serif+script hierarchy.",
                            "dimension_scores": {
                                "framing_full_9_16": 9.6,
                                "lyric_accuracy_clarity": 9.5,
                                "motion_pacing_energy": 9.4,
                                "editorial_collage_layering": 9.5,
                                "mixed_font_typography_and_depth": 9.6,
                                "active_word_highlight_timing": 9.4,
                                "color_grading_and_outro_polish": 9.5,
                            },
                            "clipped_or_overlapping_text": False,
                            "letterbox_visible": False,
                            "garbled_or_repeated_lyrics": False,
                            "summary": "Style parity matches Drive benchmarks.",
                        }
                    )
                )

        fake_client = SimpleNamespace(files=FakeFiles(), models=FakeModels())

        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            drive_slice = fx["fdir"] / "ref_slice_20s.mp4"
            drive_slice.write_bytes(b"\x00" * 80_000)
            trend_slice = fx["fdir"] / "trending_slice_20s.mp4"
            trend_slice.write_bytes(b"\x00" * 80_000)

            def fake_prepare(videos, out_dir, max_sec=20.0, max_bytes=25_000_000, dest_name="ref_slice_20s.mp4"):
                return (trend_slice if "trending" in dest_name else drive_slice), 20.0, ""

            uploads = [
                SimpleNamespace(name="files/drive_slice_1", state="ACTIVE"),
                SimpleNamespace(name="files/reel_reused_1", state="ACTIVE"),
                SimpleNamespace(name="files/trending_slice_1", state="ACTIVE"),
            ]
            with (
                mock.patch.object(critic, "_prepare_reference_video_slice", side_effect=fake_prepare),
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["frames_5"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.05),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(4, 2.6)),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fx["audio_ok"]),
                mock.patch("agents.utils.make_gemini_client", return_value=fake_client),
                mock.patch("agents.utils.upload_and_wait_gemini_file", side_effect=uploads),
            ):
                res = critic.run_vision_critic(
                    video_path=fx["reel"],
                    render_result=fx["render_result"],
                    caption_path=fx["caption"],
                    lyrics_json_path=fx["lyrics_json"],
                    props_path=fx["props"],
                    master_playbook=fx["master_playbook"],
                    render_config={},
                    reference_keyframes=fx["ref_kfs"],
                    reference_videos=[str(fx["ref_mp4"])],
                    trending_video_path=fx["trending_mp4"],
                    trending_video_meta={"url": "https://www.instagram.com/reel/TEST123/", "likes": 45000, "views": 320000},
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertEqual(call_labels, ["style", "viral"])
            # Uploaded reel.mp4 once and reused across both calls; all 3 deleted cleanly.
            self.assertEqual(sorted(deleted_names), ["files/drive_slice_1", "files/reel_reused_1", "files/trending_slice_1"])
            self.assertFalse(drive_slice.exists())
            self.assertFalse(trend_slice.exists())

            # Scores remain completely distinct!
            self.assertEqual(res["style_parity"]["score"], 9.5)
            self.assertTrue(res["style_parity"]["passed"])
            self.assertEqual(res["viral_retention_parity"]["score"], 6.2)
            self.assertFalse(res["viral_retention_parity"]["passed"])
            self.assertEqual(res["viral_retention_parity"]["source_url"], "https://www.instagram.com/reel/TEST123/")
            self.assertEqual(res["score"], 7.8)
            self.assertFalse(res["approved"])
            self.assertIn("VIRAL_RETENTION_PARITY_FAILED", res["penalties"])

            # Report displays both separately.
            report = critic.format_critic_report(
                fx["track_info"], {"archetype_id": "test"}, [{"score": 8.5, "approved": True}], True, False, post_render=res
            )
            self.assertIn("Style Parity (vs. Drive reference slice): 9.5/10", report)
            self.assertIn("Viral/Retention Parity (vs. trending Reel slice): 6.2/10", report)

    def test_trending_keyframe_fallback_when_no_file_api_session(self) -> None:
        class FakeModels:
            def generate_content(self, model: str, contents: list):
                joined = " ".join(str(x) for x in contents if isinstance(x, str))
                if "TRENDING REEL KEYFRAME" in joined:
                    return SimpleNamespace(
                        text=json.dumps(
                            {
                                "matches_viral_benchmark": True,
                                "viral_parity_notes": "Tight hook and pacing match trending reel.",
                                "dimension_scores": {
                                    "first_2s_hook_strength": 9.4,
                                    "cut_and_lyric_pacing": 9.4,
                                    "beat_sync_and_audio_mix": 9.4,
                                    "replay_loopability": 9.4,
                                    "optimal_trending_duration": 9.4,
                                },
                            }
                        )
                    )
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "score": 6.0,
                            "indistinguishable_from_reference": False,
                            "looks_like_flat_stock_broll": True,
                            "flat_static_subtitles": False,
                            "has_editorial_collage_layering": False,
                            "has_mixed_font_script_serif": True,
                            "outro_watermark_clean": True,
                            "blind_parity_notes": "Flat stock B-roll.",
                            "dimension_scores": {
                                "framing_full_9_16": 9.0,
                                "lyric_accuracy_clarity": 8.8,
                                "motion_pacing_energy": 6.8,
                                "editorial_collage_layering": 4.5,
                                "mixed_font_typography_and_depth": 7.8,
                                "active_word_highlight_timing": 7.5,
                                "color_grading_and_outro_polish": 7.5,
                            },
                            "summary": "Generic B-roll.",
                        }
                    )
                )

        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            with (
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["frames_5"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.05),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(4, 2.5)),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fx["audio_ok"]),
                mock.patch("agents.utils.make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
            ):
                res = critic.run_vision_critic(
                    video_path=fx["reel"],
                    render_result=fx["render_result"],
                    caption_path=fx["caption"],
                    lyrics_json_path=fx["lyrics_json"],
                    props_path=fx["props"],
                    master_playbook=fx["master_playbook"],
                    render_config={},
                    reference_keyframes=fx["ref_kfs"],
                    trending_video_path=fx["trending_mp4"],
                    trending_video_meta={"url": "https://www.instagram.com/reel/VIRAL99/"},
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            # High viral score (9.4) must NOT overwrite or rescue failed style score (<=6.5)!
            self.assertLessEqual(res["style_parity"]["score"], 6.5)
            self.assertFalse(res["style_parity"]["passed"])
            self.assertEqual(res["viral_retention_parity"]["score"], 9.4)
            self.assertTrue(res["viral_retention_parity"]["passed"])
            self.assertEqual(res["viral_retention_parity"]["evaluation_mode"], "dense_keyframes_fallback")
            self.assertLessEqual(res["score"], 6.5)
            self.assertFalse(res["approved"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for trending cache trim test")
    def test_cache_and_load_trending_reel_slice_real_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "ig_reel.mp4"
            subprocess.run(
                [
                    shutil.which("ffmpeg"),
                    "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=size=360x640:rate=24:duration=3",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(src),
                ],
                check=True,
            )
            cache_dir = root / ".cache" / "trending_ref"
            cached = viral_scout.cache_trending_reel_slice(
                src,
                url="https://www.instagram.com/reel/ABC123/",
                cache_dir=cache_dir,
                likes=12000,
                views=250000,
                style_score=9.1,
                accepted_style_gate=True,
                max_sec=20.0,
            )
            self.assertIsNotNone(cached)
            loaded_path, loaded_meta = viral_scout.load_cached_trending_reel(cache_dir)
            self.assertEqual(loaded_path, cached)
            self.assertEqual(loaded_meta["url"], "https://www.instagram.com/reel/ABC123/")
            self.assertTrue(loaded_meta["accepted_style_gate"])
            self.assertEqual(loaded_meta["likes"], 12000)


if __name__ == "__main__":
    unittest.main()
