"""Unit tests for Gemini File API overall-video critic mode, 20s reference slicing, and dense 8-12 keyframe fallback."""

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

from agents import critic, reference_synthesizer as rs


class VideoCriticFileApiTests(unittest.TestCase):
    def _make_fixtures(self, root: Path) -> dict:
        reel = root / "reel.mp4"
        reel.write_bytes(b"\x00" * 120_000)
        ref_mp4 = root / "drive_ref.mp4"
        ref_mp4.write_bytes(b"\x00" * 150_000)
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
            Image.new("RGB", (64, 112), (30 + idx * 30, 30, 40)).save(p)
            ref_kfs.append(str(p))

        fdir = root / "frames"
        fdir.mkdir(parents=True)
        frames_5 = []
        for i in range(5):
            p = fdir / f"reel_kf_{i}.jpg"
            Image.new("RGB", (64, 112), (20 + i * 25, 25 + i * 15, 45)).save(p)
            frames_5.append(p)

        frames_10 = []
        ddir = fdir / "dense_fallback"
        ddir.mkdir(parents=True)
        for i in range(10):
            p = ddir / f"reel_kf_{i}.jpg"
            Image.new("RGB", (64, 112), (10 + i * 20, 20 + i * 15, 50)).save(p)
            frames_10.append(p)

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
            "caption": caption,
            "lyrics_json": lyrics_json,
            "props": props,
            "ref_kfs": ref_kfs,
            "fdir": fdir,
            "frames_5": frames_5,
            "frames_10": frames_10,
            "audio_ok": audio_ok,
            "render_result": {
                "video": {"width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "duration_sec": 10.4, "size_bytes": 400_000},
                "expected_total_duration_sec": 10.4,
            },
            "master_playbook": {"source_count": 11, "technical_stats": {"avg_cut_length_sec": 2.4}, "synthesized_traits": {"framing": "full_9_16"}},
            "track_info": {"title": "Jo Tum Mere Ho", "artist": "Anuv Jain", "language": "Hindi", "mood_hint": "moody", "hook_lyrics_hint": "Jo tum mere ho"},
        }

    def test_video_file_api_uploads_both_videos_cleans_up_and_enforces_hard_fails(self) -> None:
        captured_contents: list = []
        deleted_names: list[str] = []

        class FakeFiles:
            def delete(self, name: str) -> None:
                deleted_names.append(name)

        class FakeModels:
            def generate_content(self, model: str, contents: list):
                captured_contents.extend(contents)
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "score": 8.9,
                            "indistinguishable_from_reference": True,
                            "looks_like_flat_stock_broll": True,
                            "flat_static_subtitles": False,
                            "has_editorial_collage_layering": False,
                            "has_mixed_font_script_serif": True,
                            "outro_watermark_clean": False,
                            "blind_parity_notes": "Motion feels like generic stock B-roll and watermark bled onto outro.",
                            "dimension_scores": {
                                "framing_full_9_16": 9.2,
                                "lyric_accuracy_clarity": 9.0,
                                "motion_pacing_energy": 8.2,
                                "editorial_collage_layering": 5.0,
                                "mixed_font_typography_and_depth": 8.0,
                                "active_word_highlight_timing": 8.0,
                                "color_grading_and_outro_polish": 6.5,
                            },
                            "clipped_or_overlapping_text": False,
                            "letterbox_visible": False,
                            "garbled_or_repeated_lyrics": False,
                            "summary": "Overall pacing is flat stock B-roll with an outro watermark leak.",
                        }
                    )
                )

        fake_client = SimpleNamespace(files=FakeFiles(), models=FakeModels())

        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            slice_path = fx["fdir"] / "ref_slice_20s.mp4"
            slice_path.write_bytes(b"\x00" * 90_000)

            uploaded_objs = [
                SimpleNamespace(name="files/ref_slice_1", state="ACTIVE"),
                SimpleNamespace(name="files/rendered_reel_1", state="ACTIVE"),
            ]

            with (
                mock.patch.object(critic, "_prepare_reference_video_slice", return_value=(slice_path, 20.0, "")),
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["frames_5"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.045),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(4, 2.6)),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fx["audio_ok"]),
                mock.patch("agents.utils.make_gemini_client", return_value=fake_client),
                mock.patch("agents.utils.upload_and_wait_gemini_file", side_effect=uploaded_objs),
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
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertEqual(res["evaluation_mode"], "video_file_api")
            self.assertTrue(res["video_evaluation_used"])
            self.assertEqual(res["reference_video_slice_sec"], 20.0)
            self.assertTrue(res["source"].startswith("gemini_video:"))
            self.assertFalse(res["approved"])
            self.assertFalse(res["indistinguishable_from_reference"])
            self.assertLessEqual(res["score"], 6.5)
            self.assertIn("FLAT_STOCK_BROLL_PENALTY (-2.5)", res["penalties"])
            self.assertIn("OUTRO_WATERMARK_PENALTY (-1.5)", res["penalties"])
            self.assertEqual(sorted(deleted_names), ["files/ref_slice_1", "files/rendered_reel_1"])
            self.assertFalse(slice_path.exists())
            labels = [x for x in captured_contents if isinstance(x, str)]
            self.assertTrue(any("REFERENCE VIDEO SLICE" in s for s in labels))
            self.assertTrue(any("FULL RENDERED REEL" in s for s in labels))

    def test_file_api_timeout_falls_back_to_dense_10_keyframes_and_cut_metrics(self) -> None:
        captured_contents: list = []
        deleted_names: list[str] = []

        class FakeFiles:
            def delete(self, name: str) -> None:
                deleted_names.append(name)

        class FakeModels:
            def generate_content(self, model: str, contents: list):
                captured_contents.extend(contents)
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "score": 6.4,
                            "indistinguishable_from_reference": False,
                            "looks_like_flat_stock_broll": False,
                            "flat_static_subtitles": True,
                            "has_editorial_collage_layering": True,
                            "has_mixed_font_script_serif": False,
                            "outro_watermark_clean": True,
                            "blind_parity_notes": "Static subtitle feel across middle frames.",
                            "dimension_scores": {
                                "framing_full_9_16": 9.0,
                                "lyric_accuracy_clarity": 9.0,
                                "motion_pacing_energy": 6.8,
                                "editorial_collage_layering": 7.2,
                                "mixed_font_typography_and_depth": 5.2,
                                "active_word_highlight_timing": 7.0,
                                "color_grading_and_outro_polish": 7.5,
                            },
                            "summary": "Typography still reads static across 10 sampled frames.",
                        }
                    )
                )

        fake_client = SimpleNamespace(files=FakeFiles(), models=FakeModels())

        def fake_extract(video_path: Path, out_dir: Path, dur: float, count: int = 5):
            return fx["frames_10"] if count == 10 else fx["frames_5"]

        def fake_upload(client, file_path: Path, poll_timeout_sec: int = 90):
            if "ref_slice" in file_path.name:
                return SimpleNamespace(name="files/ref_slice_partial", state="ACTIVE")
            raise TimeoutError("Timed out waiting for Gemini to process reel.mp4.")

        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            slice_path = fx["fdir"] / "ref_slice_20s.mp4"
            slice_path.write_bytes(b"\x00" * 90_000)

            with (
                mock.patch.object(critic, "_prepare_reference_video_slice", return_value=(slice_path, 20.0, "")),
                mock.patch.object(critic, "extract_rendered_keyframes", side_effect=fake_extract),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.052),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(5, 2.08)),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fx["audio_ok"]),
                mock.patch("agents.utils.make_gemini_client", return_value=fake_client),
                mock.patch("agents.utils.upload_and_wait_gemini_file", side_effect=fake_upload),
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
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertEqual(res["evaluation_mode"], "dense_keyframes_fallback")
            self.assertFalse(res["video_evaluation_used"])
            self.assertTrue(res["image_to_image_used"])
            self.assertEqual(res["rendered_keyframes_compared"], 10)
            self.assertEqual(res["scene_cut_count"], 5)
            self.assertEqual(res["avg_shot_sec"], 2.08)
            self.assertIn("timeout:", res["video_fallback_reason"])
            self.assertEqual(deleted_names, ["files/ref_slice_partial"])
            self.assertFalse(slice_path.exists())
            self.assertLessEqual(res["score"], 6.8)
            self.assertIn("STATIC_SUBTITLES_PENALTY (-2.0)", res["penalties"])
            self.assertTrue(any("scene_cuts=5" in str(x) for x in captured_contents if isinstance(x, str)))
            self.assertEqual(sum(1 for x in captured_contents if isinstance(x, Image.Image)), 13)

    def test_oversized_reel_triggers_size_limit_fallback_and_keeps_lyric_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            slice_path = fx["fdir"] / "ref_slice_20s.mp4"
            slice_path.write_bytes(b"\x00" * 90_000)
            bad_audio = {**fx["audio_ok"], "verified": False, "failed": True, "garbled": True, "reason": "Garbled Punjabi"}

            orig_stat = Path.stat

            def fake_stat(self_p: Path, *args, **kwargs):
                st = orig_stat(self_p, *args, **kwargs)
                if self_p == fx["reel"]:
                    return SimpleNamespace(st_size=30 * 1024 * 1024, st_mode=st.st_mode)
                return st

            with (
                mock.patch.dict("os.environ", {"CRITIC_MAX_VIDEO_MB": "5"}, clear=False),
                mock.patch.object(critic, "_prepare_reference_video_slice", return_value=(slice_path, 20.0, "")),
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["frames_10"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.04),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(3, 3.4)),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=bad_audio),
                mock.patch.object(Path, "stat", fake_stat),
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
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertEqual(res["evaluation_mode"], "dense_keyframes_fallback")
            self.assertIn("size_limit:", res["video_fallback_reason"])
            self.assertLessEqual(res["score"], 7.0)
            self.assertFalse(res["approved"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for real trim test")
    def test_prepare_reference_video_slice_real_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src_ref.mp4"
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
            sliced, sec, err = critic._prepare_reference_video_slice([str(src)], root / "out", max_sec=20.0)
            self.assertEqual(err, "")
            self.assertIsNotNone(sliced)
            self.assertTrue(sliced.exists() and sliced.stat().st_size > 20_000)
            self.assertEqual(sec, 20.0)

    def test_reference_synthesizer_returns_reference_videos_without_persisting_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs_dir = root / "refs"
            refs_dir.mkdir(parents=True)
            pb_path = root / "master_playbook.json"
            pb_path.write_text(json.dumps({"version": 1, "source_count": 0}), encoding="utf-8")
            clip = refs_dir / "ref_a.mp4"
            clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"a" * 25_000)

            with (
                mock.patch.object(rs.shutil, "which", return_value="/usr/bin/ffprobe"),
                mock.patch.object(
                    rs,
                    "_probe_video_specs",
                    return_value={"width": 1080, "height": 2400, "duration_sec": 18.0, "fps": 60.0, "aspect_ratio": "1080x2400"},
                ),
                mock.patch.object(rs, "_estimate_avg_cut_length", return_value=(2.5, 6)),
                mock.patch.object(rs, "_extract_keyframes", return_value=[]),
                mock.patch.object(
                    rs,
                    "_analyze_frame_stats",
                    return_value={"brightness": 0.25, "contrast": 0.22, "letterbox_fraction": 0.0, "dominant_hex": ["#111111"]},
                ),
            ):
                res = rs.run(
                    references_dir=refs_dir,
                    playbook_out_path=pb_path,
                    cache_dir=root / "kf",
                    drive_cache_dir=root / "drive",
                    drive_folder_url="",
                    gemini_api_key="",
                )

            self.assertEqual(res["reference_videos"], [str(clip)])
            saved = json.loads(pb_path.read_text(encoding="utf-8"))
            self.assertNotIn("video_path", saved["references_analyzed"][0])
            self.assertNotIn("duration_sec", saved["references_analyzed"][0]["specs"])


if __name__ == "__main__":
    unittest.main()
