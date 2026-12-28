"""Unit tests for upgraded image-to-image Vision Critic, flat B-roll penalties, audio-lyric verification, and Whisper language resolution."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

from agents import critic, lyric_sync


class WhisperLanguageResolutionTests(unittest.TestCase):
    def test_resolve_compound_and_indian_languages(self) -> None:
        self.assertEqual(lyric_sync.resolve_whisper_language("Urdu/Punjabi"), "pa")
        self.assertEqual(lyric_sync.resolve_whisper_language("Punjabi"), "pa")
        self.assertEqual(lyric_sync.resolve_whisper_language("Hindi/English"), "hi")
        self.assertEqual(lyric_sync.resolve_whisper_language("Hinglish"), "hi")
        self.assertEqual(lyric_sync.resolve_whisper_language("Tamil"), "ta")
        self.assertEqual(lyric_sync.resolve_whisper_language("English"), "en")
        self.assertEqual(lyric_sync.resolve_whisper_language("pa"), "pa")
        self.assertIsNone(lyric_sync.resolve_whisper_language("Auto"))


class UpgradedVisionCriticTests(unittest.TestCase):
    def _make_fixtures(self, root: Path) -> dict:
        video = root / "reel.mp4"
        video.write_bytes(b"\x00" * 80_000)
        caption = root / "caption.txt"
        caption.write_text("Late night lyric hook", encoding="utf-8")
        lyrics_json = root / "lyrics.json"
        phrases = [
            {"index": 1, "start_sec": 0.0, "end_sec": 3.0, "text": "Chann vekheya te yaad teri aayi"},
            {"index": 2, "start_sec": 3.0, "end_sec": 6.0, "text": "Raat chup si lagdi hai"},
            {"index": 3, "start_sec": 6.0, "end_sec": 9.0, "text": "Dil vich tera hi naa"},
        ]
        lyrics_json.write_text(json.dumps({"source": "faster-whisper:base", "detected_language": "pa", "word_count": 16, "phrases": phrases}), encoding="utf-8")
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
        # Create 3 distinct reference keyframe folders and 5 rendered frames
        ref_kfs: list[str] = []
        for idx in range(3):
            d = root / "refs" / f"drive_ref_{idx}"
            d.mkdir(parents=True)
            p = d / "kf_0.jpg"
            Image.new("RGB", (64, 112), (40 + idx * 30, 30, 50)).save(p)
            ref_kfs.append(str(p))

        render_frames: list[Path] = []
        fdir = root / "rframes"
        fdir.mkdir(parents=True)
        for idx in range(5):
            p = fdir / f"reel_kf_{idx}.jpg"
            Image.new("RGB", (64, 112), (10 + idx * 25, 20 + idx * 20, 40)).save(p)
            render_frames.append(p)

        render_result = {
            "video": {"width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "duration_sec": 10.4, "size_bytes": 500_000},
            "expected_total_duration_sec": 10.4,
        }
        master_playbook = {"source_count": 11, "technical_stats": {"avg_cut_length_sec": 2.4}, "synthesized_traits": {"framing": "full_9_16"}}
        return {
            "video": video,
            "caption": caption,
            "lyrics_json": lyrics_json,
            "props": props,
            "ref_kfs": ref_kfs,
            "render_frames": render_frames,
            "fdir": fdir,
            "render_result": render_result,
            "master_playbook": master_playbook,
            "track_info": {"title": "Jhol", "artist": "Maanu", "language": "Urdu/Punjabi", "mood_hint": "soulful", "hook_lyrics_hint": "Chann vekheya"},
        }

    def test_interleaved_image_to_image_and_flat_broll_hard_fail(self) -> None:
        captured_contents: list = []

        class FakeModels:
            def generate_content(self, model: str, contents: list):
                captured_contents.extend(contents)
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "score": 8.6,
                            "indistinguishable_from_reference": True,  # Intentionally over-optimistic; flat B-roll must override!
                            "looks_like_flat_stock_broll": True,
                            "flat_static_subtitles": True,
                            "has_editorial_collage_layering": False,
                            "has_mixed_font_script_serif": False,
                            "blind_parity_notes": "Plain stock B-roll with centered subtitle text vs layered collage reference.",
                            "dimension_scores": {
                                "framing_full_9_16": 9.4,
                                "lyric_accuracy_clarity": 9.0,
                                "motion_pacing_energy": 8.5,
                                "editorial_collage_layering": 5.0,
                                "mixed_font_typography_and_depth": 5.2,
                                "active_word_highlight_timing": 8.0,
                                "color_grading_and_outro_polish": 8.0,
                            },
                            "clipped_or_overlapping_text": False,
                            "letterbox_visible": False,
                            "garbled_or_repeated_lyrics": False,
                            "summary": "Looks like stock B-roll with flat subtitles.",
                        }
                    )
                )

        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            fake_audio_ok = {
                "checked": True,
                "verified": True,
                "failed": False,
                "garbled": False,
                "matches_audio": True,
                "matches_mood_and_hook": True,
                "detected_audio_language": "pa",
                "match_confidence": 0.92,
                "reason": "",
                "source": "gemini_audio_verify:mock",
                "score_cap": 7.0,
            }
            with (
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["render_frames"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.05),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fake_audio_ok),
                mock.patch("agents.utils.make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
            ):
                res = critic.run_vision_critic(
                    video_path=fx["video"],
                    render_result=fx["render_result"],
                    caption_path=fx["caption"],
                    lyrics_json_path=fx["lyrics_json"],
                    props_path=fx["props"],
                    master_playbook=fx["master_playbook"],
                    render_config={},
                    reference_keyframes=fx["ref_kfs"],
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertTrue(res["image_to_image_used"])
            self.assertEqual(res["ref_keyframes_compared"], 3)
            self.assertEqual(res["rendered_keyframes_compared"], 3)
            self.assertTrue(res["flat_stock_broll_detected"])
            self.assertTrue(res["static_subtitles_detected"])
            self.assertFalse(res["approved"])
            self.assertFalse(res["indistinguishable_from_reference"])
            self.assertLessEqual(res["score"], 6.5)
            self.assertIn("FLAT_STOCK_BROLL_PENALTY (-2.5)", res["penalties"])
            self.assertIn("STATIC_SUBTITLES_PENALTY (-2.0)", res["penalties"])
            self.assertFalse(res["checks"]["no_flat_stock_broll"]["passed"])

            labels = [x for x in captured_contents if isinstance(x, str) and "KEYFRAME" in x]
            self.assertTrue(any("REFERENCE KEYFRAME 1/3" in s for s in labels))
            self.assertTrue(any("REFERENCE KEYFRAME 3/3" in s for s in labels))
            self.assertTrue(any("RENDERED KEYFRAME 1/3" in s for s in labels))
            self.assertTrue(any("RENDERED KEYFRAME 3/3" in s for s in labels))
            img_count = sum(1 for x in captured_contents if isinstance(x, Image.Image))
            self.assertEqual(img_count, 6)

    def test_garbled_punjabi_audio_mismatch_caps_score_at_7_0_and_blocks_publish(self) -> None:
        class FakeModels:
            def generate_content(self, model: str, contents: list):
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "score": 9.8,
                            "indistinguishable_from_reference": True,
                            "looks_like_flat_stock_broll": False,
                            "flat_static_subtitles": False,
                            "has_editorial_collage_layering": True,
                            "has_mixed_font_script_serif": True,
                            "blind_parity_notes": "Strong visuals.",
                            "dimension_scores": {
                                "framing_full_9_16": 9.8,
                                "lyric_accuracy_clarity": 9.8,
                                "motion_pacing_energy": 9.8,
                                "editorial_collage_layering": 9.8,
                                "mixed_font_typography_and_depth": 9.8,
                                "active_word_highlight_timing": 9.8,
                                "color_grading_and_outro_polish": 9.8,
                            },
                            "clipped_or_overlapping_text": False,
                            "letterbox_visible": False,
                            "garbled_or_repeated_lyrics": False,
                            "summary": "Great visuals.",
                        }
                    )
                )

        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            fake_audio_bad = {
                "checked": True,
                "verified": False,
                "failed": True,
                "garbled": True,
                "matches_audio": False,
                "matches_mood_and_hook": False,
                "detected_audio_language": "pa",
                "match_confidence": 0.21,
                "reason": "Garbled Punjabi transcription does not match sung chorus.",
                "source": "gemini_audio_verify:mock",
                "score_cap": 7.0,
            }
            with (
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["render_frames"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.05),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fake_audio_bad),
                mock.patch("agents.utils.make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
            ):
                res = critic.run_vision_critic(
                    video_path=fx["video"],
                    render_result=fx["render_result"],
                    caption_path=fx["caption"],
                    lyrics_json_path=fx["lyrics_json"],
                    props_path=fx["props"],
                    master_playbook=fx["master_playbook"],
                    render_config={},
                    reference_keyframes=fx["ref_kfs"],
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertLessEqual(res["score"], 7.0)
            self.assertFalse(res["approved"])
            self.assertFalse(res["indistinguishable_from_reference"])
            self.assertIn("LYRIC_AUDIO_MISMATCH_CAP (<=7.0)", res["penalties"])
            self.assertFalse(res["checks"]["audio_lyric_verification"]["passed"])

    def test_missing_real_reference_keyframes_blocks_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._make_fixtures(Path(td))
            fake_audio_ok = {
                "checked": True,
                "verified": True,
                "failed": False,
                "garbled": False,
                "matches_audio": True,
                "matches_mood_and_hook": True,
                "detected_audio_language": "pa",
                "match_confidence": 0.9,
                "reason": "",
                "source": "gemini_audio_verify:mock",
                "score_cap": 7.0,
            }
            with (
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=fx["render_frames"]),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.05),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=fake_audio_ok),
            ):
                res = critic.run_vision_critic(
                    video_path=fx["video"],
                    render_result=fx["render_result"],
                    caption_path=fx["caption"],
                    lyrics_json_path=fx["lyrics_json"],
                    props_path=fx["props"],
                    master_playbook=fx["master_playbook"],
                    render_config={},
                    reference_keyframes=[],
                    out_frames_dir=fx["fdir"],
                    gemini_api_key="test-key",
                    track_info=fx["track_info"],
                )

            self.assertFalse(res["image_to_image_used"])
            self.assertFalse(res["approved"])
            self.assertFalse(res["indistinguishable_from_reference"])
            self.assertIn("MISSING_REF_KEYFRAMES", res["penalties"])
            self.assertLessEqual(res["score"], 7.5)

    def test_verify_rendered_audio_offline_ascii_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "reel.mp4"
            video.write_bytes(b"fake")
            wav_mock = root / "rendered_audio_check.wav"

            def fake_extract(_vp: Path, out_w: Path) -> bool:
                out_w.write_bytes(b"\x00" * 32_000)
                return True

            with (
                mock.patch.object(critic, "_extract_audio_for_verification", side_effect=fake_extract),
                mock.patch.object(critic, "_transcribe_audio_with_whisper", return_value=("we danced through the neon rain all night", "en", "")),
            ):
                bad = critic.verify_rendered_audio_lyrics(
                    video_path=video,
                    phrases=[{"text": "completely wrong unrelated lyrics here"}],
                    track_info={"title": "Test", "language": "English"},
                    lyrics_meta={"detected_language": "en"},
                    out_dir=root,
                    gemini_api_key="",
                )
            self.assertTrue(bad["failed"])
            self.assertFalse(bad["verified"])
            self.assertEqual(bad["score_cap"], 7.0)
            self.assertFalse(wav_mock.exists())


if __name__ == "__main__":
    unittest.main()
