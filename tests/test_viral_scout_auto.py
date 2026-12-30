"""Unit tests for resilient automatic viral_scout discovery, 7-aspect viral blueprint extraction, and strict no-silent-pass Viral Parity gating."""

from __future__ import annotations

import json
from pathlib import Path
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

from agents import critic, viral_scout


def _make_vertical_clip(dest: Path, *, width: int = 180, height: int = 320, duration: float = 3.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate=12:duration={duration:.2f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(dest),
        ],
        check=True,
    )
    return dest


class ViralScoutAutoTests(unittest.TestCase):
    def test_lyric_short_filter_and_ranking(self) -> None:
        ok_noise, reason_noise, _ = viral_scout._is_valid_lyric_short_info(
            {"title": "CapCut lyric edit tutorial", "duration": 20, "width": 720, "height": 1280}
        )
        self.assertFalse(ok_noise)
        self.assertEqual(reason_noise, "noise_title")

        ok_land, reason_land, _ = viral_scout._is_valid_lyric_short_info(
            {"title": "Hindi lyrics aesthetic", "duration": 20, "width": 1280, "height": 720}
        )
        self.assertFalse(ok_land)
        self.assertIn("landscape", reason_land)

        ok_long, reason_long, _ = viral_scout._is_valid_lyric_short_info(
            {"title": "Aesthetic lyrics", "duration": 180, "width": 720, "height": 1280}
        )
        self.assertFalse(ok_long)
        self.assertIn("duration_out_of_range", reason_long)

        ok_v1, _, rank_v1 = viral_scout._is_valid_lyric_short_info(
            {"title": "Hindi aesthetic lyric edit", "duration": 18, "width": 720, "height": 1280, "view_count": 500_000}
        )
        ok_v2, _, rank_v2 = viral_scout._is_valid_lyric_short_info(
            {"title": "Song edit", "duration": 42, "width": 720, "height": 1280, "view_count": 1000}
        )
        self.assertTrue(ok_v1)
        self.assertTrue(ok_v2)
        self.assertGreater(rank_v1, rank_v2)

    def test_download_strategies_and_ddg_shorts_backup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "cookies.txt"
            ck.write_text("cookie", encoding="utf-8")
            strats = viral_scout._build_shorts_download_strategies({"js_runtimes": {"node": {}}}, cookie_path=ck)
            labels = [s[0] for s in strats]
            self.assertIn("cookies:web_safari,mweb,default", labels)
            self.assertIn("cookies:tv,android_vr", labels)
            self.assertIn("cookies:auto_format", labels)
            self.assertIn("no_cookies:android,ios,web_safari", labels)
            self.assertIn("no_cookies:tv_embedded,mweb", labels)
            self.assertIn("no_cookies:auto_format", labels)
            self.assertIsNone(dict(strats)["no_cookies:auto_format"]["format"])

        fake_html = (
            '<a href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.youtube.com%2Fshorts%2FAbCdEf12345">Short 1</a>'
            '<a href="https://m.youtube.com/shorts/ZyXwVu98765?feature=share">Short 2</a>'
            '<a href="https://www.youtube.com/shorts/AbCdEf12345">Dup</a>'
        )
        with mock.patch.object(
            viral_scout.requests,
            "get",
            return_value=SimpleNamespace(status_code=200, text=fake_html),
        ):
            urls = viral_scout._discover_shorts_urls_via_ddg(["hindi aesthetic lyric edit"])
        self.assertEqual(
            urls,
            [
                "https://www.youtube.com/shorts/AbCdEf12345",
                "https://www.youtube.com/shorts/ZyXwVu98765",
            ],
        )

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for real blueprint extraction test")
    def test_shorts_fallback_multi_client_and_full_viral_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "tmp_shorts"
            cache_dir = root / ".cache" / "trending_ref"
            sample_src = _make_vertical_clip(root / "sample_vert.mp4", width=180, height=320, duration=3.0)
            calls: list[tuple[str, list[str] | None, bool]] = []

            class FakeYDL:
                def __init__(self, opts: dict) -> None:
                    self.opts = opts

                def __enter__(self) -> "FakeYDL":
                    return self

                def __exit__(self, *args) -> None:
                    return None

                def extract_info(self, target: str, download: bool = False):
                    if not download:
                        # Force Stage B DDG backup so we verify both Stage A empty handling and Stage B execution
                        return {"entries": []}
                    clients = ((self.opts.get("extractor_args") or {}).get("youtube") or {}).get("player_client")
                    calls.append((target, clients, "format" in self.opts))
                    # Simulate first client failing, second client succeeding!
                    if clients == ["android", "ios", "web_safari"]:
                        raise RuntimeError("Requested format is not available")
                    dest = out_dir / "yt_short_AbCdEf12345.mp4"
                    shutil.copy2(sample_src, dest)
                    return {"id": "AbCdEf12345", "view_count": 420_000, "like_count": 21_000}

            fake_mod = SimpleNamespace(
                YoutubeDL=FakeYDL,
                options=SimpleNamespace(create_parser=lambda: SimpleNamespace(option_groups=[], option_list=[])),
            )
            with (
                mock.patch.dict(sys.modules, {"yt_dlp": fake_mod}),
                mock.patch.object(
                    viral_scout,
                    "_discover_shorts_urls_via_ddg",
                    return_value=["https://www.youtube.com/shorts/AbCdEf12345"],
                ),
            ):
                cached, meta = viral_scout._discover_and_cache_public_shorts_fallback(
                    ["hindi aesthetic lyric edit"],
                    out_dir,
                    cache_dir,
                    yt_cookies="",
                )

            self.assertIsNotNone(cached)
            self.assertTrue(cached.exists())
            self.assertGreaterEqual(len(calls), 2)
            self.assertEqual(calls[0][1], ["android", "ios", "web_safari"])
            self.assertEqual(calls[1][1], ["tv_embedded", "mweb"])
            self.assertEqual(meta["source"], "youtube_shorts_fallback")
            self.assertEqual(meta["download_strategy"], "yt_dlp_mod:no_cookies:tv_embedded,mweb")
            self.assertEqual(meta["views"], 420_000)
            self.assertTrue((cache_dir / "viral_blueprint.json").exists())
            bp = json.loads((cache_dir / "viral_blueprint.json").read_text(encoding="utf-8"))
            self.assertGreater(int(bp.get("frames_sampled") or 0), 0)
            for key in (
                "cut_timestamps",
                "cuts_per_min",
                "avg_shot_duration_sec",
                "dominant_palette",
                "motion_energy_curve",
                "text_zone_ratio",
                "sfx_timestamps",
            ):
                self.assertIn(key, bp)
            self.assertTrue(meta.get("viral_keyframes"))
            self.assertTrue(all(Path(p).exists() for p in meta["viral_keyframes"]))
            pal_sum = (meta.get("blueprint_summary") or {}).get("dominant_palette") or []
            self.assertTrue(pal_sum and all(isinstance(c, str) and c.startswith("#") for c in pal_sum))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for viral_scout.run() analysis test")
    def test_viral_scout_run_populates_blueprint_and_keyframes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / ".cache" / "trending_ref"
            sample_src = _make_vertical_clip(root / "seed_short.mp4", width=180, height=320, duration=3.0)

            def fake_fallback(queries, out_dir, trending_cache_dir, yt_cookies=""):
                cached = viral_scout.cache_trending_reel_slice(
                    sample_src,
                    url="https://www.youtube.com/shorts/TestShort99",
                    cache_dir=trending_cache_dir,
                    views=150_000,
                )
                _, meta = viral_scout.load_cached_trending_reel(trending_cache_dir)
                meta["source"] = "youtube_shorts_fallback"
                return cached, meta

            with (
                mock.patch.object(viral_scout, "_discover_via_web_search", return_value=[]),
                mock.patch.object(viral_scout, "_discover_and_cache_public_shorts_fallback", side_effect=fake_fallback),
            ):
                summary = viral_scout.run(
                    watchlist_path=root / "watchlist.json",
                    master_playbook_path=root / "master_playbook.json",
                    tmp_dir=root / "tmp",
                    trending_cache_dir=cache_dir,
                    cache_only=True,
                )

            self.assertIn("youtube_shorts_fallback", summary["discovery_source"])
            self.assertTrue(Path(summary["trending_video_path"]).exists())
            self.assertTrue(Path(summary["viral_blueprint_path"]).exists())
            self.assertIsInstance(summary["viral_blueprint"], dict)
            self.assertTrue(summary["viral_keyframes"])
            self.assertTrue(all(Path(p).exists() for p in summary["viral_keyframes"]))

    def test_missing_trending_clip_blocks_silent_pass_and_passes_blueprint_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reel = root / "reel.mp4"
            reel.write_bytes(b"\x00" * 120_000)
            caption = root / "caption.txt"
            caption.write_text("hook", encoding="utf-8")
            phrases = [
                {"index": 1, "start_sec": 0.0, "end_sec": 3.0, "text": "Jo tum mere ho"},
                {"index": 2, "start_sec": 3.0, "end_sec": 6.0, "text": "Toh main kuch nahi maangoon"},
            ]
            lyrics = root / "lyrics.json"
            lyrics.write_text(json.dumps({"source": "faster-whisper:base", "word_count": 9, "phrases": phrases}), encoding="utf-8")
            props = root / "props.json"
            props.write_text(
                json.dumps({"aspectRatioMode": "full_9_16", "crossDissolveSec": 0.5, "scenes": [{"index": 1}, {"index": 2}], "phrases": phrases}),
                encoding="utf-8",
            )
            fdir = root / "frames"
            fdir.mkdir()
            frames = []
            for i in range(5):
                p = fdir / f"r{i}.jpg"
                Image.new("RGB", (64, 112), (25 + i * 20, 30, 50)).save(p)
                frames.append(p)
            ref_kfs = [str(frames[0]), str(frames[1])]
            audio_ok = {"checked": True, "verified": True, "failed": False, "source": "mock", "score_cap": 7.0}

            class FakeModels:
                def generate_content(self, model: str, contents: list):
                    return SimpleNamespace(
                        text=json.dumps(
                            {
                                "score": 9.7,
                                "indistinguishable_from_reference": True,
                                "looks_like_flat_stock_broll": False,
                                "flat_static_subtitles": False,
                                "has_editorial_collage_layering": True,
                                "has_mixed_font_script_serif": True,
                                "outro_watermark_clean": True,
                                "blind_parity_notes": "Perfect Drive style.",
                                "dimension_scores": {
                                    "framing_full_9_16": 9.7,
                                    "lyric_accuracy_clarity": 9.7,
                                    "motion_pacing_energy": 9.7,
                                    "editorial_collage_layering": 9.7,
                                    "mixed_font_typography_and_depth": 9.7,
                                    "active_word_highlight_timing": 9.7,
                                    "color_grading_and_outro_polish": 9.7,
                                },
                                "clipped_or_overlapping_text": False,
                                "letterbox_visible": False,
                                "garbled_or_repeated_lyrics": False,
                                "summary": "High style score but missing viral clip.",
                            }
                        )
                    )

            with (
                mock.patch.object(critic, "extract_rendered_keyframes", return_value=frames),
                mock.patch.object(critic, "_detect_letterbox_on_frames", return_value=(False, 0.0)),
                mock.patch.object(critic, "_measure_frame_motion", return_value=0.05),
                mock.patch.object(critic, "_estimate_video_cut_count", return_value=(4, 2.5)),
                mock.patch.object(critic, "verify_rendered_audio_lyrics", return_value=audio_ok),
                mock.patch("agents.utils.make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
            ):
                res = critic.run_vision_critic(
                    video_path=reel,
                    render_result={
                        "video": {"width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "duration_sec": 10.0, "size_bytes": 200_000},
                        "expected_total_duration_sec": 10.0,
                    },
                    caption_path=caption,
                    lyrics_json_path=lyrics,
                    props_path=props,
                    master_playbook={"source_count": 11, "synthesized_traits": {}},
                    render_config={},
                    reference_keyframes=ref_kfs,
                    trending_video_path=None,
                    out_frames_dir=fdir,
                    gemini_api_key="test-key",
                    track_info={"title": "Test", "artist": "Art"},
                )

            self.assertFalse(res["approved"])
            self.assertFalse(res["indistinguishable_from_reference"])
            self.assertIn("VIRAL_PARITY_UNAVAILABLE", res["penalties"])
            self.assertFalse(res["checks"]["viral_retention_parity"]["advisory"])
            self.assertFalse(res["checks"]["viral_blueprint_diff"]["advisory"])
            self.assertLessEqual(res["score"], 9.2)

            prompt = critic._build_viral_retention_prompt(
                mode_header="hdr",
                track_info={"title": "Song"},
                trending_meta={"url": "https://www.youtube.com/shorts/AbCdEf12345"},
                actual_dur=45.0,
                motion_delta=0.05,
                cut_count=15,
                avg_shot_sec=2.8,
                lyric_texts=["Line 1"],
                audio_lyric_check=audio_ok,
                target_score=9.0,
                viral_blueprint={
                    "duration_sec": 18.0,
                    "cuts_per_min": 20.0,
                    "avg_shot_duration_sec": 2.4,
                    "dominant_palette": {"hex_colors": ["#121212", "#D4AF37"]},
                    "text_zone_ratio": 0.22,
                    "avg_motion_energy": 0.2,
                    "motion_energy_curve": [0.12, 0.28],
                    "transition_types": ["hard_cut", "whip_pan"],
                    "sfx_timestamps": [1.2, 3.4],
                },
            )
            self.assertIn("viral_blueprint.json", prompt)
            self.assertIn("cuts_per_min=20.0", prompt)
            self.assertIn("#D4AF37", prompt)
            self.assertIn("motion_energy_mean=0.2", prompt)
            self.assertIn("sfx_peaks=2", prompt)


if __name__ == "__main__":
    unittest.main()
