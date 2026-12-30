"""Unit tests verifying style-only reference synthesis and retention-based Reels duration planning."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from agents import critic, metaphor_analyst, reference_synthesizer as rs, trend_scout


class StyleOnlyReferenceSynthesisTests(unittest.TestCase):
    def test_synthesis_strips_total_duration_from_playbook_and_gemini_prompt(self) -> None:
        captured_prompts: list[str] = []

        class FakeModels:
            def generate_content(self, model: str, contents: list):
                captured_prompts.append(str(contents[0]))
                payload = {
                    "synthesized_traits": {
                        "framing": "full_bleed_9_16_vertical",
                        "pacing": {"target_avg_cut_sec": 2.2, "cross_dissolve_sec": 0.55, "energy": "dynamic", "rule": "cut on beats"},
                    },
                    "recommended_render_defaults": {
                        "aspect_ratio_mode": "full_9_16",
                        "cross_dissolve_sec": 0.55,
                        "grain_strength": 0.06,
                        "vignette_strength": 0.42,
                        "glow_intensity": 0.16,
                        "light_leak_opacity": 0.14,
                        "ken_burns_zoom": 1.13,
                    },
                }
                return SimpleNamespace(text=json.dumps(payload))

        fake_client = SimpleNamespace(models=FakeModels())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs_dir = root / "refs"
            refs_dir.mkdir(parents=True)
            pb_path = root / "master_playbook.json"
            pb_path.write_text(json.dumps({"version": 1, "source_count": 0}), encoding="utf-8")

            clip_short = refs_dir / "ref_10s.mp4"
            clip_long = refs_dir / "ref_58s.mp4"
            clip_short.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"a" * 25_000)
            clip_long.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"b" * 25_000)

            kf_path = root / "kf.jpg"
            from PIL import Image

            Image.new("RGB", (64, 64), (20, 20, 30)).save(kf_path)

            def fake_probe(vp: Path) -> dict:
                dur = 10.55 if "10s" in vp.name else 58.42
                return {"width": 1080, "height": 2400, "duration_sec": dur, "fps": 60.0, "aspect_ratio": "1080x2400"}

            with (
                mock.patch.object(rs.shutil, "which", return_value="/usr/bin/ffprobe"),
                mock.patch.object(rs, "_probe_video_specs", side_effect=fake_probe),
                mock.patch.object(rs, "_estimate_avg_cut_length", return_value=(2.3, 4)),
                mock.patch.object(rs, "_extract_keyframes", return_value=[kf_path]),
                mock.patch.object(
                    rs,
                    "_analyze_frame_stats",
                    return_value={"brightness": 0.25, "contrast": 0.22, "letterbox_fraction": 0.0, "dominant_hex": ["#111111"]},
                ),
                mock.patch.object(rs, "make_gemini_client", return_value=fake_client),
            ):
                rs.run(
                    references_dir=refs_dir,
                    playbook_out_path=pb_path,
                    cache_dir=root / "kf_cache",
                    drive_cache_dir=root / "drive_cache",
                    drive_folder_url="",
                    gemini_api_key="test-key",
                )

            saved = json.loads(pb_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["duration_policy"], "style_only_ignore_reference_total_duration")
            self.assertEqual(saved["source_count"], 2)
            for ref in saved["references_analyzed"]:
                self.assertNotIn("duration_sec", ref["specs"])
                self.assertIn("avg_cut_length_sec", ref)
                self.assertIn("aspect_ratio", ref["specs"])

            self.assertEqual(len(captured_prompts), 1)
            prompt = captured_prompts[0]
            self.assertIn("STRICT STYLE-ONLY RULE", prompt)
            stats_line = next(line for line in prompt.splitlines() if line.startswith("Reference visual/pacing stats"))
            self.assertNotIn("duration_sec", stats_line)
            self.assertNotIn("58.42", prompt)
            self.assertNotIn("10.55", prompt)


class RetentionDurationPlanningTests(unittest.TestCase):
    def test_gemini_duration_clamps_strictly_to_40_50s_window(self) -> None:
        # Old 12s short recommendation is clamped UP to 40.0s total (38.6s hook + 1.4s outro).
        res_min = trend_scout._choose_optimal_reel_duration(
            {"title": "Short Old Rec", "energy_level": "mid", "recommended_duration_sec": 12.0},
            outro_sec=1.4,
        )
        self.assertEqual(res_min["target_total_duration_sec"], 40.0)
        self.assertEqual(res_min["hook_duration_sec"], 38.6)
        self.assertFalse(res_min["payoff_requires_extension"])
        self.assertEqual(res_min["duration_source"], "gemini_retention_plan")

        # Over-long 65s recommendation is clamped DOWN to 50.0s total (48.6s hook + 1.4s outro).
        res_max = trend_scout._choose_optimal_reel_duration(
            {"recommended_duration_sec": 65.0},
            outro_sec=1.4,
        )
        self.assertEqual(res_max["target_total_duration_sec"], 50.0)
        self.assertEqual(res_max["hook_duration_sec"], 48.6)

        # In-window 45.5s recommendation is preserved verbatim.
        res_ok = trend_scout._choose_optimal_reel_duration(
            {"recommended_duration_sec": 45.5, "duration_rationale": "Full viral chorus + bridge payoff."},
            outro_sec=1.4,
        )
        self.assertEqual(res_ok["target_total_duration_sec"], 45.5)
        self.assertEqual(res_ok["hook_duration_sec"], 44.1)

    def test_heuristic_targets_40_50s_around_45s_default(self) -> None:
        upbeat = trend_scout._choose_optimal_reel_duration(
            {"energy_level": "upbeat", "mood_hint": "hype drive", "hook_lyrics_hint": "Husn tera tauba tauba"},
            outro_sec=1.4,
        )
        self.assertTrue(40.0 <= upbeat["target_total_duration_sec"] <= 50.0)
        self.assertEqual(upbeat["target_total_duration_sec"], 42.5)

        mid = trend_scout._choose_optimal_reel_duration(
            {"energy_level": "mid", "mood_hint": "warm nostalgic pop", "hook_lyrics_hint": "Birds of a feather we should stick together"},
            outro_sec=1.4,
        )
        self.assertEqual(mid["target_total_duration_sec"], 45.0)

        moody_short = trend_scout._choose_optimal_reel_duration(
            {"energy_level": "moody", "mood_hint": "heartbreak indie", "hook_lyrics_hint": "Jo tum mere ho"},
            outro_sec=1.4,
        )
        self.assertTrue(40.0 <= moody_short["target_total_duration_sec"] <= 50.0)
        self.assertEqual(moody_short["target_total_duration_sec"], 46.0)

        long_payoff = trend_scout._choose_optimal_reel_duration(
            {
                "energy_level": "moody",
                "mood_hint": "slow heartbreak story",
                "hook_lyrics_hint": (
                    "Dekho dekho kaisi baatein yahan ki, saath reh ke bhi dooriyaan bani hain, "
                    "ab kaise samjhaaun is khaamoshi ko, dil ab bhi tera hi naam leta"
                ),
            },
            outro_sec=1.4,
        )
        self.assertTrue(40.0 <= long_payoff["target_total_duration_sec"] <= 50.0)
        self.assertEqual(long_payoff["target_total_duration_sec"], 47.5)

    def test_env_override_takes_precedence(self) -> None:
        res = trend_scout._choose_optimal_reel_duration(
            {"recommended_duration_sec": 45.0},
            outro_sec=1.4,
            env_override="44.0",
        )
        self.assertEqual(res["hook_duration_sec"], 44.0)
        self.assertEqual(res["target_total_duration_sec"], 45.4)
        self.assertEqual(res["duration_source"], "env_override")

    def test_metaphor_analyst_and_critic_scale_phrase_bounds_with_duration(self) -> None:
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(7.0), (3, 4))
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(10.5), (4, 5))
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(14.0), (5, 6))
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(26.0), (8, 12))
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(43.6), (12, 18))

        full_plan = metaphor_analyst._fallback_metaphor_plan(
            {"title": "Viral Track", "language": "Hindi", "hook_duration_sec": 43.6, "hook_lyrics_hint": "Jo tum mere ho"}
        )
        self.assertTrue(12 <= len(full_plan["phrases"]) <= 18)

        hook_plan = {
            "opening_visual_directive": "Start mid-motion with bold light.",
            "caption": "Some lines hit harder at midnight.",
            "pinned_comment": "Which line stayed with you?",
        }
        creative_plan = {
            "archetype_id": "arch_a",
            "original_concept": "Rain fogged rear window reflecting amber city glow",
            "art_style_summary": "35mm analog solitude",
            "aspect_ratio_mode": "full_9_16",
            "color_palette": {"primary": "#E2B26B"},
            "shots": [{"camera_perspective": f"cam_{i}"} for i in range(len(full_plan["phrases"]))],
        }
        ok_crit = critic.run(
            track_info={"song_key": "viral::a", "hook_duration_sec": 43.6},
            metaphor_plan=full_plan,
            hook_plan=hook_plan,
            creative_plan=creative_plan,
            playbook={},
            history={"reels": []},
            gemini_api_key="",
        )
        self.assertFalse(any("lyric phrases" in hf for hf in ok_crit["hard_failures"]), ok_crit["hard_failures"])

        short_plan = metaphor_analyst._fallback_metaphor_plan(
            {"title": "Loop", "language": "Hindi", "hook_duration_sec": 7.6, "hook_lyrics_hint": "Ek line bas"}
        )
        # 3 phrases must fail on a 43.6s hook.
        bad_crit = critic.run(
            track_info={"song_key": "short::b", "hook_duration_sec": 43.6},
            metaphor_plan=short_plan,
            hook_plan=hook_plan,
            creative_plan=creative_plan,
            playbook={},
            history={"reels": []},
            gemini_api_key="",
        )
        self.assertTrue(any("lyric phrases" in hf for hf in bad_crit["hard_failures"]), bad_crit["hard_failures"])


class ViralSelectionAndVocalSliceTests(unittest.TestCase):
    def test_viral_filter_rejects_obscure_and_instrumental_and_ranks_by_velocity(self) -> None:
        self.assertFalse(trend_scout._is_viral_non_instrumental_candidate({"title": "Sad Piano Cover", "viral_score": 9.1})[0])
        self.assertFalse(trend_scout._is_viral_non_instrumental_candidate({"title": "Chill BGM", "viral_score": 9.0})[0])
        self.assertFalse(trend_scout._is_viral_non_instrumental_candidate({"title": "Track", "is_instrumental": True, "viral_score": 9.5})[0])
        self.assertFalse(trend_scout._is_viral_non_instrumental_candidate({"title": "Obscure Track", "viral_score": 5.8})[0])
        self.assertTrue(trend_scout._is_viral_non_instrumental_candidate({"title": "Jo Tum Mere Ho", "viral_score": 9.5, "is_instrumental": False})[0])

        mock_gemini = {
            "candidates": [
                {"title": "Obscure Song", "artist": "X", "viral_score": 5.2, "trending_velocity": "rising", "is_instrumental": False},
                {"title": "Lofi Beat Study", "artist": "Y", "viral_score": 9.8, "trending_velocity": "explosive", "is_instrumental": False},
                {"title": "Evergreen Hit", "artist": "Z", "viral_score": 8.9, "trending_velocity": "evergreen_viral", "is_instrumental": False},
                {"title": "Top Viral Anthem", "artist": "W", "viral_score": 9.7, "trending_velocity": "explosive", "is_instrumental": False},
            ]
        }
        with mock.patch.object(trend_scout, "gemini_generate_json", return_value=(mock_gemini, "mock-model")):
            picked = trend_scout._pick_candidates(gemini_api_key="demo", used_keys=set())
        titles = [c["title"] for c in picked]
        self.assertEqual(titles, ["Top Viral Anthem", "Evergreen Hit"])

    def test_vocal_presence_and_reslice_skips_instrumental_intro(self) -> None:
        import shutil
        import subprocess
        from agents import lyric_sync

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg unavailable")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            full_wav = tdir / "full.wav"
            intro_wav = tdir / "intro_slice.wav"
            # 16s bass-only intro (110 Hz) + 16s modulated vocal-formant chorus (620 + 1350 + 2300 Hz @ 3.5 Hz syllable modulation)
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostats",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "aevalsrc='0.45*sin(2*PI*110*t)':s=16000:d=16",
                    "-f",
                    "lavfi",
                    "-i",
                    "aevalsrc='(0.45+0.42*sin(2*PI*3.5*t))*(0.4*sin(2*PI*620*t)+0.35*sin(2*PI*1350*t)+0.25*sin(2*PI*2300*t))':s=16000:d=16",
                    "-filter_complex",
                    "[0:a][1:a]concat=n=2:v=0:a=1[outa]",
                    "-map",
                    "[outa]",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(full_wav),
                ],
                check=True,
            )
            lyric_sync._extract_audio_slice(full_wav, 0.0, 6.0, intro_wav)
            chk_intro = lyric_sync.detect_vocal_presence(intro_wav, gemini_api_key="")
            self.assertFalse(chk_intro["has_vocals"], chk_intro)

            best_start = lyric_sync.find_highest_vocal_energy_window(full_wav, hook_duration=6.0, exclude_starts=[0.0])
            self.assertIsNotNone(best_start)
            self.assertGreaterEqual(best_start, 14.0)

            res = lyric_sync.ensure_vocal_slice(
                raw_audio_path=intro_wav,
                full_audio_path=full_wav,
                hook_duration=6.0,
                initial_start=0.0,
                gemini_api_key="",
                max_reslices=2,
            )
            self.assertTrue(res["resliced"], res)
            self.assertTrue(res["vocal_check"]["has_vocals"], res)
            self.assertGreaterEqual(res["start_sec"], 14.0)


class HardCutAndParallaxTests(unittest.TestCase):
    def test_45s_blueprint_schedule_emits_15_to_19_hard_cuts_and_lifts_dark_palette(self) -> None:
        from agents import renderer
        import reference_blueprint

        drive_bp = {
            "source_video": "drive_ref.mp4",
            "cuts_per_min": 17.64,
            "avg_shot_duration_sec": 2.92,
            "cut_timestamps": [2.9, 5.8, 8.7, 11.6, 14.5, 17.4],
            "analyzed_duration_sec": 20.4,
            "dominant_palette": {
                "mapped_palette": {
                    "bg": "#0A0C0F",
                    "primary": "#091012",
                    "secondary": "#0A1012",
                    "text": "#90807A",
                    "accent": "#323832",
                }
            },
        }
        shots = [{"index": i + 1, "start_sec": i * 3.1, "end_sec": (i + 1) * 3.1, "camera_motion": "zoom_in"} for i in range(14)]
        scheduled = renderer._build_blueprint_cut_schedule(shots, drive_bp, beats=[], hook_duration=43.6)
        self.assertTrue(15 <= len(scheduled) <= 19, f"Expected 15-19 cuts, got {len(scheduled)}")
        cpm = (len(scheduled) - 1) * 60.0 / 43.6
        self.assertGreaterEqual(cpm, 15.0)
        # Consecutive camera motions vary
        for i in range(1, len(scheduled)):
            self.assertNotEqual(scheduled[i]["camera_motion"], scheduled[i - 1]["camera_motion"])

        # Dark near-black Drive slots must be lifted while preserving readable contrast
        lifted, adopted = renderer._adopt_blueprint_palette({}, drive_bp)
        self.assertTrue(adopted)
        self.assertGreaterEqual(renderer._rel_luma_hex(lifted["primary"]), 0.42)
        self.assertGreaterEqual(renderer._rel_luma_hex(lifted["accent"]), 0.48)
        self.assertGreaterEqual(renderer._hex_contrast_ratio(lifted["bg"], lifted["text"]), 4.5)

        # Blueprint extractor slot mapper also refuses to crush dark palettes
        mapped = reference_blueprint._map_palette_slots([((10, 12, 15), 0.7), ((9, 16, 18), 0.2), ((50, 56, 50), 0.1)])
        self.assertGreaterEqual(reference_blueprint._rel_luminance(reference_blueprint.parse_hex_color(mapped["primary"])), 0.42)
        self.assertGreaterEqual(reference_blueprint._rel_luminance(reference_blueprint.parse_hex_color(mapped["accent"])), 0.48)
        self.assertEqual(reference_blueprint.MAX_ANALYSIS_SEC, 50.0)

    def test_remotion_hard_cut_mode_and_parallax_amplitude(self) -> None:
        root = Path(__file__).resolve().parents[1]
        tsx = (root / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        self.assertIn("const hardCutMode = bpCutsPerMin >= 10 || crossDissolveSec <= 0.16;", tsx)
        self.assertIn("hardCutMode={hardCutMode}", tsx)
        self.assertIn("Math.min(0.85, Number(depthProfile.parallax_speed", tsx)
        self.assertIn("[-72 * dirSign * pAmp, 72 * dirSign * pAmp]", tsx)
        self.assertIn("[-58 * dirSign * pf * eg, 58 * dirSign * pf * eg]", tsx)
        self.assertIn("bg: rawPalette.bg || bpPal?.bg", tsx)


class ViralRefCacheAndWorkflowTests(unittest.TestCase):
    def test_viral_scout_cache_only_populates_trending_cache_without_mutating_watchlist(self) -> None:
        import shutil
        import subprocess
        from agents import viral_scout

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg unavailable")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wl_path = root / "watchlist.json"
            pb_path = root / "master_playbook.json"
            cache_dir = root / ".cache" / "trending_ref"
            wl_init = {"niche_queries": ["hindi aesthetic lyric reel"], "seen_urls": []}
            pb_init = {"version": 1, "source_count": 1, "synthesized_traits": {}}
            wl_path.write_text(json.dumps(wl_init), encoding="utf-8")
            pb_path.write_text(json.dumps(pb_init), encoding="utf-8")

            src_mp4 = root / "cand.mp4"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostats",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=320x568:r=12:d=3",
                    "-f",
                    "lavfi",
                    "-i",
                    "aevalsrc='0.3*sin(2*PI*440*t)':s=22050:d=3",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(src_mp4),
                ],
                check=True,
            )

            with (
                mock.patch.object(
                    viral_scout,
                    "_discover_via_web_search",
                    return_value=[{"url": "https://www.instagram.com/reel/AbCdEf12345/", "source": "mock"}],
                ),
                mock.patch.object(viral_scout, "_download_reel", return_value=src_mp4),
                mock.patch.object(viral_scout, "evaluate_candidate_style_gate") as mock_gate,
            ):
                summary = viral_scout.run(
                    watchlist_path=wl_path,
                    master_playbook_path=pb_path,
                    tmp_dir=root / "tmp",
                    trending_cache_dir=cache_dir,
                    cache_only=True,
                )

            mock_gate.assert_not_called()
            self.assertTrue(summary["cache_only"])
            self.assertTrue(Path(summary["trending_video_path"]).exists())
            self.assertEqual(json.loads(wl_path.read_text(encoding="utf-8"))["seen_urls"], [])
            self.assertEqual(json.loads(pb_path.read_text(encoding="utf-8"))["source_count"], 1)

    def test_viral_scout_rate_limit_aborts_ig_and_falls_back_gracefully(self) -> None:
        from agents import viral_scout

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wl_path = root / "watchlist.json"
            pb_path = root / "master_playbook.json"
            cache_dir = root / ".cache" / "trending_ref"
            wl_path.write_text(json.dumps({"niche_queries": ["punjabi lyrics reel"], "seen_urls": []}), encoding="utf-8")
            pb_path.write_text(json.dumps({"version": 1, "source_count": 1}), encoding="utf-8")
            fake_cached = cache_dir / viral_scout.TRENDING_SLICE_FILENAME
            fake_cached.parent.mkdir(parents=True, exist_ok=True)

            def fake_download(url: str, out_dir: Path, yt_cookies: str = "", block_events=None):
                if block_events is not None:
                    block_events.append({"source": "yt_dlp:cli", "url": url, "kind": "rate_limit", "detail": "429"})
                return None

            def fake_shorts(queries, out_dir, trending_cache_dir, yt_cookies=""):
                fake_cached.write_bytes(b"0" * 30_000)
                return fake_cached, {"source": "youtube_shorts_fallback"}

            with (
                mock.patch.object(
                    viral_scout,
                    "_discover_via_web_search",
                    return_value=[
                        {"url": "https://www.instagram.com/reel/RateLim111/", "source": "mock"},
                        {"url": "https://www.instagram.com/reel/RateLim222/", "source": "mock"},
                    ],
                ),
                mock.patch.object(viral_scout, "_download_reel", side_effect=fake_download) as mock_dl,
                mock.patch.object(viral_scout, "_discover_and_cache_public_shorts_fallback", side_effect=fake_shorts) as mock_fb,
                mock.patch.object(viral_scout, "send_alert"),
            ):
                summary = viral_scout.run(
                    watchlist_path=wl_path,
                    master_playbook_path=pb_path,
                    tmp_dir=root / "tmp",
                    trending_cache_dir=cache_dir,
                    cache_only=True,
                )

            # Aborted immediately after first 429 rate_limit, then fell back cleanly to Shorts helper
            self.assertEqual(mock_dl.call_count, 1)
            self.assertEqual(mock_fb.call_count, 1)
            self.assertTrue(summary["rate_limited"])
            self.assertIn("youtube_shorts_fallback", summary["discovery_source"])
            self.assertEqual(summary["trending_video_path"], str(fake_cached))

    def test_ensure_vocal_slice_reslices_when_gemini_audio_verify_reports_no_vocals(self) -> None:
        from agents import lyric_sync

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "hook_raw.wav"
            full = root / "full_track.mp3"
            raw.write_bytes(b"RIFF" + b"0" * 1000)
            full.write_bytes(b"ID3" + b"0" * 1000)

            checks = [
                {"has_vocals": False, "source": "gemini_audio_verify:mock", "vocal_band_ratio": 0.4, "modulation_cv": 0.1, "reason": "instrumental only"},
                {"has_vocals": True, "source": "gemini_audio_verify:mock", "vocal_band_ratio": 1.1, "modulation_cv": 0.5, "reason": "clear chorus vocals"},
            ]
            with (
                mock.patch.object(lyric_sync, "detect_vocal_presence", side_effect=checks),
                mock.patch.object(lyric_sync, "find_highest_vocal_energy_window", return_value=42.5),
                mock.patch.object(lyric_sync, "_extract_audio_slice", side_effect=lambda fp, st, d, out: out.write_bytes(b"RIFF" + b"1" * 1000)),
            ):
                res = lyric_sync.ensure_vocal_slice(
                    raw_audio_path=raw,
                    full_audio_path=full,
                    hook_duration=44.0,
                    initial_start=0.0,
                    gemini_api_key="test-key",
                )
            self.assertTrue(res["resliced"])
            self.assertEqual(res["start_sec"], 42.5)
            self.assertTrue(res["vocal_check"]["has_vocals"])

    def test_workflow_preserves_v7_actions_and_main_backfills_trending_cache(self) -> None:
        root = Path(__file__).resolve().parents[1]
        wf = (root / ".github" / "workflows" / "daily_reel.yml").read_text(encoding="utf-8")
        for token in (
            "actions/checkout@v7",
            "actions/setup-node@v7",
            "actions/setup-python@v7",
            "actions/upload-artifact@v7",
        ):
            self.assertIn(token, wf)
        self.assertNotIn("actions/cache@v6", wf)
        main_src = (root / "main.py").read_text(encoding="utf-8")
        self.assertIn("should_run_scout = (run_mode == \"daily\") or (existing_trending_path is None)", main_src)
        self.assertIn("cache_only=cache_only_mode", main_src)

    def test_motion_energy_curve_alignment_and_active_word_pop_scaling(self) -> None:
        from agents import renderer

        drive_bp = {
            "motion_energy_curve": [0.01, 0.01, 0.02, 0.09, 0.12, 0.01, 0.01, 0.10, 0.14, 0.01],
            "first_2s_motion_energy": 0.01,
        }
        scenes = [
            {"index": i + 1, "start_sec": i * 4.0, "end_sec": (i + 1) * 4.0, "duration_sec": 4.0}
            for i in range(6)
        ]
        assigned = renderer._assign_scene_blocks_and_transitions(
            scenes, drive_blueprint=drive_bp, viral_blueprint=None, asset_mode="collage_editorial", staged_cutouts=[]
        )
        # Low-energy valley scenes stay calm (hard_cut); peak scenes trigger energetic transitions
        low_scenes = [s for s in assigned if s["sceneEnergy"] <= 0.30]
        high_scenes = [s for s in assigned if s["sceneEnergy"] >= 0.55]
        self.assertTrue(low_scenes, assigned)
        self.assertTrue(high_scenes, assigned)
        self.assertTrue(all(s["transitionIn"] == "hard_cut" for s in low_scenes[1:] or low_scenes))
        self.assertTrue(all(s["transitionIn"] in {"whip_pan", "flash", "zoom_punch"} for s in high_scenes))

        root = Path(__file__).resolve().parents[1]
        tsx = (root / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        for token in (
            "function sampleNormalizedCurve(",
            "function computeEnergyWarpedProgress(",
            "props.driveBlueprint?.motion_energy_curve",
            "motionCurve={activeMotionCurve}",
            "Math.min(0.28, (activeWordScale || 1.18) - 1)",
            "Math.min(1.30, Math.max(1.01, props.activeWordScale ?? 1.18))",
        ):
            self.assertIn(token, tsx)
        cfg = json.loads((root / "data" / "render_config.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(float(cfg["active_word_scale"]), 1.18)

    def test_shorts_ejs_flags_and_local_trending_ref_fallback_readme(self) -> None:
        from agents import viral_scout

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_cache = root / ".cache" / "trending_ref"
            assets_dir = root / "assets" / "trending_ref"
            assets_dir.mkdir(parents=True, exist_ok=True)
            local_clip = assets_dir / "trending_01.mp4"
            local_clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"v" * 30_000)

            picked, meta = viral_scout.load_cached_trending_reel(
                cache_dir=empty_cache,
                extra_dirs=(assets_dir,),
            )
            self.assertEqual(picked, local_clip)
            self.assertEqual(meta.get("source"), "local_cache")

        ejs_args = viral_scout._shorts_ejs_cli_args()
        self.assertIn("--remote-components", ejs_args)
        self.assertIn("ejs:github", ejs_args)

        readme = (Path(__file__).resolve().parents[1] / "assets" / "trending_ref" / "README.md").read_text(encoding="utf-8")
        self.assertIn("APIFY_TOKEN", readme)
        self.assertIn("SCRAPFLY_KEY", readme)
        self.assertIn("assets/trending_ref/", readme)
        self.assertIn("never silently passes", readme)


if __name__ == "__main__":
    unittest.main()
