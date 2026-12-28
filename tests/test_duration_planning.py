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
    def test_gemini_duration_clamps_to_7_15_sweet_spot_unless_extension_justified(self) -> None:
        # Unjustified 19s recommendation is clamped back into the 7–15s sweet spot.
        res_clamped = trend_scout._choose_optimal_reel_duration(
            {
                "title": "Test Song",
                "energy_level": "mid",
                "recommended_duration_sec": 19.0,
                "payoff_requires_extension": False,
            },
            outro_sec=1.4,
        )
        self.assertEqual(res_clamped["target_total_duration_sec"], 15.0)
        self.assertEqual(res_clamped["hook_duration_sec"], 13.6)
        self.assertFalse(res_clamped["payoff_requires_extension"])
        self.assertEqual(res_clamped["duration_source"], "gemini_retention_plan")

        # Very short 4s recommendation is clamped up to 7.0s total (5.6s hook + 1.4s outro).
        res_min = trend_scout._choose_optimal_reel_duration(
            {"recommended_duration_sec": 4.0, "payoff_requires_extension": False},
            outro_sec=1.4,
        )
        self.assertEqual(res_min["target_total_duration_sec"], 7.0)
        self.assertEqual(res_min["hook_duration_sec"], 5.6)

        # Justified lyric payoff extension may exceed 15s (capped at 22s).
        res_ext = trend_scout._choose_optimal_reel_duration(
            {
                "recommended_duration_sec": 17.5,
                "payoff_requires_extension": True,
                "duration_rationale": "Slow build resolves on final chorus line.",
            },
            outro_sec=1.4,
        )
        self.assertEqual(res_ext["target_total_duration_sec"], 17.5)
        self.assertEqual(res_ext["hook_duration_sec"], 16.1)
        self.assertTrue(res_ext["payoff_requires_extension"])

    def test_heuristic_picks_loop_friendly_sweet_spot_and_only_extends_long_payoff(self) -> None:
        upbeat = trend_scout._choose_optimal_reel_duration(
            {"energy_level": "upbeat", "mood_hint": "hype drive", "hook_lyrics_hint": "Husn tera tauba tauba"},
            outro_sec=1.4,
        )
        self.assertTrue(7.0 <= upbeat["target_total_duration_sec"] <= 12.0)
        self.assertFalse(upbeat["payoff_requires_extension"])

        mid = trend_scout._choose_optimal_reel_duration(
            {"energy_level": "mid", "mood_hint": "warm nostalgic pop", "hook_lyrics_hint": "Birds of a feather we should stick together forever"},
            outro_sec=1.4,
        )
        self.assertTrue(7.0 <= mid["target_total_duration_sec"] <= 15.0)
        self.assertFalse(mid["payoff_requires_extension"])

        moody_short = trend_scout._choose_optimal_reel_duration(
            {"energy_level": "moody", "mood_hint": "heartbreak indie", "hook_lyrics_hint": "Jo tum mere ho"},
            outro_sec=1.4,
        )
        self.assertTrue(7.0 <= moody_short["target_total_duration_sec"] <= 15.0)
        self.assertFalse(moody_short["payoff_requires_extension"])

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
        self.assertGreater(long_payoff["target_total_duration_sec"], 15.0)
        self.assertTrue(long_payoff["payoff_requires_extension"])

    def test_env_override_takes_precedence(self) -> None:
        res = trend_scout._choose_optimal_reel_duration(
            {"recommended_duration_sec": 10.0},
            outro_sec=1.4,
            env_override="9.5",
        )
        self.assertEqual(res["hook_duration_sec"], 9.5)
        self.assertEqual(res["target_total_duration_sec"], 10.9)
        self.assertEqual(res["duration_source"], "env_override")

    def test_metaphor_analyst_and_critic_scale_phrase_bounds_with_duration(self) -> None:
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(7.0), (3, 4))
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(10.5), (4, 5))
        self.assertEqual(metaphor_analyst.target_phrase_count_bounds(14.0), (5, 6))

        short_plan = metaphor_analyst._fallback_metaphor_plan(
            {"title": "Loop", "language": "Hindi", "hook_duration_sec": 7.6, "hook_lyrics_hint": "Ek line bas"}
        )
        self.assertEqual(len(short_plan["phrases"]), 3)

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
            "shots": [{"camera_perspective": f"cam_{i}"} for i in range(3)],
        }
        short_crit = critic.run(
            track_info={"song_key": "loop::a", "hook_duration_sec": 7.6},
            metaphor_plan=short_plan,
            hook_plan=hook_plan,
            creative_plan=creative_plan,
            playbook={},
            history={"reels": []},
            gemini_api_key="",
        )
        self.assertFalse(any("lyric phrases" in hf for hf in short_crit["hard_failures"]), short_crit["hard_failures"])

        # Same 3 phrases should fail on a longer 13.6s hook.
        long_crit = critic.run(
            track_info={"song_key": "long::b", "hook_duration_sec": 13.6},
            metaphor_plan=short_plan,
            hook_plan=hook_plan,
            creative_plan=creative_plan,
            playbook={},
            history={"reels": []},
            gemini_api_key="",
        )
        self.assertTrue(any("lyric phrases" in hf for hf in long_crit["hard_failures"]), long_crit["hard_failures"])


if __name__ == "__main__":
    unittest.main()
