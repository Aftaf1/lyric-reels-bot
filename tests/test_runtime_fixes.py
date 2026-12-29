"""Unit tests for run #52463431957 fixes: Gemini 429/503 fallback, TSX patch hardening, outro watermark, and trending cache diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import critic, self_coder, utils, viral_scout
import main


class GeminiFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        utils._DAILY_EXHAUSTED_MODELS.clear()

    def tearDown(self) -> None:
        utils._DAILY_EXHAUSTED_MODELS.clear()

    def test_default_model_chain_excludes_404_gemini_2_5_flash(self) -> None:
        self.assertIn("gemini-3.5-flash-lite", utils.DEFAULT_GEMINI_MODELS)
        self.assertIn("gemini-3.6-flash", utils.DEFAULT_GEMINI_MODELS)
        self.assertIn("gemini-3.1-flash-lite", utils.DEFAULT_GEMINI_MODELS)
        self.assertNotIn("gemini-2.5-flash", utils.DEFAULT_GEMINI_MODELS)

    def test_daily_429_skips_model_and_falls_back_immediately(self) -> None:
        calls: list[str] = []

        class FakeModels:
            def generate_content(self, model: str, contents):
                calls.append(model)
                if model == "gemini-3.8-flash":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier limit: 20")
                return SimpleNamespace(text='{"ok": true, "used": "' + model + '"}')

        fake_client = SimpleNamespace(models=FakeModels())
        fake_types = SimpleNamespace(GenerateContentConfig=lambda **kw: kw, Tool=lambda **kw: kw, GoogleSearch=lambda: object())
        fake_genai = SimpleNamespace(types=fake_types)
        fake_google = SimpleNamespace(genai=fake_genai)
        with (
            mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai, "google.genai.types": fake_types}),
            mock.patch.object(utils, "make_gemini_client", return_value=fake_client),
            mock.patch.object(utils.time, "sleep") as mock_sleep,
        ):
            data, used = utils.gemini_generate_json(
                "fake-key",
                "hi",
                model_candidates=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
            )
            self.assertEqual(used, "gemini-3.5-flash-lite")
            self.assertTrue(data["ok"])
            self.assertEqual(calls, ["gemini-3.8-flash", "gemini-3.5-flash-lite"])
            mock_sleep.assert_not_called()

            # Second call skips the daily-exhausted model completely
            calls.clear()
            _, used2 = utils.gemini_generate_json(
                "fake-key",
                "hi again",
                model_candidates=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
            )
            self.assertEqual(used2, "gemini-3.5-flash-lite")
            self.assertEqual(calls, ["gemini-3.5-flash-lite"])

    def test_transient_503_retries_before_falling_back(self) -> None:
        calls: list[str] = []

        class FakeModels:
            def generate_content(self, model: str, contents):
                calls.append(model)
                if model == "gemini-3.5-flash-lite":
                    raise RuntimeError("503 UNAVAILABLE high demand")
                return SimpleNamespace(text='{"ok": true}')

        fake_types = SimpleNamespace(GenerateContentConfig=lambda **kw: kw, Tool=lambda **kw: kw, GoogleSearch=lambda: object())
        fake_genai = SimpleNamespace(types=fake_types)
        fake_google = SimpleNamespace(genai=fake_genai)
        with (
            mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai, "google.genai.types": fake_types}),
            mock.patch.object(utils, "make_gemini_client", return_value=SimpleNamespace(models=FakeModels())),
            mock.patch.object(utils.time, "sleep") as mock_sleep,
        ):
            data, used = utils.gemini_generate_json(
                "fake-key",
                "prompt",
                model_candidates=["gemini-3.5-flash-lite", "gemini-3.6-flash"],
                max_transient_retries=1,
            )
        self.assertTrue(data["ok"])
        self.assertEqual(used, "gemini-3.6-flash")
        self.assertEqual(calls, ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash"])
        mock_sleep.assert_called_once()


class SelfCoderHardeningTests(unittest.TestCase):
    def test_lyric_reel_fits_in_prompt_without_truncation(self) -> None:
        src = (ROOT / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        snippet = self_coder._build_file_snippet(src, "fix outro watermark", [])
        self.assertEqual(len(snippet), len(src))
        self.assertIn("export const LyricReel", snippet)
        self.assertIn("outroLineW", snippet)

    def test_rejects_unbalanced_brace_and_jsx_patches_before_writing(self) -> None:
        original = (
            "export const Demo = () => {\n"
            "  const x = 1;\n"
            "  return (\n"
            "    <div>\n"
            "      <span>{x}</span>\n"
            "    </div>\n"
            "  );\n"
            "};\n"
        )
        # Missing closing brace '}'
        bad_brace_search = "  return (\n    <div>\n      <span>{x}</span>\n    </div>\n  );\n};"
        bad_brace_replace = "  return (\n    <div>\n      <span>{x}</span>\n    </div>\n  );"
        ok_b, reason_b = self_coder._validate_tsx_patch(
            original,
            original.replace(bad_brace_search, bad_brace_replace, 1),
            bad_brace_search,
            bad_brace_replace,
            "remotion/src/LyricReel.tsx",
        )
        self.assertFalse(ok_b)
        self.assertIn("delimiter", reason_b.lower())

        # Missing closing </div>
        bad_jsx_search = "    <div>\n      <span>{x}</span>\n    </div>"
        bad_jsx_replace = "    <div>\n      <span>{x}</span>"
        ok_j, reason_j = self_coder._validate_tsx_patch(
            original,
            original.replace(bad_jsx_search, bad_jsx_replace, 1),
            bad_jsx_search,
            bad_jsx_replace,
            "remotion/src/LyricReel.tsx",
        )
        self.assertFalse(ok_j)
        self.assertTrue("jsx" in reason_j.lower() or "delimiter" in reason_j.lower())

        # Valid balanced patch passes
        good_search = "      <span>{x}</span>"
        good_replace = "      <span>{x + 1}</span>"
        ok_g, _ = self_coder._validate_tsx_patch(
            original,
            original.replace(good_search, good_replace, 1),
            good_search,
            good_replace,
            "remotion/src/LyricReel.tsx",
        )
        self.assertTrue(ok_g)

    def test_apply_edits_rejects_corrupt_tsx_without_modifying_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rel = "remotion/src/LyricReel.tsx"
            target = root / rel
            target.parent.mkdir(parents=True)
            orig = "export const A = () => {\n  return <div><span>hi</span></div>;\n};\n"
            target.write_text(orig, encoding="utf-8")

            corrupt_resp = {
                "summary": "broken",
                "patches": [
                    {
                        "file": rel,
                        "search": "  return <div><span>hi</span></div>;\n};",
                        "replace": "  return <div><span>hi</span></div>;\n",
                    }
                ],
            }
            with mock.patch.object(self_coder, "gemini_generate_json", return_value=(corrupt_resp, "gemini-3.5-flash-lite")):
                res = self_coder.apply_edits(root, [rel], "fix", ["issue"], "fake-key")
            self.assertFalse(res["applied"])
            self.assertIn("delimiter", res["reason"].lower())
            self.assertEqual(target.read_text(encoding="utf-8"), orig)

    def test_lyric_reel_passes_delimiter_balance(self) -> None:
        src = (ROOT / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        p, b, c, min_d = self_coder._js_delimiter_balance(src)
        self.assertEqual((p, b, c), (0, 0, 0))
        self.assertGreaterEqual(min_d, 0)


class OutroWatermarkAndTrendingCacheTests(unittest.TestCase):
    def test_outro_card_has_no_duplicate_bottom_watermark(self) -> None:
        src = (ROOT / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        outro_marker = src.index("outroOpacity > 0.005 ? (")
        outro_block = src[outro_marker:]
        self.assertIn("zIndex: 50", outro_block)
        self.assertIn("{props.brandHandle}", outro_block)
        self.assertNotIn("@{props.brandHandle}", outro_block)
        self.assertGreaterEqual(src.count("!hidePersistentChrome && outroOpacity <= 0.005"), 4)

    def test_trending_cache_picks_up_fallback_dir_and_logs_missing_reason(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            missing_cache = root / ".cache" / "trending_ref"
            fallback_dir = root / "assets" / "trending_ref"

            # Empty/missing reports clear diagnostic
            path_none, meta_none = viral_scout.load_cached_trending_reel(
                cache_dir=missing_cache,
                extra_dirs=(fallback_dir,),
            )
            self.assertIsNone(path_none)
            self.assertIn("missing", meta_none["missing_reason"].lower())

            # Propagated through critic._evaluate_viral_retention_parity
            vp = critic._evaluate_viral_retention_parity(
                trending_video_path=None,
                trending_video_meta=meta_none,
                video_path=root / "reel.mp4",
                client_video=None,
                uploaded_reel=None,
                rendered_fallback_paths=[],
                out_frames_dir=root,
                gemini_api_key="k",
                track_info={},
                actual_dur=10.0,
                motion_delta=0.05,
                cut_count=3,
                avg_shot_sec=2.5,
                lyric_texts=[],
                audio_lyric_check={},
                target_score=9.0,
                max_upload_bytes=25_000_000,
                poll_timeout_sec=30,
            )
            self.assertFalse(vp["checked"])
            self.assertIn("missing", vp["notes"].lower())

            # Propagated into $GITHUB_STEP_SUMMARY
            summary_file = root / "summary.md"
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_file)}, clear=False):
                main._write_github_step_summary(
                    track_info={"title": "Song", "artist": "Art", "language": "Hindi"},
                    master_playbook={"source_count": 11, "synthesized_traits": {}},
                    plan_score=8.7,
                    vision_history=[],
                    best_vision={"score": 1.1, "viral_retention_parity": vp, "style_parity": {"score": 1.1, "passed": False}},
                    self_code_log=[],
                    gate_status="NEEDS_REVIEW",
                    gate_reason="blocked",
                    dry_run=True,
                    ig_uploaded=False,
                    run_mode="bootcamp",
                )
            summary_txt = summary_file.read_text(encoding="utf-8")
            self.assertIn("passed=False`, `checked=False`", summary_txt)
            self.assertIn("missing", summary_txt.lower())

            # Local .mp4 placed in fallback dir is automatically picked up
            fallback_dir.mkdir(parents=True)
            local_clip = fallback_dir / "viral_sample.mp4"
            local_clip.write_bytes(b"\x00" * 30_000)
            picked, picked_meta = viral_scout.load_cached_trending_reel(
                cache_dir=missing_cache,
                extra_dirs=(fallback_dir,),
            )
            self.assertEqual(picked, local_clip)
            self.assertEqual(picked_meta["source"], "local_cache")


if __name__ == "__main__":
    unittest.main()
