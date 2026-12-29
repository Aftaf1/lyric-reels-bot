"""Unit tests for operational hardening: posted_history dedup, supervisor cooldown, alerts, loop guard, IG blocks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from agents import supervisor, trend_scout, viral_scout
from utils import alerts, loop_guard, posted_history


class PostedHistoryTests(unittest.TestCase):
    def test_dedup_by_normalized_artist_title_url_and_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "posted_history.json"
            posted_history.record_posted_track(
                p,
                artist="Anuv Jain feat. Someone",
                title="Husn (Official Audio)",
                source_url="https://youtu.be/dQw4w9WgXcQ?si=abc123&utm_source=ig",
                ig_media_id="1789001122",
                timestamp="2026-12-28T10:00:00+00:00",
            )
            data = posted_history.load_posted_history(p)
            self.assertEqual(len(data["posted"]), 1)
            self.assertEqual(data["posted"][0]["ig_media_id"], "1789001122")
            self.assertEqual(data["posted"][0]["source_id"], "dQw4w9WgXcQ")
            self.assertEqual(data["posted"][0]["posted_at"], "2026-12-28T10:00:00+00:00")

            # Duplicate record with same ig_media_id should not append twice
            posted_history.record_posted_track(
                p,
                artist="Anuv Jain",
                title="Husn",
                source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                ig_media_id="1789001122",
            )
            self.assertEqual(len(posted_history.load_posted_history(p)["posted"]), 1)

            # Match by normalized artist + title (suffix stripped)
            dup, reason = posted_history.is_already_posted(
                {"artist": "Anuv Jain", "title": "Husn (Official Video)"},
                data,
            )
            self.assertTrue(dup)
            self.assertIn("song_key", reason)

            # Match by canonical URL / ID across youtu.be vs watch?v=
            dup_url, reason_url = posted_history.is_already_posted(
                {
                    "artist": "Different Label",
                    "title": "Reupload",
                    "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=12",
                },
                data,
            )
            self.assertTrue(dup_url)
            self.assertIn("source_id", reason_url)

            # Non-matching fresh track passes
            dup_fresh, _ = posted_history.is_already_posted(
                {"artist": "The Local Train", "title": "Choo Lo", "youtube_id": "FRESH123456"},
                data,
            )
            self.assertFalse(dup_fresh)

    def test_trend_scout_skips_posted_override_and_curated_tracks(self) -> None:
        posted_data = {
            "version": 1,
            "posted": [
                {
                    "artist": "Anuv Jain",
                    "title": "Husn",
                    "source_url": "",
                    "source_id": "",
                    "song_key": "anuv jain::husn",
                }
            ],
        }
        cands = trend_scout._pick_candidates(
            gemini_api_key="",
            used_keys=set(),
            title_override="Husn (Official Audio)",
            artist_override="Anuv Jain",
            posted_history_data=posted_data,
        )
        self.assertTrue(cands)
        self.assertFalse(
            any(posted_history.is_already_posted(c, posted_data)[0] for c in cands),
            "trend_scout should skip already-posted override and curated entries",
        )


class SupervisorCooldownTests(unittest.TestCase):
    def test_cooldown_enforces_min_2_streak_and_max_1_edit_per_3_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir(parents=True)
            mp_path = data_dir / "master_playbook.json"
            ps_path = data_dir / "pipeline_state.json"
            wl_path = data_dir / "watchlist.json"
            hist_path = root / "history.json"
            dec_path = data_dir / "supervisor_decisions.json"

            mp_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "source_count": 2,
                        "target_score_threshold": 9.3,
                        "default_aspect_ratio_mode": "full_9_16",
                        "supervisor_weights": {"motion_pacing": 1.0, "typography": 1.0},
                        "recommended_render_defaults": {"grain_strength": 0.05},
                    }
                ),
                encoding="utf-8",
            )
            ps_path.write_text(json.dumps({"finalized": False, "best_score": 8.0}), encoding="utf-8")
            wl_path.write_text(
                json.dumps({"min_style_similarity": 8.8, "min_engagement": {"likes": 10000, "views": 100000}, "seen_urls": []}),
                encoding="utf-8",
            )
            hist_path.write_text(json.dumps({"version": 1, "reels": []}), encoding="utf-8")
            dec_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "retry_limits": {"max_critic_retries": 2, "max_vision_retries": 2},
                        "last_bottleneck_category": None,
                        "consecutive_bottleneck_count": 0,
                        "decisions": [],
                    }
                ),
                encoding="utf-8",
            )

            def run_once(score: float = 8.0, mode: str = "daily") -> dict:
                return supervisor.run(
                    repo_root=root,
                    master_playbook_path=mp_path,
                    pipeline_state_path=ps_path,
                    watchlist_path=wl_path,
                    history_path=hist_path,
                    decisions_path=dec_path,
                    run_mode=mode,
                    gate_status="NEEDS_REVIEW",
                    scout_summary={},
                    critic_result={"score": 8.5, "approved": True},
                    render_result={"ok": True, "duration_sec": 16.0},
                    vision_result={
                        "score": score,
                        "approved": False,
                        "indistinguishable_from_reference": False,
                        "dimension_scores": {"motion_pacing": 6.5, "typography": 8.5},
                        "hard_failures": [],
                    },
                    gemini_api_key="",
                    write_step_summary=False,
                    unit_test_fn=lambda: (True, "mock_ok"),
                )

            # Daily mode: streak=1 -> observe only (no edit)
            r1 = run_once(8.0, mode="daily")
            self.assertFalse(r1["applied"])
            self.assertEqual(r1["consecutive_bottleneck_count"], 1)

            # Daily mode: streak=2, no prior edit -> edit allowed
            r2 = run_once(8.0, mode="daily")
            self.assertTrue(r2["applied"])
            self.assertEqual(r2["consecutive_bottleneck_count"], 2)
            self.assertFalse(r2["cooldown_active"])

            # Daily mode: streak=3, runs_since_last_edit=1 -> blocked by cooldown
            r3 = run_once(8.1, mode="daily")
            self.assertFalse(r3["applied"])
            self.assertTrue(r3["cooldown_active"])
            self.assertEqual(r3["runs_since_last_edit"], 1)
            self.assertEqual(r3["validation_status"], "skipped_cooldown")

            # Daily mode: streak=4, runs_since_last_edit=2 -> still blocked by cooldown
            r4 = run_once(8.1, mode="daily")
            self.assertFalse(r4["applied"])
            self.assertTrue(r4["cooldown_active"])
            self.assertEqual(r4["runs_since_last_edit"], 2)
            self.assertEqual(r4["validation_status"], "skipped_cooldown")

            # Daily mode: streak=5, runs_since_last_edit=3 -> cooldown cleared, edit allowed again
            r5 = run_once(8.1, mode="daily")
            self.assertEqual(r5["runs_since_last_edit"], 3)
            self.assertFalse(r5["cooldown_active"])
            self.assertTrue(r5["applied"])

            # Locked threshold stayed untouched throughout
            mp_after = json.loads(mp_path.read_text(encoding="utf-8"))
            self.assertEqual(mp_after["target_score_threshold"], 9.3)

    def test_bootcamp_allows_tuning_after_single_failure_without_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir(parents=True)
            mp_path = data_dir / "master_playbook.json"
            ps_path = data_dir / "pipeline_state.json"
            wl_path = data_dir / "watchlist.json"
            hist_path = root / "history.json"
            dec_path = data_dir / "supervisor_decisions.json"

            mp_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "source_count": 2,
                        "target_score_threshold": 9.3,
                        "default_aspect_ratio_mode": "full_9_16",
                        "supervisor_weights": {"motion_pacing": 1.0, "typography": 1.0},
                        "recommended_render_defaults": {"grain_strength": 0.05},
                    }
                ),
                encoding="utf-8",
            )
            ps_path.write_text(json.dumps({"finalized": False, "best_score": 8.0}), encoding="utf-8")
            wl_path.write_text(
                json.dumps({"min_style_similarity": 8.8, "min_engagement": {"likes": 10000, "views": 100000}, "seen_urls": []}),
                encoding="utf-8",
            )
            hist_path.write_text(json.dumps({"version": 1, "reels": []}), encoding="utf-8")
            dec_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "retry_limits": {"max_critic_retries": 2, "max_vision_retries": 2},
                        "last_bottleneck_category": None,
                        "consecutive_bottleneck_count": 0,
                        "decisions": [],
                    }
                ),
                encoding="utf-8",
            )

            def run_bc(score: float) -> dict:
                return supervisor.run(
                    repo_root=root,
                    master_playbook_path=mp_path,
                    pipeline_state_path=ps_path,
                    watchlist_path=wl_path,
                    history_path=hist_path,
                    decisions_path=dec_path,
                    run_mode="bootcamp",
                    gate_status="NEEDS_REVIEW",
                    scout_summary={},
                    critic_result={"score": 8.6, "approved": True},
                    render_result={"ok": True, "duration_sec": 15.0},
                    vision_result={
                        "score": score,
                        "approved": False,
                        "indistinguishable_from_reference": False,
                        "dimension_scores": {"motion_pacing": 6.5, "typography": 8.5},
                        "hard_failures": [],
                    },
                    gemini_api_key="",
                    write_step_summary=False,
                    unit_test_fn=lambda: (True, "mock_ok"),
                )

            # Bootcamp round 1: streak=1 -> tunes immediately with no cooldown
            b1 = run_bc(8.0)
            self.assertEqual(b1["consecutive_bottleneck_count"], 1)
            self.assertFalse(b1["cooldown_active"])
            self.assertTrue(b1["applied"])

            # Bootcamp round 2: no multi-run cooldown blocks tuning (when previous didn't regress)
            b2 = run_bc(8.2)
            self.assertEqual(b2["runs_since_last_edit"], 1)
            self.assertFalse(b2["cooldown_active"])
            self.assertTrue(b2["applied"])
            mp_after = json.loads(mp_path.read_text(encoding="utf-8"))
            self.assertEqual(mp_after["target_score_threshold"], 9.3)


class AlertsTests(unittest.TestCase):
    def test_alerts_skip_silently_when_unconfigured(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"DISCORD_WEBHOOK_URL": "", "TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""},
            clear=False,
        ):
            res = alerts.send_alert("Test", "Hello world")
            self.assertTrue(res["skipped"])
            self.assertFalse(res["sent"])

    def test_alerts_send_and_redact_secrets(self) -> None:
        posted: list[tuple[str, dict]] = []

        def fake_post(url: str, payload: dict, timeout: int = 10) -> int:
            posted.append((url, payload))
            return 204

        with (
            mock.patch.dict(
                "os.environ",
                {
                    "DISCORD_WEBHOOK_URL": "https://discord.example/api/webhooks/1/tok",
                    "TELEGRAM_BOT_TOKEN": "123456:ABCDEF_SECRET_BOT",
                    "TELEGRAM_CHAT_ID": "99999",
                    "IG_ACCESS_TOKEN": "IGQVJ_SUPER_SECRET_TOKEN",
                },
                clear=False,
            ),
            mock.patch.object(alerts, "_post_json", side_effect=fake_post),
        ):
            res = alerts.send_alert("IG Fail", "Bad token IGQVJ_SUPER_SECRET_TOKEN", level="critical")
            self.assertTrue(res["sent"])
            self.assertFalse(res["skipped"])
            self.assertEqual(len(posted), 2)
            for _, payload in posted:
                blob = json.dumps(payload)
                self.assertNotIn("IGQVJ_SUPER_SECRET_TOKEN", blob)
                self.assertIn("[REDACTED]", blob)


class LoopGuardAndBlockTests(unittest.TestCase):
    def test_zero_refs_and_failures_trigger_backoff_pause(self) -> None:
        now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
        state: dict = {"finalized": False, "bootcamp_rounds": 0}
        for i in range(3):
            ev = loop_guard.record_bootcamp_outcome(
                state,
                run_mode="bootcamp",
                succeeded=True,
                ref_count=0,
                now=now + timedelta(minutes=20 * i),
            )
        self.assertTrue(ev["zero_ref_alert"])
        self.assertTrue(ev["pause_triggered"])
        skip, reason = loop_guard.check_bootcamp_guard(state, now=now + timedelta(hours=1))
        self.assertTrue(skip)
        self.assertIn("paused until", reason)

        # After backoff window passes, runs resume
        skip_later, _ = loop_guard.check_bootcamp_guard(state, now=now + timedelta(hours=26))
        self.assertFalse(skip_later)

        # Max rounds cap stops runaway bootcamp loops
        capped_state = {"finalized": False, "bootcamp_rounds": 24}
        skip_cap, reason_cap = loop_guard.check_bootcamp_guard(capped_state, max_rounds=24)
        self.assertTrue(skip_cap)
        self.assertIn("max-retry cap", reason_cap)

        # Consecutive zero-download scout runs trigger backoff
        dl_state: dict = {"finalized": False, "bootcamp_rounds": 0}
        for _ in range(3):
            dl_ev = loop_guard.record_bootcamp_outcome(
                dl_state,
                run_mode="daily",
                succeeded=True,
                scout_ran=True,
                downloaded_count=0,
                now=now,
            )
        self.assertTrue(dl_ev["pause_triggered"])
        self.assertIn("0 reels downloaded", dl_ev["pause_reason"])

        # Consecutive bootcamp failures trigger backoff
        fail_state: dict = {"finalized": False, "bootcamp_rounds": 0}
        for _ in range(3):
            fail_ev = loop_guard.record_bootcamp_outcome(
                fail_state,
                run_mode="bootcamp",
                succeeded=False,
                failure_reason="yt-dlp error",
                now=now,
            )
        self.assertTrue(fail_ev["pause_triggered"])
        self.assertIn("3 consecutive bootcamp failures", fail_ev["pause_reason"])

    def test_viral_scout_block_classifier(self) -> None:
        self.assertEqual(viral_scout._classify_ig_block("HTTP Error 429: Too Many Requests"), "rate_limit")
        self.assertEqual(viral_scout._classify_ig_block("", status_code=429), "rate_limit")
        self.assertEqual(viral_scout._classify_ig_block("Login required to view this reel"), "login_block")
        self.assertEqual(viral_scout._classify_ig_block("checkpoint_required"), "login_block")
        self.assertEqual(viral_scout._classify_ig_block("", status_code=401), "login_block")
        self.assertEqual(viral_scout._classify_ig_block("network timeout"), "")


if __name__ == "__main__":
    unittest.main()
