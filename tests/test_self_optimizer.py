"""Unit tests for the lightweight event-driven Self-Optimization Agent and workflow."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import self_optimizer


def _seed_repo(root: Path, *, bootcamp_rounds: int = 24, finalized: bool = False, refs: int = 11) -> dict[str, Path]:
    (root / "agents").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(parents=True, exist_ok=True)

    critic_file = root / "agents" / "critic.py"
    critic_file.write_text(
        "\n".join(self_optimizer.LOCKED_CRITIC_TOKENS) + "\n",
        encoding="utf-8",
    )
    main_file = root / "main.py"
    main_file.write_text(
        "\n".join(self_optimizer.LOCKED_MAIN_TOKENS) + "\n",
        encoding="utf-8",
    )
    pipeline_state = root / "data" / "pipeline_state.json"
    pipeline_state.write_text(
        json.dumps({"finalized": finalized, "bootcamp_rounds": bootcamp_rounds, "best_score": 6.2}),
        encoding="utf-8",
    )
    mp = root / "data" / "master_playbook.json"
    mp.write_text(
        json.dumps(
            {
                "source_count": refs,
                "target_score_threshold": 9.3,
                "default_aspect_ratio_mode": "full_9_16",
            }
        ),
        encoding="utf-8",
    )
    wl = root / "data" / "watchlist.json"
    wl.write_text(
        json.dumps(
            {
                "niche_queries": ["hindi aesthetic lyric reel", "punjabi lyrics reel"],
                "min_style_similarity": 8.8,
                "min_engagement": {"likes": 10000, "views": 100000},
                "max_clips_per_run": 3,
                "seen_urls": ["https://www.instagram.com/reel/ABC/"],
            }
        ),
        encoding="utf-8",
    )
    dec = root / "data" / "supervisor_decisions.json"
    dec.write_text(
        json.dumps({"retry_limits": {"max_critic_retries": 2, "max_vision_retries": 3}}),
        encoding="utf-8",
    )
    opt_state = root / "data" / "self_optimizer_state.json"
    summary = root / "step_summary.md"
    return {
        "pipeline_state": pipeline_state,
        "master_playbook": mp,
        "watchlist": wl,
        "decisions": dec,
        "opt_state": opt_state,
        "summary": summary,
    }


class SelfOptimizerTests(unittest.TestCase):
    def test_workflow_structure_and_safeguards(self) -> None:
        wf_path = ROOT / ".github" / "workflows" / "self_optimize.yml"
        self.assertTrue(wf_path.exists())
        text = wf_path.read_text(encoding="utf-8")
        self.assertIn("workflow_run:", text)
        self.assertIn('workflows: ["Daily Lyric Reel"]', text)
        self.assertIn("types: [completed]", text)
        self.assertIn("github.event.workflow_run.conclusion == 'failure'", text)
        self.assertIn("group: lyric-self-optimizer", text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertIn("timeout-minutes: 5", text)
        self.assertIn("actions/checkout@v7", text)
        self.assertIn("actions/setup-python@v7", text)
        self.assertIn("python -m agents.self_optimizer", text)
        self.assertIn("[skip ci]", text)
        # Ensure pipeline_state.json is never staged in git add line
        git_add_lines = [ln for ln in text.splitlines() if "git add" in ln]
        self.assertTrue(git_add_lines)
        for ln in git_add_lines:
            self.assertNotIn("pipeline_state.json", ln)

    def test_root_cause_classification(self) -> None:
        cases = [
            ("RuntimeError: Process killed — Out of memory", [], "hard_crash_oom_timeout", False, True),
            ("SyntaxError: invalid syntax in main.py line 10", [], "hard_crash_syntax_or_import", False, True),
            ("429 RESOURCE_EXHAUSTED: daily quota reached", [], "gemini_quota_exhausted", True, False),
            ("All yt-dlp strategies failed (Sign in to confirm)", [], "audio_download_blocked", False, True),
            ("ERROR: Viral/Retention Parity unavailable: VIRAL_PARITY_UNAVAILABLE", [], "missing_trending_clip", True, False),
            ("OAuthException: Error validating access token", ["Publish"], "instagram_auth_or_upload_error", False, True),
            ("totally unexpected custom failure XYZ", [], "unknown_failure", False, True),
        ]
        for log_txt, steps, exp_cat, exp_tunable, exp_hard in cases:
            res = self_optimizer.classify_root_cause(
                event_name="workflow_run",
                log_text=log_txt,
                failed_steps=steps,
                pipeline_state={"bootcamp_rounds": 4, "finalized": False},
                master_playbook={"source_count": 11},
                trending_cache_present=True,
            )
            self.assertEqual(res["category"], exp_cat, log_txt)
            self.assertEqual(res["tunable"], exp_tunable, log_txt)
            self.assertEqual(res["hard_crash"], exp_hard, log_txt)

    def test_cooldown_dedupe_daily_cap_and_escalation(self) -> None:
        now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

        ok, _ = self_optimizer.check_safeguards({}, run_id="100", now=now)
        self.assertTrue(ok)

        dup_ok, dup_reason = self_optimizer.check_safeguards({"last_processed_run_id": "100"}, run_id="100", now=now)
        self.assertFalse(dup_ok)
        self.assertIn("duplicate run_id", dup_reason)

        cd_ok, cd_reason = self_optimizer.check_safeguards(
            {"last_auto_edit_utc": (now - timedelta(minutes=10)).isoformat()},
            run_id="101",
            now=now,
        )
        self.assertFalse(cd_ok)
        self.assertIn("cooldown active", cd_reason)

        cap_ts = [
            (now - timedelta(hours=20)).isoformat(),
            (now - timedelta(hours=10)).isoformat(),
            (now - timedelta(hours=2)).isoformat(),
        ]
        cap_ok, cap_reason = self_optimizer.check_safeguards(
            {"auto_edit_timestamps_utc": cap_ts},
            run_id="102",
            now=now,
        )
        self.assertFalse(cap_ok)
        self.assertIn("daily auto-edit cap reached", cap_reason)

        esc_ok, esc_reason = self_optimizer.check_safeguards(
            {"consecutive_hard_failures": 4},
            run_id="103",
            now=now,
        )
        self.assertFalse(esc_ok)
        self.assertIn("escalated", esc_reason)

    def test_safe_tuning_never_mutates_locked_keys_or_pipeline_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = _seed_repo(root, bootcamp_rounds=24, finalized=False, refs=11)
            orig_ps = p["pipeline_state"].read_text(encoding="utf-8")
            now = datetime(2026, 12, 30, 14, 0, tzinfo=timezone.utc)

            # 1. Quota 429 safely lowers retry_limits without touching pipeline_state (24/24 preserved!)
            with mock.patch.object(
                self_optimizer,
                "fetch_failed_run_diagnostics",
                return_value={
                    "available": True,
                    "failed_jobs": ["render-and-publish"],
                    "failed_steps": ["Run @lyrisongs Two-Phase multi-agent pipeline"],
                    "log_excerpt": "RuntimeError: 429 RESOURCE_EXHAUSTED daily quota exceeded",
                    "fetch_error": "",
                },
            ):
                res1 = self_optimizer.run(
                    repo_root=root,
                    event_name="workflow_run",
                    run_id="9001",
                    run_url="https://github.com/Aftaf1/lyric-reels-bot/actions/runs/9001",
                    run_conclusion="failure",
                    state_path=p["opt_state"],
                    pipeline_state_path=p["pipeline_state"],
                    master_playbook_path=p["master_playbook"],
                    watchlist_path=p["watchlist"],
                    decisions_path=p["decisions"],
                    summary_file=str(p["summary"]),
                    now=now,
                )
            self.assertEqual(res1["applied_diff"], {"retry_limits": {"max_critic_retries": 1, "max_vision_retries": 2}})
            self.assertEqual(p["pipeline_state"].read_text(encoding="utf-8"), orig_ps)

            # 2. Immediate follow-up failure inside 45m cooldown is blocked from auto-editing
            with mock.patch.object(
                self_optimizer,
                "fetch_failed_run_diagnostics",
                return_value={
                    "available": True,
                    "failed_jobs": ["render-and-publish"],
                    "failed_steps": ["Run pipeline"],
                    "log_excerpt": "No downloadable trending clip found across IG + public YouTube Shorts",
                    "fetch_error": "",
                },
            ):
                res2 = self_optimizer.run(
                    repo_root=root,
                    event_name="workflow_run",
                    run_id="9002",
                    run_conclusion="failure",
                    state_path=p["opt_state"],
                    pipeline_state_path=p["pipeline_state"],
                    master_playbook_path=p["master_playbook"],
                    watchlist_path=p["watchlist"],
                    decisions_path=p["decisions"],
                    summary_file=str(p["summary"]),
                    now=now + timedelta(minutes=15),
                )
            self.assertEqual(res2["applied_diff"], {})
            self.assertIn("cooldown active", res2["action_note"])

            # 3. After cooldown, missing_trending_clip rotates niche_queries while preserving locked watchlist fields
            with mock.patch.object(
                self_optimizer,
                "fetch_failed_run_diagnostics",
                return_value={
                    "available": True,
                    "failed_jobs": ["render-and-publish"],
                    "failed_steps": ["Run pipeline"],
                    "log_excerpt": "No downloadable trending clip found",
                    "fetch_error": "",
                },
            ):
                res3 = self_optimizer.run(
                    repo_root=root,
                    event_name="workflow_run",
                    run_id="9003",
                    run_conclusion="failure",
                    state_path=p["opt_state"],
                    pipeline_state_path=p["pipeline_state"],
                    master_playbook_path=p["master_playbook"],
                    watchlist_path=p["watchlist"],
                    decisions_path=p["decisions"],
                    summary_file=str(p["summary"]),
                    now=now + timedelta(minutes=50),
                )
            self.assertIn("watchlist_niche_queries", res3["applied_diff"])
            wl_after = json.loads(p["watchlist"].read_text(encoding="utf-8"))
            self.assertEqual(wl_after["min_style_similarity"], 8.8)
            self.assertEqual(wl_after["min_engagement"], {"likes": 10000, "views": 100000})
            self.assertEqual(wl_after["max_clips_per_run"], 3)
            self.assertEqual(wl_after["seen_urls"], ["https://www.instagram.com/reel/ABC/"])
            self.assertEqual(p["pipeline_state"].read_text(encoding="utf-8"), orig_ps)

            summary_txt = p["summary"].read_text(encoding="utf-8")
            self.assertIn("Self-Optimization Agent Summary", summary_txt)
            self.assertIn("bootcamp_rounds=24/24", summary_txt)

    def test_daily_health_check_reports_cap_without_resetting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = _seed_repo(root, bootcamp_rounds=24, finalized=False, refs=11)
            orig_ps = p["pipeline_state"].read_text(encoding="utf-8")
            res = self_optimizer.run(
                repo_root=root,
                event_name="schedule",
                run_id="",
                state_path=p["opt_state"],
                pipeline_state_path=p["pipeline_state"],
                master_playbook_path=p["master_playbook"],
                watchlist_path=p["watchlist"],
                decisions_path=p["decisions"],
                summary_file=str(p["summary"]),
            )
            self.assertEqual(res["diagnosis"]["category"], "bootcamp_cap_reached")
            self.assertEqual(res["applied_diff"], {})
            self.assertEqual(p["pipeline_state"].read_text(encoding="utf-8"), orig_ps)

    def test_rollback_when_locked_guard_tampered(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = _seed_repo(root, bootcamp_rounds=2, finalized=False, refs=11)
            # Tamper with locked threshold in critic.py
            (root / "agents" / "critic.py").write_text("VISION_TARGET_SCORE = 7.0\n", encoding="utf-8")
            orig_dec = p["decisions"].read_text(encoding="utf-8")
            diff, note = self_optimizer._apply_safe_tuning(
                category="gemini_quota_exhausted",
                repo_root=root,
                master_playbook_path=p["master_playbook"],
                watchlist_path=p["watchlist"],
                decisions_path=p["decisions"],
            )
            self.assertEqual(diff, {})
            self.assertIn("rolled_back", note)
            self.assertIn("HARD_GUARD_MISSING", note)
            self.assertEqual(p["decisions"].read_text(encoding="utf-8"), orig_dec)


if __name__ == "__main__":
    unittest.main()
