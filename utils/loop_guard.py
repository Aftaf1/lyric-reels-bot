"""Bootcamp loop protection (max-retry cap, consecutive-failure & zero-output backoff)."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any, Optional

DEFAULT_PIPELINE_STATE_PATH = Path("data/pipeline_state.json")
MAX_BOOTCAMP_ROUNDS = int(os.getenv("MAX_BOOTCAMP_ROUNDS", "24") or 24)
MAX_CONSECUTIVE_FAILURES = 3
MAX_CONSECUTIVE_ZERO_DOWNLOADS = 3
ZERO_REF_ALERT_THRESHOLD = 3
BOOTCAMP_BACKOFF_HOURS = 24


def _parse_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def check_bootcamp_guard(
    pipeline_state: dict[str, Any],
    *,
    now: Optional[datetime] = None,
    max_rounds: int = MAX_BOOTCAMP_ROUNDS,
) -> tuple[bool, str]:
    """Return (should_skip, reason) for scheduled bootcamp runs."""
    state = pipeline_state if isinstance(pipeline_state, dict) else {}
    if state.get("finalized") is True:
        return True, "data/pipeline_state.json already has finalized=true"

    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    paused_until = _parse_utc(state.get("bootcamp_paused_until_utc"))
    if paused_until and paused_until > ts:
        reason = str(state.get("bootcamp_pause_reason") or "backoff active").strip()
        return True, f"bootcamp paused until {paused_until.isoformat()} ({reason})"

    rounds = int(state.get("bootcamp_rounds") or 0)
    if max_rounds > 0 and rounds >= max_rounds:
        return True, f"bootcamp max-retry cap reached ({rounds}/{max_rounds} rounds)"

    return False, ""


def record_bootcamp_outcome(
    pipeline_state: dict[str, Any],
    *,
    run_mode: str,
    succeeded: bool,
    ref_count: Optional[int] = None,
    scout_ran: bool = False,
    downloaded_count: Optional[int] = None,
    failure_reason: str = "",
    now: Optional[datetime] = None,
    backoff_hours: int = BOOTCAMP_BACKOFF_HOURS,
) -> dict[str, Any]:
    """Update failure/zero-ref/zero-download streaks and trigger backoff pause if capped.

    Returns dict of alert triggers: {"pause_triggered", "pause_reason", "zero_ref_alert"}.
    """
    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pause_reason = ""
    zero_ref_alert = False

    if not succeeded:
        if run_mode == "bootcamp":
            pipeline_state["consecutive_failures"] = int(pipeline_state.get("consecutive_failures") or 0) + 1
            pipeline_state["last_failure_reason"] = str(failure_reason or "unknown error")[:240]
            if pipeline_state["consecutive_failures"] >= MAX_CONSECUTIVE_FAILURES:
                pause_reason = (
                    f"{pipeline_state['consecutive_failures']} consecutive bootcamp failures"
                )
    else:
        if run_mode == "bootcamp":
            pipeline_state["consecutive_failures"] = 0
            pipeline_state.pop("last_failure_reason", None)
        elif run_mode == "manual" and (ref_count or 0) >= 1:
            pipeline_state["consecutive_failures"] = 0
            pipeline_state.pop("bootcamp_paused_until_utc", None)
            pipeline_state.pop("bootcamp_pause_reason", None)

    if ref_count is not None and run_mode in {"bootcamp", "manual"}:
        if int(ref_count) <= 0:
            if run_mode == "bootcamp":
                streak = int(pipeline_state.get("consecutive_zero_ref_runs") or 0) + 1
                pipeline_state["consecutive_zero_ref_runs"] = streak
                if streak >= ZERO_REF_ALERT_THRESHOLD:
                    zero_ref_alert = True
                    if not pause_reason:
                        pause_reason = (
                            f"reference_videos_synthesized == 0 for {streak} consecutive bootcamp runs"
                        )
        else:
            pipeline_state["consecutive_zero_ref_runs"] = 0
            pipeline_state.pop("bootcamp_paused_until_utc", None)
            pipeline_state.pop("bootcamp_pause_reason", None)

    if scout_ran and downloaded_count is not None:
        if int(downloaded_count) <= 0:
            dl_streak = int(pipeline_state.get("consecutive_zero_download_runs") or 0) + 1
            pipeline_state["consecutive_zero_download_runs"] = dl_streak
            if dl_streak >= MAX_CONSECUTIVE_ZERO_DOWNLOADS and not pause_reason:
                pause_reason = (
                    f"0 reels downloaded across {dl_streak} consecutive runs"
                )
        else:
            pipeline_state["consecutive_zero_download_runs"] = 0

    pause_triggered = False
    if pause_reason and run_mode in {"bootcamp", "daily"}:
        until = ts + timedelta(hours=backoff_hours)
        pipeline_state["bootcamp_paused_until_utc"] = until.isoformat()
        pipeline_state["bootcamp_pause_reason"] = pause_reason
        pause_triggered = True

    return {
        "pause_triggered": pause_triggered,
        "pause_reason": pause_reason,
        "zero_ref_alert": zero_ref_alert,
        "consecutive_failures": int(pipeline_state.get("consecutive_failures") or 0),
        "consecutive_zero_ref_runs": int(pipeline_state.get("consecutive_zero_ref_runs") or 0),
        "consecutive_zero_download_runs": int(pipeline_state.get("consecutive_zero_download_runs") or 0),
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Check bootcamp loop guard status.")
    parser.add_argument("--state", default=str(DEFAULT_PIPELINE_STATE_PATH))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    p = Path(args.state)
    state = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    should_skip, reason = check_bootcamp_guard(state)
    if args.check:
        print(json.dumps({"skip": should_skip, "reason": reason, "finalized": state.get("finalized") is True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
