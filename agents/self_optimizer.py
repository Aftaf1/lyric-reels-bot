"""Lightweight, stdlib-only event-driven Self-Optimization Agent for @lyrisongs.

Triggered by `.github/workflows/self_optimize.yml` after `Daily Lyric Reel` fails
(or during a tiny once-daily health check). Uses ONLY Python stdlib so the workflow
needs zero `pip install` / `npm install` / `ffmpeg` and finishes in seconds.

Hard safety guardrails:
  - Strictly bounded cooldown (`45m`), rolling 24h edit cap (`3`), run_id dedupe,
    and consecutive hard-fail escalation (`4`).
  - NEVER touches `data/pipeline_state.json` (never resets `24/24` or flips
    `finalized`), `.github/workflows/`, source code (`.py`/`.tsx`), or secrets.
  - Only edits allowlisted non-locked keys in `data/master_playbook.json`,
    `data/watchlist.json`, and `data/supervisor_decisions.json` (plus its own
    state file `data/self_optimizer_state.json`).
  - Validates `py_compile` + locked threshold invariants and rolls back on any error.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import py_compile
import re
import sys
from typing import Any, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request
import zipfile

DEFAULT_STATE_PATH = Path("data/self_optimizer_state.json")
DEFAULT_PIPELINE_STATE_PATH = Path("data/pipeline_state.json")
DEFAULT_MASTER_PLAYBOOK_PATH = Path("data/master_playbook.json")
DEFAULT_WATCHLIST_PATH = Path("data/watchlist.json")
DEFAULT_DECISIONS_PATH = Path("data/supervisor_decisions.json")

COOLDOWN_MINUTES = 45
MAX_AUTO_EDITS_PER_DAY = 3
MAX_CONSECUTIVE_HARD_FAILS = 4
MAX_HISTORY_ENTRIES = 30
MAX_LOG_BYTES = 200_000

RETRY_LIMIT_BOUNDS = {
    "max_critic_retries": (1, 4),
    "max_vision_retries": (1, 4),
}

CURATED_QUERY_POOL: tuple[str, ...] = (
    "hindi aesthetic lyric reel",
    "punjabi lyrics reel",
    "aesthetic song lyrics edits",
    "hindi lyric edit vertical",
    "punjabi aesthetic status lyrics",
    "english aesthetic lyrics edit",
)

LOCKED_CRITIC_TOKENS: tuple[str, ...] = (
    "ref_videos_synthesized < 1",
    "indistinguishable_from_reference",
    "PLAN_MIN_SCORE = 8.5",
    "VISION_TARGET_SCORE = 9.3",
    "STYLE_PARITY_MIN_SCORE = 9.2",
    "VIRAL_PARITY_MIN_SCORE = 9.0",
)

LOCKED_MAIN_TOKENS: tuple[str, ...] = (
    "PLAN_MIN_SCORE = 8.5",
    "VISION_TARGET_SCORE = 9.3",
    "STYLE_PARITY_MIN_SCORE = 9.2",
    "VIRAL_PARITY_MIN_SCORE = 9.0",
    "ref_videos_synthesized >= 1",
)

DEFAULT_OPTIMIZER_STATE: dict[str, Any] = {
    "version": 1,
    "last_run_utc": "",
    "last_auto_edit_utc": "",
    "last_processed_run_id": "",
    "consecutive_hard_failures": 0,
    "escalated": False,
    "auto_edit_timestamps_utc": [],
    "events": [],
}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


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


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _clamp_int(val: Any, low: int, high: int, fallback: int) -> int:
    try:
        num = int(round(float(val)))
        return max(low, min(high, num))
    except (TypeError, ValueError):
        return fallback


def _github_get_bytes(url: str, token: str, timeout: int = 20) -> tuple[Optional[bytes], str]:
    """Fetch GitHub API endpoint bytes (handles log redirect cleanly without leaking auth)."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "lyrisongs-self-optimizer/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib_request.Request(url, headers=headers, method="GET")
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            return resp.read(MAX_LOG_BYTES * 3), ""
    except urllib_error.HTTPError as exc:
        return None, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def fetch_failed_run_diagnostics(repo: str, run_id: str, token: str) -> dict[str, Any]:
    """Fetch failed job names and tail of error logs from GitHub Actions REST API."""
    info: dict[str, Any] = {
        "available": False,
        "failed_jobs": [],
        "failed_steps": [],
        "log_excerpt": "",
        "fetch_error": "",
    }
    if not repo or not run_id or not token:
        info["fetch_error"] = "missing repo/run_id/token"
        return info

    jobs_url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs?per_page=20"
    raw_jobs, err = _github_get_bytes(jobs_url, token)
    if err or not raw_jobs:
        info["fetch_error"] = err or "empty jobs response"
        return info

    try:
        payload = json.loads(raw_jobs.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        info["fetch_error"] = f"invalid jobs JSON: {exc}"
        return info

    jobs = payload.get("jobs") or []
    failed_jobs = [j for j in jobs if isinstance(j, dict) and j.get("conclusion") == "failure"]
    info["available"] = True
    info["failed_jobs"] = [str(j.get("name") or "unknown") for j in failed_jobs]

    for job in failed_jobs[:2]:
        for step in job.get("steps") or []:
            if isinstance(step, dict) and step.get("conclusion") == "failure":
                info["failed_steps"].append(str(step.get("name") or "unknown"))

    chunks: list[str] = []
    for job in failed_jobs[:2]:
        job_id = job.get("id")
        if not job_id:
            continue
        log_url = f"https://api.github.com/repos/{repo}/actions/jobs/{job_id}/logs"
        log_bytes, log_err = _github_get_bytes(log_url, token, timeout=25)
        if log_bytes:
            # Handle rare zipped response safely
            if log_bytes[:2] == b"PK":
                try:
                    with zipfile.ZipFile(io.BytesIO(log_bytes)) as zf:
                        for name in zf.namelist()[:2]:
                            chunks.append(zf.read(name)[-MAX_LOG_BYTES:].decode("utf-8", errors="replace"))
                except Exception:  # noqa: BLE001
                    pass
            else:
                chunks.append(log_bytes[-MAX_LOG_BYTES:].decode("utf-8", errors="replace"))
        elif log_err:
            info["fetch_error"] = f"log fetch failed: {log_err}"

    info["log_excerpt"] = "\n".join(chunks)[-MAX_LOG_BYTES:]
    return info


def _extract_concrete_error_line(log_text: str) -> str:
    """Return the sharpest error/root-cause line from a failed job log."""
    if not log_text:
        return "No log excerpt available."
    interesting = re.compile(
        r"(error|exception|traceback|fatal|killed|out of memory|resource_exhausted|"
        r"no space left|failed|missing|unavailable|429|401|403|sign in to confirm|"
        r"requested format is not available|syntaxerror|importerror|modulenotfounderror|"
        r"ts\d{4}:|viral_parity_unavailable|reference_videos_synthesized=0)",
        flags=re.IGNORECASE,
    )
    lines = [re.sub(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z\s*", "", ln).strip() for ln in log_text.splitlines()]
    matches = [ln for ln in lines if ln and interesting.search(ln) and not ln.startswith("##[debug]")]
    if matches:
        return matches[-1][:240]
    non_empty = [ln for ln in lines if ln]
    return (non_empty[-1][:240] if non_empty else "No non-empty log lines.")


def classify_root_cause(
    *,
    event_name: str,
    log_text: str,
    failed_steps: list[str],
    pipeline_state: dict[str, Any],
    master_playbook: dict[str, Any],
    trending_cache_present: bool,
) -> dict[str, Any]:
    """Deterministically classify the exact root cause and whether safe config tuning applies."""
    low = (log_text or "").lower()
    steps_low = " ".join(failed_steps).lower()
    snippet = _extract_concrete_error_line(log_text)
    refs = int(master_playbook.get("source_count") or 0)
    rounds = int(pipeline_state.get("bootcamp_rounds") or 0)

    if event_name == "schedule":
        paused_until = _parse_utc(pipeline_state.get("bootcamp_paused_until_utc"))
        if refs < 1:
            return {
                "category": "missing_drive_references",
                "severity": "critical",
                "tunable": False,
                "hard_crash": False,
                "evidence": f"Daily health check: reference_videos_synthesized={refs} (need >= 1).",
                "recommended_action": "Verify REF_DRIVE_FOLDER_URL is publicly viewable and holds readable .mp4 files.",
            }
        if paused_until and paused_until > _now_utc():
            return {
                "category": "bootcamp_paused",
                "severity": "warning",
                "tunable": False,
                "hard_crash": False,
                "evidence": (
                    f"Bootcamp paused until {paused_until.isoformat()} "
                    f"({pipeline_state.get('bootcamp_pause_reason') or 'backoff active'}). Not auto-resetting."
                ),
                "recommended_action": "Inspect the underlying failure before manually clearing backoff if resolved.",
            }
        if not pipeline_state.get("finalized") and rounds >= 24:
            return {
                "category": "bootcamp_cap_reached",
                "severity": "warning",
                "tunable": False,
                "hard_crash": False,
                "evidence": f"Bootcamp retry cap active ({rounds}/24 rounds, finalized=false). Optimizer will NOT reset it.",
                "recommended_action": "Review latest comparison_sheet.jpg/critic_report.txt before manually resetting bootcamp_rounds.",
            }
        if not trending_cache_present:
            return {
                "category": "missing_trending_clip",
                "severity": "warning",
                "tunable": True,
                "hard_crash": False,
                "evidence": "Daily health check: no cached trending clip found in .cache/trending_ref/ or assets/trending_ref/.",
                "recommended_action": "Check viral_scout Shorts fallback logs or optionally place a <=20s .mp4 in assets/trending_ref/.",
            }
        return {
            "category": "healthy",
            "severity": "info",
            "tunable": False,
            "hard_crash": False,
            "evidence": (
                f"Healthy: refs={refs}, finalized={bool(pipeline_state.get('finalized'))}, "
                f"rounds={rounds}, best_score={pipeline_state.get('best_score', 0.0)}."
            ),
            "recommended_action": "No action needed.",
        }

    # Workflow failure classification (ordered: most specific hard crashes first)
    if any(k in low for k in ("out of memory", "oom", "killed", "sigkill", "no space left on device", "timed out", "exceeded the maximum execution time")):
        return {
            "category": "hard_crash_oom_timeout",
            "severity": "critical",
            "tunable": False,
            "hard_crash": True,
            "evidence": snippet,
            "recommended_action": "Inspect runner memory/disk usage or step timeout; do not auto-tune configs for infra crashes.",
        }

    if any(k in low for k in ("syntaxerror", "indentationerror", "importerror", "modulenotfounderror", "nameerror", "error ts")):
        return {
            "category": "hard_crash_syntax_or_import",
            "severity": "critical",
            "tunable": False,
            "hard_crash": True,
            "evidence": snippet,
            "recommended_action": "Fix the Python/TypeScript error shown above in the repo and re-run py_compile/tsc/unit tests.",
        }

    if any(k in low for k in ("ig_access_token", "oauthexception", "code\": 190", "error validating access token")) or "instagram" in steps_low and ("401" in low or "403" in low):
        return {
            "category": "instagram_auth_or_upload_error",
            "severity": "critical",
            "tunable": False,
            "hard_crash": True,
            "evidence": snippet,
            "recommended_action": "Run the Refresh Instagram Access Token workflow or update IG_ACCESS_TOKEN secret.",
        }

    if any(k in low for k in ("gemini_api_key", "cf_api_token", "cf_account_id")) and any(k in low for k in ("missing", "unset", "empty", "401", "403")):
        return {
            "category": "missing_secret_or_config",
            "severity": "critical",
            "tunable": False,
            "hard_crash": True,
            "evidence": snippet,
            "recommended_action": "Verify required repository secrets are set and not expired.",
        }

    if "429" in low or "resource_exhausted" in low or "quota" in low:
        return {
            "category": "gemini_quota_exhausted",
            "severity": "high",
            "tunable": True,
            "hard_crash": False,
            "evidence": snippet,
            "recommended_action": "Reduce retry churn until Gemini daily quota resets or switch to a higher-quota key.",
        }

    if any(k in low for k in ("all yt-dlp strategies failed", "sign in to confirm", "requested format is not available", "unable to extract", "no valid audio")):
        return {
            "category": "audio_download_blocked",
            "severity": "high",
            "tunable": False,
            "hard_crash": True,
            "evidence": snippet,
            "recommended_action": "Refresh YT_COOKIES secret or verify yt-dlp/EJS resolver status in the failed job log.",
        }

    if refs < 1 or any(k in low for k in ("reference_videos_synthesized=0", "no readable drive reference mp4")):
        return {
            "category": "missing_drive_references",
            "severity": "critical",
            "tunable": False,
            "hard_crash": False,
            "evidence": snippet if log_text else f"reference_videos_synthesized={refs}",
            "recommended_action": "Ensure REF_DRIVE_FOLDER_URL is publicly shared and holds valid .mp4 files.",
        }

    if any(k in low for k in ("no downloadable trending clip", "viral_blueprint.json unavailable", "viral_parity_unavailable", ".cache/trending_ref/ is empty")):
        return {
            "category": "missing_trending_clip",
            "severity": "high",
            "tunable": True,
            "hard_crash": False,
            "evidence": snippet,
            "recommended_action": "Rotated watchlist queries; check Shorts fallback logs or optionally add a <=20s .mp4 in assets/trending_ref/.",
        }

    return {
        "category": "unknown_failure",
        "severity": "high",
        "tunable": False,
        "hard_crash": True,
        "evidence": snippet,
        "recommended_action": "Inspect the failed workflow job log manually; no speculative auto-edit was made.",
    }


def check_safeguards(
    state: dict[str, Any],
    *,
    run_id: str,
    now: datetime,
    cooldown_minutes: int = COOLDOWN_MINUTES,
    max_edits_per_day: int = MAX_AUTO_EDITS_PER_DAY,
    max_consecutive_hard_fails: int = MAX_CONSECUTIVE_HARD_FAILS,
) -> tuple[bool, str]:
    """Return (can_auto_edit, reason) enforcing dedupe, cooldown, rolling 24h cap, and escalation."""
    if run_id and str(state.get("last_processed_run_id") or "") == str(run_id):
        return False, f"duplicate run_id {run_id} already processed"

    if int(state.get("consecutive_hard_failures") or 0) >= max_consecutive_hard_fails:
        return False, (
            f"escalated: {state.get('consecutive_hard_failures')} consecutive hard failures "
            f"(>= {max_consecutive_hard_fails}); auto-editing halted"
        )

    last_edit = _parse_utc(state.get("last_auto_edit_utc"))
    if last_edit and (now - last_edit) < timedelta(minutes=cooldown_minutes):
        remaining = int((timedelta(minutes=cooldown_minutes) - (now - last_edit)).total_seconds() // 60) + 1
        return False, f"cooldown active ({remaining}m remaining of {cooldown_minutes}m cooldown)"

    cutoff = now - timedelta(hours=24)
    recent_edits = [
        ts for ts in (state.get("auto_edit_timestamps_utc") or [])
        if (_parse_utc(ts) is not None and _parse_utc(ts) >= cutoff)
    ]
    if len(recent_edits) >= max_edits_per_day:
        return False, f"daily auto-edit cap reached ({len(recent_edits)}/{max_edits_per_day} in last 24h)"

    return True, "ok"


def _validate_safe_invariants(
    repo_root: Path,
    master_playbook_path: Path,
    watchlist_path: Path,
    decisions_path: Path,
    locked_snapshot: dict[str, Any],
) -> tuple[bool, str]:
    """Validate py_compile, locked JSON fields, and locked threshold tokens in critic.py/main.py."""
    for rel in ("agents/self_optimizer.py", "agents/supervisor.py", "agents/critic.py", "main.py"):
        fp = repo_root / rel
        if fp.exists():
            try:
                py_compile.compile(str(fp), doraise=True)
            except py_compile.PyCompileError as exc:
                return False, f"py_compile failed for {rel}: {exc}"

    mp = _load_json(master_playbook_path, {}) or {}
    if mp.get("target_score_threshold", 9.3) != locked_snapshot["target_score_threshold"]:
        return False, "LOCKED_KEY_VIOLATION: master_playbook.target_score_threshold"
    if mp.get("default_aspect_ratio_mode", "full_9_16") != locked_snapshot["default_aspect_ratio_mode"]:
        return False, "LOCKED_KEY_VIOLATION: master_playbook.default_aspect_ratio_mode"
    if int(mp.get("source_count") or 0) != locked_snapshot["source_count"]:
        return False, "LOCKED_KEY_VIOLATION: master_playbook.source_count"

    wl = _load_json(watchlist_path, {}) or {}
    if wl.get("min_style_similarity", 8.8) != locked_snapshot["min_style_similarity"]:
        return False, "LOCKED_KEY_VIOLATION: watchlist.min_style_similarity"
    if wl.get("min_engagement") != locked_snapshot["min_engagement"]:
        return False, "LOCKED_KEY_VIOLATION: watchlist.min_engagement"
    if wl.get("seen_urls") != locked_snapshot["seen_urls"]:
        return False, "LOCKED_KEY_VIOLATION: watchlist.seen_urls"
    if wl.get("max_clips_per_run") != locked_snapshot["max_clips_per_run"]:
        return False, "LOCKED_KEY_VIOLATION: watchlist.max_clips_per_run"

    dec = _load_json(decisions_path, {}) or {}
    rl = dec.get("retry_limits") or {}
    for k, (low, high) in RETRY_LIMIT_BOUNDS.items():
        if k in rl and (not isinstance(rl[k], int) or not (low <= rl[k] <= high)):
            return False, f"INVALID_RETRY_LIMIT: {k}={rl[k]}"

    critic_file = repo_root / "agents" / "critic.py"
    if critic_file.exists():
        ctxt = critic_file.read_text(encoding="utf-8")
        for token in LOCKED_CRITIC_TOKENS:
            if token not in ctxt:
                return False, f"HARD_GUARD_MISSING in agents/critic.py: {token}"

    main_file = repo_root / "main.py"
    if main_file.exists():
        mtxt = main_file.read_text(encoding="utf-8")
        for token in LOCKED_MAIN_TOKENS:
            if token not in mtxt:
                return False, f"HARD_GUARD_MISSING in main.py: {token}"

    return True, "py_compile + locked-guard invariants passed"


def _apply_safe_tuning(
    *,
    category: str,
    repo_root: Path,
    master_playbook_path: Path,
    watchlist_path: Path,
    decisions_path: Path,
) -> tuple[dict[str, Any], str]:
    """Apply minimal, strictly allowlisted config/playbook tuning with automatic rollback."""
    mp = _load_json(master_playbook_path, {}) or {}
    wl = _load_json(watchlist_path, {}) or {}
    dec = _load_json(decisions_path, {}) or {}

    locked_snapshot = {
        "target_score_threshold": mp.get("target_score_threshold", 9.3),
        "default_aspect_ratio_mode": mp.get("default_aspect_ratio_mode", "full_9_16"),
        "source_count": int(mp.get("source_count") or 0),
        "min_style_similarity": wl.get("min_style_similarity", 8.8),
        "min_engagement": wl.get("min_engagement"),
        "seen_urls": wl.get("seen_urls"),
        "max_clips_per_run": wl.get("max_clips_per_run"),
    }

    mp_orig_raw = master_playbook_path.read_text(encoding="utf-8") if master_playbook_path.exists() else None
    wl_orig_raw = watchlist_path.read_text(encoding="utf-8") if watchlist_path.exists() else None
    dec_orig_raw = decisions_path.read_text(encoding="utf-8") if decisions_path.exists() else None

    diff: dict[str, Any] = {}
    if category == "gemini_quota_exhausted":
        cur_rl = dict(dec.get("retry_limits") or {"max_critic_retries": 2, "max_vision_retries": 2})
        cur_v = _clamp_int(cur_rl.get("max_vision_retries", 2), 1, 4, 2)
        cur_c = _clamp_int(cur_rl.get("max_critic_retries", 2), 1, 4, 2)
        nxt_v = max(1, cur_v - 1)
        nxt_c = max(1, cur_c - 1)
        if nxt_v != cur_v or nxt_c != cur_c:
            dec["retry_limits"] = {"max_critic_retries": nxt_c, "max_vision_retries": nxt_v}
            _save_json(decisions_path, dec)
            diff["retry_limits"] = dec["retry_limits"]
    elif category == "missing_trending_clip":
        cur_q = [str(q).strip() for q in (wl.get("niche_queries") or []) if str(q).strip()]
        # Rotate / introduce fresh curated lyric-edit queries while keeping 3..5 clean non-URL entries
        rotated = cur_q[1:] + cur_q[:1] if len(cur_q) > 1 else list(cur_q)
        for cand in CURATED_QUERY_POOL:
            if cand not in rotated and len(rotated) < 5:
                rotated.append(cand)
        rotated = rotated[:5]
        if rotated and rotated != cur_q:
            wl["niche_queries"] = rotated
            _save_json(watchlist_path, wl)
            diff["watchlist_niche_queries"] = rotated

    if not diff:
        return {}, "no safe non-locked delta available"

    ok, detail = _validate_safe_invariants(
        repo_root,
        master_playbook_path,
        watchlist_path,
        decisions_path,
        locked_snapshot,
    )
    if not ok:
        if mp_orig_raw is not None:
            master_playbook_path.write_text(mp_orig_raw, encoding="utf-8", newline="\n")
        if wl_orig_raw is not None:
            watchlist_path.write_text(wl_orig_raw, encoding="utf-8", newline="\n")
        if dec_orig_raw is not None:
            decisions_path.write_text(dec_orig_raw, encoding="utf-8", newline="\n")
        return {}, f"rolled_back ({detail})"

    return diff, detail


def _format_step_summary(
    *,
    event_name: str,
    run_id: str,
    run_url: str,
    diagnosis: dict[str, Any],
    applied_diff: dict[str, Any],
    action_note: str,
    state: dict[str, Any],
    pipeline_state: dict[str, Any],
    failed_steps: list[str],
) -> str:
    lines = [
        "## Self-Optimization Agent Summary",
        "",
        f"- **Trigger:** `{event_name}`" + (f" (run `{run_id}`)" if run_id else "") + (f" — [View Failed Run]({run_url})" if run_url else ""),
        f"- **Root Cause:** `{diagnosis['category']}` (`{diagnosis['severity']}`)"
        + (f" | failed step(s): `{', '.join(failed_steps)}`" if failed_steps else ""),
        f"- **Evidence:** `{diagnosis['evidence']}`",
        (
            f"- **Auto-Tune Applied:** `{json.dumps(applied_diff, ensure_ascii=False)}` ({action_note})"
            if applied_diff
            else f"- **Auto-Tune:** Skipped — {action_note}"
        ),
        (
            f"- **Guards:** `bootcamp_rounds={pipeline_state.get('bootcamp_rounds', 0)}/24` (untouched), "
            f"`finalized={bool(pipeline_state.get('finalized'))}`, "
            f"`hard_fail_streak={state.get('consecutive_hard_failures', 0)}/{MAX_CONSECUTIVE_HARD_FAILS}`, "
            f"`edits_24h={len(state.get('auto_edit_timestamps_utc') or [])}/{MAX_AUTO_EDITS_PER_DAY}`"
        ),
        f"- **Next Action:** {diagnosis['recommended_action']}",
    ]
    return "\n".join(lines) + "\n"


def _trending_cache_exists(repo_root: Path) -> bool:
    for rel in (".cache/trending_ref", "assets/trending_ref", "references/trending"):
        d = repo_root / rel
        if d.exists() and d.is_dir():
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"} and p.stat().st_size > 20_000:
                    return True
    return False


def run(
    *,
    repo_root: Path = Path("."),
    event_name: str = "workflow_run",
    run_id: str = "",
    run_url: str = "",
    run_conclusion: str = "failure",
    github_repo: str = "",
    github_token: str = "",
    state_path: Path = DEFAULT_STATE_PATH,
    pipeline_state_path: Path = DEFAULT_PIPELINE_STATE_PATH,
    master_playbook_path: Path = DEFAULT_MASTER_PLAYBOOK_PATH,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    decisions_path: Path = DEFAULT_DECISIONS_PATH,
    summary_file: Optional[str] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Run one lightweight diagnosis + safeguarded config-only optimization cycle."""
    ts = (now or _now_utc()).astimezone(timezone.utc)
    state = dict(DEFAULT_OPTIMIZER_STATE)
    loaded_state = _load_json(state_path, {})
    if isinstance(loaded_state, dict):
        state.update(loaded_state)

    # Prune rolling 24h edit timestamps
    cutoff = ts - timedelta(hours=24)
    state["auto_edit_timestamps_utc"] = [
        t for t in (state.get("auto_edit_timestamps_utc") or [])
        if (_parse_utc(t) is not None and _parse_utc(t) >= cutoff)
    ]

    pipeline_state = _load_json(pipeline_state_path, {}) or {}
    master_playbook = _load_json(master_playbook_path, {}) or {}
    trending_present = _trending_cache_exists(repo_root)

    diag_fetch: dict[str, Any] = {"failed_steps": [], "log_excerpt": "", "fetch_error": ""}
    if event_name == "workflow_run" and run_id and run_conclusion == "failure":
        diag_fetch = fetch_failed_run_diagnostics(github_repo, run_id, github_token)

    diagnosis = classify_root_cause(
        event_name=event_name,
        log_text=str(diag_fetch.get("log_excerpt") or ""),
        failed_steps=list(diag_fetch.get("failed_steps") or []),
        pipeline_state=pipeline_state,
        master_playbook=master_playbook,
        trending_cache_present=trending_present,
    )

    if event_name == "workflow_run" and run_conclusion == "failure":
        if diagnosis.get("hard_crash"):
            state["consecutive_hard_failures"] = int(state.get("consecutive_hard_failures") or 0) + 1
        elif diagnosis["category"] not in {"healthy"}:
            # Soft/config failure resets hard-crash streak only when it isn't a crash
            state["consecutive_hard_failures"] = int(state.get("consecutive_hard_failures") or 0)
    elif diagnosis["category"] == "healthy":
        state["consecutive_hard_failures"] = 0
        state["escalated"] = False

    if int(state.get("consecutive_hard_failures") or 0) >= MAX_CONSECUTIVE_HARD_FAILS:
        state["escalated"] = True

    can_edit, guard_reason = check_safeguards(state, run_id=run_id, now=ts)
    applied_diff: dict[str, Any] = {}
    action_note = guard_reason

    if not diagnosis.get("tunable"):
        action_note = f"non-tunable category `{diagnosis['category']}` (no speculative or code edit allowed)"
    elif not can_edit:
        action_note = guard_reason
    else:
        applied_diff, action_note = _apply_safe_tuning(
            category=diagnosis["category"],
            repo_root=repo_root,
            master_playbook_path=master_playbook_path,
            watchlist_path=watchlist_path,
            decisions_path=decisions_path,
        )
        if applied_diff:
            iso = ts.isoformat()
            state["last_auto_edit_utc"] = iso
            state["auto_edit_timestamps_utc"].append(iso)

    state["last_run_utc"] = ts.isoformat()
    if run_id:
        state["last_processed_run_id"] = str(run_id)
    event_rec = {
        "timestamp": ts.isoformat(),
        "event_name": event_name,
        "run_id": str(run_id),
        "category": diagnosis["category"],
        "severity": diagnosis["severity"],
        "evidence": diagnosis["evidence"],
        "applied_diff": applied_diff,
        "action_note": action_note,
    }
    state["events"] = [*list(state.get("events") or []), event_rec][-MAX_HISTORY_ENTRIES:]
    _save_json(state_path, state)

    summary_md = _format_step_summary(
        event_name=event_name,
        run_id=run_id,
        run_url=run_url,
        diagnosis=diagnosis,
        applied_diff=applied_diff,
        action_note=action_note,
        state=state,
        pipeline_state=pipeline_state,
        failed_steps=list(diag_fetch.get("failed_steps") or []),
    )
    print(summary_md)
    target_summary = (summary_file if summary_file is not None else os.getenv("GITHUB_STEP_SUMMARY", "")).strip()
    if target_summary:
        p = Path(target_summary)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(summary_md)

    return {
        "diagnosis": diagnosis,
        "applied_diff": applied_diff,
        "action_note": action_note,
        "state": state,
        "summary_md": summary_md,
        "failed_steps": list(diag_fetch.get("failed_steps") or []),
        "fetch_error": str(diag_fetch.get("fetch_error") or ""),
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run lightweight @lyrisongs self-optimizer.")
    parser.add_argument("--event", default=os.getenv("GITHUB_EVENT_NAME", "workflow_dispatch"))
    parser.add_argument("--run-id", default=os.getenv("WORKFLOW_RUN_ID", ""))
    parser.add_argument("--run-url", default=os.getenv("WORKFLOW_RUN_URL", ""))
    parser.add_argument("--conclusion", default=os.getenv("WORKFLOW_RUN_CONCLUSION", "failure"))
    args = parser.parse_args()
    run(
        repo_root=Path("."),
        event_name=args.event,
        run_id=args.run_id,
        run_url=args.run_url,
        run_conclusion=args.conclusion,
        github_repo=os.getenv("GITHUB_REPOSITORY", ""),
        github_token=os.getenv("GITHUB_TOKEN", ""),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
