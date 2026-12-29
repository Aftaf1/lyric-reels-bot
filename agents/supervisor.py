"""Meta-Supervisor Agent for @lyrisongs.

Acts like a human founder reviewing the entire multi-agent dashboard after each run:
  1. Inspects all agent outputs (`viral_scout`, `reference_synthesizer`, `planner`,
     `renderer`, `vision_critic`), `data/master_playbook.json`, `data/pipeline_state.json`,
     and recent score trends in `history.json`.
  2. Uses the strongest available Gemini model (`SUPERVISOR_GEMINI_MODEL` override,
     then `gemini-3.8-flash`, then `gemini-3.5-flash-lite`) to pinpoint the single
     biggest bottleneck and summarize next steps.
  3. Auto-reverts the previous autonomous change if the next run regressed.
  4. When the same bottleneck repeats (>= 2 consecutive runs), safely tunes ONLY
     non-locked parameters (`data/master_playbook.json` weights & render defaults,
     `data/watchlist.json` `niche_queries`, and `retry_limits` in
     `data/supervisor_decisions.json`).
  5. Hard safety guardrails:
       - Validates every autonomous edit with `py_compile` + invariant unit checks
         before accepting; rolls back immediately on any failure.
       - Logs every decision and reasoning to `data/supervisor_decisions.json`.
       - NEVER touches `.github/workflows/`, secrets, or the hard publish guard
         (`reference_videos_synthesized >= 1`, `score >= 9.3`,
         `indistinguishable_from_reference == true`).
  6. Prepends a crisp 5-line **Supervisor Executive Summary** to the very top of
     `$GITHUB_STEP_SUMMARY`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Optional

from agents.utils import (
    clamp,
    extract_json_object,
    load_json,
    make_gemini_client,
    save_json,
)

# Strongest available Gemini model first (gemini-2.5-flash returns 404 on v1 API).
STRONGEST_SUPERVISOR_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

ALLOWED_CONFIG_PATHS = {
    "data/master_playbook.json",
    "data/watchlist.json",
    "data/supervisor_decisions.json",
}

FORBIDDEN_PATH_PARTS = (
    ".github",
    ".env",
    "secret",
    "critic.py",
    "self_coder.py",
    "supervisor.py",
    "main.py",
    "pipeline_state.json",
)

LOCKED_PLAYBOOK_KEYS = {
    "target_score_threshold",
    "default_aspect_ratio_mode",
    "source_count",
    "finalized",
    "version",
}

LOCKED_WATCHLIST_KEYS = {
    "min_style_similarity",
    "min_engagement",
    "seen_urls",
    "max_clips_per_run",
}

PLAYBOOK_WEIGHT_BOUNDS: dict[str, tuple[float, float]] = {
    "framing": (0.7, 1.8),
    "lyrics": (0.7, 1.8),
    "motion_pacing": (0.6, 1.8),
    "typography": (0.6, 1.8),
    "active_word_highlight": (0.6, 1.8),
    "color_and_outro": (0.6, 1.8),
}

PLAYBOOK_RENDER_BOUNDS: dict[str, tuple[float, float]] = {
    "cross_dissolve_sec": (0.35, 1.0),
    "grain_strength": (0.02, 0.14),
    "vignette_strength": (0.18, 0.68),
    "glow_intensity": (0.04, 0.36),
    "light_leak_opacity": (0.0, 0.32),
    "ken_burns_zoom": (1.06, 1.25),
}

RETRY_LIMIT_BOUNDS: dict[str, tuple[int, int]] = {
    "max_critic_retries": (1, 4),
    "max_vision_retries": (1, 4),
}

MIN_REPEAT_FOR_TUNING = 2
MIN_RUNS_BETWEEN_EDITS = 3
BOOTCAMP_MIN_REPEAT_FOR_TUNING = 1
BOOTCAMP_MIN_RUNS_BETWEEN_EDITS = 0
MAX_DECISIONS_KEPT = 50
REGRESSION_TOLERANCE = 0.1


def runs_since_last_applied_edit(decisions: list[dict[str, Any]]) -> Optional[int]:
    """Return how many runs have elapsed since the last applied autonomous edit (1 = previous run)."""
    for offset, entry in enumerate(reversed(decisions or []), start=1):
        if isinstance(entry, dict) and entry.get("applied") is True:
            return offset
    return None


def is_forbidden_path(rel_path: str) -> bool:
    """Hard blocklist protecting workflows, secrets, hard guards, and supervisor itself."""
    raw = str(rel_path or "").replace("\\", "/").strip().lower()
    norm = re.sub(r"^(\./)+", "", raw)
    if not norm or norm.startswith("/") or ".." in norm.split("/"):
        return True
    if any(part in norm for part in FORBIDDEN_PATH_PARTS):
        return True
    return norm not in ALLOWED_CONFIG_PATHS


def supervisor_model_candidates() -> list[str]:
    override = os.getenv("SUPERVISOR_GEMINI_MODEL", "").strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return list(dict.fromkeys(m for m in [override, *STRONGEST_SUPERVISOR_MODELS, env_model] if m))


def get_retry_limits(
    decisions_path: Path = Path("data/supervisor_decisions.json"),
    default_critic: int = 2,
    default_vision: int = 2,
) -> tuple[int, int]:
    """Read bounded retry limits tuned by the supervisor (safe fallback to defaults)."""
    data = load_json(decisions_path, default={}) or {}
    limits = data.get("retry_limits") if isinstance(data.get("retry_limits"), dict) else {}
    c_raw = limits.get("max_critic_retries", default_critic)
    v_raw = limits.get("max_vision_retries", default_vision)
    try:
        c_val = int(round(clamp(float(c_raw), *RETRY_LIMIT_BOUNDS["max_critic_retries"])))
    except (TypeError, ValueError):
        c_val = default_critic
    try:
        v_val = int(round(clamp(float(v_raw), *RETRY_LIMIT_BOUNDS["max_vision_retries"])))
    except (TypeError, ValueError):
        v_val = default_vision
    return c_val, v_val


def _compute_score_trends(history: dict[str, Any], curr_vision_score: float, curr_plan_score: float) -> dict[str, Any]:
    reels = list(history.get("reels") or [])
    recent = reels[-10:]
    v_scores = [float(r["vision_score"]) for r in recent if r.get("vision_score") is not None]
    p_scores = [float(r["critic_score"]) for r in recent if r.get("critic_score") is not None]
    prev_v = v_scores[-1] if v_scores else None
    avg_v = round(sum(v_scores) / len(v_scores), 2) if v_scores else None
    avg_p = round(sum(p_scores) / len(p_scores), 2) if p_scores else None
    delta_v = round(curr_vision_score - prev_v, 2) if prev_v is not None else 0.0
    direction = "flat"
    if delta_v > 0.15:
        direction = "improving"
    elif delta_v < -0.15:
        direction = "regressing"
    return {
        "recent_count": len(recent),
        "prev_vision_score": prev_v,
        "curr_vision_score": round(curr_vision_score, 2),
        "vision_delta": delta_v,
        "avg_recent_vision_score": avg_v,
        "avg_recent_plan_score": avg_p,
        "curr_plan_score": round(curr_plan_score, 2),
        "trend_direction": direction,
        "recent_gate_statuses": [str(r.get("gate_status") or "") for r in recent[-5:]],
    }


def _agent_health_snapshot(
    *,
    run_mode: str,
    scout_summary: dict[str, Any],
    master_playbook: dict[str, Any],
    critic_result: dict[str, Any],
    render_result: dict[str, Any],
    vision_result: dict[str, Any],
    pipeline_state: dict[str, Any],
) -> dict[str, str]:
    refs = int(master_playbook.get("source_count") or 0)
    if run_mode != "daily":
        scout_stat = "skipped (non-daily)"
    elif scout_summary.get("error"):
        scout_stat = f"error ({str(scout_summary['error'])[:36]})"
    elif int(scout_summary.get("download_failed") or 0) > 0 and int(scout_summary.get("downloaded") or 0) == 0:
        scout_stat = "blocked (downloads failed)"
    elif int(scout_summary.get("discovered_count") or 0) == 0:
        scout_stat = "dry (0 discovered)"
    else:
        scout_stat = f"ok ({len(scout_summary.get('accepted') or [])} accepted)"

    ref_stat = f"ok ({refs} refs)" if refs >= 1 else "blocked (0 refs baseline)"

    plan_score = float(critic_result.get("score") or 0.0)
    plan_stat = f"ok ({plan_score:.1f})" if critic_result.get("approved") else f"weak ({plan_score:.1f})"

    video = (render_result or {}).get("video") or {}
    vis_src = str((render_result or {}).get("visual_source") or "unknown")
    streams_ok = bool(video.get("width") == 1080 and video.get("height") == 1920 and video.get("video_codec") == "h264")
    if not streams_ok:
        rend_stat = "failed (invalid mp4)"
    elif "procedural_fallback" in vis_src:
        rend_stat = "degraded (procedural art)"
    else:
        rend_stat = f"ok ({vis_src.split(':')[0]})"

    v_score = float(vision_result.get("score") or 0.0)
    parity = vision_result.get("indistinguishable_from_reference") is True
    if refs < 1:
        vc_stat = f"blocked ({v_score:.1f}, 0 refs)"
    elif vision_result.get("approved") and parity:
        vc_stat = f"passed ({v_score:.1f}, parity=true)"
    elif pipeline_state.get("finalized") and not parity:
        vc_stat = f"parity_fail ({v_score:.1f})"
    else:
        vc_stat = f"below_gate ({v_score:.1f}, parity={str(parity).lower()})"

    return {
        "viral_scout": scout_stat,
        "reference_synthesizer": ref_stat,
        "planner": plan_stat,
        "renderer": rend_stat,
        "vision_critic": vc_stat,
    }


def _detect_deterministic_bottleneck(
    *,
    run_mode: str,
    scout_summary: dict[str, Any],
    master_playbook: dict[str, Any],
    critic_result: dict[str, Any],
    render_result: dict[str, Any],
    vision_result: dict[str, Any],
) -> dict[str, str]:
    refs = int(master_playbook.get("source_count") or 0)
    if refs < 1:
        return {
            "agent": "reference_synthesizer",
            "category": "reference_sync_missing",
            "severity": "critical",
            "evidence": f"reference_videos_synthesized={refs} (baseline mode blocks finalization and publishing).",
            "recommended_human_action": "Add >=1 real .mp4 to assets/references/ or configure REF_DRIVE_FOLDER_URL.",
        }

    checks = vision_result.get("checks") or {}
    if checks.get("streams_valid", {}).get("passed") is False:
        return {
            "agent": "renderer",
            "category": "renderer_invalid_streams",
            "severity": "critical",
            "evidence": str(checks["streams_valid"].get("detail") or "Invalid MP4 stream."),
            "recommended_human_action": "Inspect Remotion render logs and FFmpeg codec output.",
        }

    if checks.get("full_9_16_no_letterbox", {}).get("passed") is False:
        return {
            "agent": "renderer",
            "category": "renderer_letterbox",
            "severity": "high",
            "evidence": str(checks["full_9_16_no_letterbox"].get("detail") or "Letterboxing detected."),
            "recommended_human_action": "Ensure aspect_ratio_mode stays full_9_16 with no black bars.",
        }

    if checks.get("no_duplicate_consecutive_lyrics", {}).get("passed") is False:
        return {
            "agent": "renderer",
            "category": "lyric_sync_defect",
            "severity": "high",
            "evidence": str(checks["no_duplicate_consecutive_lyrics"].get("detail") or "Duplicate/garbled lyrics."),
            "recommended_human_action": "Inspect output/lyrics_timestamps.json and Whisper language settings.",
        }

    if run_mode == "daily" and (
        scout_summary.get("error")
        or (int(scout_summary.get("download_failed") or 0) > 0 and int(scout_summary.get("downloaded") or 0) == 0)
        or (int(scout_summary.get("discovered_count") or 0) == 0 and scout_summary)
    ):
        return {
            "agent": "viral_scout",
            "category": "scout_blocked",
            "severity": "high",
            "evidence": (
                f"source={scout_summary.get('discovery_source')}, "
                f"discovered={scout_summary.get('discovered_count', 0)}, "
                f"download_failed={scout_summary.get('download_failed', 0)}, "
                f"error={scout_summary.get('error', '')}"
            ),
            "recommended_human_action": "Check APIFY_TOKEN/SCRAPFLY_KEY or refine niche_queries in data/watchlist.json.",
        }

    if not critic_result.get("approved"):
        return {
            "agent": "planner",
            "category": "planner_low_score",
            "severity": "high",
            "evidence": f"Pre-render plan score={critic_result.get('score')}/10 (< 8.5).",
            "recommended_human_action": "Review metaphor_plan and hook_plan quality in output/plan.json.",
        }

    if not vision_result.get("approved"):
        dims = vision_result.get("dimension_scores") or {}
        if dims:
            worst_k, worst_v = min(dims.items(), key=lambda kv: float(kv[1]))
            return {
                "agent": "vision_critic",
                "category": f"vision_{worst_k}",
                "severity": "high",
                "evidence": (
                    f"Lowest dimension {worst_k}={worst_v}/10 "
                    f"(score={vision_result.get('score')}/10, parity={vision_result.get('indistinguishable_from_reference')})."
                ),
                "recommended_human_action": f"Improve {worst_k} via assets/clips or review comparison_sheet.jpg.",
            }
        return {
            "agent": "vision_critic",
            "category": "vision_below_threshold",
            "severity": "high",
            "evidence": f"score={vision_result.get('score')}/10, parity={vision_result.get('indistinguishable_from_reference')}.",
            "recommended_human_action": "Inspect output/comparison_sheet.jpg against reference keyframes.",
        }

    return {
        "agent": "none",
        "category": "none_healthy",
        "severity": "low",
        "evidence": f"All gates passed ({vision_result.get('score')}/10, refs={refs}, parity=true).",
        "recommended_human_action": "Keep monitoring daily runs and adding top references.",
    }


def _sanitize_proposed_adjustments(raw: Any, bottleneck_category: str) -> dict[str, Any]:
    """Strictly allowlist ONLY non-locked parameters; drop anything forbidden or out of bounds."""
    if not isinstance(raw, dict):
        return {}

    clean: dict[str, Any] = {}

    # 1. Master playbook weights
    raw_weights = raw.get("playbook_weights")
    if isinstance(raw_weights, dict):
        clean_w: dict[str, float] = {}
        for k, v in raw_weights.items():
            if k in PLAYBOOK_WEIGHT_BOUNDS and k not in LOCKED_PLAYBOOK_KEYS:
                try:
                    low, high = PLAYBOOK_WEIGHT_BOUNDS[k]
                    clean_w[k] = round(clamp(float(v), low, high), 2)
                except (TypeError, ValueError):
                    continue
        if clean_w:
            clean["playbook_weights"] = clean_w

    # 2. Master playbook recommended_render_defaults (never aspect_ratio_mode)
    raw_rd = raw.get("recommended_render_defaults")
    if isinstance(raw_rd, dict):
        clean_rd: dict[str, float] = {}
        for k, v in raw_rd.items():
            if k in PLAYBOOK_RENDER_BOUNDS and k not in LOCKED_PLAYBOOK_KEYS:
                try:
                    low, high = PLAYBOOK_RENDER_BOUNDS[k]
                    clean_rd[k] = round(clamp(float(v), low, high), 3)
                except (TypeError, ValueError):
                    continue
        if clean_rd:
            clean["recommended_render_defaults"] = clean_rd

    # 3. Scout query terms (never min_style_similarity / min_engagement / seen_urls)
    raw_q = raw.get("scout_niche_queries")
    if isinstance(raw_q, list) and bottleneck_category in {"scout_blocked", "reference_sync_missing"}:
        cleaned_q: list[str] = []
        for item in raw_q:
            q = re.sub(r"\s+", " ", str(item or "")).strip()
            if 3 <= len(q) <= 60 and "http" not in q.lower() and not any(ord(c) < 32 for c in q):
                if q not in cleaned_q:
                    cleaned_q.append(q)
        if 2 <= len(cleaned_q) <= 6:
            clean["scout_niche_queries"] = cleaned_q

    # 4. Retry limits
    raw_rl = raw.get("retry_limits")
    if isinstance(raw_rl, dict):
        clean_rl: dict[str, int] = {}
        for k, v in raw_rl.items():
            if k in RETRY_LIMIT_BOUNDS:
                try:
                    low, high = RETRY_LIMIT_BOUNDS[k]
                    clean_rl[k] = int(round(clamp(float(v), low, high)))
                except (TypeError, ValueError):
                    continue
        if clean_rl:
            clean["retry_limits"] = clean_rl

    return clean


def _default_tuning_for_repeated_bottleneck(
    category: str,
    master_playbook: dict[str, Any],
    watchlist: dict[str, Any],
    decisions_data: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic conservative fallback tuning when a bottleneck repeats without Gemini."""
    cur_weights = dict(master_playbook.get("supervisor_weights") or {})
    cur_rd = dict(master_playbook.get("recommended_render_defaults") or {})
    cur_rl = dict(decisions_data.get("retry_limits") or {"max_critic_retries": 2, "max_vision_retries": 2})

    if category == "scout_blocked":
        base_q = list(watchlist.get("niche_queries") or [])
        extras = ["hindi slow reverb lyrics reel", "lofi hindi song lyrics status"]
        merged = list(dict.fromkeys([*base_q, *extras]))[:5]
        if merged != base_q:
            return {"scout_niche_queries": merged}
    elif category == "planner_low_score":
        nxt = min(4, int(cur_rl.get("max_critic_retries") or 2) + 1)
        if nxt != cur_rl.get("max_critic_retries"):
            return {"retry_limits": {"max_critic_retries": nxt}}
    elif category in {"vision_motion_pacing_energy", "renderer_static"}:
        w = round(clamp(float(cur_weights.get("motion_pacing") or 1.0) + 0.1, 0.6, 1.8), 2)
        z = round(clamp(float(cur_rd.get("ken_burns_zoom") or 1.13) + 0.03, 1.06, 1.25), 3)
        return {"playbook_weights": {"motion_pacing": w}, "recommended_render_defaults": {"ken_burns_zoom": z}}
    elif category in {
        "vision_typography_hierarchy_legibility",
        "vision_mixed_font_typography_and_depth",
        "vision_editorial_collage_layering",
        "vision_active_word_highlight_timing",
    }:
        w_key = "typography" if "typography" in category else "active_word_highlight"
        w = round(clamp(float(cur_weights.get(w_key) or 1.0) + 0.1, 0.6, 1.8), 2)
        g = round(clamp(float(cur_rd.get("glow_intensity") or 0.16) + 0.03, 0.04, 0.36), 3)
        return {"playbook_weights": {w_key: w}, "recommended_render_defaults": {"glow_intensity": g}}
    elif category.startswith("vision_"):
        nxt = min(4, int(cur_rl.get("max_vision_retries") or 2) + 1)
        if nxt != cur_rl.get("max_vision_retries"):
            return {"retry_limits": {"max_vision_retries": nxt}}
    return {}


def _validate_repository_safety(
    repo_root: Path,
    master_playbook_path: Path,
    watchlist_path: Path,
    decisions_path: Path,
    expected_locked: dict[str, Any],
    unit_test_fn: Optional[Callable[[], tuple[bool, str]]] = None,
) -> tuple[bool, str]:
    """Run py_compile + locked-guard invariants (+ optional unit test hook) before accepting edits."""
    py_targets = [repo_root / "main.py", *sorted((repo_root / "agents").glob("*.py"))]
    py_existing = [str(p) for p in py_targets if p.exists()]
    if py_existing:
        res = subprocess.run(
            [sys.executable, "-m", "py_compile", *py_existing],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if res.returncode != 0:
            return False, f"py_compile failed: {(res.stderr or res.stdout)[-500:]}"

    # Verify locked keys were NOT modified
    pb = load_json(master_playbook_path, default={}) or {}
    if float(pb.get("target_score_threshold") or 0.0) != float(expected_locked["target_score_threshold"]):
        return False, "LOCKED_KEY_VIOLATION: master_playbook.target_score_threshold changed"
    if str(pb.get("default_aspect_ratio_mode") or "") != str(expected_locked["default_aspect_ratio_mode"]):
        return False, "LOCKED_KEY_VIOLATION: master_playbook.default_aspect_ratio_mode changed"
    if int(pb.get("source_count") or 0) != int(expected_locked["source_count"]):
        return False, "LOCKED_KEY_VIOLATION: master_playbook.source_count changed"

    wl = load_json(watchlist_path, default={}) or {}
    if float(wl.get("min_style_similarity") or 0.0) != float(expected_locked["min_style_similarity"]):
        return False, "LOCKED_KEY_VIOLATION: watchlist.min_style_similarity changed"
    if wl.get("min_engagement") != expected_locked["min_engagement"]:
        return False, "LOCKED_KEY_VIOLATION: watchlist.min_engagement changed"
    if wl.get("seen_urls") != expected_locked["seen_urls"]:
        return False, "LOCKED_KEY_VIOLATION: watchlist.seen_urls changed"

    dec = load_json(decisions_path, default={}) or {}
    rl = dec.get("retry_limits") or {}
    for k, (low, high) in RETRY_LIMIT_BOUNDS.items():
        val = rl.get(k)
        if not isinstance(val, int) or not (low <= val <= high):
            return False, f"INVALID_RETRY_LIMIT: {k}={val}"

    # Hard verify publish guard strings & ALL locked quality thresholds remain intact in critic.py & main.py
    critic_file = repo_root / "agents" / "critic.py"
    main_file = repo_root / "main.py"
    if critic_file.exists():
        ctxt = critic_file.read_text(encoding="utf-8")
        for token in (
            "ref_videos_synthesized < 1",
            "indistinguishable_from_reference",
            "PLAN_MIN_SCORE = 8.5",
            "VISION_TARGET_SCORE = 9.3",
            "STYLE_PARITY_MIN_SCORE = 9.2",
            "VIRAL_PARITY_MIN_SCORE = 9.0",
        ):
            if token not in ctxt:
                return False, f"HARD_GUARD_MISSING: agents/critic.py guard tampered ({token})"
    if main_file.exists():
        mtxt = main_file.read_text(encoding="utf-8")
        for token in (
            "PLAN_MIN_SCORE = 8.5",
            "VISION_TARGET_SCORE = 9.3",
            "STYLE_PARITY_MIN_SCORE = 9.2",
            "VIRAL_PARITY_MIN_SCORE = 9.0",
            "ref_videos_synthesized >= 1",
        ):
            if token not in mtxt:
                return False, f"HARD_GUARD_MISSING: main.py publish guard tampered ({token})"

    if unit_test_fn is not None:
        ok, msg = unit_test_fn()
        if not ok:
            return False, f"unit_tests failed: {msg}"

    return True, "py_compile + locked-guard invariants passed"


def _apply_adjustments_with_snapshots(
    adjustments: dict[str, Any],
    master_playbook_path: Path,
    watchlist_path: Path,
    decisions_path: Path,
    decisions_data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply allowlisted tuning adjustments and return (before_snapshot, applied_diff)."""
    before_snap: dict[str, Any] = {}
    applied_diff: dict[str, Any] = {}

    pb = load_json(master_playbook_path, default={}) or {}
    pb_orig = json.loads(json.dumps(pb))
    pb_changed = False

    if "playbook_weights" in adjustments:
        cur_w = dict(pb.get("supervisor_weights") or {})
        nxt_w = {**cur_w, **adjustments["playbook_weights"]}
        if nxt_w != cur_w:
            pb["supervisor_weights"] = nxt_w
            applied_diff["playbook_weights"] = adjustments["playbook_weights"]
            pb_changed = True

    if "recommended_render_defaults" in adjustments:
        cur_rd = dict(pb.get("recommended_render_defaults") or {})
        nxt_rd = {**cur_rd, **adjustments["recommended_render_defaults"]}
        if nxt_rd != cur_rd:
            pb["recommended_render_defaults"] = nxt_rd
            applied_diff["recommended_render_defaults"] = adjustments["recommended_render_defaults"]
            pb_changed = True

    if pb_changed:
        before_snap["master_playbook"] = pb_orig
        save_json(master_playbook_path, pb)

    if "scout_niche_queries" in adjustments:
        wl = load_json(watchlist_path, default={}) or {}
        wl_orig = json.loads(json.dumps(wl))
        if list(wl.get("niche_queries") or []) != adjustments["scout_niche_queries"]:
            before_snap["watchlist"] = wl_orig
            wl["niche_queries"] = adjustments["scout_niche_queries"]
            save_json(watchlist_path, wl)
            applied_diff["scout_niche_queries"] = adjustments["scout_niche_queries"]

    if "retry_limits" in adjustments:
        cur_rl = dict(decisions_data.get("retry_limits") or {"max_critic_retries": 2, "max_vision_retries": 2})
        nxt_rl = {**cur_rl, **adjustments["retry_limits"]}
        if nxt_rl != cur_rl:
            before_snap["retry_limits"] = cur_rl
            decisions_data["retry_limits"] = nxt_rl
            applied_diff["retry_limits"] = adjustments["retry_limits"]
            save_json(decisions_path, decisions_data)

    return before_snap, applied_diff


def _restore_snapshots(
    before_snap: dict[str, Any],
    master_playbook_path: Path,
    watchlist_path: Path,
    decisions_path: Path,
    decisions_data: dict[str, Any],
) -> list[str]:
    restored: list[str] = []
    if "master_playbook" in before_snap:
        save_json(master_playbook_path, before_snap["master_playbook"])
        restored.append("data/master_playbook.json")
    if "watchlist" in before_snap:
        save_json(watchlist_path, before_snap["watchlist"])
        restored.append("data/watchlist.json")
    if "retry_limits" in before_snap:
        decisions_data["retry_limits"] = before_snap["retry_limits"]
        save_json(decisions_path, decisions_data)
        restored.append("data/supervisor_decisions.json:retry_limits")
    return restored


def _check_and_revert_regression(
    *,
    decisions_data: dict[str, Any],
    curr_vision_score: float,
    curr_hard_failures_count: int,
    master_playbook_path: Path,
    watchlist_path: Path,
    decisions_path: Path,
) -> Optional[str]:
    """Auto-revert the previous un-evaluated autonomous adjustment if this run regressed."""
    decisions = list(decisions_data.get("decisions") or [])
    prev = next(
        (d for d in reversed(decisions) if d.get("applied") and not d.get("reverted") and not d.get("evaluated")),
        None,
    )
    if not prev:
        return None

    prev_score = float(prev.get("vision_score_at_decision") or 0.0)
    prev_hf = int(prev.get("hard_failures_at_decision") or 0)
    regressed = (curr_vision_score < prev_score - REGRESSION_TOLERANCE) or (curr_hard_failures_count > prev_hf and prev_hf == 0)

    prev["evaluated"] = True
    prev["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
    prev["next_run_vision_score"] = round(curr_vision_score, 2)

    if regressed and prev.get("before_snapshot"):
        restored = _restore_snapshots(
            prev["before_snapshot"],
            master_playbook_path,
            watchlist_path,
            decisions_path,
            decisions_data,
        )
        prev["reverted"] = True
        prev["outcome"] = "reverted_regression"
        prev["revert_reason"] = (
            f"Regressed from {prev_score:.1f} -> {curr_vision_score:.1f} "
            f"(hard_failures {prev_hf} -> {curr_hard_failures_count}); restored {restored}."
        )
        decisions_data["decisions"] = decisions
        print(f"[supervisor] AUTO-REVERT: {prev['revert_reason']}")
        return prev["revert_reason"]

    prev["outcome"] = "kept"
    decisions_data["decisions"] = decisions
    return f"kept prev decision ({prev_score:.1f} -> {curr_vision_score:.1f})"


def _consult_strongest_gemini(
    gemini_api_key: str,
    dashboard_payload: dict[str, Any],
) -> tuple[Optional[dict[str, Any]], str]:
    if not gemini_api_key:
        return None, "deterministic_fallback"
    prompt = (
        "You are the Meta-Supervisor Founder Agent for @lyrisongs.\n"
        "Inspect ALL 5 agent statuses, data/master_playbook.json, data/pipeline_state.json, recent score trends, "
        "and previous supervisor decisions.\n"
        "RULES:\n"
        "- Identify the SINGLE BIGGEST bottleneck across viral_scout, reference_synthesizer, planner, renderer, vision_critic.\n"
        "- Propose parameter tweaks when `consecutive_bottleneck_count >= min_repeat_for_tuning` AND `cooldown_active` is false "
        "(in `bootcamp` mode: allowed after 1 bottleneck failure with no multi-run cooldown to climb faster; "
        "in `daily`/`manual` modes: require `>= 2` consecutive failures and at most 1 edit every 3 runs).\n"
        "- NEVER propose editing .github/workflows/, secrets, target_score_threshold, default_aspect_ratio_mode, "
        "finalized, min_style_similarity, min_engagement, seen_urls, or any .py/.tsx code.\n"
        "- Only non-locked keys allowed in `proposed_adjustments`: "
        "`playbook_weights` (framing, lyrics, motion_pacing, typography, active_word_highlight, color_and_outro in 0.6..1.8), "
        "`recommended_render_defaults` (cross_dissolve_sec, grain_strength, vignette_strength, glow_intensity, light_leak_opacity, ken_burns_zoom), "
        "`scout_niche_queries` (2..6 clean search strings), "
        "`retry_limits` (max_critic_retries, max_vision_retries in 1..4).\n\n"
        f"DASHBOARD SNAPSHOT:\n{json.dumps(dashboard_payload, ensure_ascii=False)}\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "biggest_bottleneck": {"agent": "...", "category": "...", "severity": "critical|high|medium|low", "evidence": "...", "recommended_human_action": "..."},\n'
        '  "reasoning": "1-2 crisp founder-level sentences explaining root cause",\n'
        '  "proposed_adjustments": {},\n'
        '  "executive_summary_5lines": ["line1", "line2", "line3", "line4", "line5"]\n'
        "}"
    )
    try:
        client = make_gemini_client(gemini_api_key)
        for model in supervisor_model_candidates():
            try:
                resp = client.models.generate_content(model=model, contents=prompt)
                parsed = extract_json_object(getattr(resp, "text", "") or "")
                return parsed, f"gemini_supervisor:{model}"
            except Exception as exc:  # noqa: BLE001
                print(f"[supervisor] Model '{model}' failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"[supervisor] Gemini consultation skipped ({exc}); using deterministic diagnostics.")
    return None, "deterministic_fallback"


def _build_5_line_summary(
    *,
    gate_status: str,
    trends: dict[str, Any],
    agent_health: dict[str, str],
    bottleneck: dict[str, str],
    repeat_count: int,
    refs: int,
    applied_diff: dict[str, Any],
    revert_note: Optional[str],
    validation_note: str,
    model_used: str,
    gemini_lines: Optional[list[str]] = None,
) -> list[str]:
    """Guarantee a crisp, founder-ready 5-line Executive Summary."""
    if gemini_lines and len([x for x in gemini_lines if str(x).strip()]) == 5:
        cleaned = [str(x).replace("\n", " ").strip() for x in gemini_lines]
        return cleaned

    delta = trends.get("vision_delta", 0.0)
    sign = "+" if delta >= 0 else ""
    line1 = (
        f"- **1. Health:** `{gate_status}` | Vision `{trends['curr_vision_score']:.1f}/10` "
        f"(trend `{sign}{delta:.1f}`, {trends['trend_direction']}), Plan `{trends['curr_plan_score']:.1f}/10`, Refs `{refs}`"
    )
    line2 = (
        f"- **2. Agents:** scout=`{agent_health['viral_scout']}`, refs=`{agent_health['reference_synthesizer']}`, "
        f"planner=`{agent_health['planner']}`, renderer=`{agent_health['renderer']}`, critic=`{agent_health['vision_critic']}`"
    )
    line3 = (
        f"- **3. Bottleneck:** `[{bottleneck['agent']}]` `{bottleneck['category']}` "
        f"(streak `{repeat_count}`, {bottleneck['severity']}) — {bottleneck['evidence'][:120]}"
    )
    if applied_diff:
        action_txt = f"Auto-tuned `{json.dumps(applied_diff, ensure_ascii=False)[:110]}` ({validation_note})"
    elif revert_note and "Regressed" in revert_note:
        action_txt = f"Auto-reverted previous tweak ({revert_note[:100]})"
    else:
        action_txt = f"Diagnosed only (no auto-edit; {validation_note}; model=`{model_used}`)"
    line4 = f"- **4. Action:** {action_txt}"
    line5 = f"- **5. Next Step:** {bottleneck['recommended_human_action'][:140]}"
    return [line1, line2, line3, line4, line5]


def prepend_executive_summary(lines: list[str], summary_file: Optional[str] = None) -> None:
    """Prepend the 5-line Supervisor Executive Summary at the very top of $GITHUB_STEP_SUMMARY."""
    target = (summary_file if summary_file is not None else os.getenv("GITHUB_STEP_SUMMARY", "")).strip()
    if not target:
        return
    p = Path(target)
    existing = p.read_text(encoding="utf-8") if p.exists() else ""
    block = "## Supervisor Executive Summary\n\n" + "\n".join(lines[:5]) + "\n\n---\n\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(block + existing, encoding="utf-8", newline="\n")


def run(
    *,
    repo_root: Optional[Path] = None,
    master_playbook_path: Path = Path("data/master_playbook.json"),
    pipeline_state_path: Path = Path("data/pipeline_state.json"),
    watchlist_path: Path = Path("data/watchlist.json"),
    history_path: Path = Path("history.json"),
    decisions_path: Path = Path("data/supervisor_decisions.json"),
    run_mode: str = "manual",
    gate_status: str = "NEEDS_REVIEW",
    scout_summary: Optional[dict[str, Any]] = None,
    synth_result: Optional[dict[str, Any]] = None,
    critic_result: Optional[dict[str, Any]] = None,
    render_result: Optional[dict[str, Any]] = None,
    vision_result: Optional[dict[str, Any]] = None,
    vision_history: Optional[list[dict[str, Any]]] = None,
    self_code_log: Optional[list[str]] = None,
    gemini_api_key: str = "",
    write_step_summary: bool = True,
    unit_test_fn: Optional[Callable[[], tuple[bool, str]]] = None,
) -> dict[str, Any]:
    """Run post-run Meta-Supervisor review, optional safe auto-tuning, regression revert, and summary prepend."""
    root = repo_root or Path(__file__).resolve().parent.parent
    master_playbook = load_json(master_playbook_path, default={}) or {}
    pipeline_state = load_json(pipeline_state_path, default={}) or {}
    watchlist = load_json(watchlist_path, default={}) or {}
    history = load_json(history_path, default={"version": 1, "reels": []}) or {"version": 1, "reels": []}
    decisions_data = load_json(
        decisions_path,
        default={
            "version": 1,
            "retry_limits": {"max_critic_retries": 2, "max_vision_retries": 2},
            "last_bottleneck_category": None,
            "consecutive_bottleneck_count": 0,
            "decisions": [],
        },
    ) or {}
    decisions_data.setdefault("version", 1)
    decisions_data.setdefault("retry_limits", {"max_critic_retries": 2, "max_vision_retries": 2})
    decisions_data.setdefault("decisions", [])

    scout = scout_summary or {}
    plan_crit = critic_result or {}
    rend = render_result or {}
    vis = vision_result or {}
    curr_v_score = float(vis.get("score") or 0.0)
    curr_p_score = float(plan_crit.get("score") or 0.0)
    curr_hf_count = len(vis.get("hard_failures") or [])

    # 1. Check previous autonomous edit for regression & auto-revert if needed
    revert_note = _check_and_revert_regression(
        decisions_data=decisions_data,
        curr_vision_score=curr_v_score,
        curr_hard_failures_count=curr_hf_count,
        master_playbook_path=master_playbook_path,
        watchlist_path=watchlist_path,
        decisions_path=decisions_path,
    )
    if revert_note and "Regressed" in revert_note:
        master_playbook = load_json(master_playbook_path, default=master_playbook) or master_playbook
        watchlist = load_json(watchlist_path, default=watchlist) or watchlist

    # 2. Compute dashboard snapshot & deterministic baseline diagnosis
    trends = _compute_score_trends(history, curr_v_score, curr_p_score)
    agent_health = _agent_health_snapshot(
        run_mode=run_mode,
        scout_summary=scout,
        master_playbook=master_playbook,
        critic_result=plan_crit,
        render_result=rend,
        vision_result=vis,
        pipeline_state=pipeline_state,
    )
    bottleneck = _detect_deterministic_bottleneck(
        run_mode=run_mode,
        scout_summary=scout,
        master_playbook=master_playbook,
        critic_result=plan_crit,
        render_result=rend,
        vision_result=vis,
    )

    is_bootcamp = run_mode == "bootcamp"
    min_repeat = BOOTCAMP_MIN_REPEAT_FOR_TUNING if is_bootcamp else MIN_REPEAT_FOR_TUNING
    min_runs_between = BOOTCAMP_MIN_RUNS_BETWEEN_EDITS if is_bootcamp else MIN_RUNS_BETWEEN_EDITS

    prev_cat = decisions_data.get("last_bottleneck_category")
    prev_streak = int(decisions_data.get("consecutive_bottleneck_count") or 0)
    repeat_count = (prev_streak + 1) if prev_cat == bottleneck["category"] else 1
    runs_since_edit = runs_since_last_applied_edit(list(decisions_data.get("decisions") or []))
    cooldown_active = (
        min_runs_between > 0
        and runs_since_edit is not None
        and runs_since_edit < min_runs_between
    )

    # 3. Consult strongest available Gemini model
    dashboard_payload = {
        "run_mode": run_mode,
        "gate_status": gate_status,
        "agent_health": agent_health,
        "deterministic_bottleneck": bottleneck,
        "consecutive_bottleneck_count": repeat_count,
        "min_repeat_for_tuning": min_repeat,
        "runs_since_last_edit": runs_since_edit,
        "min_runs_between_edits": min_runs_between,
        "cooldown_active": cooldown_active,
        "score_trends": trends,
        "pipeline_state": pipeline_state,
        "master_playbook": {
            "source_count": master_playbook.get("source_count", 0),
            "target_score_threshold": master_playbook.get("target_score_threshold"),
            "supervisor_weights": master_playbook.get("supervisor_weights", {}),
            "recommended_render_defaults": master_playbook.get("recommended_render_defaults", {}),
        },
        "scout_summary": {
            "discovery_source": scout.get("discovery_source"),
            "discovered_count": scout.get("discovered_count", 0),
            "downloaded": scout.get("downloaded", 0),
            "download_failed": scout.get("download_failed", 0),
            "accepted_count": len(scout.get("accepted") or []),
            "discarded_count": len(scout.get("discarded") or []),
            "error": scout.get("error"),
        },
        "vision_report": {
            "score": vis.get("score"),
            "approved": vis.get("approved"),
            "indistinguishable_from_reference": vis.get("indistinguishable_from_reference"),
            "dimension_scores": vis.get("dimension_scores"),
            "hard_failures": vis.get("hard_failures"),
            "penalties": vis.get("penalties"),
            "summary": vis.get("summary"),
            "retry_attempts": len(vision_history or []),
        },
        "self_code_log": (self_code_log or [])[-6:],
        "recent_decisions": [
            {k: d.get(k) for k in ("timestamp", "bottleneck_category", "applied", "outcome", "applied_diff")}
            for d in (decisions_data.get("decisions") or [])[-3:]
        ],
    }
    llm_data, model_used = _consult_strongest_gemini(gemini_api_key, dashboard_payload)
    reasoning = bottleneck["evidence"]
    raw_adjustments: Any = {}
    gemini_summary_lines: Optional[list[str]] = None

    if llm_data:
        llm_bn = llm_data.get("biggest_bottleneck")
        if isinstance(llm_bn, dict) and str(llm_bn.get("category") or "").strip():
            # Never hide a critical baseline (0 real refs) block behind a cosmetic recommendation
            if bottleneck["category"] != "reference_sync_missing":
                bottleneck = {
                    "agent": str(llm_bn.get("agent") or bottleneck["agent"]).strip(),
                    "category": str(llm_bn.get("category") or bottleneck["category"]).strip(),
                    "severity": str(llm_bn.get("severity") or bottleneck["severity"]).strip(),
                    "evidence": str(llm_bn.get("evidence") or bottleneck["evidence"]).strip(),
                    "recommended_human_action": str(llm_bn.get("recommended_human_action") or bottleneck["recommended_human_action"]).strip(),
                }
                repeat_count = (prev_streak + 1) if prev_cat == bottleneck["category"] else 1
        reasoning = str(llm_data.get("reasoning") or reasoning).strip()
        raw_adjustments = llm_data.get("proposed_adjustments") or {}
        if isinstance(llm_data.get("executive_summary_5lines"), list):
            gemini_summary_lines = [str(x) for x in llm_data["executive_summary_5lines"]]

    # 4. Safe autonomous tuning:
    #    - bootcamp mode: allow after 1 bottleneck failure with no multi-run cooldown to climb faster
    #    - daily/manual modes: require >= 2 repeats and >= 3 runs since last edit
    #    Always skip when previous edit just reverted and always enforce locked guards.
    applied = False
    applied_diff: dict[str, Any] = {}
    before_snap: dict[str, Any] = {}
    validation_status = "skipped_no_edit"
    validation_note = "hard guards locked"

    just_reverted = bool(revert_note and "Regressed" in revert_note)
    if (
        repeat_count >= min_repeat
        and not cooldown_active
        and not just_reverted
        and bottleneck["category"] != "none_healthy"
    ):
        proposed = _sanitize_proposed_adjustments(raw_adjustments, bottleneck["category"])
        if not proposed and not llm_data:
            proposed = _sanitize_proposed_adjustments(
                _default_tuning_for_repeated_bottleneck(bottleneck["category"], master_playbook, watchlist, decisions_data),
                bottleneck["category"],
            )
        if proposed:
            expected_locked = {
                "target_score_threshold": master_playbook.get("target_score_threshold", 9.3),
                "default_aspect_ratio_mode": master_playbook.get("default_aspect_ratio_mode", "full_9_16"),
                "source_count": int(master_playbook.get("source_count") or 0),
                "min_style_similarity": watchlist.get("min_style_similarity", 8.8),
                "min_engagement": watchlist.get("min_engagement"),
                "seen_urls": watchlist.get("seen_urls"),
            }
            before_snap, applied_diff = _apply_adjustments_with_snapshots(
                proposed,
                master_playbook_path,
                watchlist_path,
                decisions_path,
                decisions_data,
            )
            if applied_diff:
                ok, v_detail = _validate_repository_safety(
                    root,
                    master_playbook_path,
                    watchlist_path,
                    decisions_path,
                    expected_locked,
                    unit_test_fn=unit_test_fn,
                )
                if ok:
                    applied = True
                    validation_status = "passed"
                    validation_note = v_detail
                    print(f"[supervisor] Applied & validated autonomous tuning: {applied_diff}")
                else:
                    _restore_snapshots(before_snap, master_playbook_path, watchlist_path, decisions_path, decisions_data)
                    before_snap = {}
                    applied_diff = {}
                    validation_status = "rolled_back"
                    validation_note = f"validation failed & rolled back: {v_detail}"
                    print(f"[supervisor] Validation FAILED — rolled back: {v_detail}")
        else:
            validation_note = f"streak={repeat_count}, no safe non-locked edit applicable"
    elif just_reverted:
        validation_status = "reverted_previous"
        validation_note = "reverted prior regression"
    elif repeat_count >= min_repeat and cooldown_active:
        validation_status = "skipped_cooldown"
        validation_note = f"cooldown active ({runs_since_edit}/{min_runs_between} runs since last edit)"

    refs = int(master_playbook.get("source_count") or 0)
    exec_lines = _build_5_line_summary(
        gate_status=gate_status,
        trends=trends,
        agent_health=agent_health,
        bottleneck=bottleneck,
        repeat_count=repeat_count,
        refs=refs,
        applied_diff=applied_diff,
        revert_note=revert_note,
        validation_note=validation_note,
        model_used=model_used,
        gemini_lines=gemini_summary_lines,
    )

    decision_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_mode": run_mode,
        "model_used": model_used,
        "gate_status": gate_status,
        "agent_health": agent_health,
        "score_trends": trends,
        "bottleneck_agent": bottleneck["agent"],
        "bottleneck_category": bottleneck["category"],
        "bottleneck_severity": bottleneck["severity"],
        "consecutive_bottleneck_count": repeat_count,
        "runs_since_last_edit": runs_since_edit,
        "cooldown_active": cooldown_active,
        "reasoning": reasoning,
        "recommended_human_action": bottleneck["recommended_human_action"],
        "applied": applied,
        "applied_diff": applied_diff,
        "before_snapshot": before_snap if applied else {},
        "validation_status": validation_status,
        "validation_note": validation_note,
        "vision_score_at_decision": round(curr_v_score, 2),
        "hard_failures_at_decision": curr_hf_count,
        "evaluated": False if applied else True,
        "reverted": False,
        "outcome": "pending_next_run" if applied else ("reverted_previous" if just_reverted else "observe"),
        "executive_summary_5lines": exec_lines,
    }

    decisions_data["last_bottleneck_category"] = bottleneck["category"]
    decisions_data["consecutive_bottleneck_count"] = repeat_count
    decisions_data["last_run_utc"] = decision_entry["timestamp"]
    decisions_data["decisions"] = [*list(decisions_data.get("decisions") or []), decision_entry][-MAX_DECISIONS_KEPT:]
    save_json(decisions_path, decisions_data)

    print("\n=== Supervisor Executive Summary ===")
    for ln in exec_lines:
        print(ln)

    if write_step_summary:
        prepend_executive_summary(exec_lines)

    return {
        "model_used": model_used,
        "agent_health": agent_health,
        "bottleneck": bottleneck,
        "consecutive_bottleneck_count": repeat_count,
        "runs_since_last_edit": runs_since_edit,
        "cooldown_active": cooldown_active,
        "score_trends": trends,
        "applied": applied,
        "applied_diff": applied_diff,
        "validation_status": validation_status,
        "revert_note": revert_note,
        "executive_summary_5lines": exec_lines,
        "decisions_path": str(decisions_path),
    }
