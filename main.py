"""Self-coding, multi-reference @lyrisongs lyric Reels orchestrator.

Pipeline:
    reference_synthesizer (assets/references/ + optional REF_DRIVE_FOLDER_URL -> data/master_playbook.json)
      -> viral_analyzer (optional URL/video breakdown into references/analyzed/)
      -> trend_scout (strict real audio; zero synthetic fallback)
      -> metaphor_analyst
      -> hook_specialist (writes output/caption.txt, UTF-8)
      -> creative_director (blends master_playbook + render_config + history)
      -> critic (pre-render plan score; up to 2 retry rounds if < 8.5)
      -> renderer.master_audio + lyric_sync (Faster-Whisper word-level sync)
      -> Render + Vision Critic + Blind Parity + Auto-Tune / Self-Coder retry loop (overall >= 9.3, style >= 9.2, viral >= 9.0)
      -> comparison_sheet.jpg + data/pipeline_state.json + $GITHUB_STEP_SUMMARY
      -> Hard Instagram Publish Gate (strictly blocked unless reference_videos_synthesized >= 1,
         pipeline_state.finalized=true, DRY_RUN=false, IG creds set, pre-render approved >= 8.5, AND
         Vision Critic approved overall >= 9.3, style >= 9.2, viral >= 9.0, indistinguishable_from_reference=true, zero hard failures)
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import shutil
import time
from typing import Any

from dotenv import load_dotenv
import requests

from agents import (
    creative_director,
    critic,
    hook_specialist,
    lyric_sync,
    metaphor_analyst,
    reference_synthesizer,
    renderer,
    self_coder,
    supervisor,
    trend_scout,
    viral_analyzer,
    viral_scout,
)
from agents.utils import env_bool, load_json, save_json, write_utf8_text
import reference_blueprint
from utils.alerts import send_alert
from utils.loop_guard import check_bootcamp_guard, record_bootcamp_outcome
from utils.posted_history import (
    DEFAULT_POSTED_HISTORY_PATH,
    is_already_posted,
    load_posted_history,
    record_posted_track,
)

MAX_CRITIC_RETRIES = 2
MAX_VISION_RETRIES = 2
# Locked non-relaxable quality thresholds
PLAN_MIN_SCORE = 8.5
VISION_TARGET_SCORE = 9.3
STYLE_PARITY_MIN_SCORE = 9.2
VIRAL_PARITY_MIN_SCORE = 9.0
PIPELINE_STATE_PATH = Path("data/pipeline_state.json")
POSTED_HISTORY_PATH = DEFAULT_POSTED_HISTORY_PATH


def _is_ig_token_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    markers = ("oauthexception", "invalid oauth", "session has expired", "error validating access token", "190", "401", "expired")
    return any(m in msg for m in markers)


def upload_to_instagram_reel(
    video_path: Path,
    caption: str,
    ig_user_id: str,
    ig_access_token: str,
    api_version: str = "v27.0",
    public_video_url: str = "",
) -> dict:
    graph_base = f"https://graph.facebook.com/{api_version}"
    create_url = f"{graph_base}/{ig_user_id}/media"

    if public_video_url:
        print("[instagram] Creating Reels container using PUBLIC_VIDEO_URL...")
        create_resp = requests.post(
            create_url,
            data={
                "media_type": "REELS",
                "video_url": public_video_url,
                "caption": caption,
                "share_to_feed": "true",
                "access_token": ig_access_token,
            },
            timeout=60,
        )
        create_resp.raise_for_status()
        creation_id = create_resp.json()["id"]
    else:
        file_size = video_path.stat().st_size
        print(f"[instagram] Initializing resumable Reels upload ({file_size} bytes)...")
        create_resp = requests.post(
            create_url,
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": caption,
                "share_to_feed": "true",
                "access_token": ig_access_token,
            },
            timeout=60,
        )
        create_resp.raise_for_status()
        create_data = create_resp.json()
        creation_id = create_data["id"]
        upload_uri = create_data.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{api_version}/{creation_id}"

        print("[instagram] Uploading MP4 bytes to Meta rupload endpoint...")
        video_bytes = video_path.read_bytes()
        upload_resp = requests.post(
            upload_uri,
            headers={
                "Authorization": f"OAuth {ig_access_token}",
                "offset": "0",
                "file_size": str(len(video_bytes)),
                "Content-Type": "application/octet-stream",
            },
            data=video_bytes,
            timeout=(30, 300),
        )
        upload_resp.raise_for_status()

    status_url = f"{graph_base}/{creation_id}"
    for attempt in range(1, 31):
        status_resp = requests.get(
            status_url,
            params={"fields": "status_code,status", "access_token": ig_access_token},
            timeout=30,
        )
        status_resp.raise_for_status()
        status_data = status_resp.json()
        code = status_data.get("status_code", "UNKNOWN")
        print(f"[instagram] Container status ({attempt}/30): {code}")
        if code == "FINISHED":
            break
        if code in {"ERROR", "EXPIRED"}:
            raise RuntimeError(f"Instagram container failed: {status_data}")
        time.sleep(5)
    else:
        raise RuntimeError(f"Timed out waiting for Instagram container {creation_id}.")

    publish_resp = requests.post(
        f"{graph_base}/{ig_user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": ig_access_token},
        timeout=60,
    )
    publish_resp.raise_for_status()
    published = publish_resp.json()
    print(f"[instagram] Published Reel! Media ID: {published.get('id')}")
    return {"creation_id": creation_id, "media_id": published.get("id")}


def _is_better_vision(cand: dict[str, Any], best: dict[str, Any]) -> bool:
    cand_ok = bool(cand.get("approved"))
    best_ok = bool(best.get("approved"))
    if cand_ok != best_ok:
        return cand_ok
    cand_score = float(cand.get("score") or 0.0)
    best_score = float(best.get("score") or 0.0)
    if cand_score != best_score:
        return cand_score > best_score
    return len(cand.get("hard_failures") or []) < len(best.get("hard_failures") or [])


def _apply_aspect_sync(creative_plan: dict[str, Any], render_config: dict[str, Any]) -> None:
    cfg_aspect = str(render_config.get("aspect_ratio_mode") or "full_9_16")
    if cfg_aspect in {"full_9_16", "letterbox_16_9", "rotated_16_9"}:
        creative_plan["aspect_ratio_mode"] = cfg_aspect
        creative_plan["show_rotate_icon"] = cfg_aspect == "rotated_16_9"
        creative_plan["rotate_icon_sec"] = 1.0 if cfg_aspect == "rotated_16_9" else 0.0


def _write_github_step_summary(
    *,
    track_info: dict[str, Any],
    master_playbook: dict[str, Any],
    plan_score: Any,
    vision_history: list[dict[str, Any]],
    best_vision: dict[str, Any],
    self_code_log: list[str],
    gate_status: str,
    gate_reason: str,
    dry_run: bool,
    ig_uploaded: bool,
    run_mode: str = "manual",
    pipeline_state: dict[str, Any] | None = None,
    scout_summary: dict[str, Any] | None = None,
) -> None:
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_file:
        return

    state = pipeline_state or {}
    first_score = vision_history[0].get("score") if vision_history else "n/a"
    final_score = best_vision.get("score", "n/a")
    parity_ok = bool(best_vision.get("indistinguishable_from_reference"))
    traits = master_playbook.get("synthesized_traits") or {}
    pacing = traits.get("pacing") or {}
    typo = traits.get("typography_hierarchy") or {}
    texture = traits.get("film_texture") or {}

    lines = [
        f"## @lyrisongs — {gate_status}",
        "",
        f"- **Run Mode:** `{run_mode}` | **Pipeline State:** `finalized={state.get('finalized', False)}`, `best_score={state.get('best_score', 0.0)}`, `bootcamp_rounds={state.get('bootcamp_rounds', 0)}`",
        f"- **Track:** {track_info.get('title')} — {track_info.get('artist')} ({track_info.get('language')})",
        f"- **Target Duration (Retention-Planned):** `{track_info.get('target_total_duration_sec', 'n/a')}s` total (`hook={track_info.get('hook_duration_sec', 'n/a')}s`, `extended={track_info.get('payoff_requires_extension', False)}`, `source={track_info.get('duration_source', 'n/a')}`) — {track_info.get('duration_rationale', '')}",
        f"- **Publish Gate:** `{gate_status}` ({gate_reason})",
        f"- **DRY_RUN:** `{dry_run}` | **Instagram Uploaded:** `{ig_uploaded}`",
        f"- **Pre-Render Plan Score:** `{plan_score}/10` (threshold `>= {PLAN_MIN_SCORE}`)",
        f"- **Vision Critic Score (Before → Best):** `{first_score}/10` → **`{final_score}/10`** (threshold `>= {VISION_TARGET_SCORE}`)",
        f"- **Style Parity (vs. Drive reference slice):** `{(best_vision.get('style_parity') or {}).get('score', best_vision.get('style_parity_score', 'n/a'))}/10` (threshold `>= {STYLE_PARITY_MIN_SCORE}`, `passed={(best_vision.get('style_parity') or {}).get('passed', False)}`)",
        (
            f"- **Viral/Retention Parity (vs. trending Reel slice):** `{(best_vision.get('viral_retention_parity') or {}).get('score')}/10` "
            f"(threshold `>= {VIRAL_PARITY_MIN_SCORE}`, `passed={(best_vision.get('viral_retention_parity') or {}).get('passed', False)}`, `checked=True`)"
            if (best_vision.get("viral_retention_parity") or {}).get("checked")
            else (
                f"- **Viral/Retention Parity (vs. trending Reel slice):** `n/a` "
                f"(`passed=False`, `checked=False`) — {(best_vision.get('viral_retention_parity') or {}).get('notes') or '.cache/trending_ref/ empty/missing'}"
            )
        ),
        f"- **Blind Parity (`indistinguishable_from_reference`):** `{parity_ok}` (must be `True`)",
        f"- **Reference Videos Synthesized:** `{master_playbook.get('source_count', 0)}` (`{master_playbook.get('synthesis_source', 'baseline')}`)",
        "",
        "### Reference Blueprint Diff Gate (`drive_blueprint.json` + `viral_blueprint.json`)",
    ]
    bp_diff = best_vision.get("blueprint_diff") or {}
    d_diff = bp_diff.get("drive_diff") or {}
    v_diff = bp_diff.get("viral_diff") or {}
    dm = d_diff.get("metrics") or {}
    vm = v_diff.get("metrics") or {}
    lines.append(
        f"- **Gate Status:** `checked={bp_diff.get('checked', False)}`, "
        f"`gate_passed={bp_diff.get('gate_passed', False)}`, "
        f"`structural_failed={bp_diff.get('structural_failed', False)}`, "
        f"`score_cap={bp_diff.get('score_cap')}`"
    )
    if d_diff.get("available"):
        lines.append(
            f"- **Drive Blueprint Diff:** `passed={d_diff.get('passed')}` | `sim={d_diff.get('structural_similarity')}` | "
            f"`cuts_per_min={dm.get('rendered_cuts_per_min')} vs {dm.get('ref_cuts_per_min')}` | "
            f"`avg_shot={dm.get('rendered_avg_shot_sec')}s vs {dm.get('ref_avg_shot_sec')}s` | "
            f"`motion_corr={dm.get('motion_curve_corr')}`"
        )
    else:
        lines.append("- **Drive Blueprint Diff:** `unavailable` — WARNING: no extracted Drive blueprint MP4.")
    if v_diff.get("available"):
        lines.append(
            f"- **Viral Blueprint Diff:** `passed={v_diff.get('passed')}` | `sim={v_diff.get('structural_similarity')}` | "
            f"`cuts_per_min={vm.get('rendered_cuts_per_min')} vs {vm.get('ref_cuts_per_min')}` | "
            f"`avg_shot={vm.get('rendered_avg_shot_sec')}s vs {vm.get('ref_avg_shot_sec')}s` | "
            f"`motion_corr={vm.get('motion_curve_corr')}`"
        )
    else:
        lines.append(
            "- **Viral Blueprint Diff:** `unavailable` (`passed=False`) — "
            "WARNING: trending cache empty/missing; viral parity cannot pass silently."
        )
    for bw in (bp_diff.get("warnings") or []):
        lines.append(f"- **Blueprint Warning:** {bw}")
    lines.extend([
        "",
        "### Synthesized Traits Used (`data/master_playbook.json`)",
        f"- **Framing:** {traits.get('framing', 'full_9_16')}",
        f"- **Pacing:** target cut `{pacing.get('target_avg_cut_sec', 'n/a')}s`, cross-dissolve `{pacing.get('cross_dissolve_sec', 'n/a')}s`",
        f"- **Typography:** {typo.get('display_style', 'n/a')} / {typo.get('secondary_style', 'n/a')}",
        f"- **Film Texture:** grain `{texture.get('grain_strength', 'n/a')}`, light-leak `{texture.get('light_leak_opacity', 'n/a')}`, vignette `{texture.get('vignette_strength', 'n/a')}`",
        "",
        "### Render & Vision Retry History",
        "| Attempt | Score | Blind Parity | Approved | Source | Hard Failures |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for vh in vision_history:
        hf_count = len(vh.get("hard_failures") or [])
        lines.append(
            f"| {vh.get('attempt')} | {vh.get('score')}/10 | `{vh.get('indistinguishable_from_reference', False)}` | "
            f"`{vh.get('approved')}` | `{vh.get('source')}` | {hf_count} |"
        )

    if scout_summary:
        lines.append("")
        lines.append("### Viral Reel Scout (8.8/10 Reference Style Gate)")
        lines.append(
            f"- **Discovery:** `{scout_summary.get('discovery_source', 'none')}` | "
            f"discovered=`{scout_summary.get('discovered_count', 0)}`, "
            f"skipped_seen=`{scout_summary.get('skipped_seen', 0)}`, "
            f"filtered_engagement=`{scout_summary.get('filtered_engagement', 0)}`, "
            f"downloaded=`{scout_summary.get('downloaded', 0)}`, "
            f"accepted=`{len(scout_summary.get('accepted') or [])}`, "
            f"discarded=`{len(scout_summary.get('discarded') or [])}`, "
            f"playbook_updated=`{scout_summary.get('playbook_updated', False)}`"
        )
        c_log = scout_summary.get("candidates_log") or []
        if c_log:
            lines.append("| URL | Likes | Views | Style Score | Status | Notes |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for item in c_log[:12]:
                likes = item.get("likes") if item.get("likes") is not None else "n/a"
                views = item.get("views") if item.get("views") is not None else "n/a"
                s_score = f"{item.get('style_score')}/10" if item.get("style_score") is not None else "n/a"
                note = str(item.get("reason") or "").replace("|", "/").replace("\n", " ")[:120]
                lines.append(f"| {item.get('url')} | {likes} | {views} | {s_score} | `{item.get('status')}` | {note} |")
        s_edits = scout_summary.get("code_edits") or []
        if s_edits:
            lines.append("- **Triggered Pipeline Edits (`self_coder.py` → `self-improve` PR):**")
            for se in s_edits:
                lines.append(f"  - `{se.get('url')}` applied=`{se.get('applied')}` files=`{se.get('touched_files')}` — {se.get('summary')}")

    if best_vision.get("failures"):
        lines.append("")
        lines.append("### Blocking Failures")
        for f in best_vision["failures"]:
            lines.append(f"- {f}")

    if self_code_log:
        lines.append("")
        lines.append("### Auto-Tune & Self-Coding Log")
        for entry in self_code_log:
            lines.append(f"- {entry}")

    lines.append("")
    lines.append("_Review artifacts attached: `reel.mp4`, `comparison_sheet.jpg`, `caption.txt`, `critic_report.txt`, `lyrics_timestamps.json`, `self_improve.json`._")
    lines.append("")

    with Path(summary_file).open("a", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def main() -> int:
    global lyric_sync, renderer  # allow safe importlib.reload after self_coder edits
    load_dotenv()
    repo_root = Path(__file__).resolve().parent

    run_mode = os.getenv("RUN_MODE", "manual").strip().lower() or "manual"
    if run_mode not in {"bootcamp", "daily", "manual"}:
        run_mode = "manual"

    pipeline_state = load_json(
        PIPELINE_STATE_PATH,
        default={"finalized": False, "best_score": 0.0, "bootcamp_rounds": 0},
    ) or {"finalized": False, "best_score": 0.0, "bootcamp_rounds": 0}
    if run_mode == "bootcamp":
        should_skip, skip_reason = check_bootcamp_guard(pipeline_state)
        if should_skip:
            print(f"[main] Skipping bootcamp run: {skip_reason}")
            summary_file = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
            if summary_file:
                with Path(summary_file).open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(f"## @lyrisongs Bootcamp — Skipped\n\nReason: {skip_reason}.\n")
            return 0

    cf_account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    cf_api_token = os.getenv("CF_API_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    yt_cookies = os.getenv("YT_COOKIES", "")
    ref_drive_folder_url = os.getenv("REF_DRIVE_FOLDER_URL", "").strip()
    apify_token = os.getenv("APIFY_TOKEN", "").strip()
    scrapfly_key = os.getenv("SCRAPFLY_KEY", "").strip()
    dry_run = True if run_mode == "bootcamp" else env_bool("DRY_RUN", default=True)
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    ig_access_token = os.getenv("IG_ACCESS_TOKEN", "").strip()
    ig_api_version = os.getenv("IG_API_VERSION", "v27.0").strip() or "v27.0"
    public_video_url = os.getenv("PUBLIC_VIDEO_URL", "").strip()
    skip_history_update = env_bool("SKIP_HISTORY_UPDATE", default=False)

    references_dir = Path("references")
    asset_refs_dir = Path("assets/references")
    master_playbook_path = Path("data/master_playbook.json")
    watchlist_path = Path("data/watchlist.json")
    render_config_path = Path("data/render_config.json")
    supervisor_decisions_path = Path("data/supervisor_decisions.json")
    max_critic_retries, max_vision_retries = supervisor.get_retry_limits(
        supervisor_decisions_path,
        default_critic=MAX_CRITIC_RETRIES,
        default_vision=MAX_VISION_RETRIES,
    )
    playbook_path = Path("viral_playbook.json")
    history_path = Path("history.json")
    output_dir = Path("output")
    tmp_dir = output_dir / ".tmp"
    output_video = Path(os.getenv("OUTPUT_PATH", "output/reel.mp4").strip() or "output/reel.mp4")
    caption_path = output_dir / "caption.txt"
    critic_report_path = output_dir / "critic_report.txt"
    lyrics_json_path = output_dir / "lyrics_timestamps.json"
    props_path = output_dir / "remotion_props.json"
    plan_path = output_dir / "plan.json"
    comparison_sheet_path = output_dir / "comparison_sheet.jpg"
    self_improve_path = output_dir / "self_improve.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[main] @lyrisongs Two-Phase pipeline starting | mode={run_mode} "
        f"finalized={pipeline_state.get('finalized', False)} "
        f"bootcamp_rounds={pipeline_state.get('bootcamp_rounds', 0)} "
        f"dry_run={dry_run} "
        f"gemini={'set' if gemini_api_key else 'unset'} "
        f"cloudflare={'set' if (cf_account_id and cf_api_token) else 'unset'} "
        f"yt_cookies={'set' if yt_cookies.strip() else 'unset'} "
        f"ref_drive={'set' if ref_drive_folder_url else 'unset'} "
        f"ig_creds={'set' if (ig_user_id and ig_access_token) else 'unset'}"
    )

    try:
        # 1a. Multi-Reference Ingestion & Master Playbook Synthesis
        print("\n=== Step 1/8: reference_synthesizer + viral_analyzer ===")
        synth_result = reference_synthesizer.run(
            references_dir=asset_refs_dir,
            playbook_out_path=master_playbook_path,
            cache_dir=Path(".cache/ref_frames"),
            drive_cache_dir=Path(".cache/drive_refs"),
            drive_folder_url=ref_drive_folder_url,
            gemini_api_key=gemini_api_key,
        )
        master_playbook = synth_result.get("master_playbook") or load_json(master_playbook_path, default={}) or {}
        reference_keyframes: list[str] = list(synth_result.get("reference_keyframes") or [])
        reference_videos: list[str] = list(synth_result.get("reference_videos") or [])

        # 1b. Viral Reel Scout (full style-gate in daily mode; cache_only backfill whenever trending_ref cache is empty)
        scout_summary: dict[str, Any] = {}
        scout_code_files: list[str] = []
        existing_trending_path, existing_trending_meta = viral_scout.load_cached_trending_reel()
        should_run_scout = (run_mode == "daily") or (existing_trending_path is None)
        if should_run_scout:
            cache_only_mode = run_mode != "daily"
            mode_label = "cache-fill <=20s trending slice" if cache_only_mode else "8.8/10 style gate"
            print(f"\n=== Step 1b/8: viral_scout ({mode_label}) ===")
            try:
                scout_summary = viral_scout.run(
                    watchlist_path=watchlist_path,
                    master_playbook_path=master_playbook_path,
                    reference_keyframes=reference_keyframes,
                    tmp_dir=tmp_dir,
                    repo_root=repo_root,
                    gemini_api_key=gemini_api_key,
                    yt_cookies=yt_cookies,
                    apify_token=apify_token,
                    scrapfly_key=scrapfly_key,
                    cache_only=cache_only_mode,
                )
                if scout_summary.get("playbook_updated"):
                    master_playbook = load_json(master_playbook_path, default=master_playbook) or master_playbook
                scout_code_files = list(scout_summary.get("code_files_changed") or [])
                if "agents/lyric_sync.py" in scout_code_files:
                    lyric_sync = importlib.reload(lyric_sync)
                if "agents/renderer.py" in scout_code_files:
                    renderer = importlib.reload(renderer)
            except Exception as exc:  # noqa: BLE001
                print(f"[main] viral_scout failed gracefully (continuing Reel): {exc}")
                scout_summary = {"discovery_source": "error", "error": str(exc), "discovered_count": 0, "accepted": [], "discarded": []}

        # Resolve cached/fresh <=20s trending Reel slice for Viral/Retention Parity benchmarking
        trending_video_path: Optional[Path] = None
        trending_video_meta: dict[str, Any] = {}
        scout_trending_raw = str(scout_summary.get("trending_video_path") or "").strip()
        if scout_trending_raw and Path(scout_trending_raw).exists():
            trending_video_path = Path(scout_trending_raw)
            trending_video_meta = dict(scout_summary.get("trending_video_meta") or {})
        elif existing_trending_path is not None and existing_trending_path.exists():
            trending_video_path = existing_trending_path
            trending_video_meta = dict(existing_trending_meta or {})
        else:
            trending_video_path, trending_video_meta = viral_scout.load_cached_trending_reel()
        if trending_video_path:
            print(f"[main] Using cached trending Reel slice for retention parity: {trending_video_path}")
        else:
            raw_reason = str(trending_video_meta.get("missing_reason") or ".cache/trending_ref/ is empty/missing.")
            if scout_summary.get("rate_limited") or scout_summary.get("login_blocked"):
                raw_reason = f"{raw_reason} — Instagram blocked/rate-limited during scout."
            elif run_mode != "daily":
                raw_reason = (
                    f"{raw_reason} — cache-fill attempt found no downloadable clip; "
                    "add a <=20s .mp4 to assets/trending_ref/ or configure APIFY_TOKEN/SCRAPFLY_KEY."
                )
            trending_video_meta["missing_reason"] = raw_reason
            print(f"[main] WARNING: Trending Reel cache unavailable for Viral/Retention Parity: {raw_reason}")

        # 1b-ii. Programmatic Reference Blueprint Extraction (zero paid APIs: ffmpeg/OpenCV/Pillow)
        drive_blueprint_path = output_dir / "drive_blueprint.json"
        viral_blueprint_path = output_dir / "viral_blueprint.json"
        drive_blueprint: dict[str, Any] | None = None
        viral_blueprint: dict[str, Any] | None = None
        viral_keyframes: list[str] = [
            str(p)
            for p in (scout_summary.get("viral_keyframes") or trending_video_meta.get("viral_keyframes") or [])
            if p and Path(p).exists()
        ]
        for ref_cand in reference_videos:
            rp = Path(ref_cand)
            if rp.exists() and rp.stat().st_size > 20_000:
                try:
                    extracted = reference_blueprint.extract_blueprint(
                        rp,
                        out_json=drive_blueprint_path,
                        role="drive",
                    )
                    if int(extracted.get("frames_sampled") or 0) > 0:
                        drive_blueprint = extracted
                        break
                except Exception as exc:  # noqa: BLE001
                    print(f"[main] Drive blueprint extraction failed for {rp.name}: {exc}")
        if drive_blueprint is None:
            print("[main] WARNING: drive_blueprint.json could not be extracted (no readable Drive reference MP4).")

        scout_viral_bp = scout_summary.get("viral_blueprint")
        if isinstance(scout_viral_bp, dict) and int(scout_viral_bp.get("frames_sampled") or 0) > 0:
            viral_blueprint = scout_viral_bp
            save_json(viral_blueprint_path, viral_blueprint)
        elif trending_video_path and trending_video_path.exists() and trending_video_path.stat().st_size > 20_000:
            try:
                extracted_v = reference_blueprint.extract_blueprint(
                    trending_video_path,
                    out_json=viral_blueprint_path,
                    role="viral",
                )
                if int(extracted_v.get("frames_sampled") or 0) > 0:
                    viral_blueprint = extracted_v
            except Exception as exc:  # noqa: BLE001
                print(f"[main] Viral blueprint extraction failed for {trending_video_path.name}: {exc}")
        if viral_blueprint is not None:
            pal_raw = viral_blueprint.get("dominant_palette")
            raw_colors = pal_raw.get("hex_colors") if isinstance(pal_raw, dict) else (pal_raw if isinstance(pal_raw, list) else [])
            pal_hex = [
                str(c.get("hex") if isinstance(c, dict) else c).strip()
                for c in (raw_colors or [])
                if c and str(c.get("hex") if isinstance(c, dict) else c).strip()
            ][:4]
            print(
                f"[main] Loaded viral_blueprint.json: cuts/min={viral_blueprint.get('cuts_per_min')}, "
                f"avg_shot={viral_blueprint.get('avg_shot_duration_sec')}s, "
                f"palette={pal_hex}, "
                f"text_zone_ratio={viral_blueprint.get('text_zone_ratio')}, "
                f"viral_keyframes={len(viral_keyframes)}"
            )
        else:
            print(
                "[main] WARNING: viral_blueprint.json unavailable — viral parity will NOT pass silently "
                f"({trending_video_meta.get('missing_reason', 'trending cache empty/missing')})."
            )

        # 1c. Optional individual reference URL/video analyzer
        analyzer_result = viral_analyzer.run(
            references_dir=references_dir,
            playbook_path=playbook_path,
            gemini_api_key=gemini_api_key,
            yt_cookies=yt_cookies,
        )

        playbook = load_json(playbook_path, default={}) or {}
        history = load_json(history_path, default={"version": 1, "reels": []}) or {"version": 1, "reels": []}
        initial_render_config = dict(load_json(render_config_path, default={}) or {})
        render_config = dict(initial_render_config)

        # 2. Trend Scout (strict real audio; retention-based duration, NEVER copying reference length)
        print("\n=== Step 2/8: trend_scout ===")
        configured_outro = float(render_config.get("outro_duration_sec") or 1.4)
        track_info = trend_scout.run(
            history_path=history_path,
            tmp_dir=tmp_dir,
            gemini_api_key=gemini_api_key,
            yt_cookies=yt_cookies,
            posted_history_path=POSTED_HISTORY_PATH,
            outro_duration_sec=configured_outro,
        )

        # 3–6. Creative loop with Pre-Render Critic gatekeeper
        metaphor_plan: dict = {}
        hook_plan: dict = {}
        creative_plan: dict = {}
        critic_result: dict = {}
        critic_history: list[dict] = []
        feedback_map = {"metaphor_analyst": "", "hook_specialist": "", "creative_director": ""}

        max_plan_attempts = 1 + max_critic_retries
        for attempt in range(1, max_plan_attempts + 1):
            print(f"\n=== Creative Round {attempt}/{max_plan_attempts} ===")

            print("--- Step 3/8: metaphor_analyst ---")
            metaphor_plan = metaphor_analyst.run(
                track_info=track_info,
                gemini_api_key=gemini_api_key,
                critic_feedback=feedback_map.get("metaphor_analyst", ""),
                attempt=attempt,
            )

            print("--- Step 4/8: hook_specialist ---")
            hook_plan = hook_specialist.run(
                track_info=track_info,
                metaphor_plan=metaphor_plan,
                playbook=playbook,
                caption_path=caption_path,
                gemini_api_key=gemini_api_key,
                critic_feedback=feedback_map.get("hook_specialist", ""),
                attempt=attempt,
            )

            print("--- Step 5/8: creative_director ---")
            creative_plan = creative_director.run(
                track_info=track_info,
                metaphor_plan=metaphor_plan,
                hook_plan=hook_plan,
                playbook=playbook,
                history=history,
                gemini_api_key=gemini_api_key,
                critic_feedback=feedback_map.get("creative_director", ""),
                attempt=attempt,
                master_playbook=master_playbook,
                render_config=render_config,
            )

            print("--- Step 6/8: critic (pre-render plan) ---")
            critic_result = critic.run(
                track_info=track_info,
                metaphor_plan=metaphor_plan,
                hook_plan=hook_plan,
                creative_plan=creative_plan,
                playbook=playbook,
                history=history,
                gemini_api_key=gemini_api_key,
                attempt=attempt,
            )
            critic_history.append(critic_result)

            if critic_result["approved"]:
                print(f"[main] Pre-render Critic APPROVED plan on attempt {attempt} (score={critic_result['score']}/10).")
                break

            if attempt < max_plan_attempts:
                feedback_map = critic_result.get("feedback") or feedback_map
                print(
                    f"[main] Pre-render Critic requested revision (score={critic_result['score']}/10 < 8). "
                    f"Retrying ({attempt}/{max_critic_retries})..."
                )
            else:
                print(
                    f"[main] Max plan retries reached. Final plan score={critic_result['score']}/10 "
                    f"(approved=False). Instagram upload will be blocked."
                )

        # Save initial pre-render report defensively
        write_utf8_text(
            critic_report_path,
            critic.format_critic_report(track_info, creative_plan, critic_history, dry_run=dry_run, instagram_uploaded=False),
        )

        # 7. Master audio + Vocal-slice verification + Faster-Whisper word-level lyric sync
        print("\n=== Step 7/8: audio mastering + vocal verification + lyric_sync (Faster-Whisper) ===")
        mastered_wav = tmp_dir / "hook_mastered.wav"
        raw_audio_file = Path(track_info["raw_audio_path"])
        full_audio_raw = str(track_info.get("full_audio_path") or "").strip()
        full_audio_file = Path(full_audio_raw) if full_audio_raw else None
        try:
            hook_dur = renderer.master_audio(
                raw_audio_path=raw_audio_file,
                audio_mode=creative_plan.get("audio_mode", "original"),
                out_wav=mastered_wav,
            )

            def _remaster_after_reslice() -> float:
                return renderer.master_audio(
                    raw_audio_path=raw_audio_file,
                    audio_mode=creative_plan.get("audio_mode", "original"),
                    out_wav=mastered_wav,
                )

            attempt_lyrics_path = tmp_dir / "lyrics_attempt_1.json"
            lyrics_data = lyric_sync.run(
                audio_path=mastered_wav,
                duration_sec=hook_dur,
                metaphor_plan=metaphor_plan,
                out_json=attempt_lyrics_path,
                gemini_api_key=gemini_api_key,
                language_hint=str(track_info.get("language") or ""),
                phrase_max_words=int(render_config.get("phrase_max_words") or 6),
                full_audio_path=full_audio_file,
                raw_audio_path=raw_audio_file,
                hook_start_sec=float(track_info.get("hook_start_sec") or 0.0),
                allow_reslice=True,
                remaster_fn=_remaster_after_reslice,
            )
            if lyrics_data.get("resliced"):
                track_info["hook_start_sec"] = lyrics_data.get("hook_start_sec", track_info.get("hook_start_sec", 0.0))
                hook_dur = float(lyrics_data.get("duration_sec") or hook_dur)
                print(f"[main] Audio re-sliced to verified vocal window at {track_info['hook_start_sec']:.1f}s ({hook_dur:.2f}s).")
        finally:
            if full_audio_file and full_audio_file.exists():
                full_audio_file.unlink(missing_ok=True)

        # 8. Remotion Render + Vision Critic + Auto-Tune / Self-Coding Retry Loop
        max_render_attempts = 1 + max_vision_retries
        vision_history: list[dict[str, Any]] = []
        self_code_log: list[str] = []
        winning_code_files: list[str] = []
        best: dict[str, Any] = {}

        pending_code_snapshot: dict[str, str] = {}
        pending_config_snapshot: dict[str, Any] = dict(render_config)
        pending_touched_files: list[str] = []
        pending_config_changed = False

        for r_attempt in range(1, max_render_attempts + 1):
            print(f"\n=== Step 8/8: Render & Vision Critic Attempt {r_attempt}/{max_render_attempts} ===")
            cand_video = tmp_dir / f"reel_attempt_{r_attempt}.mp4"
            cand_props = tmp_dir / f"remotion_props_{r_attempt}.json"
            cand_frames_dir = tmp_dir / f"reel_frames_{r_attempt}"
            cand_lyrics_path = attempt_lyrics_path

            try:
                render_result = renderer.run(
                    track_info=track_info,
                    metaphor_plan=metaphor_plan,
                    hook_plan=hook_plan,
                    creative_plan=creative_plan,
                    output_path=cand_video,
                    cf_account_id=cf_account_id,
                    cf_api_token=cf_api_token,
                    tmp_dir=tmp_dir,
                    mastered_audio_path=mastered_wav,
                    lyrics_data=lyrics_data,
                    props_out_path=cand_props,
                    render_config=render_config,
                    reuse_existing_media=(r_attempt > 1),
                    drive_blueprint=drive_blueprint,
                    viral_blueprint=viral_blueprint,
                )

                vision_result = critic.run_vision_critic(
                    video_path=cand_video,
                    render_result=render_result,
                    caption_path=caption_path,
                    lyrics_json_path=cand_lyrics_path,
                    props_path=cand_props,
                    master_playbook=master_playbook,
                    render_config=render_config,
                    reference_keyframes=reference_keyframes,
                    reference_videos=reference_videos,
                    trending_video_path=trending_video_path,
                    trending_video_meta=trending_video_meta,
                    out_frames_dir=cand_frames_dir,
                    gemini_api_key=gemini_api_key,
                    attempt=r_attempt,
                    target_score=VISION_TARGET_SCORE,
                    style_target_score=STYLE_PARITY_MIN_SCORE,
                    viral_target_score=VIRAL_PARITY_MIN_SCORE,
                    track_info=track_info,
                    drive_blueprint=drive_blueprint,
                    viral_blueprint=viral_blueprint,
                    viral_keyframes=viral_keyframes,
                )
            except Exception as exc:  # noqa: BLE001
                if r_attempt == 1 or not best:
                    raise
                err_msg = f"Attempt {r_attempt} crashed ({exc}) — rolling back candidate edits and keeping best attempt {best['attempt']}."
                print(f"[main] {err_msg}")
                self_code_log.append(err_msg)
                if pending_code_snapshot:
                    rolled = self_coder.rollback(repo_root, pending_code_snapshot)
                    if "agents/lyric_sync.py" in rolled:
                        lyric_sync = importlib.reload(lyric_sync)
                    if "agents/renderer.py" in rolled:
                        renderer = importlib.reload(renderer)
                render_config = dict(pending_config_snapshot)
                save_json(render_config_path, render_config)
                creative_plan = dict(best["creative_plan"])
                lyrics_data = dict(best["lyrics_data"])
                attempt_lyrics_path = best["lyrics_path"]
                pending_code_snapshot = {}
                pending_touched_files = []
                pending_config_changed = False
                break
            vision_history.append(vision_result)

            candidate = {
                "attempt": r_attempt,
                "render_result": render_result,
                "vision": vision_result,
                "video_path": cand_video,
                "props_path": cand_props,
                "lyrics_path": cand_lyrics_path,
                "render_config": dict(render_config),
                "creative_plan": dict(creative_plan),
                "lyrics_data": dict(lyrics_data),
            }

            if r_attempt == 1:
                best = candidate
            elif _is_better_vision(vision_result, best["vision"]):
                prev_score = best["vision"]["score"]
                best = candidate
                self_code_log.append(
                    f"Attempt {r_attempt} IMPROVED score {prev_score}/10 -> {vision_result['score']}/10 "
                    f"(kept config={pending_config_changed}, code={pending_touched_files or 'none'})."
                )
                for f in pending_touched_files:
                    if f not in winning_code_files:
                        winning_code_files.append(f)
            else:
                msg = (
                    f"Attempt {r_attempt} did NOT beat best ({vision_result['score']}/10 vs best {best['vision']['score']}/10) "
                    f"— rolling back candidate edits."
                )
                print(f"[main] {msg}")
                self_code_log.append(msg)
                if pending_code_snapshot:
                    rolled = self_coder.rollback(repo_root, pending_code_snapshot)
                    if "agents/lyric_sync.py" in rolled:
                        lyric_sync = importlib.reload(lyric_sync)
                    if "agents/renderer.py" in rolled:
                        renderer = importlib.reload(renderer)
                render_config = dict(pending_config_snapshot)
                save_json(render_config_path, render_config)
                creative_plan = dict(best["creative_plan"])
                lyrics_data = dict(best["lyrics_data"])
                attempt_lyrics_path = best["lyrics_path"]

            pending_code_snapshot = {}
            pending_touched_files = []
            pending_config_changed = False

            if best["vision"].get("approved"):
                print(f"[main] Vision Critic APPROVED on attempt {best['attempt']} (score={best['vision']['score']}/10 >= {VISION_TARGET_SCORE}).")
                break

            if r_attempt >= max_render_attempts:
                print(
                    f"[main] Max render retries reached. Best Vision score={best['vision']['score']}/10 "
                    f"(approved={best['vision']['approved']})."
                )
                break

            # Prepare auto-tune / self-coder retry mutations
            pending_config_snapshot = dict(render_config)
            need_resync = False
            trial_code_ok = False

            if vision_result.get("needs_code_edit") and vision_result.get("target_files"):
                edit_res = self_coder.apply_edits(
                    repo_root=repo_root,
                    target_files=list(vision_result.get("target_files") or []),
                    instructions=str(vision_result.get("code_edit_instructions") or ""),
                    critic_issues=list(vision_result.get("issues") or []),
                    gemini_api_key=gemini_api_key,
                )
                if edit_res.get("applied"):
                    trial_code_ok = True
                    pending_code_snapshot = dict(edit_res.get("snapshot") or {})
                    pending_touched_files = list(edit_res.get("touched_files") or [])
                    self_code_log.append(
                        f"Attempt {r_attempt}→{r_attempt + 1} self_coder applied {edit_res.get('patch_count')} patch(es) "
                        f"to {pending_touched_files}: {edit_res.get('summary')}"
                    )
                    if "agents/lyric_sync.py" in pending_touched_files:
                        lyric_sync = importlib.reload(lyric_sync)
                        need_resync = True
                    if "agents/renderer.py" in pending_touched_files:
                        renderer = importlib.reload(renderer)
                else:
                    self_code_log.append(
                        f"Attempt {r_attempt}→{r_attempt + 1} self_coder skipped/rolled back: {edit_res.get('reason')}"
                    )

            clean_patch = critic.sanitize_config_patch(vision_result.get("config_patch"))
            changed_keys = {k: v for k, v in clean_patch.items() if render_config.get(k) != v}
            if changed_keys:
                old_max_words = render_config.get("phrase_max_words")
                render_config.update(changed_keys)
                save_json(render_config_path, render_config)
                _apply_aspect_sync(creative_plan, render_config)
                pending_config_changed = True
                self_code_log.append(f"Attempt {r_attempt}→{r_attempt + 1} config_patch applied: {changed_keys}")
                if render_config.get("phrase_max_words") != old_max_words:
                    need_resync = True

            if not trial_code_ok and not pending_config_changed:
                self_code_log.append(
                    f"Attempt {r_attempt}→{r_attempt + 1} stopped early: no code edits or config_patch changes proposed."
                )
                break

            if need_resync:
                attempt_lyrics_path = tmp_dir / f"lyrics_attempt_{r_attempt + 1}.json"
                lyrics_data = lyric_sync.run(
                    audio_path=mastered_wav,
                    duration_sec=hook_dur,
                    metaphor_plan=metaphor_plan,
                    out_json=attempt_lyrics_path,
                    gemini_api_key=gemini_api_key,
                    language_hint=str(track_info.get("language") or ""),
                    phrase_max_words=int(render_config.get("phrase_max_words") or 6),
                )

        # Promote winning attempt artifacts & ensure winning render_config is on disk
        shutil.copy2(best["video_path"], output_video)
        shutil.copy2(best["props_path"], props_path)
        shutil.copy2(best["lyrics_path"], lyrics_json_path)
        winning_render_config = dict(best["render_config"])
        save_json(render_config_path, winning_render_config)
        creative_plan = dict(best["creative_plan"])
        best_vision = dict(best["vision"])
        best_render_result = dict(best["render_result"])
        best_render_result.setdefault("video", {})["path"] = str(output_video)
        best_render_result["props_path"] = str(props_path)

        ref_videos_synthesized = int(master_playbook.get("source_count") or 0)
        style_obj = best_vision.get("style_parity") or {}
        viral_obj = best_vision.get("viral_retention_parity") or {}
        style_score_val = float(
            style_obj.get("score")
            if style_obj.get("score") is not None
            else (best_vision.get("style_parity_score") or 0.0)
        )
        viral_checked_val = bool(viral_obj.get("checked"))
        viral_score_val = (
            viral_obj.get("score")
            if viral_obj.get("score") is not None
            else best_vision.get("viral_retention_score")
        )
        style_gate_ok = style_score_val >= STYLE_PARITY_MIN_SCORE and (style_obj.get("passed") is not False)
        viral_gate_ok = (
            viral_checked_val
            and viral_score_val is not None
            and float(viral_score_val) >= VIRAL_PARITY_MIN_SCORE
            and (viral_obj.get("passed") is True)
        )
        bp_diff_final = best_vision.get("blueprint_diff") or {}
        blueprint_gate_ok = not bool(bp_diff_final.get("structural_failed")) and not (
            bool(bp_diff_final.get("checked")) and bool(bp_diff_final.get("block_blind_parity"))
        )
        vision_gate_ok = (
            ref_videos_synthesized >= 1
            and bool(best_vision.get("approved"))
            and blueprint_gate_ok
            and float(best_vision.get("score") or 0.0) >= VISION_TARGET_SCORE
            and style_gate_ok
            and viral_gate_ok
            and (best_vision.get("indistinguishable_from_reference") is True)
            and not (best_vision.get("hard_failures") or [])
        )

        # Update Two-Phase pipeline state (`data/pipeline_state.json`)
        prev_best_score = float(pipeline_state.get("best_score") or 0.0)
        curr_score = float(best_vision.get("score") or 0.0)
        pipeline_state["best_score"] = round(max(prev_best_score, curr_score), 1)
        pipeline_state["last_run_utc"] = datetime.now(timezone.utc).isoformat()
        pipeline_state["last_run_mode"] = run_mode
        pipeline_state["last_blind_parity"] = bool(best_vision.get("indistinguishable_from_reference"))
        pipeline_state["reference_videos_synthesized"] = ref_videos_synthesized
        newly_finalized = False
        if run_mode == "bootcamp":
            pipeline_state["bootcamp_rounds"] = int(pipeline_state.get("bootcamp_rounds") or 0) + 1
            if vision_gate_ok and ref_videos_synthesized >= 1 and not pipeline_state.get("finalized"):
                pipeline_state["finalized"] = True
                pipeline_state["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
                newly_finalized = True
        elif "bootcamp_rounds" not in pipeline_state:
            pipeline_state["bootcamp_rounds"] = 0
        if "finalized" not in pipeline_state:
            pipeline_state["finalized"] = False
        guard_events = record_bootcamp_outcome(
            pipeline_state,
            run_mode=run_mode,
            succeeded=True,
            ref_count=ref_videos_synthesized,
            scout_ran=bool(run_mode == "daily" and scout_summary),
            downloaded_count=int(scout_summary.get("downloaded") or 0) if scout_summary else None,
        )
        save_json(PIPELINE_STATE_PATH, pipeline_state)
        if guard_events.get("zero_ref_alert"):
            send_alert(
                "Zero reference videos synced (3+ bootcamp runs)",
                (
                    f"reference_videos_synthesized == 0 for "
                    f"{guard_events['consecutive_zero_ref_runs']} consecutive bootcamp runs."
                ),
                level="error",
                context=f"paused_until={pipeline_state.get('bootcamp_paused_until_utc', '')}",
            )
        elif guard_events.get("pause_triggered"):
            send_alert(
                "Bootcamp loop paused by backoff guard",
                f"Loop guard paused bootcamp runs: {guard_events['pause_reason']}.",
                level="warning",
                context=f"paused_until={pipeline_state.get('bootcamp_paused_until_utc', '')}",
            )
        print(
            f"[main] Updated {PIPELINE_STATE_PATH}: finalized={pipeline_state['finalized']} "
            f"best_score={pipeline_state['best_score']} refs={ref_videos_synthesized} "
            f"bootcamp_rounds={pipeline_state['bootcamp_rounds']} "
            f"zero_ref_streak={guard_events['consecutive_zero_ref_runs']} "
            f"zero_dl_streak={guard_events['consecutive_zero_download_runs']}"
        )

        config_diff = {k: v for k, v in winning_render_config.items() if initial_render_config.get(k) != v}
        all_code_files = list(dict.fromkeys([*winning_code_files, *scout_code_files]))
        self_improve_payload = {
            "run_mode": run_mode,
            "finalized": bool(pipeline_state.get("finalized")),
            "newly_finalized": newly_finalized,
            "reference_videos_synthesized": ref_videos_synthesized,
            "bootcamp_rounds": int(pipeline_state.get("bootcamp_rounds") or 0),
            "improved": bool(config_diff or all_code_files),
            "config_changed": bool(config_diff),
            "config_diff": config_diff,
            "code_files_changed": all_code_files,
            "scout_code_files": scout_code_files,
            "before_score": vision_history[0].get("score") if vision_history else None,
            "after_score": best_vision.get("score"),
            "best_attempt": best.get("attempt"),
            "indistinguishable_from_reference": bool(best_vision.get("indistinguishable_from_reference")),
            "approved": bool(vision_gate_ok),
            "log": self_code_log,
        }
        save_json(self_improve_path, self_improve_payload)

        # Side-by-side benchmark comparison sheet
        critic.generate_comparison_sheet(
            reel_keyframes=list(best_vision.get("reel_keyframes") or []),
            reference_keyframes=reference_keyframes,
            out_path=comparison_sheet_path,
            meta={
                "song_title": track_info.get("title", ""),
                "artist": track_info.get("artist", ""),
                "aspect_ratio_mode": creative_plan.get("aspect_ratio_mode", "full_9_16"),
                "ref_count": ref_videos_synthesized,
                "score": best_vision.get("score"),
                "approved": bool(vision_gate_ok),
                "finalized": bool(newly_finalized),
            },
        )

        # Hard Two-Phase Instagram Publish Gate
        ig_uploaded = False
        ig_result = None
        full_caption = f"{hook_plan.get('caption', '')}\n\n{' '.join(hook_plan.get('hashtags') or [])}".strip()
        posted_history_data = load_posted_history(POSTED_HISTORY_PATH)
        already_posted, already_posted_reason = is_already_posted(track_info, posted_history_data)

        if run_mode == "bootcamp":
            if ref_videos_synthesized < 1:
                gate_status = "NEEDS_REVIEW — Upload Blocked"
                gate_reason = (
                    f"Bootcamp round {pipeline_state['bootcamp_rounds']}: "
                    f"reference_videos_synthesized={ref_videos_synthesized} (baseline; need >= 1 real reference video to finalize/publish)"
                )
            elif newly_finalized and vision_gate_ok:
                if not (critic_result.get("approved") and float(critic_result.get("score") or 0.0) >= PLAN_MIN_SCORE):
                    gate_status = "NEEDS_REVIEW — Upload Blocked"
                    gate_reason = (
                        f"Pre-render Critic score={critic_result.get('score')}/10 < {PLAN_MIN_SCORE} "
                        "(bootcamp immediate publish blocked)"
                    )
                elif already_posted:
                    gate_status = "FINALIZED — Duplicate Upload Skipped"
                    gate_reason = (
                        f"Track '{track_info.get('title')}' already recorded in {POSTED_HISTORY_PATH} "
                        f"({already_posted_reason}); skipped duplicate Instagram upload"
                    )
                elif ig_user_id and ig_access_token:
                    try:
                        print("[bootcamp] Parity reached (finalized=true) — publishing winning Reel to Instagram immediately...")
                        ig_result = upload_to_instagram_reel(
                            video_path=output_video,
                            caption=full_caption,
                            ig_user_id=ig_user_id,
                            ig_access_token=ig_access_token,
                            api_version=ig_api_version,
                            public_video_url=public_video_url,
                        )
                        ig_uploaded = True
                        record_posted_track(
                            POSTED_HISTORY_PATH,
                            artist=str(track_info.get("artist") or ""),
                            title=str(track_info.get("title") or ""),
                            source_url=str(track_info.get("youtube_url") or ""),
                            source_id=str(track_info.get("youtube_id") or ""),
                            ig_media_id=str((ig_result or {}).get("media_id") or ""),
                        )
                        print(f"[instagram] Logged published Reel to {POSTED_HISTORY_PATH}")
                        gate_status = "FINALIZED — Reference Parity Reached & PUBLISHED"
                        gate_reason = (
                            f"Bootcamp round {pipeline_state['bootcamp_rounds']} hit {best_vision.get('score')}/10 "
                            f"with refs={ref_videos_synthesized} and indistinguishable_from_reference=True — published immediately to Instagram"
                        )
                    except Exception as exc:  # noqa: BLE001
                        if _is_ig_token_error(exc):
                            send_alert(
                                "IG_ACCESS_TOKEN failure during publish",
                                f"Bootcamp immediate Instagram upload failed with auth/expiry error: {exc}",
                                level="critical",
                            )
                        else:
                            send_alert(
                                "Instagram upload failed",
                                f"Bootcamp immediate Instagram upload failed: {exc}",
                                level="error",
                            )
                        gate_status = "FINALIZED — Reference Parity Reached (Upload Error)"
                        gate_reason = (
                            f"Bootcamp round {pipeline_state['bootcamp_rounds']} finalized at {best_vision.get('score')}/10 "
                            f"but immediate Instagram upload failed: {exc}"
                        )
                else:
                    gate_status = "FINALIZED — Reference Parity Reached"
                    gate_reason = (
                        f"Bootcamp round {pipeline_state['bootcamp_rounds']} hit {best_vision.get('score')}/10 "
                        f"with refs={ref_videos_synthesized} and indistinguishable_from_reference=True (IG creds unset — skipped immediate publish)"
                    )
            elif pipeline_state.get("finalized") and vision_gate_ok:
                gate_status = "FINALIZED — Reference Parity Reached"
                gate_reason = (
                    f"Bootcamp round {pipeline_state['bootcamp_rounds']} hit {best_vision.get('score')}/10 "
                    f"with refs={ref_videos_synthesized} and indistinguishable_from_reference=True"
                )
            else:
                gate_status = "NEEDS_REVIEW — Upload Blocked"
                gate_reason = (
                    f"Bootcamp round {pipeline_state['bootcamp_rounds']}: score={best_vision.get('score')}/10 "
                    f"(need >= {VISION_TARGET_SCORE}, style={style_score_val}/10>={STYLE_PARITY_MIN_SCORE}, "
                    f"viral={viral_score_val if viral_score_val is not None else 'n/a'}>={VIRAL_PARITY_MIN_SCORE}), "
                    f"refs={ref_videos_synthesized}, blind_parity={best_vision.get('indistinguishable_from_reference')}"
                )
            print(f"[bootcamp] {gate_status}: {gate_reason}")
        elif ref_videos_synthesized < 1:
            gate_status = "NEEDS_REVIEW — Upload Blocked"
            gate_reason = (
                f"reference_videos_synthesized={ref_videos_synthesized} (baseline; need >= 1 real reference video before finalizing or publishing)"
            )
            print(f"[instagram] {gate_status}: {gate_reason}. Artifact saved at {output_video}.")
        elif not pipeline_state.get("finalized"):
            gate_status = "NEEDS_REVIEW — Upload Blocked"
            gate_reason = (
                f"data/pipeline_state.json has finalized=false (bootcamp has not yet reached >= {VISION_TARGET_SCORE} blind parity)"
            )
            print(f"[instagram] {gate_status}: {gate_reason}. Artifact saved at {output_video}.")
        elif not vision_gate_ok:
            gate_status = "NEEDS_REVIEW — Upload Blocked"
            gate_reason = (
                f"Vision Critic score={best_vision.get('score')}/10 (need >= {VISION_TARGET_SCORE}, "
                f"style={style_score_val}/10>={STYLE_PARITY_MIN_SCORE}, "
                f"viral={viral_score_val if viral_score_val is not None else 'n/a'}>={VIRAL_PARITY_MIN_SCORE}), "
                f"refs={ref_videos_synthesized}, blind_parity={best_vision.get('indistinguishable_from_reference')}, "
                f"hard failures={best_vision.get('hard_failures')}"
            )
            print(f"[instagram] {gate_status}: {gate_reason}. Artifact saved at {output_video}.")
        elif not (critic_result.get("approved") and float(critic_result.get("score") or 0.0) >= PLAN_MIN_SCORE):
            gate_status = "NEEDS_REVIEW — Upload Blocked"
            gate_reason = f"Pre-render Critic score={critic_result.get('score')}/10 < {PLAN_MIN_SCORE}"
            print(f"[instagram] {gate_status}: {gate_reason}. Artifact saved at {output_video}.")
        elif already_posted:
            gate_status = "SKIPPED — Duplicate Track"
            gate_reason = (
                f"Track '{track_info.get('title')}' already recorded in {POSTED_HISTORY_PATH} "
                f"({already_posted_reason}); skipped duplicate Instagram upload"
            )
            print(f"[instagram] {gate_status}: {gate_reason}.")
        elif dry_run:
            gate_status = "APPROVED (DRY_RUN)"
            gate_reason = (
                f"DRY_RUN=true; finalized=true, refs={ref_videos_synthesized} & Vision score={best_vision.get('score')}/10 "
                "with blind_parity=True passed gate"
            )
            print(f"[instagram] {gate_status} — skipping upload. Artifact ready at {output_video}.")
        elif not ig_user_id or not ig_access_token:
            gate_status = "APPROVED (No IG Creds)"
            gate_reason = (
                f"IG credentials unset; finalized=true, refs={ref_videos_synthesized} & Vision score={best_vision.get('score')}/10 "
                "with blind_parity=True passed gate"
            )
            print(f"[instagram] {gate_status} — skipping upload. Artifact ready at {output_video}.")
        else:
            try:
                ig_result = upload_to_instagram_reel(
                    video_path=output_video,
                    caption=full_caption,
                    ig_user_id=ig_user_id,
                    ig_access_token=ig_access_token,
                    api_version=ig_api_version,
                    public_video_url=public_video_url,
                )
            except Exception as exc:  # noqa: BLE001
                if _is_ig_token_error(exc):
                    send_alert(
                        "IG_ACCESS_TOKEN failure during publish",
                        f"Daily Instagram upload failed with auth/expiry error: {exc}",
                        level="critical",
                    )
                else:
                    send_alert(
                        "Instagram upload failed",
                        f"Daily Instagram upload failed: {exc}",
                        level="error",
                    )
                raise
            ig_uploaded = True
            record_posted_track(
                POSTED_HISTORY_PATH,
                artist=str(track_info.get("artist") or ""),
                title=str(track_info.get("title") or ""),
                source_url=str(track_info.get("youtube_url") or ""),
                source_id=str(track_info.get("youtube_id") or ""),
                ig_media_id=str((ig_result or {}).get("media_id") or ""),
            )
            print(f"[instagram] Logged published Reel to {POSTED_HISTORY_PATH}")
            gate_status = "PUBLISHED"
            gate_reason = (
                f"Passed all gates ({best_vision.get('score')}/10, blind_parity=True, finalized=True) "
                "and published to Instagram"
            )

        # Save final UTF-8 report
        write_utf8_text(
            critic_report_path,
            critic.format_critic_report(
                track_info,
                creative_plan,
                critic_history,
                dry_run=dry_run,
                instagram_uploaded=ig_uploaded,
                post_render=best_vision,
                vision_history=vision_history,
                self_code_log=self_code_log,
            ),
        )
        print(f"[main] Saved critic report -> {critic_report_path} (UTF-8)")

        summary_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_mode": run_mode,
            "pipeline_state": pipeline_state,
            "dry_run": dry_run,
            "gate_status": gate_status,
            "gate_reason": gate_reason,
            "master_playbook_source_count": int(master_playbook.get("source_count") or 0),
            "drive_blueprint_path": str(drive_blueprint_path) if drive_blueprint else "",
            "viral_blueprint_path": str(viral_blueprint_path) if viral_blueprint else "",
            "blueprint_diff": best_vision.get("blueprint_diff") or {},
            "viral_scout": scout_summary,
            "analyzer": analyzer_result,
            "track": {k: v for k, v in track_info.items() if k != "raw_audio_path"},
            "metaphor_plan": metaphor_plan,
            "hook_plan": hook_plan,
            "creative_plan": creative_plan,
            "lyrics_sync": {k: v for k, v in best["lyrics_data"].items() if k not in {"words", "phrases"}},
            "critic_final": critic_result,
            "critic_history": critic_history,
            "vision_final": {k: v for k, v in best_vision.items() if k != "reel_keyframes"},
            "vision_history": [{k: v for k, v in vh.items() if k != "reel_keyframes"} for vh in vision_history],
            "self_improve": self_improve_payload,
            "render": best_render_result,
            "comparison_sheet": str(comparison_sheet_path),
            "instagram_uploaded": ig_uploaded,
            "instagram_result": ig_result,
        }
        save_json(plan_path, summary_payload)
        print(f"[main] Saved full pipeline plan -> {plan_path} (UTF-8)")

        _write_github_step_summary(
            track_info=track_info,
            master_playbook=master_playbook,
            plan_score=critic_result.get("score"),
            vision_history=vision_history,
            best_vision=best_vision,
            self_code_log=self_code_log,
            gate_status=gate_status,
            gate_reason=gate_reason,
            dry_run=dry_run,
            ig_uploaded=ig_uploaded,
            run_mode=run_mode,
            pipeline_state=pipeline_state,
            scout_summary=scout_summary or None,
        )

        # Meta-Supervisor Agent: review all agents, auto-revert regressions, tune repeated bottlenecks safely,
        # and prepend the 5-line Executive Summary to the very top of $GITHUB_STEP_SUMMARY.
        supervisor_result: dict[str, Any] = {}
        try:
            print("\n=== Post-Run: supervisor (Meta-Supervisor Review) ===")
            supervisor_result = supervisor.run(
                repo_root=repo_root,
                master_playbook_path=master_playbook_path,
                pipeline_state_path=PIPELINE_STATE_PATH,
                watchlist_path=watchlist_path,
                history_path=history_path,
                decisions_path=supervisor_decisions_path,
                run_mode=run_mode,
                gate_status=gate_status,
                scout_summary=scout_summary,
                synth_result=synth_result,
                critic_result=critic_result,
                render_result=best_render_result,
                vision_result=best_vision,
                vision_history=vision_history,
                self_code_log=self_code_log,
                gemini_api_key=gemini_api_key,
                write_step_summary=True,
            )
            summary_payload["supervisor"] = supervisor_result
            save_json(plan_path, summary_payload)
        except Exception as exc:  # noqa: BLE001
            print(f"[main] supervisor review failed gracefully (continuing): {exc}")

        if not skip_history_update:
            history.setdefault("reels", []).append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_mode": run_mode,
                    "song_title": track_info["title"],
                    "artist": track_info["artist"],
                    "song_key": track_info["song_key"],
                    "language": track_info["language"],
                    "archetype_id": creative_plan["archetype_id"],
                    "original_concept": creative_plan.get("original_concept", ""),
                    "palette_primary": (creative_plan.get("color_palette") or {}).get("primary", ""),
                    "aspect_ratio_mode": creative_plan["aspect_ratio_mode"],
                    "audio_mode": creative_plan["audio_mode"],
                    "branding_mode": creative_plan["branding_mode"],
                    "target_total_duration_sec": track_info.get("target_total_duration_sec"),
                    "hook_duration_sec": track_info.get("hook_duration_sec"),
                    "payoff_requires_extension": bool(track_info.get("payoff_requires_extension")),
                    "duration_source": track_info.get("duration_source", ""),
                    "critic_score": critic_result["score"],
                    "vision_score": best_vision.get("score"),
                    "style_parity_score": best_vision.get("style_parity_score"),
                    "viral_retention_score": best_vision.get("viral_retention_score"),
                    "blind_parity": bool(best_vision.get("indistinguishable_from_reference")),
                    "approved": bool(vision_gate_ok and critic_result.get("approved")),
                    "post_render_passed": bool(vision_gate_ok),
                    "dry_run": dry_run,
                    "instagram_uploaded": ig_uploaded,
                    "gate_status": gate_status,
                }
            )
            save_json(history_path, history)
            print(f"[main] Updated {history_path}")

        return 0
    except Exception as exc:
        try:
            fail_events = record_bootcamp_outcome(
                pipeline_state,
                run_mode=run_mode,
                succeeded=False,
                failure_reason=str(exc),
            )
            pipeline_state["last_run_utc"] = datetime.now(timezone.utc).isoformat()
            pipeline_state["last_run_mode"] = run_mode
            save_json(PIPELINE_STATE_PATH, pipeline_state)
            if fail_events.get("pause_triggered"):
                send_alert(
                    "Bootcamp paused after repeated failures",
                    f"Run failed ({type(exc).__name__}: {str(exc)[:240]}). Backoff triggered: {fail_events['pause_reason']}.",
                    level="critical",
                    context=f"paused_until={pipeline_state.get('bootcamp_paused_until_utc', '')}",
                )
            elif not _is_ig_token_error(exc):
                send_alert(
                    f"lyric-reels-bot run failed ({run_mode})",
                    f"{type(exc).__name__}: {str(exc)[:300]}",
                    level="error",
                )
        except Exception as inner_exc:  # noqa: BLE001
            print(f"[main] Failed to record failure state/alert cleanly: {inner_exc}")
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
