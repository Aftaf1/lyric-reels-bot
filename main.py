"""Multi-agent orchestrator for @lyrisongs motion-design lyric Reels.

Pipeline:
    viral_analyzer
      -> trend_scout (strict real audio; zero synthetic fallback)
      -> metaphor_analyst
      -> hook_specialist (writes output/caption.txt, UTF-8)
      -> creative_director
      -> critic (pre-render plan score; up to 2 retry rounds if < 8)
      -> renderer.master_audio (slowed+reverb / original / sped_up + loudnorm)
      -> lyric_sync (Faster-Whisper word-level timestamps -> output/lyrics_timestamps.json)
      -> renderer (Remotion 9:16 composition + drop-in clips or FLUX art -> output/reel.mp4)
      -> critic.run_post_render_checks (honest post-render verification -> output/critic_report.txt)
      -> optional Instagram Reels upload (ONLY when DRY_RUN=false, IG creds set, plan approved, & post-render checks pass)
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time

from dotenv import load_dotenv
import requests

from agents import (
    creative_director,
    critic,
    hook_specialist,
    lyric_sync,
    metaphor_analyst,
    renderer,
    trend_scout,
    viral_analyzer,
)
from agents.utils import env_bool, load_json, save_json, write_utf8_text

MAX_CRITIC_RETRIES = 2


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


def main() -> int:
    load_dotenv()

    cf_account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    cf_api_token = os.getenv("CF_API_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    yt_cookies = os.getenv("YT_COOKIES", "")
    dry_run = env_bool("DRY_RUN", default=True)
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    ig_access_token = os.getenv("IG_ACCESS_TOKEN", "").strip()
    ig_api_version = os.getenv("IG_API_VERSION", "v27.0").strip() or "v27.0"
    public_video_url = os.getenv("PUBLIC_VIDEO_URL", "").strip()
    skip_history_update = env_bool("SKIP_HISTORY_UPDATE", default=False)

    references_dir = Path("references")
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

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[main] @lyrisongs Remotion pipeline starting | dry_run={dry_run} "
        f"gemini={'set' if gemini_api_key else 'unset'} "
        f"cloudflare={'set' if (cf_account_id and cf_api_token) else 'unset'} "
        f"yt_cookies={'set' if yt_cookies.strip() else 'unset'} "
        f"ig_creds={'set' if (ig_user_id and ig_access_token) else 'unset'}"
    )

    try:
        # 1. Viral Reference Analyzer
        print("\n=== Step 1/8: viral_analyzer ===")
        analyzer_result = viral_analyzer.run(
            references_dir=references_dir,
            playbook_path=playbook_path,
            gemini_api_key=gemini_api_key,
            yt_cookies=yt_cookies,
        )

        playbook = load_json(playbook_path, default={})
        history = load_json(history_path, default={"version": 1, "reels": []})

        # 2. Trend Scout (strict real audio; NEVER synthetic)
        print("\n=== Step 2/8: trend_scout ===")
        track_info = trend_scout.run(
            history_path=history_path,
            tmp_dir=tmp_dir,
            gemini_api_key=gemini_api_key,
            yt_cookies=yt_cookies,
        )

        # 3–6. Creative loop with Pre-Render Critic gatekeeper
        metaphor_plan: dict = {}
        hook_plan: dict = {}
        creative_plan: dict = {}
        critic_result: dict = {}
        critic_history: list[dict] = []
        feedback_map = {"metaphor_analyst": "", "hook_specialist": "", "creative_director": ""}

        max_attempts = 1 + MAX_CRITIC_RETRIES
        for attempt in range(1, max_attempts + 1):
            print(f"\n=== Creative Round {attempt}/{max_attempts} ===")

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
                print(f"[main] Critic APPROVED plan on attempt {attempt} (score={critic_result['score']}/10).")
                break

            if attempt < max_attempts:
                feedback_map = critic_result.get("feedback") or feedback_map
                print(
                    f"[main] Critic requested revision (score={critic_result['score']}/10 < 8). "
                    f"Retrying ({attempt}/{MAX_CRITIC_RETRIES})..."
                )
            else:
                print(
                    f"[main] Max critic retries reached. Final plan score={critic_result['score']}/10 "
                    f"(approved=False). Rendering artifact only; Instagram upload will be blocked."
                )

        # Save initial pre-render report (in case downstream step exits early)
        write_utf8_text(
            critic_report_path,
            critic.format_critic_report(track_info, creative_plan, critic_history, dry_run=dry_run, instagram_uploaded=False),
        )

        # 7. Master audio first, then Faster-Whisper word-level sync on exact playback WAV
        print("\n=== Step 7/8: audio mastering + lyric_sync (Faster-Whisper) ===")
        mastered_wav = tmp_dir / "hook_mastered.wav"
        hook_dur = renderer.master_audio(
            raw_audio_path=Path(track_info["raw_audio_path"]),
            audio_mode=creative_plan.get("audio_mode", "original"),
            out_wav=mastered_wav,
        )
        lyrics_data = lyric_sync.run(
            audio_path=mastered_wav,
            duration_sec=hook_dur,
            metaphor_plan=metaphor_plan,
            out_json=lyrics_json_path,
            gemini_api_key=gemini_api_key,
            language_hint=str(track_info.get("language") or ""),
        )

        # 8. Remotion motion-design renderer
        print("\n=== Step 8/8: renderer (Remotion) ===")
        render_result = renderer.run(
            track_info=track_info,
            metaphor_plan=metaphor_plan,
            hook_plan=hook_plan,
            creative_plan=creative_plan,
            output_path=output_video,
            cf_account_id=cf_account_id,
            cf_api_token=cf_api_token,
            tmp_dir=tmp_dir,
            mastered_audio_path=mastered_wav,
            lyrics_data=lyrics_data,
            props_out_path=props_path,
        )

        # Honest post-render verification
        post_render = critic.run_post_render_checks(
            render_result=render_result,
            caption_path=caption_path,
            lyrics_json_path=lyrics_json_path,
            props_path=props_path,
        )

        # Strict Instagram posting gate
        ig_uploaded = False
        ig_result = None
        full_caption = f"{hook_plan.get('caption', '')}\n\n{' '.join(hook_plan.get('hashtags') or [])}".strip()

        if dry_run:
            print(f"[instagram] DRY_RUN=true — skipping upload. Artifact ready at {output_video}.")
        elif not ig_user_id or not ig_access_token:
            print(f"[instagram] IG_USER_ID or IG_ACCESS_TOKEN empty — skipping upload. Artifact ready at {output_video}.")
        elif not critic_result.get("approved"):
            print(
                f"[instagram] Pre-render Critic did NOT approve (score={critic_result.get('score')}/10 < 8) — "
                f"blocking Instagram upload. Artifact ready at {output_video}."
            )
        elif not post_render.get("passed"):
            print(
                f"[instagram] Post-render checks FAILED ({post_render.get('failures')}) — "
                f"blocking Instagram upload. Artifact ready at {output_video}."
            )
        else:
            ig_result = upload_to_instagram_reel(
                video_path=output_video,
                caption=full_caption,
                ig_user_id=ig_user_id,
                ig_access_token=ig_access_token,
                api_version=ig_api_version,
                public_video_url=public_video_url,
            )
            ig_uploaded = True

        # Save final UTF-8 report separating pre-render score & post-render checks
        write_utf8_text(
            critic_report_path,
            critic.format_critic_report(
                track_info,
                creative_plan,
                critic_history,
                dry_run=dry_run,
                instagram_uploaded=ig_uploaded,
                post_render=post_render,
            ),
        )
        print(f"[main] Saved critic report -> {critic_report_path} (UTF-8)")

        summary_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run,
            "analyzer": analyzer_result,
            "track": {k: v for k, v in track_info.items() if k != "raw_audio_path"},
            "metaphor_plan": metaphor_plan,
            "hook_plan": hook_plan,
            "creative_plan": creative_plan,
            "lyrics_sync": {k: v for k, v in lyrics_data.items() if k not in {"words", "phrases"}},
            "critic_final": critic_result,
            "critic_history": critic_history,
            "post_render_checks": post_render,
            "render": render_result,
            "instagram_uploaded": ig_uploaded,
            "instagram_result": ig_result,
        }
        save_json(plan_path, summary_payload)
        print(f"[main] Saved full pipeline plan -> {plan_path} (UTF-8)")

        if not skip_history_update:
            history.setdefault("reels", []).append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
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
                    "critic_score": critic_result["score"],
                    "approved": bool(critic_result["approved"]),
                    "post_render_passed": bool(post_render["passed"]),
                    "dry_run": dry_run,
                    "instagram_uploaded": ig_uploaded,
                }
            )
            save_json(history_path, history)
            print(f"[main] Updated {history_path}")

        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
