# lyric-reels-bot (`@lyrisongs`)

Modular, self-checking multi-agent motion-design pipeline that studies viral reference Reels, selects non-repeating trending tracks, syncs word-level timestamps with Faster-Whisper, renders 9:16 kinetic Reels with Remotion (supporting drop-in video clips or FLUX artwork), verifies outputs honestly post-render, and optionally publishes to Instagram Reels.

## Pipeline Architecture

```
viral_analyzer
  → trend_scout (yt-dlp + Node EJS + YT_COOKIES + SoundCloud fallback; never synthetic audio)
  → metaphor_analyst (visual metaphors & emotional arc)
  → hook_specialist (0–2s scroll-stop hook + UTF-8 output/caption.txt)
  → creative_director (original concept, palette, aspect mode, fonts, audio & branding mode)
  → critic (pre-render plan score /10; retries up to 2x if < 8)
  → renderer.master_audio (audio_mode + loudnorm + 0.2s fades)
  → lyric_sync (Faster-Whisper word-level timestamps → output/lyrics_timestamps.json)
  → renderer (Remotion 9:16 LyricReel + assets/clips/*.mp4 or FLUX artwork → output/reel.mp4)
  → critic.run_post_render_checks (UTF-8, duplicate lyrics, transitions, duration, streams → output/critic_report.txt)
  → Instagram Reels upload (ONLY if DRY_RUN=false, IG creds set, plan approved, & post-render checks pass)
```

## Key Features

- **Remotion Motion-Design (`remotion/`):** Kinetic word-by-word & phrase-by-phrase spring typography, dynamic Google Fonts editorial pairing, continuous subtle film grain, soft warm glow, ambient floating particles, smooth cross-dissolve transitions (no hard cuts or white flashes), and a crisp minimalist `@lyrisongs` outro card.
- **Drop-in Video Clips (`assets/clips/`):** Drop `.mp4`/`.mov`/`.webm` clips in `assets/clips/` to have them auto-trimmed, cropped, palette-graded, and cross-dissolved behind the lyrics. When empty, generated FLUX artwork animates with smooth 2.5D Ken Burns zoom/pan + particles.
- **Word-Level Sync (`agents/lyric_sync.py`):** Runs Faster-Whisper (CPU `int8`, `WHISPER_MODEL=base` default, configurable to `small`) on the exact mastered playback audio to avoid drift or hallucinated loops, deduplicating consecutive repeated phrases.
- **UTF-8 Clean Everywhere:** Explicit `encoding="utf-8"` on all JSON/text I/O, `PYTHONUTF8=1` in CI, mojibake detection/repair helpers, and a post-render `utf8_clean` Critic check.
- **Honest Post-Render Critic (`output/critic_report.txt`):** Clearly separates the pre-render plan score from post-render checks (`no_duplicate_consecutive_lyrics`, `utf8_clean`, `transitions_present`, `duration_matches_audio`, `streams_valid`, and `word_sync_source`).

## GitHub Actions

[`.github/workflows/daily_reel.yml`](.github/workflows/daily_reel.yml):
- **Schedule:** Daily at `13:00 UTC` (`18:30 IST`).
- **Manual dispatch:** `workflow_dispatch` with boolean input `dry_run` (default: `true`).
- **Review artifacts:** Uploads `output/reel.mp4`, `output/caption.txt`, `output/critic_report.txt`, and `output/lyrics_timestamps.json` via separate single-file `actions/upload-artifact@v7` steps (`archive: false`).
- **Bot memory persistence:** Final step commits and pushes updated `references/analyzed/`, `viral_playbook.json`, and `history.json` back to `main` with `[skip ci]`.

### Secrets

`GEMINI_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN`, `YT_COOKIES`, `IG_USER_ID`, `IG_ACCESS_TOKEN`.
