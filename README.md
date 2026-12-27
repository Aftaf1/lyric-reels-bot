# lyric-reels-bot (`@lyrisongs`)

Modular, self-checking 7-agent pipeline that studies viral reference Reels, selects non-repeating trending tracks, generates beat-synced visuals and typography, scores the plan with a critic gatekeeper, renders `output/reel.mp4`, and optionally publishes to Instagram Reels.

## Pipeline Architecture

```
viral_analyzer
  → trend_scout (yt-dlp + YT_COOKIES + FFmpeg; strict real audio, no synthetic fallback)
  → metaphor_analyst (5–6 Romanized phrases + non-cliché visual metaphors)
  → hook_specialist (0–2s scroll-stop hook + output/caption.txt)
  → creative_director (archetype, aspect mode, cameras, 2 Google Fonts, audio & branding mode)
  → critic (scores /10; retries metaphor/hook/direction up to 2x if score < 8)
  → renderer (audio mastering, librosa/FFmpeg beats, FLUX visuals, grain/flashes, 1.2s white-flash outro)
  → Instagram Reels upload (ONLY if DRY_RUN=false, IG creds set, and critic approved)
```

## Key Data Files

- `references/urls.txt` — Optional viral Shorts/Reel URLs for `viral_analyzer` to download and study.
- `references/*.mp4` — Optional local reference clips to analyze.
- `references/analyzed/` — Saved Gemini multimodal JSON breakdowns per reference video.
- `viral_playbook.json` — Version 2 playbook containing 17 quality-benchmark archetypes (including 9 distilled high-retention editing benchmarks: Minimalist Editorial Kinetic, Dark Code / Terminal Lyric, Everyday Digital UI Metaphor, Tactile Storybook Surrealism, Dark Academia / Gothic Frames, Painterly Romance Contrast, Crimson Graphic-Novel Noir, Baroque Depth Collage, and Celestial Dreamscape + Waveform), strict **never-clone** originality policy, plus 3 aspect ratio modes:
  - `full_9_16` — Full-bleed `1080x1920`
  - `letterbox_16_9` — Cinema `1080x608` band framed inside `1080x1920`
  - `rotated_16_9` — Widescreen `1920x1080` rotated 90° CW into `1080x1920` with a 1.0s upright rotate-phone icon
- `history.json` — Tracks previously used songs, archetypes, original concepts, primary palette colors, and aspect ratio modes to prevent consecutive repeats.

## Outputs

- `output/reel.mp4` — Instagram-ready `1080x1920`, 30 fps, H.264 `yuv420p`, closed 2s GOP, stereo AAC 44.1 kHz, `+faststart`.
- `output/caption.txt` — 1-line trendy caption, hashtags, and pinned comment question.
- `output/critic_report.txt` — Human-readable Critic score breakdown, originality checks, and retry summary.
- `output/plan.json` — Full track metadata, metaphor plan, hook plan, shot list, critic score history, and render summary.

## GitHub Actions

[`.github/workflows/daily_reel.yml`](.github/workflows/daily_reel.yml):
- **Schedule:** Daily at `13:00 UTC` (`18:30 IST`).
- **Manual dispatch:** `workflow_dispatch` with boolean input `dry_run` (default: `true`).
- **Review artifacts:** Uploads `output/reel.mp4`, `output/caption.txt`, and `output/critic_report.txt` via separate single-file `actions/upload-artifact@v7` steps (`archive: false`).
- **Bot memory persistence:** Final step commits and pushes updated `references/analyzed/`, `viral_playbook.json`, and `history.json` back to `main` with `[skip ci]` (skipping cleanly when unchanged).

### Secrets

| Secret | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Multimodal reference analysis, trend scouting, metaphors, hooks, direction, critic |
| `CF_ACCOUNT_ID` | Cloudflare account ID for Workers AI FLUX |
| `CF_API_TOKEN` | Cloudflare Workers AI API token |
| `YT_COOKIES` | Netscape `cookies.txt` content for `yt-dlp` audio & reference downloads |
| `IG_USER_ID` | Instagram Business/Creator user ID |
| `IG_ACCESS_TOKEN` | Meta Graph API access token (`instagram_content_publish`) |

### Optional Env Overrides

`SONG_TITLE`, `SONG_ARTIST`, `SONG_QUERY`, `SONG_URL`, `SONG_LANGUAGE`, `AUDIO_START_SEC`, `HOOK_DURATION_SEC` (15–18s), `ASPECT_RATIO_MODE`, `LYRICS_TEXT`, `GEMINI_MODEL`, `CF_IMAGE_MODEL`, `STRICT_VISUALS`, `REEL_FPS`, `IG_API_VERSION`, `PUBLIC_VIDEO_URL`, `SKIP_HISTORY_UPDATE`.

## Local Usage

```bash
python -m pip install -r requirements.txt
# Requires ffmpeg (and libsndfile1 for librosa) on PATH
DRY_RUN=true python main.py
```

Note: `trend_scout.py` **never** falls back to synthetic audio—if `yt-dlp` cannot download a real audio track, the run fails explicitly with a `RuntimeError`.
