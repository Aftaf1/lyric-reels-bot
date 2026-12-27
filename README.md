# lyric-reels-bot

Automated daily pipeline that generates romanized lyric Reels (`1080x1920`, H.264/AAC) and optionally publishes them to Instagram Reels via the Meta Graph API.

## How it works

1. **Lyrics & visual prompt (`GEMINI_API_KEY`):** Uses `google-genai` to generate original romanized lyric lines (or romanize `LYRICS_TEXT` if supplied), a matching visual scene prompt, accent color, caption, and hashtags. Falls back to built-in original romanized lyric packs when unavailable.
2. **Background visual (`CF_ACCOUNT_ID`, `CF_API_TOKEN`):** Calls Cloudflare Workers AI (`@cf/black-forest-labs/flux-1-schnell`) for a moody vertical background image. Falls back to a procedural atmospheric gradient when unconfigured.
3. **Audio (`YT_COOKIES`):** When `AUDIO_URL` or `AUDIO_QUERY` is set, downloads the track with `yt-dlp` (using `YT_COOKIES` as raw Netscape cookie text, base64, or a file path). Otherwise synthesizes a soft ambient chord bed via FFmpeg.
4. **Render (`output/reel.mp4`):** Streams animated Ken Burns motion, dark readability scrim, typography, crossfaded lyrics, and a progress bar into `ffmpeg` to produce an Instagram Reels-ready `1080x1920` 30fps MP4 (`yuv420p`, closed GOP, AAC 44.1 kHz, `+faststart`), alongside `output/metadata.json`.
5. **Instagram publishing (`IG_USER_ID`, `IG_ACCESS_TOKEN`, `DRY_RUN`):** Skips publishing cleanly whenever `DRY_RUN=true` or either Instagram credential is empty. Otherwise uploads `output/reel.mp4` via Meta's resumable Reels upload flow (or `PUBLIC_VIDEO_URL` if provided).

## GitHub Actions

[`.github/workflows/daily_reel.yml`](.github/workflows/daily_reel.yml) runs:
- **Daily schedule:** `13:00 UTC` (`18:30 IST`) with `DRY_RUN=false` (still safely skips upload until `IG_USER_ID` and `IG_ACCESS_TOKEN` secrets are added).
- **Manual trigger (`workflow_dispatch`):** Boolean input `dry_run` (default: `true`).
- **Artifact upload:** Uploads `output/reel.mp4` using `actions/upload-artifact@v7` with `archive: false`.

### Repository Secrets

| Secret | Purpose |
| --- | --- |
| `CF_ACCOUNT_ID` | Cloudflare account ID for Workers AI |
| `CF_API_TOKEN` | Cloudflare Workers AI API token |
| `GEMINI_API_KEY` | Google Gemini API key |
| `YT_COOKIES` | Optional Netscape `cookies.txt` content for `yt-dlp` |
| `IG_USER_ID` | Instagram Business/Creator user ID |
| `IG_ACCESS_TOKEN` | Meta Graph API token with `instagram_content_publish` |

## Local usage

```bash
python -m pip install -r requirements.txt
# Ensure ffmpeg is installed on PATH
DRY_RUN=true python main.py
```

The rendered video is saved to `output/reel.mp4`.
