# Trending Reference Clips (`assets/trending_ref/`)

Drop **`<= 20s` vertical 9:16 `.mp4` clips** of currently viral/trending lyric Reels here to benchmark retention pacing, first-2s hook energy, cut cadence, and beat sync.

Guidelines:
- Duration: **<= 20 seconds** (trimmed to the strongest hook/payoff segment).
- Format: standard H.264/AAC `.mp4` (1080x1920 preferred; avoid heavy screen-recording UI chrome where possible).
- Naming: descriptive lowercase filenames, e.g., `trending_hindi_hook_01.mp4`.

How the pipeline uses them:
- `viral_scout.load_cached_trending_reel()` checks `.cache/trending_ref/`, `assets/trending_ref/`, and `references/trending/` automatically.
- `reference_blueprint.py` extracts measurable metrics (`cut_timestamps`, `cuts_per_min`, `avg_shot_duration_sec`, `motion_energy_curve`, `text_zone_ratio`) into `output/viral_blueprint.json` so both `remotion/src/LyricReel.tsx` and the programmatic diff gate in `agents/critic.py` enforce real retention parity.
- Keep at least one real `.mp4` here (or populated via daily `viral_scout`) so Viral/Retention Parity can be verified instead of logging an empty-cache warning.

## Running Without `APIFY_TOKEN` or `SCRAPFLY_KEY`

When paid scraper secrets (`APIFY_TOKEN` / `SCRAPFLY_KEY`) are not configured (and public Instagram/YouTube Shorts downloads are rate-limited or blocked on GitHub Actions runners):
1. Trim **one** currently viral/trending vertical lyric Reel to **`<= 20s`** (H.264/AAC `.mp4`, e.g. `ffmpeg -i source.mp4 -t 18 -c:v libx264 -crf 24 -c:a aac assets/trending_ref/trending_01.mp4`).
2. Save it directly inside `assets/trending_ref/` and commit/push it (`.gitignore` already allows `!assets/trending_ref/*.mp4`).
3. On every CI run, `viral_scout.load_cached_trending_reel()` picks up `assets/trending_ref/*.mp4` automatically (checking `.cache/trending_ref/`, `assets/trending_ref/`, and `references/trending/` in order) and generates `output/viral_blueprint.json`.
4. If all three directories are empty and automated downloads fail, the pipeline logs an explicit warning and **never silently passes** Viral/Retention Parity.

