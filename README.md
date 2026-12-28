# lyric-reels-bot (`@lyrisongs`)

Two-phase, self-coding, multi-reference motion-design pipeline that synthesizes craft benchmarks across viral reference Reels, runs an automated 20-minute Bootcamp loop until reaching **`>= 9.3/10`** AND passing a Gemini **Blind Parity Check** (`indistinguishable_from_reference: true`), and only then unlocks daily Instagram publishing.

## Two-Phase Mode (`data/pipeline_state.json`)

Starts with:
```json
{ "finalized": false, "best_score": 0.0, "bootcamp_rounds": 0 }
```

- **Phase 1 — Bootcamp (`*/20 * * * *`):**
  - Protected by `concurrency` (`lyric-reels-bootcamp`, `cancel-in-progress: false`).
  - Exits immediately if `finalized` is already `true`.
  - Forces `DRY_RUN=true` on non-finalized rounds (never publishes below parity).
  - Runs the full Vision Critic (`>= 9.3/10` + Blind Parity Check) and `self_coder.py` retry/rollback loop, increments `bootcamp_rounds`, updates `best_score`, and commits winning changes back to `main`.
  - On the exact round where `approved == true` (`reference_videos_synthesized >= 1`, `>= 9.3/10`, AND `indistinguishable_from_reference == true`) flips `finalized` to `true`, immediately publishes that winning `output/reel.mp4` to Instagram (if IG credentials are set) and logs `FINALIZED — Reference Parity Reached` in `$GITHUB_STEP_SUMMARY`.
- **Phase 2 — Daily Publishing (`0 13 * * *` / `18:30 IST`):**
  - Runs `agents/viral_scout.py` (strict `8.8/10` reference style gate + engagement filter) to merge genuinely stronger traits into `data/master_playbook.json` and log seen URLs in `data/watchlist.json`, and checks `REF_DRIVE_FOLDER_URL` for new reference videos.
  - Allows Instagram publishing only when `reference_videos_synthesized >= 1`, `finalized == true`, `DRY_RUN=false`, IG creds are set, pre-render score `>= 8.0`, and Vision Critic `approved == true` (`>= 9.3/10`, `indistinguishable_from_reference == true`, zero hard failures).

## Key Files & Directories

- `data/pipeline_state.json`: Two-Phase gate state (`finalized`, `best_score`, `bootcamp_rounds`).
- `data/supervisor_decisions.json`: Persistent Meta-Supervisor log, reasoning, before-snapshots for regression auto-revert, and bounded `retry_limits`.
- `data/watchlist.json`: Viral Reel Scout queries, handles, `min_style_similarity: 8.8`, `min_engagement`, and persistent `seen_urls`.
- `data/master_playbook.json`: Synthesized multi-reference quality benchmark (`target_score_threshold: 9.3`).
- `data/render_config.json`: Bounded tunable render knobs (`full_9_16` default, cross-dissolve, grain, vignette, glow, light leak, scrim, font scale, word gap, active-word scale, Ken Burns zoom, particles, outro duration, max words/phrase).
- `assets/references/`: Drop `.mp4` reference Reels here (or set `REF_DRIVE_FOLDER_URL` to a public Google Drive folder).
- `assets/clips/`: Optional drop-in background `.mp4`/`.mov`/`.webm` clips.
- `agents/supervisor.py`: Post-run Meta-Supervisor using the strongest available Gemini model (`SUPERVISOR_GEMINI_MODEL`, then `gemini-3.8-flash` / `gemini-3.5-flash-lite`) to diagnose the single biggest bottleneck, safely tune non-locked config on repeated bottlenecks (`py_compile` + invariant checks + auto-revert on regression), never touch `.github/workflows/`/secrets/hard publish guards, and prepend a 5-line Executive Summary to `$GITHUB_STEP_SUMMARY`.
- `agents/viral_scout.py`: Discovers fresh Instagram Reels (Apify/Scrapfly primary, web-search fallback), enforces engagement + strict `8.8/10` Gemini Vision style gate, merges stronger traits into `data/master_playbook.json`, and triggers `self_coder.py` PR upgrades for missing techniques.
- `agents/critic.py`: Zero-tolerance Vision Critic (`>= 9.3/10` + Blind Parity Check), `comparison_sheet.jpg`, and UTF-8 `critic_report.txt`.
- `agents/self_coder.py`: Allowlisted surgical patcher (`lyric_sync.py`, `renderer.py`, `creative_director.py`, `hook_specialist.py`, `metaphor_analyst.py`, `remotion/src/*.ts{,x}`) with `py_compile`/`tsc --noEmit` validation and auto-rollback.
- `remotion/`: Remotion 4 `LyricReel` composition with kinetic word-level spring typography, film grain, beat-reactive glow, drifting light leaks, and `@lyrisongs` outro card.

## GitHub Actions Secrets & Variables

- Secrets: `GEMINI_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN`, `YT_COOKIES`, `IG_USER_ID`, `IG_ACCESS_TOKEN`.
- Optional Viral Scout scraper secrets: `APIFY_TOKEN`, `SCRAPFLY_KEY` (falls back to public web search when unset).
- Optional variable/secret: `REF_DRIVE_FOLDER_URL` (public Google Drive folder link containing reference `.mp4` files).
