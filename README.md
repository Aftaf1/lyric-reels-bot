# lyric-reels-bot (`@lyrisongs`)

Two-phase, self-coding, multi-reference motion-design pipeline that synthesizes craft benchmarks across viral reference Reels, runs an automated 2-hour Bootcamp loop until reaching **`>= 9.8/10`** AND passing a Gemini **Blind Parity Check** (`indistinguishable_from_reference: true`), and only then unlocks daily Instagram publishing.

## Two-Phase Mode (`data/pipeline_state.json`)

Starts with:
```json
{ "finalized": false, "best_score": 0.0, "bootcamp_rounds": 0 }
```

- **Phase 1 — Bootcamp (`0 */2 * * *`):**
  - Exits immediately if `finalized` is already `true`.
  - Forces `DRY_RUN=true` (never uploads to Instagram).
  - Runs the full Vision Critic (`>= 9.8/10` + Blind Parity Check) and `self_coder.py` retry/rollback loop, increments `bootcamp_rounds`, updates `best_score`, and commits winning changes back to `main`.
  - Flips `finalized` to `true` only when `approved == true` (`>= 9.8/10` AND `indistinguishable_from_reference == true` AND zero hard failures), logging `FINALIZED — Reference Parity Reached` in `$GITHUB_STEP_SUMMARY`.
- **Phase 2 — Daily Publishing (`0 13 * * *` / `18:30 IST`):**
  - Checks `REF_DRIVE_FOLDER_URL` and updates `data/master_playbook.json` daily.
  - Allows Instagram publishing only when `finalized == true`, `DRY_RUN=false`, IG creds are set, pre-render score `>= 8.0`, and Vision Critic `approved == true` (`>= 9.8/10`, `indistinguishable_from_reference == true`, zero hard failures).

## Key Files & Directories

- `data/pipeline_state.json`: Two-Phase gate state (`finalized`, `best_score`, `bootcamp_rounds`).
- `data/master_playbook.json`: Synthesized multi-reference quality benchmark (`target_score_threshold: 9.8`).
- `data/render_config.json`: Bounded tunable render knobs (`full_9_16` default, cross-dissolve, grain, vignette, glow, light leak, scrim, font scale, word gap, active-word scale, Ken Burns zoom, particles, outro duration, max words/phrase).
- `assets/references/`: Drop `.mp4` reference Reels here (or set `REF_DRIVE_FOLDER_URL` to a public Google Drive folder).
- `assets/clips/`: Optional drop-in background `.mp4`/`.mov`/`.webm` clips.
- `agents/critic.py`: Zero-tolerance Vision Critic (`>= 9.8/10` + Blind Parity Check), `comparison_sheet.jpg`, and UTF-8 `critic_report.txt`.
- `agents/self_coder.py`: Allowlisted surgical patcher (`lyric_sync.py`, `renderer.py`, `creative_director.py`, `hook_specialist.py`, `metaphor_analyst.py`, `remotion/src/*.ts{,x}`) with `py_compile`/`tsc --noEmit` validation and auto-rollback.
- `remotion/`: Remotion 4 `LyricReel` composition with kinetic word-level spring typography, film grain, beat-reactive glow, drifting light leaks, and `@lyrisongs` outro card.

## GitHub Actions Secrets & Variables

- Secrets: `GEMINI_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN`, `YT_COOKIES`, `IG_USER_ID`, `IG_ACCESS_TOKEN`.
- Optional variable/secret: `REF_DRIVE_FOLDER_URL` (public Google Drive folder link containing reference `.mp4` files).
