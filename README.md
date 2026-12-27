# lyric-reels-bot (`@lyrisongs`)

Self-coding, multi-reference motion-design pipeline that synthesizes craft benchmarks across multiple viral reference Reels, selects non-repeating trending tracks, syncs word-level timestamps with Faster-Whisper, renders full-bleed `9:16` kinetic Reels with Remotion, critiques the rendered MP4 side-by-side against references with Gemini Vision, auto-tunes or self-patches defects with automatic rollback, and enforces a strict `>= 8.5/10` Instagram publish gate.

## Pipeline Architecture

```
reference_synthesizer (assets/references/*.mp4 + optional REF_DRIVE_FOLDER_URL → data/master_playbook.json)
  → viral_analyzer (optional URL/video breakdown → references/analyzed/)
  → trend_scout (yt-dlp + Node EJS + YT_COOKIES + SoundCloud fallback; never synthetic audio)
  → metaphor_analyst (visual metaphors & emotional arc)
  → hook_specialist (0–2s scroll-stop hook + UTF-8 output/caption.txt)
  → creative_director (blends master_playbook + render_config; defaults strictly to full_9_16)
  → critic (pre-render plan score /10; retries up to 2x if < 8.0)
  → renderer.master_audio (audio_mode + loudnorm + 0.2s fades)
  → lyric_sync (Faster-Whisper word-level timestamps + hallucination filter)
  → Render + Vision Critic + Auto-Tune / Self-Coder loop (max 3 attempts; target >= 8.5/10)
      • config_patch updates data/render_config.json (sanitized bounds)
      • self_coder patches allowlisted .py/.tsx files, validates via py_compile + tsc --noEmit, rolls back on failure or regression
  → output/comparison_sheet.jpg + $GITHUB_STEP_SUMMARY
  → Hard Instagram Publish Gate (strictly blocked unless DRY_RUN=false, IG creds set, pre-render >= 8.0, AND Vision Critic >= 8.5 with zero hard failures)
```

## Key Files & Directories

- `assets/references/`: Drop `.mp4` reference Reels here (or set `REF_DRIVE_FOLDER_URL` to a public Google Drive folder). All clips are analyzed and synthesized together.
- `assets/clips/`: Optional drop-in background `.mp4`/`.mov`/`.webm` clips (auto-trimmed, palette-graded, and cross-dissolved behind lyrics).
- `data/master_playbook.json`: Synthesized multi-reference quality benchmark (framing, pacing, typography hierarchy, active-word highlight, color grading, film texture, hook & outro rules).
- `data/render_config.json`: Bounded tunable render knobs (`full_9_16` default, cross-dissolve, grain, vignette, glow, light leak, scrim, font scale, word gap, active-word scale, Ken Burns zoom, particles, outro duration, max words/phrase).
- `agents/reference_synthesizer.py`: Extracts keyframes, specs, cut pacing, brightness/contrast, and synthesizes `data/master_playbook.json`.
- `agents/self_coder.py`: Allowlisted surgical patcher (`lyric_sync.py`, `renderer.py`, `creative_director.py`, `hook_specialist.py`, `metaphor_analyst.py`, `remotion/src/*.ts{,x}`) with `py_compile`/`tsc --noEmit` verification and automatic rollback. Never edits `main.py`, `critic.py`, `self_coder.py`, or `.github/`.
- `remotion/`: Remotion 4 `LyricReel` composition with kinetic word-level spring typography, film grain, warm beat-reactive glow, drifting light leaks, and minimalist `@lyrisongs` outro card.

## GitHub Actions

[`.github/workflows/daily_reel.yml`](.github/workflows/daily_reel.yml):
- **Schedule:** Daily at `13:00 UTC` (`18:30 IST`).
- **Manual dispatch:** `workflow_dispatch` with boolean input `dry_run` (default: `true`).
- **Review artifacts:** Separate single-file `actions/upload-artifact@v7` (`archive: false`) steps for `output/reel.mp4`, `output/comparison_sheet.jpg`, `output/caption.txt`, `output/critic_report.txt`, `output/lyrics_timestamps.json`, and `output/self_improve.json`.
- **Job summary:** Writes gate decision (`APPROVED` vs `NEEDS_REVIEW — Upload Blocked`), before/after Vision scores, synthesized traits used, and retry/self-coding log to `$GITHUB_STEP_SUMMARY`.
- **Persistence & Safety:** Persists `references/analyzed/`, `viral_playbook.json`, `history.json`, and `data/master_playbook.json` to `main` (`[skip ci]`). Winning `data/render_config.json` and allowlisted self-coded patches are pushed to a `self-improve` branch/PR for review rather than directly to `main`.

### Secrets & Variables

- Secrets: `GEMINI_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN`, `YT_COOKIES`, `IG_USER_ID`, `IG_ACCESS_TOKEN`.
- Optional variable/secret: `REF_DRIVE_FOLDER_URL` (public Google Drive folder link containing reference `.mp4` files).
