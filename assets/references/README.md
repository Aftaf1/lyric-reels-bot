# Benchmark Reference Videos

Drop viral lyric Reel `.mp4` files here (or set the `REF_DRIVE_FOLDER_URL` env var/repo variable to a public Google Drive folder link).

`agents/reference_synthesizer.py` analyzes **all** reference clips together—extracting keyframes, aspect ratios, cut pacing, brightness/contrast stats, and dominant color palettes—and synthesizes their strongest shared qualities into `data/master_playbook.json`.

References are treated strictly as **quality benchmarks** (pacing, typography hierarchy, full `9:16` framing, lighting, active-word highlight, grain/light leaks, outro polish)—never as videos to clone verbatim.
