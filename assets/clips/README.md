# Drop-in Background Video Clips

Place optional `.mp4` (or `.mov` / `.webm`) vertical or widescreen footage clips here.

When clips are present in `assets/clips/`, `agents/renderer.py` automatically:
1. Sequences them across the Reel scenes (looping or trimming cleanly to match scene durations).
2. Scales/crops them to the active framing (`full_9_16`, `letterbox_16_9`, or `rotated_16_9`).
3. Color-grades them subtly to match the Reel's bespoke palette and strips original audio (`-an`).
4. Cross-dissolves them smoothly inside the Remotion `LyricReel` composition.

When this folder is empty, the pipeline automatically generates FLUX artwork (or palette-matched procedural art) and animates it with smooth 2.5D Ken Burns zoom/pan + ambient floating particles.
