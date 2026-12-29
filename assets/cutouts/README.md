# Cutouts (`assets/cutouts/`)

Drop **transparent PNG** (or WebP) cutout assets here for multi-plane editorial/collage lyric Reels:
- Ideal subjects: botanicals, antique sculptures, silhouettes, celestial motifs, torn archival paper shapes, vintage objects (pocket watches, letters, keys, vinyls).
- Format: **RGBA PNG** with clean transparent background (minimum 400px on the shorter side recommended).
- Naming: descriptive lowercase filenames, e.g., `vintage_watch_cutout.png`, `dried_rose_stem.png`.

How the pipeline uses them:
- `agents/renderer.py` scans this directory when building `collage_editorial` scenes.
- When Cloudflare FLUX hits `429` or remote APIs (`UNSPLASH_ACCESS_KEY`, public-domain museum Open Access) return no match, local cutouts are composited cleanly over archival canvas plates so no scene is ever blank.
