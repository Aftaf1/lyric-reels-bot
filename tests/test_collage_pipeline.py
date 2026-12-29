"""Unit tests for the multi-plane editorial/collage asset & compositing pipeline."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import creative_director, renderer


def _make_jpeg_bytes(w: int = 400, h: int = 500, color: tuple[int, int, int] = (92, 64, 58)) -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    # Add diagonal gradient/stripes so image variance is non-zero
    px = img.load()
    for y in range(0, h, 4):
        for x in range(0, w, 4):
            val = (x + y) % 120
            px[x, y] = ((color[0] + val) % 256, (color[1] + val // 2) % 256, (color[2] + val // 3) % 256)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _mock_response(status_code: int = 200, json_data: dict | None = None, content: bytes = b"", content_type: str = "application/json") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.headers = {"content-type": content_type}
    resp.json.return_value = json_data if json_data is not None else {}
    resp.raise_for_status.return_value = None
    return resp


SAMPLE_PALETTE = {
    "bg": "#0D0B0E",
    "primary": "#B8944A",
    "secondary": "#5B212A",
    "text": "#F8F3EA",
    "accent": "#E3C070",
}


class CollageAssetHelpersTest(unittest.TestCase):
    def test_generate_paper_parchment_texture_creates_textured_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "paper_texture.jpg"
            out = renderer._generate_paper_parchment_texture(SAMPLE_PALETTE, 240, 320, dest)
            self.assertTrue(out.exists())
            with Image.open(out) as img:
                self.assertEqual(img.size, (240, 320))
                extrema = img.convert("L").getextrema()
                self.assertGreater(extrema[1] - extrema[0], 35)

    def test_prepare_collage_insert_image_secondary_crop_and_size(self) -> None:
        raw = Image.open(BytesIO(_make_jpeg_bytes(600, 900, (140, 80, 60))))
        insert = renderer._prepare_collage_insert_image(raw, 300, 400, SAMPLE_PALETTE, shot_idx=1, secondary_crop=True)
        self.assertEqual(insert.size, (300, 400))
        self.assertEqual(insert.mode, "RGB")

    def test_build_editorial_query_strips_stopwords(self) -> None:
        q = renderer._build_editorial_query(
            {"metaphor_concept": "A lonely candle beside the mirror in velvet darkness"},
            {"original_concept": "Original visual essay about longing"},
        )
        self.assertIn("lonely", q)
        self.assertIn("candle", q)
        self.assertNotIn("original", q)
        self.assertLessEqual(len(q.split()), 4)

    def test_fetch_public_domain_museum_art_artic_success(self) -> None:
        img_bytes = _make_jpeg_bytes(420, 560, (120, 90, 55))

        def fake_get(url: str, **kwargs):
            if "api.artic.edu" in url:
                return _mock_response(
                    200,
                    json_data={
                        "config": {"iiif_url": "https://www.artic.edu/iiif/2"},
                        "data": [{"id": 1, "title": "Nocturne", "image_id": "abc-123"}],
                    },
                )
            if "abc-123" in url:
                return _mock_response(200, content=img_bytes, content_type="image/jpeg")
            return _mock_response(404)

        with patch("agents.renderer.requests.get", side_effect=fake_get):
            out = renderer._fetch_public_domain_museum_art("nocturne candle", count=1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][1], "artic:abc-123")
        self.assertEqual(out[0][0].size, (420, 560))

    def test_fetch_public_domain_museum_art_met_fallback(self) -> None:
        img_bytes = _make_jpeg_bytes(380, 480, (70, 50, 90))

        def fake_get(url: str, **kwargs):
            if "api.artic.edu" in url:
                return _mock_response(500)
            if "collectionapi.metmuseum.org/public/collection/v1/search" in url:
                return _mock_response(200, json_data={"objectIDs": [42]})
            if "objects/42" in url:
                return _mock_response(200, json_data={"isPublicDomain": True, "primaryImageSmall": "https://images.metmuseum.org/42.jpg"})
            if "42.jpg" in url:
                return _mock_response(200, content=img_bytes, content_type="image/jpeg")
            return _mock_response(404)

        with patch("agents.renderer.requests.get", side_effect=fake_get):
            out = renderer._fetch_public_domain_museum_art("moonlight window", count=1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][1], "met:42")

    def test_fetch_editorial_stock_skips_when_keys_empty_and_uses_unsplash(self) -> None:
        with patch("agents.renderer.requests.get") as mock_get:
            self.assertEqual(renderer._fetch_editorial_stock_image("mirror"), [])
            mock_get.assert_not_called()

        img_bytes = _make_jpeg_bytes(360, 540, (90, 90, 120))

        def fake_get(url: str, **kwargs):
            if "api.unsplash.com" in url:
                return _mock_response(
                    200,
                    json_data={"results": [{"id": "u99", "urls": {"regular": "https://images.unsplash.com/u99.jpg"}}]},
                )
            if "u99.jpg" in url:
                return _mock_response(200, content=img_bytes, content_type="image/jpeg")
            return _mock_response(404)

        with patch("agents.renderer.requests.get", side_effect=fake_get):
            out = renderer._fetch_editorial_stock_image("mirror", unsplash_key="demo-key", count=1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][1], "unsplash:u99")


class CollageScenePipelineTest(unittest.TestCase):
    def _sample_shots(self) -> list[dict]:
        return [
            {
                "index": 1,
                "start_sec": 0.0,
                "end_sec": 3.0,
                "duration_sec": 3.0,
                "lyric": "Dil mera kho gaya",
                "metaphor_concept": "Candle burning beside antique mirror",
                "camera_perspective": "extreme_close_up",
                "camera_motion": "zoom_in",
                "flux_prompt": "Candle beside antique mirror, no text, no watermark.",
            },
            {
                "index": 2,
                "start_sec": 3.0,
                "end_sec": 6.0,
                "duration_sec": 3.0,
                "lyric": "Raaton ke saaye mein",
                "metaphor_concept": "Solitary silhouette under rain archway",
                "camera_perspective": "wide_silhouette",
                "camera_motion": "pan_right",
                "flux_prompt": "Silhouette under archway in rain, no text, no watermark.",
            },
        ]

    def test_prepare_artwork_scenes_collage_uses_museum_bg_and_insert(self) -> None:
        bg_img = Image.open(BytesIO(_make_jpeg_bytes(420, 620, (50, 30, 40))))
        ins_img = Image.open(BytesIO(_make_jpeg_bytes(420, 620, (130, 100, 60))))
        with tempfile.TemporaryDirectory() as tmp:
            media_dir = Path(tmp)
            with patch(
                "agents.renderer._fetch_public_domain_museum_art",
                return_value=[(bg_img, "artic:bg1"), (ins_img, "artic:ins1")],
            ):
                scenes, source = renderer._prepare_artwork_scenes(
                    self._sample_shots()[:1],
                    {"color_palette": SAMPLE_PALETTE},
                    cf_account_id="",
                    cf_api_token="",
                    vw=540,
                    vh=960,
                    fw=576,
                    fh=1024,
                    media_dir=media_dir,
                    asset_mode="collage_editorial",
                    frame_style="ornate_gold",
                )
            self.assertEqual(len(scenes), 1)
            sc = scenes[0]
            self.assertEqual(sc["assetSource"], "artic+artic")
            self.assertIn("artic:1", source)
            self.assertTrue((media_dir / "scene_0.jpg").exists())
            self.assertTrue((media_dir / "insert_0.jpg").exists())
            self.assertEqual(sc["foregroundSrc"], "media/insert_0.jpg")
            self.assertEqual(sc["frameStyle"], "ornate_gold")
            self.assertEqual(sc["accentLabel"], "PLATE I")
            self.assertGreater(sc["parallaxFactor"], 1.2)

    def test_prepare_artwork_scenes_offline_fallback_still_builds_multiplane(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            media_dir = Path(tmp)
            with patch("agents.renderer._fetch_public_domain_museum_art", return_value=[]):
                scenes, source = renderer._prepare_artwork_scenes(
                    self._sample_shots(),
                    {"color_palette": SAMPLE_PALETTE},
                    cf_account_id="",
                    cf_api_token="",
                    vw=360,
                    vh=640,
                    fw=576,
                    fh=1024,
                    media_dir=media_dir,
                    asset_mode="collage_editorial",
                    frame_style="double_museum",
                    cutouts_dir=media_dir / "empty_cutouts",
                )
            self.assertIn("procedural_archival:2", source)
            self.assertEqual(len(scenes), 2)
            self.assertNotEqual(scenes[0]["cutoutShape"], scenes[1]["cutoutShape"])
            self.assertEqual(scenes[0]["assetSource"], "procedural_archival+detail_plate")
            self.assertTrue((media_dir / "insert_0.jpg").exists())
            self.assertTrue((media_dir / "insert_1.jpg").exists())

    def test_prepare_artwork_scenes_artwork_mode_skips_inserts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            media_dir = Path(tmp)
            scenes, _ = renderer._prepare_artwork_scenes(
                self._sample_shots()[:1],
                {"color_palette": SAMPLE_PALETTE},
                cf_account_id="",
                cf_api_token="",
                vw=360,
                vh=640,
                fw=576,
                fh=1024,
                media_dir=media_dir,
                asset_mode="artwork",
            )
            self.assertNotIn("foregroundSrc", scenes[0])
            self.assertFalse((media_dir / "insert_0.jpg").exists())

    def test_renderer_run_emits_collage_props_and_validates_reuse_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remotion_dir = root / "remotion"
            (remotion_dir / "node_modules" / "remotion").mkdir(parents=True)
            (remotion_dir / "render.mjs").write_text("// stub", encoding="utf-8")
            mastered_wav = root / "hook_mastered.wav"
            mastered_wav.write_bytes(b"RIFF")
            props_path = root / "output" / "remotion_props.json"
            out_mp4 = root / "output" / "reel.mp4"

            plan = {
                "aspect_ratio_mode": "full_9_16",
                "asset_mode": "collage_editorial",
                "frame_style": "ornate_gold",
                "color_palette": SAMPLE_PALETTE,
                "font_pairing": {"display_font": "Cormorant Garamond", "body_font": "Plus Jakarta Sans"},
                "shots": self._sample_shots(),
            }

            with (
                patch("agents.renderer.probe_duration", return_value=6.0),
                patch("agents.renderer.detect_beats", return_value=([0.0, 1.5, 3.0, 4.5], "mock")),
                patch("agents.renderer._encode_audio_for_remotion", side_effect=lambda src, dur, dst: dst.write_bytes(b"m4a")),
                patch("agents.renderer._fetch_public_domain_museum_art", return_value=[]),
                patch("agents.renderer.shutil.which", return_value="/usr/bin/node"),
                patch("agents.renderer.subprocess.run") as mock_sub,
                patch("agents.renderer._verify_video", return_value={"path": str(out_mp4), "duration_sec": 7.4}),
            ):
                # Reduce generated paper texture cost in unit test by keeping full_9_16 mocked via smaller viewport? No, real 1080x1920 takes <0.3s.
                res = renderer.run(
                    track_info={"title": "Test Song", "artist": "Test Artist"},
                    metaphor_plan={},
                    hook_plan={"micro_hook_text": "wait for this line", "micro_hook_duration_sec": 1.8},
                    creative_plan=plan,
                    output_path=out_mp4,
                    tmp_dir=root / "tmp",
                    mastered_audio_path=mastered_wav,
                    clips_dir=root / "no_clips",
                    remotion_dir=remotion_dir,
                    props_out_path=props_path,
                    render_config={"asset_mode": "collage_editorial", "paper_texture_opacity": 0.22},
                    reuse_existing_media=False,
                )
                self.assertEqual(mock_sub.call_count, 1)
                props = json.loads(props_path.read_text(encoding="utf-8"))
                self.assertEqual(props["assetMode"], "collage_editorial")
                self.assertEqual(props["paperTextureSrc"], "media/paper_texture.jpg")
                self.assertAlmostEqual(props["paperTextureOpacity"], 0.22, places=3)
                self.assertEqual(props["frameStyle"], "ornate_gold")
                self.assertTrue(props["enableCollageFrames"])
                self.assertEqual(props["fontPairing"]["script_font"], "Pinyon Script")
                self.assertEqual(props["fontPairing"]["display_condensed_font"], "Bodoni Moda")
                self.assertTrue((remotion_dir / "public" / "media" / "paper_texture.jpg").exists())
                self.assertEqual(res["asset_mode"], "collage_editorial")

                # Re-running with reuse_existing_media=True reuses staged collage assets
                res2 = renderer.run(
                    track_info={"title": "Test Song", "artist": "Test Artist"},
                    metaphor_plan={},
                    hook_plan={"micro_hook_text": "wait for this line", "micro_hook_duration_sec": 1.8},
                    creative_plan=plan,
                    output_path=out_mp4,
                    tmp_dir=root / "tmp",
                    mastered_audio_path=mastered_wav,
                    clips_dir=root / "no_clips",
                    remotion_dir=remotion_dir,
                    props_out_path=props_path,
                    render_config={"asset_mode": "collage_editorial", "paper_texture_opacity": 0.22},
                    reuse_existing_media=True,
                )
                self.assertTrue(res2["visual_source"].endswith(":reused"))

                # Deleting a midground insert invalidates the reuse cache cleanly
                (remotion_dir / "public" / "media" / "insert_0.jpg").unlink()
                res3 = renderer.run(
                    track_info={"title": "Test Song", "artist": "Test Artist"},
                    metaphor_plan={},
                    hook_plan={"micro_hook_text": "wait for this line", "micro_hook_duration_sec": 1.8},
                    creative_plan=plan,
                    output_path=out_mp4,
                    tmp_dir=root / "tmp",
                    mastered_audio_path=mastered_wav,
                    clips_dir=root / "no_clips",
                    remotion_dir=remotion_dir,
                    props_out_path=props_path,
                    render_config={"asset_mode": "collage_editorial", "paper_texture_opacity": 0.22},
                    reuse_existing_media=True,
                )
                self.assertFalse(res3["visual_source"].endswith(":reused"))
                self.assertTrue((remotion_dir / "public" / "media" / "insert_0.jpg").exists())

    def test_creative_director_emits_collage_and_mixed_font_defaults(self) -> None:
        playbook = {
            "brand_handle": "lyrisongs",
            "archetypes": [
                {
                    "id": "dark_academia_gothic",
                    "name": "Dark Academia / Gothic Frames",
                    "mood_tags": ["moody", "gothic"],
                    "color_palette": SAMPLE_PALETTE,
                    "art_direction_prompt": "obsidian and antique gold chiaroscuro",
                    "typography_pair": {"display_font": "Cormorant Garamond", "body_font": "Plus Jakarta Sans"},
                    "pacing": {"transition_style": "whip_blur"},
                }
            ],
        }
        plan = creative_director.run(
            track_info={"title": "Echo", "artist": "A", "mood_hint": "moody", "energy_level": "moody", "language": "English"},
            metaphor_plan={
                "emotional_arc": "quiet longing",
                "phrases": [
                    {"start_sec": 0.0, "end_sec": 2.5, "duration_sec": 2.5, "lyric": "hold the silence", "metaphor_concept": "brass pocket watch in dusk"}
                ],
            },
            hook_plan={"opening_transition": "flash_white"},
            playbook=playbook,
            history={"reels": []},
            gemini_api_key="",
        )
        self.assertEqual(plan["asset_mode"], "collage_editorial")
        self.assertEqual(plan["frame_style"], "ornate_gold")
        self.assertEqual(plan["font_pairing"]["script_font"], "Pinyon Script")
        self.assertEqual(plan["font_pairing"]["display_condensed_font"], "Bodoni Moda")
        self.assertIn("editorial archival collage", plan["shots"][0]["flux_prompt"].lower())
        self.assertIn("no text", plan["shots"][0]["flux_prompt"].lower())

    def test_remotion_layer_order_and_outro_watermark_fix(self) -> None:
        src = (ROOT / "remotion" / "src" / "LyricReel.tsx").read_text(encoding="utf-8")
        # Ensure PhraseTypography sits BELOW foreground particles, light leak, paper texture, grain, vignette, and EditorialFrameOverlay
        stage_start = src.index("const renderStageInner = () => (")
        stage_block = src[stage_start : src.index("return (\n    <AbsoluteFill style={{ backgroundColor: palette.bg", stage_start)]
        idx_scene = stage_block.index("<SceneLayer")
        idx_lyrics = stage_block.index("<PhraseTypography")
        idx_particles = stage_block.index("<ParticleField")
        idx_paper = stage_block.index("props.paperTextureSrc")
        idx_grain = stage_block.index("grain-${grainSeed}")
        idx_vignette = stage_block.index("vignetteStrength.toFixed(2)")
        idx_frame = stage_block.index("<EditorialFrameOverlay")
        self.assertLess(idx_scene, idx_lyrics)
        self.assertLess(idx_lyrics, idx_particles)
        self.assertLess(idx_lyrics, idx_paper)
        self.assertLess(idx_lyrics, idx_grain)
        self.assertLess(idx_lyrics, idx_vignette)
        self.assertLess(idx_lyrics, idx_frame)

        # Outro watermark fix intact across all aspect modes and foreground frame
        self.assertIn("const hidePersistentChrome = outroOpacity > 0.01 || t >= outroStart - 0.02;", src)
        self.assertGreaterEqual(src.count("!hidePersistentChrome && outroOpacity <= 0.005"), 4)
        self.assertGreaterEqual(src.count("!hidePersistentChrome"), 5)

        # Ensure no conditional useMemo hook inside PhraseTypography
        phrase_start = src.index("const PhraseTypography:")
        phrase_end = src.index("const RotatePhoneBadge:")
        self.assertNotIn("useMemo(", src[phrase_start:phrase_end])

    def test_flux_429_short_circuits_and_falls_back_to_unsplash(self) -> None:
        unsplash_bg = Image.open(BytesIO(_make_jpeg_bytes(420, 620, (80, 55, 45))))
        with tempfile.TemporaryDirectory() as tmp:
            media_dir = Path(tmp)
            resp_429 = _mock_response(429, json_data={"errors": [{"message": "Rate limit exceeded"}]})
            with (
                patch("agents.renderer.requests.post", return_value=resp_429) as mock_post,
                patch(
                    "agents.renderer._fetch_editorial_stock_image",
                    return_value=[(unsplash_bg, "unsplash:u1")],
                ) as mock_ed,
                patch("agents.renderer._fetch_public_domain_museum_art", return_value=[]),
            ):
                scenes, source = renderer._prepare_artwork_scenes(
                    self._sample_shots(),
                    {"color_palette": SAMPLE_PALETTE},
                    cf_account_id="acct",
                    cf_api_token="tok",
                    vw=360,
                    vh=640,
                    fw=576,
                    fh=1024,
                    media_dir=media_dir,
                    asset_mode="artwork",
                    unsplash_key="u-secret",
                    cutouts_dir=media_dir / "no_cutouts",
                )
            # Only 1 FLUX request across 2 shots because 429 short-circuits immediately
            self.assertEqual(mock_post.call_count, 1)
            self.assertGreaterEqual(mock_ed.call_count, 1)
            self.assertEqual(scenes[0]["assetSource"], "unsplash")
            self.assertIn("unsplash:", source)
            self.assertTrue((media_dir / "scene_0.jpg").exists())
            self.assertTrue((media_dir / "scene_1.jpg").exists())

    def test_local_cutouts_fallback_composites_non_blank_collage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            media_dir = tdir / "media"
            media_dir.mkdir(parents=True, exist_ok=True)
            cutouts_dir = tdir / "cutouts"
            cutouts_dir.mkdir(parents=True, exist_ok=True)
            cut_img = Image.new("RGBA", (320, 400), (0, 0, 0, 0))
            for y in range(60, 340):
                for x in range(80, 240):
                    cut_img.putpixel((x, y), (220, 185, 110, 235))
            cut_img.save(cutouts_dir / "sample_cutout.png", format="PNG")

            with (
                patch("agents.renderer._fetch_public_domain_museum_art", return_value=[]),
                patch("agents.renderer._fetch_editorial_stock_image", return_value=[]),
            ):
                scenes, source = renderer._prepare_artwork_scenes(
                    self._sample_shots()[:1],
                    {"color_palette": SAMPLE_PALETTE},
                    cf_account_id="",
                    cf_api_token="",
                    vw=360,
                    vh=640,
                    fw=576,
                    fh=1024,
                    media_dir=media_dir,
                    asset_mode="collage_editorial",
                    cutouts_dir=cutouts_dir,
                )
            self.assertIn("local_cutout:1", source)
            self.assertEqual(scenes[0]["assetSource"], "local_cutout+local_cutout")
            self.assertTrue((media_dir / "scene_0.jpg").exists())
            self.assertTrue((media_dir / "insert_0.jpg").exists())

    def test_starter_assets_and_readmes_exist(self) -> None:
        required = [
            ROOT / "assets" / "textures" / "film_grain_overlay.png",
            ROOT / "assets" / "textures" / "warm_light_leak.png",
            ROOT / "assets" / "textures" / "torn_edge_vignette.png",
            ROOT / "assets" / "sfx" / "whoosh.wav",
            ROOT / "assets" / "sfx" / "riser.wav",
            ROOT / "assets" / "sfx" / "paper_flip.wav",
            ROOT / "assets" / "sfx" / "sub_hit.wav",
            ROOT / "assets" / "cutouts" / "README.md",
            ROOT / "assets" / "trending_ref" / "README.md",
        ]
        for path in required:
            self.assertTrue(path.exists(), f"Missing starter asset: {path}")
            self.assertGreater(path.stat().st_size, 100, f"Starter asset unexpectedly tiny: {path}")


if __name__ == "__main__":
    unittest.main()
