"""Unit tests for Google Drive reference downloader compatibility, logging, and synthesis resilience."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from agents import reference_synthesizer as rs


class DriveDownloaderTests(unittest.TestCase):
    def test_normalize_drive_folder_url(self) -> None:
        self.assertEqual(
            rs._normalize_drive_folder_url(
                "https://drive.google.com/drive/u/0/folders/1DmVckhdWaXGH1tLp8goBDd7r6mmit8Fc?usp=sharing"
            ),
            "https://drive.google.com/drive/folders/1DmVckhdWaXGH1tLp8goBDd7r6mmit8Fc",
        )
        self.assertEqual(
            rs._normalize_drive_folder_url("1DmVckhdWaXGH1tLp8goBDd7r6mmit8Fc"),
            "https://drive.google.com/drive/folders/1DmVckhdWaXGH1tLp8goBDd7r6mmit8Fc",
        )

    def test_gdown_v7_signature_omits_remaining_ok_and_isolates_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td)
            seen_list_kwargs: dict = {}

            # Matches gdown 7.x signature (no remaining_ok parameter).
            def fake_download_folder(
                url=None,
                output=None,
                quiet=False,
                use_cookies=True,
                skip_download=False,
                timeout=None,
                retries=0,
            ):
                seen_list_kwargs.update(
                    {"url": url, "output": output, "quiet": quiet, "skip_download": skip_download, "timeout": timeout, "retries": retries}
                )
                return [
                    SimpleNamespace(id="id_ok", path="Screenrecording_1.mp4", local_path=str(target / "Screenrecording_1.mp4")),
                    SimpleNamespace(id="id_upper", path="Screenrecording_2.MP4", local_path=str(target / "Screenrecording_2.MP4")),
                    SimpleNamespace(id="id_mov", path="clip.mov", local_path=str(target / "clip.mov")),
                    SimpleNamespace(id="id_txt", path="notes.txt", local_path=str(target / "notes.txt")),
                    SimpleNamespace(id="id_html", path="quota_block.mp4", local_path=str(target / "quota_block.mp4")),
                    SimpleNamespace(id="id_tiny", path="tiny.mp4", local_path=str(target / "tiny.mp4")),
                    SimpleNamespace(id="id_fail", path="broken.mp4", local_path=str(target / "broken.mp4")),
                    SimpleNamespace(id="id_trav", path="../escape.mp4", local_path=str(target / "escape.mp4")),
                ]

            def fake_download(id=None, output=None, quiet=False, resume=False, use_cookies=True, timeout=None, retries=0):
                out_path = Path(output)
                if id in {"id_ok", "id_upper", "id_mov", "id_trav"}:
                    out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 25_000)
                    return str(out_path)
                if id == "id_html":
                    out_path.write_bytes(b"<!DOCTYPE html><html>quota exceeded</html>" + b" " * 25_000)
                    return str(out_path)
                if id == "id_tiny":
                    out_path.write_bytes(b"tiny")
                    return str(out_path)
                raise RuntimeError("HTTP 403 Forbidden: quota exceeded")

            fake_gdown = SimpleNamespace(
                __version__="7.0.1",
                download_folder=fake_download_folder,
                download=fake_download,
            )
            buf = StringIO()
            with mock.patch.dict(sys.modules, {"gdown": fake_gdown}), redirect_stdout(buf):
                found = rs._download_drive_folder(
                    "https://drive.google.com/drive/folders/1DmVckhdWaXGH1tLp8goBDd7r6mmit8Fc?usp=sharing",
                    target,
                )

            out = buf.getvalue()
            names = sorted(p.name for p in found)
            self.assertEqual(names, ["Screenrecording_1.mp4", "Screenrecording_2.MP4", "clip.mov", "escape.mp4"])
            self.assertFalse((target.parent / "escape.mp4").exists())
            self.assertIn("gdown=7.0.1", out)
            self.assertIn("Drive SKIPPED 'notes.txt'", out)
            self.assertIn("Google Drive returned HTML instead of video", out)
            self.assertIn("downloaded file too small", out)
            self.assertIn("quota exceeded", out)
            self.assertIn("ok=4, cached=0, skipped=1, failed=3 (listed=8)", out)
            self.assertTrue(seen_list_kwargs["skip_download"])

    def test_gdown_v5_signature_keeps_remaining_ok_and_fallback_bulk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td)
            calls: list[dict] = []

            def fake_download_folder(url=None, output=None, quiet=False, remaining_ok=False, skip_download=False):
                calls.append({"remaining_ok": remaining_ok, "skip_download": skip_download, "quiet": quiet})
                if skip_download:
                    raise RuntimeError("listing disabled")
                (target / "bulk.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 25_000)
                return [str(target / "bulk.mp4")]

            fake_gdown = SimpleNamespace(__version__="5.2.0", download_folder=fake_download_folder, download=lambda **_: "")
            buf = StringIO()
            with mock.patch.dict(sys.modules, {"gdown": fake_gdown}), redirect_stdout(buf):
                found = rs._download_drive_folder("https://drive.google.com/drive/folders/1DmVckhdWaXGH1tLp8goBDd7r6mmit8Fc", target)

            self.assertEqual([p.name for p in found], ["bulk.mp4"])
            self.assertEqual(len(calls), 2)
            self.assertTrue(calls[0]["remaining_ok"])
            self.assertTrue(calls[0]["skip_download"])
            self.assertTrue(calls[1]["remaining_ok"])
            self.assertFalse(calls[1]["skip_download"])
            self.assertIn("falling back to bulk download_folder", buf.getvalue())

    def test_probe_video_specs_uses_avg_fps_for_android_vfr(self) -> None:
        fake_ffprobe = json.dumps(
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1080,
                        "height": 2400,
                        "r_frame_rate": "90000/1",
                        "avg_frame_rate": "60000/1001",
                    }
                ],
                "format": {"duration": "16.16"},
            }
        )
        with mock.patch.object(rs.shutil, "which", return_value="/usr/bin/ffprobe"), mock.patch.object(
            rs.subprocess, "check_output", return_value=fake_ffprobe
        ):
            specs = rs._probe_video_specs(Path("dummy.mp4"))
        self.assertEqual(specs["fps"], 59.94)
        self.assertEqual(specs["width"], 1080)
        self.assertEqual(specs["height"], 2400)
        self.assertEqual(specs["duration_sec"], 16.16)

    def test_run_skips_corrupt_video_and_synthesizes_valid_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            refs_dir = root / "assets" / "references"
            refs_dir.mkdir(parents=True)
            pb_path = root / "data" / "master_playbook.json"
            pb_path.parent.mkdir(parents=True)
            pb_path.write_text(json.dumps({"version": 1, "source_count": 0}), encoding="utf-8")

            bad = refs_dir / "corrupt.mp4"
            good = refs_dir / "Screenrecording_good.MP4"
            bad.write_bytes(b"not a video" * 3000)
            good.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 25_000)

            def fake_probe(vp: Path) -> dict:
                if vp.name == "corrupt.mp4":
                    raise RuntimeError("Invalid data found when processing input")
                return {"width": 1080, "height": 1920, "duration_sec": 15.0, "fps": 30.0, "aspect_ratio": "9:16"}

            buf = StringIO()
            with (
                mock.patch.object(rs.shutil, "which", return_value="/usr/bin/ffprobe"),
                mock.patch.object(rs, "_probe_video_specs", side_effect=fake_probe),
                mock.patch.object(rs, "_estimate_avg_cut_length", return_value=(2.1, 6)),
                mock.patch.object(rs, "_extract_keyframes", return_value=[]),
                mock.patch.object(
                    rs,
                    "_analyze_frame_stats",
                    return_value={"brightness": 0.32, "contrast": 0.24, "letterbox_fraction": 0.0, "dominant_hex": ["#111111"]},
                ),
                redirect_stdout(buf),
            ):
                res = rs.run(
                    references_dir=refs_dir,
                    playbook_out_path=pb_path,
                    cache_dir=root / ".cache/kf",
                    drive_cache_dir=root / ".cache/drive",
                    drive_folder_url="",
                    gemini_api_key="",
                )

            self.assertEqual(res["source_count"], 1)
            saved = json.loads(pb_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["source_count"], 1)
            self.assertEqual(saved["references_analyzed"][0]["filename"], "Screenrecording_good.MP4")
            self.assertIn("SKIPPED 'corrupt.mp4'", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
