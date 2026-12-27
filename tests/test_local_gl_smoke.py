"""Local mode end to end, under Xvfb and Mesa software rendering: the window's
GL picture, and the pictures it hands the V7 sender (which, and how often).

Run with: .venv/bin/python -m unittest tests.test_local_gl_smoke -v
"""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SMOKE_RUNNER = ROOT / "tools" / "local_gl_smoke.py"


PICTURES = 90
FPS = 30.0


def _make_images(root):
    """Side-by-side (colour | mask) layers; every picture is recognisable."""
    ramp = np.linspace(0, 60, 120, dtype=np.uint8)[:, None]
    # Folder 0 is the resting face; the picker needs others to change to.
    for folder, channel, mask in ((root/"face"/"0_main", 0, 255),
                                  (root/"face"/"1_main", 0, 255),
                                  (root/"face"/"2_main", 0, 255),
                                  (root/"float"/"255_overlay", 2, 128)):
        folder.mkdir(parents=True)
        for index in range(PICTURES):
            layer = np.zeros((120, 160, 3), np.uint8)
            # The picture number is the brightness of one colour per layer.
            layer[:, :80, channel] = 20 + 2*index
            layer[:, :80, 1] = ramp
            layer[:, 80:] = mask
            Image.fromarray(layer).save(
                folder/f"frame_{index:03d}.jpg", quality=95, subsampling=0)


class LocalGLSmokeTests(unittest.TestCase):
    def _run(self, *options):
        """(report, delivered frames) of one bounded run of local mode."""
        xvfb_run = shutil.which("xvfb-run")
        if (not sys.platform.startswith("linux") or not xvfb_run or
                not shutil.which("xauth")):
            self.skipTest("requires Linux xvfb-run and Mesa GL")

        # Local mode performs its normal startup port check even though the
        # smoke runner disables listener startup.
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", 8888))
            except OSError:
                self.skipTest("local-mode monitor port 8888 is busy")

        tmp_root = ROOT / "tmp"
        tmp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="local-gl-smoke-",
                                         dir=tmp_root) as temp:
            work = Path(temp)
            source = work / f"source_{work.name}"
            source.mkdir()
            _make_images(source)
            result_path, frames_path = work/"result.json", work/"frames.npz"
            command = [
                xvfb_run, "-a", sys.executable, str(SMOKE_RUNNER),
                "--dir", str(source), "--seconds", "5",
                "--logs-dir", str(work/"logs"), "--result", str(result_path),
                "--frames", str(frames_path), "--fps", str(FPS), *options,
            ]
            suffix = f"{source.name}_local_None"
            try:
                run = subprocess.run(
                    command, cwd=ROOT, text=True, capture_output=True,
                    env=dict(os.environ, LIBGL_ALWAYS_SOFTWARE="1"), timeout=40)
                self.assertEqual(run.returncode, 0, run.stdout+"\n"+run.stderr)
                report = json.loads(result_path.read_text(encoding="utf-8"))
                frames = (dict(np.load(frames_path)) if frames_path.exists()
                          else None)
            finally:
                for cache_name in (f"folders_processed_{suffix}",
                                   f"generated_lists_{suffix}"):
                    shutil.rmtree(ROOT / "_cache" / cache_name,
                                  ignore_errors=True)
        self.assertTrue(report["gl_ready"], report)
        self.assertTrue(report["timer_expired"], report)
        return report, frames

    def test_the_window_shows_the_picture_with_gl(self):
        report, _ = self._run("--window")
        self.assertGreater(report["gl_composite"], 0, report)
        self.assertGreater(report["window_contrast"], 1.0, report)
        self.assertEqual(report["cpu_composite"], 0, report)

    def test_the_v7_sender_gets_the_right_pictures_at_the_rate_it_asked(self):
        report, got = self._run()
        self.assertTrue(report["offscreen_target"], report)
        self.assertEqual(report["bridge_frame_shape"], [120, 80, 3], report)
        # Nothing would read a GL frame drawn for the sender.
        self.assertEqual(report["gl_composite"], 0, report)

        # The rate: a second clock in the loop used to halve it.
        times = got["times"][len(got["times"])//4:]
        rate = (len(times)-1)/(times[-1]-times[0])
        self.assertGreater(rate, .8*FPS, report)
        self.assertLess(rate, 1.1*FPS, report)

        # The pictures: the face at 255 alpha under the overlay at 128, both
        # of them the picture the frame is stamped with.
        level = 20 + 2*got["indices"]
        red = got["frames"][..., 0].mean(axis=(1, 2))
        blue = got["frames"][..., 2].mean(axis=(1, 2))
        for name, seen, wanted in (("face", red, level*127/255),
                                   ("overlay", blue, level*128/255)):
            with self.subTest(layer=name):
                # One picture on is one level; a late load may stand in.
                exact = np.abs(seen-wanted) < .75
                self.assertGreater(exact.mean(), .8, (seen-wanted).round(1))


if __name__ == "__main__":
    unittest.main()
