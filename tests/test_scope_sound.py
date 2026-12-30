"""The sound a scope page plays: finished sweeps from the server."""
import threading
import time
import unittest
import urllib.request
from unittest.mock import patch

import numpy as np

import scope_picture
import web_service
from scope_out import Scope, marker_window
from scope_sweeps import warm
from tests.test_scope_pages import Bake, portrait

TUNING = scope_picture.Tuning(2.2, 2.0, 0.02, 0.0, False, 0, False)


def lit_x(sweeps):
    """Sweeps without their marker, back at -1..1."""
    return np.concatenate([s[12:] for s in sweeps]) / 32767.0


class SoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warm()                      # a picture goes stale while code compiles

    def setUp(self):
        self.bake = Bake(portrait())
        self.source = scope_picture.PictureSource([self.bake], [None], "raster")

    def show(self, key=0, tuning=TUNING):
        self.source.offer(self.bake, None, 0, key, tuning)

    def sound(self, mode, **options):
        return scope_picture.Sound(self.source, mode, marker=marker_window(12), **options)

    def test_every_mode_is_800_samples_a_sweep_with_one_trigger(self):
        for mode in scope_picture.MODES:
            self.show()
            sound = self.sound(mode)
            sweeps = [sound.sweep() for _ in range(12)]
            with self.subTest(mode):
                for sweep in sweeps:
                    self.assertEqual((sweep.shape, sweep.dtype), ((800, 2), np.int16))
                    x = sweep[:, int(mode == "yt")] / 32767.0
                    self.assertEqual(np.count_nonzero((x[:-1] < .95) & (x[1:] >= .95)), 1)
                self.assertFalse(np.array_equal(sweeps[0], sweeps[1]))

    def test_modes_sound_different_and_mono_is_the_x_channel(self):
        self.show()
        heard = {m: self.sound(m).sweep() for m in ("raster", "vector", "stochastic",
                                                    "stipple", "yt")}
        self.assertEqual(len({v.tobytes() for v in heard.values()}), 5)
        mono = self.sound("raster", channels=1).sweep()
        np.testing.assert_array_equal(mono[:, 0], heard["raster"][:, 0])

    def test_a_new_picture_is_in_the_very_next_sweep(self):
        left = np.zeros((128, 96), np.uint8)
        left[:, :48] = 220
        self.bake = Bake(left)
        self.source = scope_picture.PictureSource([self.bake], [None], "raster")
        self.show()
        sound = self.sound("raster")
        self.assertLess((lit_x([sound.sweep()])[:, 0] > 0).mean(), .1)
        self.bake = Bake(left[:, ::-1].copy())
        self.show(key=1)
        self.assertGreater((lit_x([sound.sweep()])[:, 0] > 0).mean(), .9)

    def test_y_t_is_upright_and_two_sweeps_make_the_picture(self):
        top_left = np.zeros((128, 96), np.uint8)
        top_left[:64, :48] = 220
        self.bake = Bake(top_left)
        self.source = scope_picture.PictureSource([self.bake], [None], "yt")
        self.show()
        sound = self.sound("yt", channels=1)
        for _ in range(4):
            x = lit_x([sound.sweep()])[:, 0]
            self.assertGreater((x[20:374] > -.02).mean(), .95)     # up, on the left
            self.assertTrue((x[414:] < -.9).all())                 # dark, on the right

    def test_y_t_in_stereo_is_the_same_picture_as_raster_on_an_xy_scope(self):
        picture = portrait().copy()
        picture[:64, 48:] = 0                   # nothing like its mirror image
        self.bake = Bake(picture)
        self.source = scope_picture.PictureSource([self.bake], [None], "raster")

        def screen(mode):
            self.show()
            sound = self.sound(mode, trim=.02)
            at = lit_x([sound.sweep() for _ in range(12)])
            at = at[np.abs(at[:, 1]) < .901]
            return np.histogram2d(at[:, 1], at[:, 0], bins=24, range=[[-.9, .9]] * 2)[0]

        raster, yt = screen("raster"), screen("yt")
        likeness = lambda picture: np.corrcoef(raster.ravel(), picture.ravel())[0, 1]
        self.assertGreater(likeness(yt), .7)
        for other in (yt.T, yt[::-1], yt[:, ::-1], np.rot90(yt), np.rot90(yt, -1)):
            self.assertGreater(likeness(yt), likeness(other) + .1)

    def test_no_picture_is_none_and_a_dark_one_is_silence(self):
        self.assertIsNone(self.sound("raster").sweep())
        self.bake = Bake(np.zeros((128, 96), np.uint8))
        self.source = scope_picture.PictureSource([self.bake], [None], "raster")
        self.show()
        self.assertFalse(lit_x([self.sound("raster").sweep()]).any())

    def test_live_images_can_be_heard_too(self):
        source = scope_picture.OutputPictures()
        with patch.object(Scope, "_luma", {"seq": 3, "data": portrait()}), \
                patch.object(Scope, "want_tap"):
            for mode in scope_picture.MODES:
                sweep = scope_picture.Sound(source, mode).sweep()
                self.assertGreater(np.ptp(sweep[:, 0].astype(int)), 20_000, mode)


class SoundStreamTests(unittest.TestCase):
    def test_real_time_and_every_picture_over_http(self):
        # 30 pictures a second, each a bar somewhere else.
        bakes = []
        for at in range(16):
            picture = np.zeros((128, 96), np.uint8)
            picture[:, 6 * at:6 * at + 6] = 220
            bakes.append(Bake(picture))
        source = scope_picture.PictureSource([bakes[0]], [None], "raster")
        stop = threading.Event()

        def show():
            began = time.monotonic()
            for turn in range(10_000):
                source.offer(bakes[turn % 16], None, 0, turn, TUNING)
                if stop.wait(max(0, began + (turn + 1) / 30 - time.monotonic())):
                    return

        server = web_service.ThreadedTCPServer(("127.0.0.1", 0), web_service.MonitorHandler)
        with patch.object(scope_picture, "current", source):
            for run in (show, server.serve_forever):
                threading.Thread(target=run, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}/scope/sound?mode=raster&trim=0"
                with urllib.request.urlopen(url, timeout=5) as reply:
                    reply.read(20 * 3200)                    # compile, settle
                    began = time.monotonic()
                    data = reply.read(120 * 3200)
                    took = time.monotonic() - began
            finally:
                stop.set(); server.shutdown(); server.server_close()
        self.assertAlmostEqual(took, 2.0, delta=.3)
        sweeps = np.frombuffer(data, "<i2").reshape(120, 800, 2)
        where = np.median(sweeps[:, 12:, 0], axis=1)
        self.assertGreaterEqual(np.count_nonzero(np.abs(np.diff(where)) > 500), 50)


if __name__ == "__main__":
    unittest.main()
