"""Sweeps for a real scope: what several of them add up to at 48 kHz."""
import unittest

import cv2
import numpy as np

from scope_sweeps import Sweeps, fusion_order
from tests.test_scope_pages import portrait

NAMES = {"r": "raster", "v": "vector", "s": "stochastic", "d": "stipple"}


def play(order, rate=48_000, hz=60, sweeps=12, picture=None, **options):
    luma = (portrait() if picture is None else picture) / 255.0
    maker = Sweeps(seed=1)
    return [maker.emit(order[k % len(order)], luma, rate // hz, hz, key=0,
                       grid=(128, 96), levels=(0.0, 0.8), **options)
            for k in range(sweeps)]


def seen(traces):
    """Light where the beam was, softened to what the eye takes in."""
    light = np.zeros((128, 128))
    for trace in traces:
        # Between two samples the beam sheds its light along the way.
        for part in np.linspace(0, 1, 8, endpoint=False):
            at = trace[:-1] + part * np.diff(trace, axis=0)
            x = np.clip((at[:, 0] / .9 + 1) * 64, 0, 127).astype(int)
            y = np.clip((1 - at[:, 1] / .9) * 64, 0, 127).astype(int)
            np.add.at(light, (y, x), 1)
    return cv2.GaussianBlur(light, (0, 0), 3)


def likeness(light, picture):
    full = np.zeros((128, 128))
    full[:, 16:112] = (picture / 255.0) ** 2.2
    return np.corrcoef(light.ravel(), cv2.GaussianBlur(full, (0, 0), 3).ravel())[0, 1]


class SweepTests(unittest.TestCase):
    def test_a_fifth_of_a_second_at_48_khz_looks_like_the_picture(self):
        for name, order, least in (
                ("raster", "r", .9), ("stochastic", "s", .85), ("stipple", "d", .9),
                ("fusion", fusion_order("vrs"), .8), ("mix", "vrsrdr", .8)):
            with self.subTest(name):
                traces = play([NAMES[c] for c in order])
                self.assertTrue(all(t.shape == (800, 2) for t in traces))
                self.assertLessEqual(max(np.abs(t).max() for t in traces), .901)
                self.assertGreater(likeness(seen(traces), portrait()), least)

    def test_the_card_does_not_change_the_picture(self):
        for mode in ("raster", "stochastic", "stipple", "vector"):
            slow, fast = (seen(play([mode], rate)) for rate in (44_100, 192_000))
            with self.subTest(mode):
                self.assertGreater(np.corrcoef(slow.ravel(), fast.ravel())[0, 1], .9)

    def test_raster_returns_to_what_is_missing(self):
        # After a picture lit only on the left, an even one gets its right first.
        half, even = np.zeros((128, 96)), np.full((128, 96), .8)
        half[:, :48] = .8
        maker = Sweeps(seed=1)
        def right(picture, key):
            trace = maker.emit("raster", picture, 800, 60, key=key,
                               grid=(128, 96), levels=(0.0, 1.0))
            return (trace[:, 0] > 0).mean()
        for _ in range(6):
            right(half, 0)
        first = right(even, 1)
        self.assertGreater(first, .7)
        for _ in range(30):
            right(even, 1)
        self.assertAlmostEqual(np.mean([right(even, 1) for _ in range(4)]), .5, delta=.05)

    def test_sweeps_share_the_picture(self):
        traces = play(["raster"], sweeps=8)
        lines = [set(np.round((.9 - t[:, 1]) / .9 * 64 - .5).astype(int)) for t in traces]
        for k in range(4):                               # each has its own lines
            for other in range(k):
                self.assertFalse(lines[k] & lines[other])
        self.assertGreater(len(set().union(*lines[:4])), 90)
        self.assertEqual(lines[0], lines[4])
        self.assertFalse(np.array_equal(traces[0], traces[4]))   # other points
        dots = play(["stipple"], sweeps=2)
        self.assertFalse(np.array_equal(*dots))

    def test_the_walk_gives_more_light_to_brighter_parts(self):
        picture = np.zeros((128, 96), np.uint8)
        picture[:, :48], picture[:, 48:] = 230, 163     # half the light, squared
        traces = np.concatenate(play(["stochastic"], sweeps=60, picture=picture,
                                     gamma=2.0))
        left = (traces[:, 0] < 0).mean()
        self.assertGreater(left, .6)            # exact proportion is 2/3
        self.assertLess(left, .85)

    def test_nothing_lit_draws_nothing(self):
        dark = np.zeros((128, 96), np.uint8)
        for mode in ("raster", "stochastic", "stipple"):
            self.assertIsNone(play([mode], sweeps=1, picture=dark)[0], mode)

    def test_fusion_takes_whole_turns(self):
        self.assertEqual(fusion_order("vrs"), ["r", "s", "r", "v"])
        self.assertEqual(fusion_order("sv"), ["s", "v"])
        self.assertEqual(fusion_order("r"), ["r"])


if __name__ == "__main__":
    unittest.main()
