"""The received picture on a larger grid (animation_modem/enlarge.py)."""
import unittest

import numpy as np

from animation_modem.enlarge import reconstruct_pixels, without_halos
from tools.modem_gl_viewer import tv_planes, tv_scale

EDGE = np.full((80, 104), -.9, np.float32)
EDGE[:, 50:] = .9
PLAIN = np.zeros((40, 52), np.float32)


class EnlargeTests(unittest.TestCase):
    def test_an_edge_gets_no_ripples(self):
        for scale in (1, 2, 4, 7.5):
            size = round(80*scale), round(104*scale)
            with self.subTest(scale=scale):
                luma = reconstruct_pixels(EDGE, size)
                self.assertEqual(luma.shape, size)
                # (only the way from one pixel to the next is in between)
                np.testing.assert_allclose(luma[:, :int(47*scale)], -.9, atol=1e-5)
                np.testing.assert_allclose(luma[:, int(53*scale)+1:], .9, atol=1e-5)

    def test_nothing_goes_beyond_the_received_pixels(self):
        rng = np.random.default_rng(5)
        plane = rng.uniform(-1, 1, (60, 80)).astype(np.float32)
        big = reconstruct_pixels(plane, (240, 320))
        self.assertLessEqual(float(big.max()), float(plane.max()))
        self.assertGreaterEqual(float(big.min()), float(plane.min()))

    def test_tv_view_is_four_times_and_colour_half_of_that(self):
        shown = tv_planes((EDGE, PLAIN, PLAIN))
        self.assertEqual([plane.shape for plane in shown],
                         [(320, 416), (80, 104), (80, 104)])
        for plane in shown:
            self.assertEqual(plane.dtype, np.float32)
            self.assertTrue(plane.flags.c_contiguous)
        np.testing.assert_allclose(shown[1], 0, atol=1e-6)

    def test_a_larger_picture_is_enlarged_less(self):
        for shape, scale in (((180, 240), 4), ((240, 320), 4), ((360, 480), 3),
                             ((480, 360), 3), ((480, 640), 2), ((640, 480), 2)):
            self.assertEqual(tv_scale(*shape), scale, shape)
        plane = np.random.default_rng(1).uniform(-1, 1, (48, 64)).astype(np.float32)
        same = reconstruct_pixels(plane, plane.shape)
        np.testing.assert_array_equal(same, plane)
        self.assertIsNot(same, plane)

    def test_a_single_bright_pixel_is_detail_and_stays(self):
        dot = np.full((80, 104), -.5, np.float32)
        dot[40, 50] = .5
        shown = tv_planes((dot, PLAIN, PLAIN))[0]
        # (four times is even: no sample falls on the pixel's very middle)
        self.assertGreater(float(shown.max()), .44)
        np.testing.assert_allclose(shown[:140], -.5, atol=1e-5)

    def test_halos_go_and_faint_detail_stays(self):
        rng = np.random.default_rng(3)
        faint = rng.normal(0, .06, (80, 104)).astype(np.float32)
        # Without a strong edge near it nothing changes, however faint.
        calm = np.clip(faint, -.15, .15)
        np.testing.assert_array_equal(without_halos(calm), calm)
        # Beside one, the same faint pattern is evened out; the edge stays.
        edge = np.where(np.arange(104) < 52, -.8, .8).astype(np.float32)
        clean = without_halos(edge+calm)
        near = np.s_[4:-4, 49:52]
        self.assertLess(np.std(clean[near]), .6*np.std((edge+calm)[near]))
        self.assertGreater(float((clean[:, 52]-clean[:, 51]).mean()), 1.5)
        np.testing.assert_array_equal(clean[:, :48], (edge+calm)[:, :48])


if __name__ == '__main__':
    unittest.main()
