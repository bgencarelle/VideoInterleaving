"""Which picture local mode shows, and how its two layers are combined."""
import unittest

import numpy as np

import renderer
from image_display import FIFOImageBufferPatched, next_picture
from settings import TOLERANCE


def reference_composite(main, floating, background):
    """Two side-by-side (colour | mask) layers over the background, by the
    definition: exact integer arithmetic, one layer at a time."""
    height, width = main.shape[0], main.shape[1]//2
    out = np.empty((height, width, 3), np.int64)
    out[:] = background
    for layer in (main, floating):
        colour = layer[:, :width].astype(np.int64)
        alpha = layer[:, width:, :1].astype(np.int64)
        out = (colour*alpha + out*(255-alpha))//255
    return out.astype(np.uint8)


class CompositeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.main, self.floating = rng.integers(0, 256, (2, 48, 64, 3), np.uint8)
        for layer in (self.main, self.floating):
            layer[:8, 32:] = 0          # fully transparent
            layer[8:16, 32:] = 255      # fully covered

    def test_both_layers_are_blended_exactly(self):
        got = renderer.composite_cpu(self.main, self.floating, True, True)
        np.testing.assert_array_equal(got, reference_composite(
            self.main, self.floating, renderer.BACKGROUND_COLOR))

    def test_transparent_and_covered_areas(self):
        got = renderer.composite_cpu(self.main, self.floating, True, True)
        self.assertTrue(np.all(got[:8] == renderer.BACKGROUND_COLOR))
        np.testing.assert_array_equal(got[8:16], self.floating[8:16, :32])

    def test_inputs_and_earlier_results_are_left_alone(self):
        kept = self.main.copy(), self.floating.copy()
        first = renderer.composite_cpu(self.main, self.floating, True, True)
        held = first.copy()
        renderer.composite_cpu(self.floating, self.main, True, True)
        np.testing.assert_array_equal(self.main, kept[0])
        np.testing.assert_array_equal(self.floating, kept[1])
        np.testing.assert_array_equal(first, held)


class PictureChoiceTests(unittest.TestCase):
    @staticmethod
    def _buffer(*indices):
        buffer = FIFOImageBufferPatched(max_size=15)
        for index in indices:
            buffer.update(index, (f'main {index}', f'float {index}', True, True))
        return buffer

    def test_the_wanted_picture_wins_whatever_order_loads_finish_in(self):
        for order in ((98, 99, 100, 101), (101, 100, 99, 98), (99, 101, 98, 100)):
            with self.subTest(order=order):
                self.assertEqual(self._buffer(*order).get(100),
                                 (100, 'main 100', 'float 100', True, True))

    def test_the_nearest_picture_stands_in_for_a_late_one(self):
        self.assertEqual(self._buffer(94, 95, 98).get(100)[0], 98)

    def test_nothing_beyond_the_tolerance_is_shown(self):
        self.assertIsNone(self._buffer(100-TOLERANCE-1).get(100))

    def test_loading_runs_ahead_of_playback_and_turns_at_the_ends(self):
        self.assertEqual(next_picture(5, 4, 10), 6)
        self.assertEqual(next_picture(5, 6, 10), 4)
        self.assertEqual(next_picture(0, 1, 10), 1)
        self.assertEqual(next_picture(9, 8, 10), 8)


if __name__ == '__main__':
    unittest.main()
