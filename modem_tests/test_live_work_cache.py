"""Capture-cache invalidation and fused callback ownership/metering checks."""
import unittest

import numpy as np

from animation_modem.input_kernels import select_and_measure
from tools.modem_frame_cache import PreparedFrameCache, preparation_settings
from tools.modem_capture import FilePlayback


class FrameCacheTests(unittest.TestCase):
    def test_paused_playback_keeps_picture_generation_and_seek_replaces_it(self):
        def open_reader(start):
            return lambda: np.full((2, 3, 3), int(start)+1, np.uint8)
        playback = FilePlayback(open_reader, duration=20, fps=1, idle=0)
        try:
            first = playback()
            generation = playback.picture_generation
            playback.pause()
            self.assertIs(playback(), first)
            self.assertEqual(playback.picture_generation, generation)
            playback.seek(5)
            changed = playback()
            self.assertGreater(playback.picture_generation, generation)
            self.assertIsNot(changed, first)
            np.testing.assert_array_equal(changed, 6)
        finally:
            playback.close()

    def test_generation_settings_and_source_identity_invalidate(self):
        cache = PreparedFrameCache()
        source = np.zeros((4, 4, 3), np.uint8)
        calls = []

        def compute():
            calls.append(True)
            return np.array([len(calls)], float), 2

        def prepare(frame=source, token=1, setting=(1.0,)):
            return cache.prepare(frame, token, setting, compute)

        self.assertIs(prepare(), prepare())
        self.assertEqual(len(calls), 1)
        prepare(token=2)                    # source may reuse the same array
        prepare(token=2, setting=(1.1,))   # tone changes on a paused picture
        prepare(frame=source.copy(), token=2, setting=(1.1,))
        prepare(token=None)
        prepare(token=None)
        self.assertEqual(len(calls), 6)

    def test_every_setting_is_in_the_key(self):
        key = preparation_settings(1.0, 1.0)
        self.assertEqual(key, preparation_settings(1.0, 1.0))
        for changed in (preparation_settings(1.1, 1.0),
                        preparation_settings(1.0, .9),
                        preparation_settings(1.0, 1.0, rotation=90),
                        preparation_settings(1.0, 1.0, mirror=True),
                        preparation_settings(1.0, 1.0, preview=True)):
            self.assertNotEqual(key, changed)


class InputMeterTests(unittest.TestCase):
    def test_selected_samples_are_owned_and_metering_matches_float64_reference(self):
        rng = np.random.default_rng(3141)
        for count in (1, 128, 1024):
            raw = rng.normal(size=(count, 8)).astype(np.float32)
            for channels in ((0,), (0, 1), (5, 2)):
                with self.subTest(count=count, channels=channels):
                    block, peak, rms, active = select_and_measure(raw, channels)
                    expected = raw[:, channels].astype(float)
                    np.testing.assert_array_equal(block, expected.astype(np.float32))
                    np.testing.assert_array_equal(peak, np.max(np.abs(expected), axis=0))
                    np.testing.assert_allclose(rms, np.sqrt(np.mean(expected*expected, axis=0)),
                                               rtol=2e-15, atol=0)
                    self.assertEqual(active, bool(np.max(np.abs(expected)) > 1e-5))
                    saved = block.copy()
                    raw[:] += 1
                    np.testing.assert_array_equal(block, saved)

    def test_activity_threshold_and_nonfinite_samples_keep_existing_policy(self):
        for value, expected in ((0, False), (1e-6, False), (.01, True),
                                (np.nan, False), (np.inf, True)):
            block = np.zeros((16, 2), np.float32)
            block[0, 0] = value
            _, peak, rms, active = select_and_measure(block, (0, 1))
            self.assertEqual(active, expected)
            if np.isnan(value):
                self.assertTrue(np.isnan(peak[0]))
                self.assertTrue(np.isnan(rms[0]))


if __name__ == '__main__':
    unittest.main()
