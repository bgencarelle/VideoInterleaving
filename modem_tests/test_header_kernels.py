"""The compiled input arithmetic against plain numpy."""
import unittest

import numpy as np

from animation_modem import resampling, transport3, v8, wire
from modem_tests.packets import stream


@unittest.skipUnless(*v8.available())
class InputKernelTests(unittest.TestCase):
    def test_compiled_sample_reads_match_numpy(self):
        rng = np.random.default_rng(3)
        for dtype in (np.float32, np.float64):
            for taps in (4, 16):
                samples = rng.standard_normal((4000, 2)).astype(dtype)
                # interior, fractional and both clamped edges
                positions = np.concatenate([
                    rng.uniform(-10, 4010, 500), [0., 3999., 1.5, 2000.25]])
                with self.subTest(dtype=dtype.__name__, taps=taps):
                    np.testing.assert_array_equal(
                        resampling._sample_at(samples, positions, taps),
                        resampling._sample_at_numpy(samples, positions, taps))

    def test_compiled_pulse_search_matches_numpy(self):
        packets = stream(range(3))
        rng = np.random.default_rng(4)
        signals = {
            'packets': packets,
            'slow': wire.speed_pulse_stream(packets, .8),    # refinement
            'noise': rng.normal(0, .2, 12000),
            'silence': np.zeros(4000),
        }
        for name, signal in signals.items():
            for dtype in (np.float32, np.float64):
                for start in (0, 1111, 4100):
                    segment = signal[start:].astype(dtype)
                    expected = transport3.measure_pulses_numpy(segment, .25, 8)
                    actual = transport3.measure_pulses(segment, .25, 8)
                    with self.subTest(signal=name, dtype=dtype.__name__,
                                      start=start):
                        self.assertEqual(expected is None, actual is None)
                        if expected is not None:
                            np.testing.assert_allclose(actual, expected,
                                                       rtol=0, atol=1e-12)

    def test_mono_mix_is_the_channel_mean(self):
        rng = np.random.default_rng(5)
        for dtype in (np.float32, np.float64):
            stereo = rng.standard_normal((999, 2)).astype(dtype)
            np.testing.assert_array_equal(wire._mono(stereo), stereo.mean(axis=1))
            np.testing.assert_array_equal(wire._mono(stereo[:, :1]), stereo[:, 0])

    def test_compiled_mono_gain_matches_scaled_numpy_mix_exactly(self):
        rng = np.random.default_rng(38)
        for dtype in (np.float32, np.float64):
            for size in (1, 17, wire.PULSE_FRAME):
                audio = rng.normal(size=(size, 2)).astype(dtype)
                for gain in (np.float32(.5), np.float32(1.73125),
                             np.float32(16.0)):
                    expected = wire._mono(audio*gain)
                    actual = wire._mono_gain(audio, gain)
                    with self.subTest(dtype=dtype.__name__, size=size,
                                      gain=float(gain)):
                        self.assertEqual(actual.dtype, expected.dtype)
                        np.testing.assert_array_equal(actual, expected)

    def test_sinc_table_is_cached_and_read_only(self):
        first = resampling._sinc_weight_table(16)
        self.assertIs(first, resampling._sinc_weight_table(16))
        self.assertFalse(first.flags.writeable)
        np.testing.assert_allclose(first.sum(axis=1), 1.0)


if __name__ == '__main__':
    unittest.main()
