"""Packets played faster and slower than they were made."""
import unittest

import numpy as np

from animation_modem import v8, wire
from animation_modem.live_input import LiveInput
from animation_modem.resampling import speed_length
from modem_tests.packets import played, stream


@unittest.skipUnless(*v8.available())
class SpeedTests(unittest.TestCase):
    def test_reference_packet_lengths(self):
        for speed, length in ((1, 3920), (1.5, 2613), (2, 1960)):
            self.assertEqual(
                speed_length(wire.PULSE_FRAME, wire.RATE, speed), length)

    def test_speed_change_keeps_packet_boundaries(self):
        fast = wire.speed_pulse_stream(np.zeros(wire.PULSE_FRAME*2), 1.5)
        self.assertEqual(fast.shape, (2613*2,))
        self.assertTrue(np.isfinite(fast).all())

    def test_from_a_quarter_to_four_times(self):
        audio = stream(range(5))
        # Over 1.33x the upper tones need more than a 48 kHz recording.
        for rate, speed in ((32000, .25), (48000, .8), (48000, 1.3),
                            (96000, 2.), (192000, 4.)):
            with self.subTest(rate=rate, speed=speed):
                got = played(LiveInput(rate=rate), wire.speed_pulse_stream(
                    audio, speed, rate=rate), rate)
                self.assertEqual([item[0] for item in got], list(range(5)))
                for item in got:
                    self.assertAlmostEqual(item[2]/speed, 1, delta=.01)


if __name__ == '__main__':
    unittest.main()
