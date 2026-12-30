"""The mark at the end of every packet, counted like the header."""
import unittest

import numpy as np

from animation_modem import v8, wire
from animation_modem.resampling import speed_resample
from modem_tests.packets import stream

COUNT = 4
FRAME = wire.PULSE_FRAME
MARK = 96                              # samples of a packet kept for the mark


@unittest.skipUnless(*v8.available())
class EndMarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio = stream(range(COUNT))

    def _marks(self, audio, rate=wire.RATE):
        return [wire._measure_eof_marker(audio, hit[0], hit[1])
                for hit in wire.pulse_frame_profile_hits(audio, rate)]

    def test_every_packet_has_one_even_the_last(self):
        marks = self._marks(self.audio)
        self.assertEqual(len(marks), COUNT)
        for packet, mark in enumerate(marks, 1):
            self.assertIsNotNone(mark)
            self.assertAlmostEqual(mark['end'], packet*FRAME, delta=.5)
            self.assertAlmostEqual(mark['packet_scale'], 1, places=3)

    def test_chatter_around_zero_near_an_edge_is_no_edge(self):
        audio = self.audio.astype(np.float64)
        edge = int(wire.EOF_MARKER_OFFSET+wire.EOF_MARKER_EDGES[1])
        audio[edge-1:edge+2] = (.01, -.01, .01)
        mark = wire._measure_eof_marker(audio, 0., 1.)
        self.assertIsNotNone(mark)
        self.assertAlmostEqual(mark['packet_scale'], 1, places=3)

    def test_a_mark_that_is_missing_or_cut_short_is_not_found(self):
        gone, cut = self.audio.copy(), self.audio[:-16]
        gone[-MARK:] = 0
        for audio in (gone, cut):
            marks = self._marks(audio)
            self.assertEqual([m is not None for m in marks],
                             [True]*(COUNT-1)+[False])

    def test_one_missing_mark_does_not_touch_the_others(self):
        audio = self.audio.copy()
        audio[2*FRAME-MARK:2*FRAME] = 0
        self.assertEqual([m is not None for m in self._marks(audio)],
                         [True, False, True, True])

    def test_other_rates_and_speeds(self):
        for rate, speed in ((48000, .75), (48000, 1.3), (44100, 1.),
                            (96000, 1.), (96000, 1.5)):
            with self.subTest(rate=rate, speed=speed):
                audio = np.concatenate([
                    speed_resample(self.audio[at:at+FRAME], rate, speed)
                    for at in range(0, len(self.audio), FRAME)])
                marks = self._marks(audio, rate)
                self.assertEqual(len(marks), COUNT)
                for mark in marks:
                    self.assertIsNotNone(mark)
                    self.assertAlmostEqual(
                        mark['packet_scale'], rate/speed/wire.RATE, delta=.002)


if __name__ == '__main__':
    unittest.main()
