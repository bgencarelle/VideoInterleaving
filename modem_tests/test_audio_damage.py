"""tools/audio_damage.py: the damage is as strong as it says, and V8 still
gives every picture after the kinds that need no program or recording."""
import unittest

import numpy as np

from animation_modem import v8
from tools import audio_damage as D

READY, WHY = v8.available()
BY_NAME = {name: number for number, (name, _) in enumerate(D.CASES)}


def tone(hz, seconds=1.):
    return .3*np.sin(2*np.pi*hz*np.arange(int(seconds*D.RATE))/D.RATE)


def decibels(ratio):
    return 20*np.log10(ratio)


class StrengthTests(unittest.TestCase):
    def test_noise_is_as_loud_as_asked(self):
        x, rng = tone(1000), np.random.default_rng(1)
        for noise in (D.white, D.pink):
            for wanted in (40, 20):
                left = noise(x, wanted, rng)-x
                self.assertAlmostEqual(decibels(D.rms(x)/D.rms(left)), wanted,
                                       delta=.01)

    def test_filters_are_3_db_down_at_their_corner(self):
        for hz, high in ((6000, False), (250, True)):
            y = D.biquad(tone(hz), hz, high)[4800:]
            self.assertAlmostEqual(decibels(D.rms(y)/D.rms(tone(hz))), -3,
                                   delta=.1)

    def test_a_compressor_leaves_a_quarter_of_what_is_over(self):
        x = tone(1000)*np.linspace(.999, 1, D.RATE)     # its level: 3 dB below 0
        for ratio, wanted in ((4, 9), (1e9, 12)):
            y = D.compress(x, -15, ratio)[D.RATE//2:]
            self.assertAlmostEqual(decibels(D.rms(x)/D.rms(y)), wanted, delta=.3)

    def test_speed_and_jitter_move_the_sound(self):
        y = D.speed(tone(1000), 1.02)
        peak = np.argmax(np.abs(np.fft.rfft(y*np.hanning(len(y)))))
        self.assertAlmostEqual(peak*D.RATE/len(y), 1020, delta=1)
        self.assertLess(D.rms(D.read_at(tone(1000), np.arange(1e4))
                              - tone(1000)[:10000]), 1e-6)

    def test_the_same_every_time_and_never_over_full_scale(self):
        x = tone(1000)
        for name in ('White noise (40 / 20 dB), strong',
                     'Equaliser, 24 bands (3 / 6.5 dB), strong'):
            once, again = (D.damaged(3*x, BY_NAME[name]) for _ in range(2))
            np.testing.assert_array_equal(once, again)
            self.assertLessEqual(np.abs(once).max(), 1)


@unittest.skipUnless(READY, WHY)
class PictureTests(unittest.TestCase):
    KINDS = ('Clean', 'White noise (40 / 20 dB)', 'Compressor 4:1 (-18 / -36 dB)',
             'Limiter (-18 / -36 dB)', 'Expander (-12 / -16 dB)',
             'Low-pass (6 / 3.5 kHz)', 'High-pass (250 / 500 Hz)',
             'Equaliser, 24 bands (3 / 6.5 dB)', 'Clock jitter (0.1 / 0.2 sample)',
             'Upside down', 'Coarse steps (12 / 8 bit)')

    def test_every_picture_arrives(self):
        rows, cols = np.mgrid[:240, :320]
        sender, receiver = v8.Sender(1e6), v8.Receiver()
        packets = [sender.packet(np.uint8(np.stack([
            127+100*np.sin(rows/(9+k)+i)*np.cos(cols/(14-k)-i) for k in range(3)],
            2)), v8.pack_details(1, i)) for i in range(5)]
        sound = np.concatenate([np.zeros(600), *packets, np.zeros(600)])
        for number, (name, _) in enumerate(D.CASES):
            if not name.startswith(self.KINDS):
                continue
            heard = D.damaged(sound, number)
            for i in range(1, 4):
                with self.subTest(name, picture=i):
                    got = receiver.picture(heard, 600+i*len(packets[0]), 1.0)
                    self.assertIsNotNone(got)
                    self.assertEqual(got.details.source_index, i)


if __name__ == '__main__':
    unittest.main()
