"""Live input policy (animation_modem/live_input.py): one decode per arriving
packet, a two-packet buffer and honest rates."""
import unittest
from unittest import mock

import numpy as np

from animation_modem import live_input, v8, wire
from animation_modem.resampling import speed_resample
from animation_modem.live_input import LiveInput, windowed_rate
from modem_tests.packets import played, stream

FRAMES = 14
BLOCK = 1024


@unittest.skipUnless(*v8.available())
class LiveInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wire = stream(range(FRAMES))

    def _run(self, audio, rate=wire.RATE):
        live, taken = LiveInput(rate=rate), []
        take = live.take

        def kept(now):
            chunk = take(now)
            if chunk is not None:
                taken.append(chunk.copy())
            return chunk
        live.take = kept
        got = played(live, audio, rate, BLOCK)
        return live, taken, [item[0] for item in got], len(audio)/rate

    def test_one_decode_per_frame_and_every_frame_decoded(self):
        live, taken, indices, _ = self._run(self.wire)
        # Every frame is decoded once, in order, the last included.
        self.assertEqual([i for i in indices if i is not None],
                         list(range(FRAMES)))
        self.assertLessEqual(len(taken), FRAMES)
        self.assertLessEqual(max(len(t) for t in taken), live.cap())
        self.assertLessEqual(live.cap(), 2.3*wire.PULSE_FRAME)   # locked at 1x

    def test_steady_stream_is_not_searched_inside_a_packet(self):
        # Small blocks: 256 samples, about 15 to a packet. Once the stream is
        # steady only the blocks around a packet's end are examined, and the
        # packets are handed over exactly as when every block is.
        def run(wait):
            live, handed, searched = LiveInput(), [], [0]
            find = live_input.pulse_frame_profile_hits

            def counted(*args, **kwargs):
                searched[0] += 1
                return find(*args, **kwargs)
            patches = [mock.patch.object(
                live_input, 'pulse_frame_profile_hits', counted)]
            if not wait:
                patches.append(mock.patch.object(
                    LiveInput, '_follow_on', lambda self: None))
            for patch in patches:
                patch.start()
            try:
                for start in range(0, len(self.wire), 256):
                    live.add(np.array(self.wire[start:start+256]))
                    audio = live.take(start/wire.RATE)
                    if audio is not None:
                        handed.append((live.total, live.pulse_hits(audio)[-1][0],
                                       audio.copy()))
                        live.decoded()
            finally:
                for patch in patches:
                    patch.stop()
            return handed, searched[0]

        waited, few = run(True)
        every, many = run(False)
        self.assertEqual(len(waited), FRAMES)
        self.assertLess(few, many/2)
        self.assertEqual(len(waited), len(every))
        for a, b in zip(waited, every):
            self.assertEqual(a[0], b[0])
            self.assertAlmostEqual(a[1], b[1], places=3)
            np.testing.assert_array_equal(a[2], b[2])

    def test_packet_cut_short_in_a_steady_stream_is_followed(self):
        # A splice takes out the middle of a packet: the next one is found.
        cut = 6*wire.PULSE_FRAME+900
        spliced = np.concatenate((self.wire[:cut], self.wire[cut+1700:]))
        _, _, indices, _ = self._run(spliced)
        self.assertEqual([i for i in indices if i is not None and i > 6],
                         list(range(7, FRAMES)))

    def test_false_header_does_not_hide_the_real_one_behind_it(self):
        live = LiveInput()
        live._headers.append((0.0, 1.0, .99, 1))
        real = wire.PULSE_FRAME+0.0

        def find(mono, **_):
            # As the real search: one hit, then on from a packet later.
            first = 40000-len(mono)
            for position, confidence in ((2000.0, .5), (real, .99)):
                if position >= first:
                    return [(position-first, 1.0, confidence, 1, None)]
            return []
        with mock.patch.object(live_input, 'pulse_frame_profile_hits', find):
            hits = list(live._hits(np.zeros(40000, np.float32), 0))
        self.assertEqual([hit[0] for hit in hits], [real])

    def test_stray_header_does_not_end_a_running_stream(self):
        live, packet = LiveInput(rate=wire.RATE), wire.PULSE_FRAME
        live._headers.append((10_000.0, 1.0, .95, 1))
        after = 10_000+1.3*packet
        self.assertTrue(live._is_stray(after, .4, .45, -1))     # turned round?
        self.assertTrue(live._is_stray(after, .4, .66, 1))      # far slower?
        self.assertFalse(live._is_stray(after, 1.01, .5, 1))    # only damaged
        self.assertFalse(live._is_stray(after, .4, .97, 1))     # clear: real
        self.assertFalse(live._is_stray(after, 1.0, .97, -1))
        # The stream has stopped: anything may be a new one.
        self.assertFalse(live._is_stray(10_000+3*packet, .4, .66, 1))
        # An unclear header was no stream to begin with.
        live._headers.append((20_000.0, .4, .5, 1))
        self.assertFalse(live._is_stray(21_000, 1.0, .6, 1))

    def test_magnitude_percentile_is_numpys(self):
        rng = np.random.default_rng(0)
        for shape in ((1,), (2,), (37,), (640,), (500, 1), (500, 2)):
            for values in (rng.normal(size=shape), np.round(rng.normal(size=shape)),
                           np.full(shape, -.3)):
                values = values.astype(np.float32)
                for percent in (50.0, 90.0, 99.5):
                    self.assertAlmostEqual(
                        live_input._magnitude_percentile(values, percent),
                        float(np.percentile(np.abs(values), percent)), places=5)
        self.assertTrue(np.isnan(live_input._magnitude_percentile(
            np.zeros(0, np.float32), 90.0)))

    def test_quiet_input_is_levelled_before_headers_are_searched(self):
        # The pulse and EOF thresholds are absolute, so a capture 30 dB below
        # line level is only found once the leveler has raised it. Scanning
        # the raw capture found nothing here at all.
        quiet = (self.wire*10**(-30/20)).astype(np.float32)
        live, _, indices, _ = self._run(
            quiet)
        decoded = sorted(i for i in indices if i is not None)
        self.assertGreater(live.gain, 10)
        # A few frames go to the slow-rise ramp; every later one decodes.
        self.assertGreaterEqual(len(decoded), FRAMES-6)
        self.assertEqual(decoded, list(range(decoded[0], FRAMES)))

    def test_leveler_rises_slowly_and_falls_at_once(self):
        live = LiveInput()
        quiet = (self.wire*.01).astype(np.float32)
        loud = (self.wire*2.0).astype(np.float32)
        frame = wire.PULSE_FRAME
        live.add(quiet[:frame].copy()); live.take(0.0)
        self.assertAlmostEqual(live.gain, 1.5)          # one step of the ramp
        for start in range(frame, 6*frame, frame):
            live.add(quiet[start:start+frame].copy()); live.take(0.0)
        self.assertAlmostEqual(live.gain, 1.5**6)
        live.add(loud[6*frame:7*frame].copy()); live.take(0.0)
        self.assertLess(live.gain, 1.0)                  # hot input: cut at once
        live.reset()
        self.assertLess(live.gain, 1.0)                  # a gap keeps the level

    def test_incoming_rate_follows_playback_speed(self):
        for speed in (1.0, .8):
            audio = wire.speed_pulse_stream(self.wire, speed).astype(np.float32)
            live, _, _, seconds = self._run(audio)
            with self.subTest(speed=speed):
                self.assertAlmostEqual(live.incoming_fps(seconds), wire.PULSE_FPS*speed, delta=.02)

    def test_device_rate_capture(self):
        """A 96 kHz device carries a 2x wire whole (carriers to 25.5 kHz);
        captured at 96 kHz the frames decode like 1x at 48 kHz, and 1x at
        96 kHz has twice as many samples per frame as at 48 kHz."""
        for speed in (2.0, 1.0):
            device = np.concatenate([
                speed_resample(self.wire[i:i+wire.PULSE_FRAME], 96000, speed)
                for i in range(0, len(self.wire), wire.PULSE_FRAME)])
            live, _, indices, seconds = self._run(device, rate=96000)
            with self.subTest(speed=speed):
                self.assertEqual([i for i in indices if i is not None],
                                 list(range(FRAMES)))
                self.assertAlmostEqual(live.incoming_fps(seconds), wire.PULSE_FPS*speed,
                                       delta=.03)

    def test_slow_playback_uses_capture_rate_as_oversampling(self):
        packets = self.wire[:5*wire.PULSE_FRAME]
        for rate in (44100, 48000, 88200, 96000):
            for speed in (.25, .8, .9):
                audio = wire.speed_pulse_stream(packets, speed, rate=rate)
                live, _, indices, seconds = self._run(audio, rate=rate)
                with self.subTest(rate=rate, speed=speed):
                    self.assertEqual(indices, list(range(5)))
                    self.assertAlmostEqual(
                        live.incoming_fps(seconds), wire.PULSE_FPS*speed,
                        delta=.03)

    def test_a_wobbling_tape_loses_no_packets(self):
        """The speed differs between a packet's header and its end, so where
        the header's speed says it ends is not where the next one starts."""
        at = np.arange(len(self.wire))
        for rate_hz, depth in ((4.3, .008), (6.3, .005)):
            with self.subTest(rate_hz=rate_hz):
                swing = depth*wire.RATE/(2*np.pi*rate_hz)
                when = at+swing*np.sin(2*np.pi*rate_hz*at/wire.RATE)
                audio = np.interp(when, at, self.wire).astype(np.float32)
                _, _, indices, _ = self._run(audio)
                self.assertGreaterEqual(
                    len([i for i in indices if i is not None]), FRAMES-1)

    def test_silence_never_decodes_and_stays_bounded(self):
        live = LiveInput()
        for step in range(40):
            live.add(np.zeros(BLOCK, np.float32))
            self.assertIsNone(live.take(step*BLOCK/wire.RATE))
        self.assertLessEqual(live.buffered(), live.cap())
        self.assertEqual(live.incoming_fps(1.0), 0.0)

    def test_windowed_rate(self):
        times = [i/12 for i in range(30)]
        self.assertAlmostEqual(windowed_rate(times, times[-1]), 12.0)
        self.assertEqual(windowed_rate(times, times[-1] + 5), 0.0)   # stalled reads 0
        self.assertEqual(windowed_rate([], 0.0), 0.0)


if __name__ == '__main__':
    unittest.main()
