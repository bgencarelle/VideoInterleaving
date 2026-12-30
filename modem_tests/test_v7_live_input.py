"""Live V7 input policy (animation_modem/v7_live_input.py): one decode per
arriving frame, a two-frame buffer, honest rates and stored-audio polarity."""
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from animation_modem import v7, v7_live_input
from animation_modem.v7_core import speed_resample
from animation_modem.v7_live_input import LiveInput, windowed_rate

TARGET = .1521/np.sqrt(1 + 10**(v7.CLOCK_REL_DB/10))
FRAMES = 14
BLOCK = 1024


class V7LiveInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = v7.load_model(TARGET, 'nearest')
        with Image.open(v7.REFERENCE_FIXTURE) as source:
            values = v7.image_values(v7.prepare_image(source, encode_filter='nearest'),
                                     cls.model.coder.grids, encode_filter='nearest')
        cls.values = values
        cls.wire = v7.encode_pulse_stream(cls.model, [values]*FRAMES, 1, [6]*FRAMES,
                                          source_indices=list(range(FRAMES)))
        cls.eof_wire = v7.encode_pulse_stream(
            cls.model, [values]*FRAMES, 1, [6]*FRAMES,
            source_indices=list(range(FRAMES)), pilot_tones=True)

    def _run(self, audio, rate=v7.RATE, *, pilot_timing='baseline'):
        live = LiveInput(rate=rate)
        state = v7.PulseState()          # as the live receiver keeps it
        taken, indices = [], []
        for start in range(0, len(audio), BLOCK):
            live.add(np.array(audio[start:start+BLOCK], copy=True))
            chunk = live.take(start/rate)
            if chunk is None:
                continue
            taken.append(chunk.copy())
            pulse_starts = live.pulse_starts(chunk)
            # Decode with LiveInput's leveler gain, as tools/v7_live.py does.
            results, _ = v7.decode_pulse_stream(self.model, chunk, latest_only=True,
                                                input_gain=live.gain,
                                                state=state,
                                                pulse_starts=pulse_starts,
                                                sample_rate=rate,
                                                pilot_timing=pilot_timing)
            live.decoded()
            indices += [r.diag.get('source_index') for r in results]
        return live, taken, indices, len(audio)/rate

    def test_one_decode_per_frame_and_every_frame_decoded(self):
        live, taken, indices, _ = self._run(self.wire)
        # Every frame is decoded once, in order, the last included.
        self.assertEqual([i for i in indices if i is not None],
                         list(range(FRAMES)))
        self.assertLessEqual(len(taken), FRAMES)
        self.assertLessEqual(max(len(t) for t in taken), live.cap())
        self.assertLessEqual(live.cap(), 2.3*v7.PULSE_FRAME)   # locked at 1x

    def test_steady_stream_is_not_searched_inside_a_packet(self):
        # Small blocks: 256 samples, about 15 to a packet. Once the stream is
        # steady only the blocks around a packet's end are examined, and the
        # packets are handed over exactly as when every block is.
        def run(wait):
            live, handed, searched = LiveInput(), [], [0]
            find = v7_live_input.pulse_frame_profile_hits

            def counted(*args, **kwargs):
                searched[0] += 1
                return find(*args, **kwargs)
            patches = [mock.patch.object(
                v7_live_input, 'pulse_frame_profile_hits', counted)]
            if not wait:
                patches.append(mock.patch.object(
                    LiveInput, '_follow_on', lambda self: None))
            for patch in patches:
                patch.start()
            try:
                for start in range(0, len(self.eof_wire), 256):
                    live.add(np.array(self.eof_wire[start:start+256]))
                    audio = live.take(start/v7.RATE)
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
        cut = 6*v7.PULSE_FRAME+900
        spliced = np.concatenate((self.eof_wire[:cut], self.eof_wire[cut+1700:]))
        _, _, indices, _ = self._run(spliced, pilot_timing='tone-seeded')
        self.assertEqual([i for i in indices if i is not None and i > 6],
                         list(range(7, FRAMES)))

    def test_false_header_does_not_hide_the_real_one_behind_it(self):
        live = LiveInput()
        live._headers.append((0.0, 1.0, .99, 1))
        real = v7.PULSE_FRAME+0.0

        def find(mono, **_):
            # As the real search: one hit, then on from a packet later.
            first = 40000-len(mono)
            for position, confidence in ((2000.0, .5), (real, .99)):
                if position >= first:
                    return [(position-first, 1.0, confidence, 1, None)]
            return []
        with mock.patch.object(v7_live_input, 'pulse_frame_profile_hits', find):
            hits = list(live._hits(np.zeros(40000, np.float32), 0))
        self.assertEqual([hit[0] for hit in hits], [real])

    def test_stray_header_does_not_end_a_running_stream(self):
        live, packet = LiveInput(rate=v7.RATE), v7.PULSE_FRAME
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
                        v7_live_input._magnitude_percentile(values, percent),
                        float(np.percentile(np.abs(values), percent)), places=5)
        self.assertTrue(np.isnan(v7_live_input._magnitude_percentile(
            np.zeros(0, np.float32), 90.0)))

    def test_quiet_input_is_levelled_before_headers_are_searched(self):
        # The pulse and EOF thresholds are absolute, so a capture 30 dB below
        # line level is only found once the leveler has raised it. Scanning
        # the raw capture found nothing here at all.
        quiet = (self.eof_wire*10**(-30/20)).astype(np.float32)
        live, _, indices, _ = self._run(
            quiet, pilot_timing='tone-seeded')
        decoded = sorted(i for i in indices if i is not None)
        self.assertGreater(live.gain, 10)
        # A few frames go to the slow-rise ramp; every later one decodes.
        self.assertGreaterEqual(len(decoded), FRAMES-6)
        self.assertEqual(decoded, list(range(decoded[0], FRAMES)))

    def test_leveler_rises_slowly_and_falls_at_once(self):
        live = LiveInput()
        quiet = (self.wire*.01).astype(np.float32)
        loud = (self.wire*2.0).astype(np.float32)
        frame = v7.PULSE_FRAME
        live.add(quiet[:frame].copy()); live.take(0.0)
        self.assertAlmostEqual(live.gain, 1.5)          # one step of the ramp
        for start in range(frame, 6*frame, frame):
            live.add(quiet[start:start+frame].copy()); live.take(0.0)
        self.assertAlmostEqual(live.gain, 1.5**6)
        live.add(loud[6*frame:7*frame].copy()); live.take(0.0)
        self.assertLess(live.gain, 1.0)                  # hot input: cut at once
        live.reset()
        self.assertLess(live.gain, 1.0)                  # a gap keeps the level

    def test_live_latest_only_commits_completed_eof_packets_at_normal_speed(self):
        # Every packet, the last included: none waits for a following header.
        _, _, indices, _ = self._run(
            self.eof_wire, pilot_timing='tone-seeded')
        self.assertEqual([i for i in indices if i is not None],
                         list(range(FRAMES)))

    def test_latest_only_still_scans_without_upstream_anchors(self):
        results, _ = v7.decode_pulse_stream(
            self.model, self.wire, latest_only=True)
        self.assertEqual(len(results), 1)

    def test_invalid_cached_anchors_fall_back_to_full_scan(self):
        expected, _ = v7.decode_pulse_stream(
            self.model, self.wire, latest_only=True)
        fallback, _ = v7.decode_pulse_stream(
            self.model, self.wire, latest_only=True,
            pulse_starts=((100.0, 1.0, .99), (110.0, 1.0, .99)))
        self.assertEqual(len(fallback), 1)
        self.assertEqual(fallback[0].diag.get('source_index'),
                         expected[0].diag.get('source_index'))

    def test_cached_anchors_match_the_full_scan_after_gain(self):
        live = LiveInput()
        live.add(np.array(self.wire, dtype=np.float32, copy=True))
        audio = live.take(0.0)
        self.assertIsNotNone(audio)
        anchors = live.pulse_starts(audio)
        self.assertGreaterEqual(len(anchors), 2)

        for force_float32 in (False, True):
            full_scan, _ = v7.decode_pulse_stream(
                self.model, audio, latest_only=True, input_gain=2.0,
                force_float32=force_float32)
            cached, _ = v7.decode_pulse_stream(
                self.model, audio, latest_only=True, input_gain=2.0,
                force_float32=force_float32, pulse_starts=anchors)
            with self.subTest(force_float32=force_float32):
                self.assertEqual(len(cached), 1)
                self.assertEqual(cached[0].diag.get('source_index'),
                                 full_scan[0].diag.get('source_index'))
                np.testing.assert_allclose(
                    cached[0].coeffs, full_scan[0].coeffs,
                    rtol=2e-5 if force_float32 else 1e-11,
                    atol=2e-6 if force_float32 else 1e-12)

    def test_incoming_rate_follows_playback_speed(self):
        for speed in (1.0, .8):
            audio = v7.speed_pulse_stream(self.wire, speed).astype(np.float32)
            live, _, _, seconds = self._run(audio)
            with self.subTest(speed=speed):
                self.assertAlmostEqual(live.incoming_fps(seconds), v7.PULSE_FPS*speed, delta=.02)

    def test_device_rate_capture(self):
        """A 96 kHz device carries a 2x wire whole (carriers to 25.5 kHz);
        captured at 96 kHz the frames decode like 1x at 48 kHz, and 1x at
        96 kHz has twice as many samples per frame as at 48 kHz."""
        for speed in (2.0, 1.0):
            device = np.concatenate([
                speed_resample(self.wire[i:i+v7.PULSE_FRAME], 96000, speed)
                for i in range(0, len(self.wire), v7.PULSE_FRAME)])
            live, _, indices, seconds = self._run(device, rate=96000)
            with self.subTest(speed=speed):
                self.assertEqual([i for i in indices if i is not None],
                                 list(range(FRAMES)))
                self.assertAlmostEqual(live.incoming_fps(seconds), v7.PULSE_FPS*speed,
                                       delta=.03)

    def test_slow_playback_uses_capture_rate_as_oversampling(self):
        wire = self.wire[:5*v7.PULSE_FRAME]
        for rate in (32000, 44100, 48000, 88200, 96000):
            for speed in (.25, .8, .9):
                audio = v7.speed_pulse_stream(wire, speed, rate=rate)
                live, _, indices, seconds = self._run(audio, rate=rate)
                results, info = v7.decode_pulse_stream(
                    self.model, audio, latest_only=True, sample_rate=rate)
                with self.subTest(rate=rate, speed=speed):
                    self.assertEqual(
                        [i for i in indices if i is not None],
                        list(range(5)))
                    self.assertAlmostEqual(
                        live.incoming_fps(seconds), v7.PULSE_FPS*speed,
                        delta=.03)
                    self.assertTrue(results, info)
                    self.assertAlmostEqual(
                        results[-1].diag['playback_speed'], speed, delta=.02)

    def test_high_speed_receiver_uses_capture_headroom(self):
        self.assertAlmostEqual(v7.max_wire_speed(48000), 48000/28000)
        self.assertAlmostEqual(v7.max_wire_speed(96000), 96000/28000)
        for speed in (3.0, 3.4):
            device = np.concatenate([
                speed_resample(self.wire[i:i+v7.PULSE_FRAME], 96000, speed)
                for i in range(0, len(self.wire), v7.PULSE_FRAME)])
            _, _, indices, _ = self._run(device, rate=96000)
            with self.subTest(speed=speed):
                self.assertEqual([i for i in indices if i is not None],
                                 list(range(FRAMES)))

    def test_a_wobbling_tape_loses_no_packets(self):
        """The speed differs between a packet's header and its end, so where
        the header's speed says it ends is not where the next one starts."""
        at = np.arange(len(self.eof_wire))
        for rate_hz, depth in ((4.3, .008), (6.3, .005)):
            with self.subTest(rate_hz=rate_hz):
                swing = depth*v7.RATE/(2*np.pi*rate_hz)
                when = at+swing*np.sin(2*np.pi*rate_hz*at/v7.RATE)
                audio = np.stack([np.interp(when, at, self.eof_wire[:, leg])
                                  for leg in (0, 1)], 1).astype(np.float32)
                _, _, indices, _ = self._run(audio)
                self.assertGreaterEqual(
                    len([i for i in indices if i is not None]), FRAMES-1)

    def test_inverted_leg_is_corrected_in_the_stored_audio(self):
        live, taken, indices, _ = self._run(self.wire*np.float32([1, -1]))
        self.assertEqual(live.polarity, -1)
        for chunk in taken:
            self.assertGreater(np.dot(chunk[:, 0], chunk[:, 1]), 0)
        self.assertGreaterEqual(len([i for i in indices if i is not None]), FRAMES-2)

    def test_input_kernel_warmup_compiles_production_float32_signatures(self):
        v7.warmup_leg_polarity()
        self.assertTrue(any(
            signature[0].ndim == 2 and signature[0].layout == 'C' and
            str(signature[0].dtype) == 'float32'
            for signature in v7._leg_correlation_sums.signatures))
        self.assertTrue(any(
            signature[0].ndim == 2 and signature[0].layout == 'C' and
            str(signature[0].dtype) == 'float32' and
            str(signature[1]) == 'float32'
            for signature in v7._mono_gain.signatures))

    def test_silence_never_decodes_and_stays_bounded(self):
        live = LiveInput()
        for step in range(40):
            live.add(np.zeros((BLOCK, 2), np.float32))
            self.assertIsNone(live.take(step*BLOCK/v7.RATE))
        self.assertLessEqual(live.buffered(), live.cap())
        self.assertEqual(live.incoming_fps(1.0), 0.0)

    def test_windowed_rate(self):
        times = [i/12 for i in range(30)]
        self.assertAlmostEqual(windowed_rate(times, times[-1]), 12.0)
        self.assertEqual(windowed_rate(times, times[-1] + 5), 0.0)   # stalled reads 0
        self.assertEqual(windowed_rate([], 0.0), 0.0)


if __name__ == '__main__':
    unittest.main()
