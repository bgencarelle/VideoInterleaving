"""Packets played backwards: found, turned round and read, one by one."""
import unittest

import numpy as np

from animation_modem import transport3, v8, wire
from animation_modem.live_input import (DirectionStreak, LiveInput,
                                        select_packet_hit)
from animation_modem.resampling import speed_resample
from modem_tests.packets import played, stream


@unittest.skipUnless(*v8.available())
class ReverseTests(unittest.TestCase):
    def test_bidirectional_matcher_matches_reference_and_separates_words(self):
        packets = stream(range(3))
        for name, signal, expected in (
                ('forward', packets, 1), ('reverse', packets[::-1].copy(), -1)):
            compiled = transport3.measure_pulses_both(signal)
            reference = transport3.measure_pulses_both_numpy(signal)
            with self.subTest(direction=name):
                self.assertIsNotNone(compiled)
                self.assertIsNotNone(reference)
                self.assertEqual(compiled[3], expected)
                np.testing.assert_allclose(compiled, reference, rtol=0, atol=1e-12)
                forced = transport3.measure_pulses_both(
                    signal, direction='forward' if expected > 0 else 'reverse')
                self.assertEqual(forced[3], expected)
                opposite = transport3.measure_pulses_both(
                    signal, direction='reverse' if expected > 0 else 'forward')
                self.assertIsNone(opposite)
        self.assertIsNone(transport3.measure_pulses_both_numpy(
            np.zeros(8000, dtype=np.float64)))
        rng = np.random.default_rng(771)
        self.assertIsNone(transport3.measure_pulses_both(
            rng.normal(0, .2, 20000).astype(np.float32)))

    def test_schmitt_interval_codes_identify_all_profile_modes_both_directions(self):
        profiles = tuple(transport3.PROFILE_PREAMBLE_BITS)
        gap_words = {
            code: tuple(int(gap == transport3.SHORT)
                        for gap in transport3._PROFILE_GAPS[index])
            for index, code in enumerate(profiles)
        }
        reversed_gap_words = {
            code: tuple(int(gap == transport3.SHORT)
                        for gap in transport3._PROFILE_REVERSED_GAPS[index])
            for index, code in enumerate(profiles)
        }
        distances = [
            sum(a != b for a, b in zip(left, right))
            for index, code in enumerate(profiles)
            for other in profiles[index+1:]
            for left, right in (
                (gap_words[code], gap_words[other]),
                (gap_words[code], reversed_gap_words[other]),
                (reversed_gap_words[code], gap_words[other]),
            )
        ]
        self.assertEqual(min(distances), 6)

        for profile_code in transport3.PROFILE_PREAMBLE_BITS:
            preamble = transport3.profile_preamble(profile_code)
            packet = np.zeros(320, dtype=np.float32)
            packet[16:16+len(preamble)] = preamble
            for direction, capture in (
                    (1, packet), (-1, packet[::-1].copy())):
                hit = transport3.measure_pulses_profile_both(capture)
                with self.subTest(profile=profile_code, direction=direction):
                    self.assertIsNotNone(hit)
                    self.assertEqual(hit[3], direction)
                    self.assertEqual(hit[4], profile_code)
                    self.assertAlmostEqual(hit[1], 1.0, places=5)

    def test_bidirectional_matcher_tolerates_signed_zero_dropout_edges(self):
        signal = np.asarray([.5, 0.0, -0.0, 0.0, -0.0, -.5],
                            dtype=np.float32)
        self.assertIsNone(transport3.measure_pulses_both(signal))

    def test_hits_have_capture_order_and_direction_through_turns(self):
        ways = (1, 1, -1, -1, 1, 1)
        packets = stream(range(6)).reshape(6, -1)
        mixed = np.concatenate([p[::way] for p, way in zip(packets, ways)])
        for audio, expected in ((packets.ravel(), [1]*6),
                                (packets.ravel()[::-1].copy(), [-1]*6),
                                (mixed, list(ways))):
            hits = wire.pulse_frame_profile_hits(audio)
            self.assertEqual([hit[3] for hit in hits], expected)
            self.assertEqual({hit[4] for hit in hits}, {v8.V8_MODE})
            np.testing.assert_allclose(
                [hit[0] for hit in hits], np.arange(6)*wire.PULSE_FRAME, atol=.2)

    def test_direction_overrides_filter_the_other_pulse_word(self):
        packets = stream(range(2))
        for audio, same, other in (
                (packets, 'forward', 'reverse'),
                (packets[::-1].copy(), 'reverse', 'forward')):
            self.assertEqual(
                len(wire.pulse_frame_profile_hits(audio, direction=same)), 2)
            self.assertEqual(
                wire.pulse_frame_profile_hits(audio, direction=other), [])

    def test_backwards_packets_are_read_in_the_order_they_arrive(self):
        """Other rates, speeds and an inverted channel as well."""
        # Not number 0: heard from its middle at 0.8 speed, its data look a little like
        # a header, and it is skipped. One synthetic packet in 200, no real picture of 40.
        packets = stream(range(1, 5)).reshape(4, -1)
        for rate, speed in ((48000, 1.), (44100, 1.), (48000, .8), (96000, 1.5)):
            audio = np.concatenate([speed_resample(p, rate, speed)
                                    for p in packets])[::-1]
            # The first header to arrive is at the end of its packet.
            for sign in (1, -1):
                with self.subTest(rate=rate, speed=speed, sign=sign):
                    got = played(LiveInput(rate=rate), sign*audio, rate)
                    self.assertEqual([item[:2] for item in got],
                                     [(4, -1), (3, -1), (2, -1), (1, -1)])

    def test_very_slow_backwards(self):
        packets = stream(range(2))
        for speed in (.2, .05):
            silence = np.zeros(round(wire.REVERSE_PACKET_MARGIN/speed)+8)
            audio = np.concatenate([
                silence, wire.speed_pulse_stream(packets, speed)[::-1], silence])
            with self.subTest(speed=speed):
                got = played(LiveInput(), audio)
                self.assertEqual([item[:2] for item in got],
                                 [(1, -1), (0, -1)])

    def test_a_tape_rocked_back_and_forth(self):
        """Forward 0-6, back over 6-3, then forward 3-8: every packet is read
        when its own end is in, the ones at the turns too."""
        packets = stream(range(9)).reshape(9, -1)
        order = ([(index, 1) for index in range(7)] +
                 [(index, -1) for index in (6, 5, 4, 3)] +
                 [(index, 1) for index in range(3, 9)])
        got = played(LiveInput(), np.concatenate(
            [packets[index][::way] for index, way in order]))
        self.assertEqual([item[:2] for item in got], order)

    def test_mirrored_turnaround_keeps_both_words(self):
        # A turn on a packet boundary (a ping-pong loop, or a tape reversing
        # exactly there) puts the reversed header and the forward one
        # SYNC_LEN apart. Both are genuine packets.
        packet = stream(range(1))
        for speed in (.96, .98, 1.0, 1.02, 1.04):
            sped = wire.speed_pulse_stream(packet, speed)
            capture = np.concatenate((sped[::-1], sped)).astype(np.float32)
            with self.subTest(speed=speed):
                hits = wire.pulse_frame_profile_hits(capture)
                self.assertEqual([hit[3] for hit in hits], [-1, 1])
                self.assertAlmostEqual(hits[0][0], 0.0, delta=1.0)
                self.assertAlmostEqual(hits[1][0], len(sped), delta=1.0)
                window = capture[len(sped)-1000:len(sped)+1000]
                self.assertEqual(transport3.measure_pulses_both(window)[3], -1)
                self.assertEqual(
                    transport3.measure_pulses_both_numpy(window)[3], -1)
        # Words that share their edges stay ambiguous.
        forward = (100.0, 1.0, 1.0, 1)
        self.assertTrue(transport3._opposite_words_overlap(
            forward, (100.0+len(transport3.PREAMBLE)-1, 1.0, 1.0, -1)))
        self.assertFalse(transport3._opposite_words_overlap(
            forward, (100.0-transport3.SYNC_LEN, 1.0, 1.0, -1)))

    def test_direction_confirmation_requires_two_distinct_valid_arrivals(self):
        streak = DirectionStreak()
        self.assertEqual(streak.observe(100, -1, True), (None, False))
        self.assertEqual(streak.observe(100, -1, True), (None, False))
        self.assertEqual(streak.observe(200, -1, True), (-1, True))
        self.assertEqual(streak.observe(300, 1, True), (-1, False))
        self.assertEqual(streak.observe(400, 1, False), (-1, False))
        self.assertEqual(streak.observe(500, 1, True), (-1, False))
        self.assertEqual(streak.observe(600, 1, True), (1, True))

    def test_turnaround_hit_choice(self):
        forward_header = (5000.0, 1.0, 1.0, 1)
        reversed_packet = (1080.0, 1.0, 1.0, -1)
        # The forward hit only starts a packet; the reversed one is complete.
        self.assertEqual(select_packet_hit(
            (forward_header, reversed_packet), audio_start=0),
            reversed_packet)
        # ... unless that reversed packet was already decoded.
        self.assertEqual(select_packet_hit(
            (reversed_packet, forward_header), audio_start=10,
            decoded_through=1090), forward_header)
        # Steady forward and reverse streams take the newest hit.
        older_forward = (1080.0, 1.0, 1.0, 1)
        self.assertEqual(select_packet_hit((older_forward, forward_header)),
                         forward_header)
        newer_reverse = (5000.0, 1.0, 1.0, -1)
        self.assertEqual(select_packet_hit((reversed_packet, newer_reverse)),
                         newer_reverse)
        self.assertEqual(select_packet_hit((older_forward, newer_reverse)),
                         newer_reverse)
        self.assertIsNone(select_packet_hit(()))


if __name__ == '__main__':
    unittest.main()
