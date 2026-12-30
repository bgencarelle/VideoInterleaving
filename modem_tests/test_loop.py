"""The loop a packet can carry: its length and phase in turn, and the clock
without an epoch that lets any receiver measure how late its picture is."""
import unittest

import numpy as np

from animation_modem import v8, wire
from animation_modem.live_input import LiveInput
from modem_tests.packets import played, stream

BIRTH_NS = 280152660*10**9          # 1978-11-17 07:11 America/New_York


class LoopClockTests(unittest.TestCase):
    def test_matches_the_application_clock(self):
        """loop_index(ticks, p, N) is index_calculator's free clock with the
        epoch reduced to p -- exact for an epoch on a whole second."""
        import index_calculator
        rng = np.random.default_rng(7)
        for frames in (2221, 1, 2, 500):
            for pingpong in (True, False):
                loop = wire.LoopInfo.from_epoch(frames, BIRTH_NS, pingpong)
                saved = index_calculator.launch_time
                index_calculator.launch_time = BIRTH_NS
                try:
                    for t in rng.integers(1.7e18, 1.9e18, 200):
                        expected, _ = index_calculator.calculate_free_clock_index(
                            frames, pingpong, at_time_ns=int(t), publish=False)
                        self.assertEqual(wire.loop_index(wire.loop_ticks(int(t)), loop),
                                         expected)
                finally:
                    index_calculator.launch_time = saved

    def test_lag_is_recovered_across_the_ping_pong_turns(self):
        loop = wire.LoopInfo.from_epoch(2221, BIRTH_NS)
        period = wire.loop_period(loop.frames)
        base = wire.loop_ticks(1_800_000_000*10**9)
        for offset in range(0, period, 97):
            sent_at = base + offset
            index = wire.loop_index(sent_at, loop)
            for lag in (-5, 0, 1, 3, 40, 900):
                with self.subTest(offset=offset, lag=lag):
                    # With the recent lag as the expectation (as the receiver
                    # passes it) every lag is recovered, through the turns.
                    got = wire.loop_lag_ticks(index, sent_at + lag, loop,
                                            expected=lag + 2)
                    self.assertEqual(got, lag)
            # With no history, small lags are still right away from a turn.
            turn = min(offset % loop.frames, loop.frames - 1 - offset % loop.frames)
            if turn > 10:
                self.assertEqual(wire.loop_lag_ticks(index, sent_at + 3, loop), 3)

    def test_direction_rides_with_the_index(self):
        for direction in (1, -1):
            details = v8.unpack_details(v8.pack_details(
                3, 12345, direction=direction))
            with self.subTest(direction=direction):
                self.assertEqual(details.source_index, 12345)
                self.assertEqual(details.direction, direction)

    def test_direction_removes_the_turn_ambiguity(self):
        loop = wire.LoopInfo.from_epoch(2221, BIRTH_NS)
        period = wire.loop_period(loop.frames)
        base = wire.loop_ticks(1_800_000_000*10**9)
        turn = base + (loop.frames - 3 - (base - loop.phase) % period)   # just before a turn
        for lag in (1, 5, 40, 200):
            for step in (0, 6):            # before and after the turn
                sent_at = turn + step
                index = wire.loop_index(sent_at, loop)
                way = wire.loop_direction(sent_at, loop)
                with self.subTest(lag=lag, step=step):
                    self.assertEqual(
                        wire.loop_lag_ticks(index, sent_at + lag, loop, direction=way),
                        lag)

    def test_loop_fields(self):
        loop = wire.LoopInfo(2221, 418, True)
        self.assertEqual(wire.LoopInfo.from_fields(loop.frames_field, loop.phase_field), loop)
        one_way = wire.LoopInfo(300, 17, False)
        self.assertEqual(one_way.frames_field, 300 | wire.LOOP_ONE_WAY)
        self.assertEqual(wire.LoopInfo.from_fields(one_way.frames_field, 17), one_way)
        self.assertFalse(wire.LoopInfo(2221, wire.LOOP_NO_CLOCK).clocked)
        self.assertTrue(loop.clocked)


@unittest.skipUnless(*v8.available())
class LoopStreamTests(unittest.TestCase):
    def _reader(self, audio):
        from tools import v8_receiver
        readers, make = [], v8_receiver.V8PacketReader
        class Kept(make):
            def __init__(self):
                super().__init__(); readers.append(self)
        v8_receiver.V8PacketReader = Kept
        try:
            got = played(LiveInput(), audio)
        finally:
            v8_receiver.V8PacketReader = make
        return got, readers[0]

    def test_the_loop_is_learned_from_two_packets(self):
        loop = wire.LoopInfo.from_epoch(2221, BIRTH_NS)
        got, reader = self._reader(stream(range(100, 104), loop))
        self.assertEqual([item[0] for item in got], list(range(100, 104)))
        self.assertEqual(reader.loop, loop)
        # A picture chosen for time t and shown 100 ms later reads ~3 ticks.
        t = 1_800_000_000*10**9
        index = wire.loop_index(wire.loop_ticks(t), reader.loop)
        lags = [wire.loop_lag_ticks(index, wire.loop_ticks(t+100_000_000+k),
                                    reader.loop)
                for k in range(0, 33_000_000, 1_000_000)]
        self.assertAlmostEqual(np.mean(lags)*1000/wire.LOOP_IPS, 100, delta=34)

    def test_a_new_length_ends_the_old_clock(self):
        _, reader = self._reader(np.concatenate([
            stream(range(2), wire.LoopInfo(300, 41)),
            stream(range(1), wire.LoopInfo(500, 7))]))
        self.assertEqual(reader.loop.frames, 500)
        self.assertFalse(reader.loop.clocked)

    def test_no_loop_information(self):
        got, reader = self._reader(stream(range(2)))
        self.assertEqual(len(got), 2)
        self.assertIsNone(reader.loop)


if __name__ == '__main__':
    unittest.main()
