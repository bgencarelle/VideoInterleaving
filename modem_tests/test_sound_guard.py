"""Which channel is played, and that modem signal never is.

One table of situations goes through the player with real packets as the
modem signal: every drop, swap, format change and kind of damage is a row,
checked by the same two questions. Was any modem signal audible, and was the
sound heard whenever there was some?
"""

from pathlib import Path
import unittest

import numpy as np

from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly

from animation_modem import wire, v8
from tools.modem_receiver_audio import AudioPassthrough
from tools.modem_sound_guard import (CLEAR_SCORE, MODEM_SCORE, V8_BACKDATE, V8_LAG,
                                     V8_SYMBOL, V8_TREBLE, V8_WINDOW,
                                     Listener, SoundGuard)
from tools.modem_torture_matrix import CASES, Case, impair
from modem_tests.packets import stream

RATE = wire.RATE
PACKET = wire.PULSE_FRAME
BLOCK = 1024


class _NoDevice:
    pass


# Five packets of version 7. Old tapes and files still have that sound, so the
# guard keeps it from being played too.
V7_SOUND = Path(__file__).parent/'fixtures/v7_sound.wav'


def _v7_signal():
    sound = wavfile.read(V7_SOUND)[1]/np.float32(32767)
    return np.ascontiguousarray(np.tile(sound, (27, 1)))


def _v8_signal():
    one = np.tile(stream(range(15)), 9)
    return np.ascontiguousarray(np.stack([one, one], 1))


def setUpModule():
    global MODEM, SOUND
    rng = np.random.default_rng(2)
    MODEM = _v8_signal()
    # Speech-like sound: a gliding voice, syllables, and breath noise.
    t = np.arange(len(MODEM))/RATE
    pitch = 2*np.pi*np.cumsum(140+40*np.sin(2*np.pi*.7*t))/RATE
    voice = sum(np.sin(h*pitch)/h for h in range(1, 20))
    SOUND = np.asarray(
        (.06*voice+.01*rng.normal(size=len(t))) *
        (.55+.45*np.sin(2*np.pi*3.1*t)), np.float32)


def scene(*parts):
    """[(seconds, left, right)] -> stereo audio, and what is on each channel.

    'M' modem, 's' sound, '-' nothing, 'n' noise at the modem's own level,
    'd' modem under heavy noise (6 dB).
    """
    rng = np.random.default_rng(9)
    level = float(np.sqrt(np.mean(MODEM**2)))
    pieces, kinds, at = [], [], 0
    for seconds, *channels in parts:
        n = int(seconds*RATE)
        block = np.zeros((n, 2), np.float32)
        for channel, kind in enumerate(channels):
            if kind in 'Md':
                block[:, channel] = MODEM[at:at+n, channel]
            if kind == 's':
                block[:, channel] = SOUND[at:at+n]
            if kind == 'd':
                block[:, channel] += rng.normal(0, level/2, n)
        pieces.append(block)
        kinds.append((at, at+n, channels))
        at += n
    return np.concatenate(pieces), kinds


class Player:
    """The receiver's player fed from a scene; packets are reported as the
    decoder does, or later, or not at all."""

    def __init__(self, audio, rate=RATE, guard=True, reports=None, lag=.02,
                 formats=((0, 'mono'),), scale=None):
        self.passthrough = AudioPassthrough(
            rate, sounddevice_module=_NoDevice, noise_guard=guard)
        if scale:
            self.passthrough.guard.scale = scale
        formats = list(formats)
        reports = sorted(reports or [], key=lambda item: item[2])
        played, sides = [], []
        for start in range(0, len(audio), BLOCK):
            now = start/rate
            while formats and formats[0][0] <= now:
                self.passthrough.follow(formats.pop(0)[1])
            while reports and reports[0][2]/rate+lag <= now:
                channel, first, last = reports.pop(0)
                self.passthrough.gate_packet(channel, first, last, rate/RATE)
            block = audio[start:start+BLOCK]
            before = self.passthrough._released_end or 0
            self.passthrough.queue_capture(start, block)
            self.passthrough.picture_shown(start)     # pictures are prompt
            out = np.zeros((self.passthrough._released_end or 0)-before,
                           np.float32)
            queued = self.passthrough.buffer.read(
                self.passthrough.buffer.available)
            if len(queued):
                out[len(out)-len(queued):] = queued
            played.append(out)
            sides += [self.passthrough.route]*len(out)
        # Aligned with capture: sample i is what was played of capture i.
        self.played = np.concatenate(played)
        self.sides = sides


def modem_heard(player, audio, kinds, rate=RATE):
    """Milliseconds in which a channel carrying modem signal was audible."""
    total = 0
    for first, last, channels in kinds:
        out = player.played[first:last]
        for channel, kind in enumerate(channels):
            if kind in 'Md':
                same = ((np.abs(out-audio[first:first+len(out), channel]) < 1e-4)
                        & (np.abs(out) > 1e-3))
                # Runs only: two unlike signals still cross now and then.
                total += 8*int(np.sum(same[:len(same)//8*8].reshape(-1, 8)
                                      .all(1)))
    return 1000*total/rate


def sound_share(player, audio, first, last, channel):
    """Share of a stretch in which that channel was played unchanged."""
    first, last = int(first*RATE), int(last*RATE)
    out = player.played[first:last]
    return float(np.mean(np.abs(out-audio[first:first+len(out), channel]) < 1e-4))


@unittest.skipUnless(*v8.available())
class ScenarioTests(unittest.TestCase):
    # Over 1.33x V8's upper tones no longer fit a 48 kHz capture.
    SPEEDS = (.5, 48000/44100, .97, 1.3)

    # name, parts, formats as the decoder confirms them (s), and where sound
    # must be heard: (from, to, channel).
    TABLE = (
        ('mono, picture right', [(4, 's', 'M')], [(0, 'mono')],
         [(1, 3.8, 0)]),
        ('mono, picture left', [(4, 'M', 's')], [(0, 'mono')],
         [(1, 3.8, 1)]),
        ('picture channel drops out and returns',
         [(2, 's', 'M'), (2, 's', '-'), (2, 's', 'M')], [(0, 'mono')],
         [(1, 5.8, 0)]),
        ('sound channel drops out and returns',
         [(2, 's', 'M'), (1, '-', 'M'), (2, 's', 'M')], [(0, 'mono')],
         [(1, 1.95, 0), (3.05, 4.8, 0)]),
        ('everything drops out and returns',
         [(2, 's', 'M'), (1, '-', '-'), (2, 's', 'M')], [(0, 'mono')],
         [(1, 1.95, 0), (3.05, 4.8, 0)]),
        ('channels swap', [(3, 's', 'M'), (3, 'M', 's')], [(0, 'mono')],
         [(1, 2.9, 0), (4, 5.8, 1)]),
        ('channels swap twice',
         [(2, 's', 'M'), (2, 'M', 's'), (2, 's', 'M')], [(0, 'mono')],
         [(1, 1.9, 0), (3, 3.9, 1), (5, 5.8, 0)]),
        ('mono to stereo, noticed late', [(2.01, 's', 'M'), (2, 'M', 'M')],
         [(0, 'mono'), (3, 'stereo')], [(1, 1.9, 0)]),
        ('stereo to mono', [(2, 'M', 'M'), (3, 's', 'M')],
         [(0, 'stereo'), (2.3, 'mono')], [(3, 4.8, 0)]),
        ('stereo, one side drops out and returns',
         [(2, 'M', 'M'), (1, '-', 'M'), (1, 'M', 'M'), (1, 'M', '-'),
          (1, 'M', 'M')], [(0, 'stereo')], []),
        ('stereo, never confirmed', [(3, 'M', 'M')], [], []),
        ('same picture on both, one side drops out and returns',
         [(2, 'M', 'M'), (1, '-', 'M'), (1, 'M', 'M')], [(0, 'mono')], []),
        ('damaged picture channel', [(4, 's', 'd')], [(0, 'mono')],
         [(1, 3.8, 0)]),
        ('nothing but sound', [(3, 's', 's')], [], []),
        ('no signal, then mono', [(1, '-', '-'), (3, 's', 'M')],
         [(1.3, 'mono')], [(2, 3.8, 0)]),
    )

    def test_every_situation_without_help_from_the_decoder(self):
        """No packet is ever reported: the audio alone must be enough."""
        for name, parts, formats, wanted in self.TABLE:
            with self.subTest(name):
                audio, kinds = scene(*parts)
                player = Player(audio, formats=formats)
                self.assertEqual(modem_heard(player, audio, kinds), 0)
                for first, last, channel in wanted:
                    self.assertGreater(
                        sound_share(player, audio, first, last, channel), .99)

    def test_an_overloaded_decoder_changes_nothing(self):
        """Packets reported half a second late, as on a slow machine."""
        for name, parts, formats, wanted in self.TABLE:
            with self.subTest(name):
                audio, kinds = scene(*parts)
                reports = [
                    (channel, at, at+PACKET)
                    for first, last, channels in kinds
                    for channel, kind in enumerate(channels) if kind == 'M'
                    for at in range(-(-first//PACKET)*PACKET,
                                    last-PACKET, PACKET)]
                player = Player(audio, formats=formats, reports=reports,
                                lag=.5)
                self.assertEqual(modem_heard(player, audio, kinds), 0)
                for first, last, channel in wanted[:1]:
                    self.assertGreater(
                        sound_share(player, audio, first+.5, last, channel)
                        if last-first > 1 else 1, .99)

    def test_badly_damaged_signal(self):
        """The packet headers outlast the picture, so the decoder still finds
        packets. Without them the audio's evidence is slower, but it adds up."""
        audio, kinds = scene((2.03, 's', 'M'), (3, 'd', 'd'))
        reports = [(channel, at, at+PACKET) for channel in (0, 1)
                   for at in range(-(-int(2.03*RATE)//PACKET)*PACKET,
                                   5*RATE-PACKET, PACKET)]
        helped = Player(audio, reports=reports)
        self.assertLess(modem_heard(helped, audio, kinds), 1000*PACKET/RATE)
        alone = Player(audio)
        self.assertLess(modem_heard(alone, audio, kinds), 400)
        self.assertEqual(float(np.max(np.abs(alone.played[int(2.5*RATE):]))), 0)

    def test_switching_at_any_point_in_a_packet_is_silent(self):
        for offset in range(0, PACKET, 490):
            with self.subTest(offset=offset):
                audio, kinds = scene((2+offset/RATE, 's', 'M'), (.6, 'M', 'M'))
                player = Player(audio)
                self.assertEqual(modem_heard(player, audio, kinds), 0)

    def test_a_packet_only_the_decoder_finds_is_cut(self):
        audio, _ = scene((3, 's', 'M'))
        at = int(2*RATE)
        # Noise hides it from the audio check, as loud as a packet: no leakage.
        audio[at:at+PACKET, 0] += np.random.default_rng(3).normal(
            0, float(np.sqrt(np.mean(MODEM**2))), PACKET).astype(np.float32)
        player = Player(audio, reports=[(0, at, at+PACKET)])
        self.assertTrue(np.all(player.played[at:at+PACKET] == 0))
        self.assertGreater(sound_share(player, audio, 1, 1.99, 0), .99)
        # One stray find is no reason to stay silent.
        self.assertGreater(sound_share(player, audio, 2.3, 2.8, 0), .99)

    def test_silence_between_words_does_not_stop_the_output(self):
        audio, _ = scene((2, 's', 'M'), (1, '-', 'M'), (1, 's', 'M'))
        player = Player(audio)
        self.assertEqual(set(player.sides[RATE:]), {'left'})

    def test_missing_audio_starts_the_judgement_over(self):
        audio, _ = scene((2, 's', 'M'))
        guard = SoundGuard(RATE)
        guard.set_format('mono', 0, 0)
        for start in range(0, len(audio)-BLOCK, BLOCK):
            guard.listen(start, audio[start:start+BLOCK])
        self.assertEqual(guard.side, 0)
        guard.listen(9*RATE, np.ascontiguousarray(MODEM[:BLOCK]))
        self.assertIsNone(guard.side)
        self.assertEqual(guard.spans, [])

    def test_nothing_is_compiled_while_audio_runs(self):
        from tools.modem_sound_guard import judge, listen, render
        audio, _ = scene((1, 's', 'M'), (1, 'M', 's'))
        Player(audio, reports=[(1, 0, PACKET)])
        SoundGuard(RATE).listen(0, audio[:1])
        self.assertEqual(len(listen.signatures), 1)
        self.assertEqual(len(judge.signatures), 1)
        self.assertEqual(len(render.signatures), 1)

    def test_other_capture_rates_and_speeds(self):
        audio, _ = scene((2.5, 's', 'M'), (1, 'M', 'M'))
        for step in self.SPEEDS:
            with self.subTest(step=step):
                at = np.arange(0, len(audio)-1, step)
                stretched = np.stack([
                    np.interp(at, np.arange(len(audio)), audio[:, channel])
                    for channel in (0, 1)], 1).astype(np.float32)
                player = Player(stretched, scale=1/step)
                switch = int(2.5*RATE/step)
                self.assertEqual(
                    float(np.max(np.abs(player.played[switch:]))), 0)
                before = player.played[int(1.5*RATE/step):switch -
                                       int(.1*RATE/step)]
                self.assertGreater(float(np.sqrt(np.mean(before**2))), .03)


class V7ScenarioTests(ScenarioTests):
    """The same situations with V7 as the modem signal."""

    SPEEDS = (.5, 48000/44100, .97, 1.5)

    @classmethod
    def setUpClass(cls):
        global MODEM
        cls.v8_signal, MODEM = MODEM, _v7_signal()

    @classmethod
    def tearDownClass(cls):
        global MODEM
        MODEM = cls.v8_signal


@unittest.skipUnless(*v8.available())
class TortureTests(unittest.TestCase):
    """The repository's tape and channel simulations. The whole scene goes
    through each: mono with sound, then the channels swap, then stereo."""

    # No repeatable expectation: one channel summed or missing leaves no
    # choice of channel.
    LEFT_OUT = ('mono-sum', 'one-leg-only')
    # Milliseconds of picture sound let through where the channels swap, with
    # no help from the decoder. All others: none.
    # They differ by picture; type-ii leaks for 1 of 40 sets of pictures.
    KNOWN_LEAKS = {'wow-flutter': 140, 'fast-flutter': 140, 'type-i': 25, 'type-ii': 15}
    SWAP, STEREO, END = 2.5, 5, 6.5

    @classmethod
    def setUpClass(cls):
        audio, _ = scene((cls.SWAP, 's', 'M'), (cls.STEREO-cls.SWAP, 'M', 's'),
                         (cls.END-cls.STEREO, 'M', 'M'))
        cls.wide = resample_poly(audio, 2, 1, axis=0)

    def _check(self, wide, least=.98, leak=0, reports=None):
        capture = np.ascontiguousarray(
            resample_poly(wide, 1, 2, axis=0), np.float32)
        player = Player(capture, reports=reports)
        out, sides = np.abs(player.played) > 1e-3, np.array(
            [{'left': 0, 'right': 1}.get(side, -1) for side in player.sides])
        at = np.arange(len(out))/RATE
        edge = .004                        # wow and filters shift the scene
        modem = np.where(at < self.SWAP+edge, sides == 1, np.where(
            at < self.STEREO-edge, (sides == 0) & (at > self.SWAP+edge),
            at > self.STEREO+edge))
        self.assertLessEqual(1000*np.sum(out & modem)/RATE, leak)
        for first, last, side in ((1, self.SWAP-.05, 0),
                                  (self.SWAP+1, self.STEREO-.05, 1)):
            part = (at >= first) & (at < last)
            self.assertGreater(float(np.mean(
                (np.abs(player.played-capture[:len(out), side]) < 1e-4)[part] &
                (sides[part] == side))), least)

    def test_every_simulation_without_help_from_the_decoder(self):
        for case in CASES:
            if case.name not in self.LEFT_OUT:
                with self.subTest(case.name):
                    self._check(impair(self.wide, case),
                                leak=self.KNOWN_LEAKS.get(case.name, 0))

    def test_noise_hiding_the_modem_from_the_ear_but_not_the_decoder(self):
        """Hiss 4 dB under the modem signal: the packets tell."""
        reports = [
            (channel, at, at+PACKET)
            for channel, spans in ((1, ((0, self.SWAP), (self.STEREO, self.END))),
                                   (0, ((self.SWAP, self.END),)))
            for first, last in spans
            for at in range(-(-int(first*RATE)//PACKET)*PACKET,
                            int(last*RATE)-PACKET, PACKET)]
        self._check(impair(self.wide, Case('hiss-20', noise_dbfs=-20)),
                    reports=reports, leak=1000*PACKET/RATE)

    def test_packets_read_from_leakage_do_not_stop_the_sound(self):
        """In pauses of the sound the decoder reads the leaked picture."""
        reports = [
            (channel, at, at+PACKET)
            for channel in (0, 1)
            for at in range(0, int(self.END*RATE)-PACKET, PACKET)]
        self._check(impair(self.wide, Case('leak', crosstalk=.1)),
                    reports=reports)


class V7TortureTests(TortureTests):
    KNOWN_LEAKS = {}

    @classmethod
    def setUpClass(cls):
        global MODEM
        cls.v8_signal, MODEM = MODEM, _v7_signal()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        global MODEM
        MODEM = cls.v8_signal


@unittest.skipUnless(*v8.available())
class ListenerTests(unittest.TestCase):
    """The listener for V8's blocks; below, the one for V7's."""

    LISTENER = dict(symbol=V8_SYMBOL, lag=V8_LAG, window=V8_WINDOW,
                    backdate=V8_BACKDATE, treble=V8_TREBLE)
    SIGNAL = staticmethod(_v8_signal)

    @classmethod
    def setUpClass(cls):
        cls.signal = cls.SIGNAL()

    def _listener(self):
        return Listener(**self.LISTENER)

    def _scores(self, audio, block=BLOCK, scale=1.):
        listener = self._listener()
        audio = np.stack((audio, audio), 1).astype(np.float32)
        return np.concatenate([
            listener.scores[0, :listener.feed(audio[at:at+block], scale)].copy()
            for at in range(0, len(audio), block)]), listener

    def test_modem_scores_high_and_sound_scores_low(self):
        modem, listener = self._scores(self.signal[:3*RATE, 0])
        gaps = np.diff(np.flatnonzero(modem > MODEM_SCORE))
        self.assertLessEqual(int(gaps.max()), listener.backdate -
                             listener.votes.shape[1])
        self.assertGreater(listener.slow[0], 2*CLEAR_SCORE)
        t = np.arange(3*RATE)/RATE
        rng = np.random.default_rng(4)
        for name, sound in (
                ('voice', SOUND[:3*RATE]), ('hiss', rng.normal(0, .1, 3*RATE)),
                ('tone', np.sin(2*np.pi*375*t)),
                ('tone with the symbol period', np.sin(2*np.pi*RATE/144*t)),
                ('digital silence', np.zeros(3*RATE))):
            with self.subTest(name):
                scores, listener = self._scores(sound)
                self.assertLess(float(scores.max()), MODEM_SCORE)
                self.assertLess(listener.slow[0], CLEAR_SCORE)

    def test_a_voice_at_the_symbol_rate_is_not_modem_signal(self):
        """Pulses every 144 samples line up with the symbols: they repeat at
        one phase, but as well at 121 or 135 samples as at 128."""
        t = np.arange(3*RATE)
        for pitch in (RATE/144, RATE/288, RATE/128, RATE/256):
            with self.subTest(pitch=pitch):
                pulses = (t % (RATE/pitch) < 1).astype(float)
                voice = np.zeros(len(t))
                for formant, width in ((500, 90), (1500, 120), (2500, 160)):
                    r = np.exp(-np.pi*width/RATE)
                    voice += lfilter([1], [1, -2*r*np.cos(
                        2*np.pi*formant/RATE), r*r], pulses)
                voice *= (.55+.45*np.sin(2*np.pi*3*t/RATE))/np.abs(voice).max()
                listener = self._listener()
                audio = np.stack((voice, voice), 1).astype(np.float32)
                for at in range(0, len(audio), BLOCK):
                    listener.feed(audio[at:at+BLOCK], 1.)
                    self.assertEqual(int(listener.hits.max()), -1)
                self.assertLess(listener.slow[0], CLEAR_SCORE)

    def test_a_steady_note_in_step_with_the_symbols_is_not_modem_signal(self):
        """Its harmonics can line up into a repeat after exactly 128 samples
        (seed 161 does), but every symbol of it is alike."""
        t = np.arange(RATE)/RATE
        for seed in range(150, 170):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                count = rng.integers(8, 30)
                pitch = RATE/144/rng.integers(1, 3)
                note = sum(np.sin(2*np.pi*pitch*h*t+rng.uniform(0, 6.28)) *
                           h**-rng.uniform(0, .8) for h in range(1, count))
                note *= (.6+.4*np.sin(2*np.pi*3*t))*.4/np.abs(note).max()
                listener = self._listener()
                audio = np.stack((note, note), 1).astype(np.float32)
                for at in range(0, len(audio), BLOCK):
                    listener.feed(audio[at:at+BLOCK], 1.)
                    self.assertEqual(int(listener.hits.max()), -1)

    def test_block_size_does_not_change_the_result(self):
        whole, _ = self._scores(self.signal[:RATE, 0], block=1024)
        for block in (1, 17, 480, 4096):
            with self.subTest(block=block):
                scores, _ = self._scores(self.signal[:RATE, 0], block=block)
                np.testing.assert_allclose(scores, whole, atol=1e-9)

    def test_bad_samples_do_not_stick(self):
        listener = self._listener()
        bad = np.full((BLOCK, 2), np.nan, np.float32)
        listener.feed(bad, 1.)
        audio = np.ascontiguousarray(self.signal[:RATE])
        for at in range(0, RATE, BLOCK):
            listener.feed(audio[at:at+BLOCK], 1.)
        self.assertTrue(np.all(np.isfinite(listener.total)))
        self.assertGreater(listener.slow[0], CLEAR_SCORE)


class V7ListenerTests(ListenerTests):
    LISTENER, SIGNAL = {}, staticmethod(_v7_signal)


if __name__ == '__main__':
    unittest.main()
