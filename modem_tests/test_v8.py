"""V8: one picture per packet, through the compiled sender and receiver and
through the live tool's own paths."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
from scipy.signal import resample_poly

from animation_modem import transport3, wire, v8

RATE, PACKET = wire.RATE, wire.PULSE_FRAME
READY, WHY = v8.available()


def scenery(index=0, height=240, width=320):
    """A picture with edges, colour and texture that moves with ``index``."""
    rows, columns = np.mgrid[0:height, 0:width]
    picture = np.stack([
        110+80*np.sin(rows/(17+4*k)+index/3)*np.cos(columns/(23-3*k)-index/5)
        for k in range(3)], 2)
    top = height//4+3*index % (height//3)
    picture[top:top+height//4, width//3:width//2] = (230, 60, 40)
    picture[(rows+columns+index) % 40 < 3] = 20
    return np.uint8(np.clip(picture, 0, 255))


def luma(picture):
    rows, cols = picture.shapes[0]
    return picture.values[:rows*cols].reshape(rows, cols)


def error(picture, source):
    """Root mean square brightness error, on 0..255."""
    from PIL import Image
    rows, cols = picture.shapes[0]
    wanted = np.asarray(Image.fromarray(source).convert('L').resize(
        (cols, rows), Image.Resampling.LANCZOS), float)
    return float(np.sqrt(np.mean((127.5*(luma(picture)+1)-wanted)**2)))


def find(audio, scale=1.0):
    hit = transport3.measure_pulses_profile(
        np.asarray(audio, np.float32), min_scale=.8*scale, max_scale=1.25*scale)
    return hit[0]-16*hit[1], hit[1], hit[3]


@unittest.skipUnless(READY, WHY)
class PacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sender = v8.Sender()
        cls.sources = [scenery(index) for index in range(6)]
        cls.packets = [cls.sender.packet(source, v8.pack_details(1, index))
                       for index, source in enumerate(cls.sources)]

    def _read(self, audio, scale=1.0, receiver=None):
        padded = np.concatenate([np.zeros(200), audio, np.zeros(200)])
        start, found, mode = find(padded, scale)
        self.assertEqual(mode, v8.V8_MODE)
        return (receiver or v8.Receiver()).picture(padded, start, found)

    def test_a_clean_packet_gives_the_picture(self):
        for index, packet in enumerate(self.packets):
            self.assertEqual(packet.shape, (PACKET,))
            self.assertLess(float(np.max(np.abs(packet))), .9)
            picture = self._read(packet)
            self.assertGreater(picture.signal_db, 40)
            self.assertEqual(picture.details.source_index, index)
            self.assertEqual(picture.details.aspect_code, 1)
            self.assertLess(error(picture, self.sources[index]), 20)

    def test_the_sender_knows_what_the_receiver_shows(self):
        sender = v8.Sender()
        self.assertIsNone(sender.shown())
        sender.keep_shown()
        source = v8.Source(self.sources[0], 1)
        got = self._read(sender.send(source, v8.pack_details(1, 1)))
        shown = np.concatenate([plane.ravel() for plane in sender.shown()])
        self.assertEqual(got.parts, v8.PARTS)
        self.assertLess(np.abs(shown/127.5-1-got.values).max()*127.5, .51)
        before = np.concatenate([plane.ravel() for plane in source.planes()])
        self.assertGreater(np.abs(shown-before.astype(float)).mean(), .5)   # after coding

    def test_every_packet_stands_alone(self):
        """A receiver that has seen others, in any order, reads each packet
        exactly as one that has seen nothing."""
        used = v8.Receiver()
        for index in (4, 0, 5, 5, 2, 1, 3):
            alone, among = (self._read(self.packets[index], receiver=receiver)
                            for receiver in (None, used))
            np.testing.assert_array_equal(alone.values, among.values)

    def test_values_beyond_their_step_are_no_accident(self):
        """Clean sound with nothing above 12 kHz: near the edge some values
        lie outside the step they must be in. That once lost the picture."""
        from scipy.signal import butter, sosfiltfilt
        lower = butter(6, 12000, fs=RATE, output='sos')
        receiver = v8.Receiver()
        for index, packet in enumerate(self.packets):
            before, after = self.packets[index-1], self.packets[index-2]
            heard = sosfiltfilt(lower, np.concatenate(
                [before[-700:], packet, after[:900]]))
            self.assertIsNotNone(receiver.picture(heard, 700, 1.0), index)

    def test_damage_to_one_packet_does_not_reach_the_next(self):
        """What a receiver worked out about a hole, an echo or a bend is
        forgotten with the packet it was in."""
        rng, used = np.random.default_rng(8), v8.Receiver()
        for turn in range(12):
            packet = self._wiped(self.packets[turn % 6], (.1, .3, 0)[turn % 3],
                                 turn)
            if turn % 4 == 1:
                packet = np.tanh(3*packet)/3
            packet = packet+rng.normal(0, (0, .004, .02)[turn//2 % 3], PACKET)
            heard = np.concatenate([np.zeros(200), packet, np.zeros(200)])
            alone, among = (receiver.picture(heard, 200, 1.0)
                            for receiver in (v8.Receiver(), used))
            self.assertEqual(alone is None, among is None, turn)
            if alone is not None:
                np.testing.assert_array_equal(alone.values, among.values)

    def test_the_picture_fades_as_the_sound_gets_worse(self):
        """No steps: every bit of noise takes a bit of detail. Too much gives
        nothing, never a broken picture."""
        rng = np.random.default_rng(6)
        parts, errors = [], []
        for noise in (0, .0002, .001, .004, .010, .020, .035):
            pictures = [self._read(packet+rng.normal(0, noise, PACKET))
                        for packet in self.packets]
            parts.append(np.mean([picture.parts for picture in pictures]))
            errors.append(np.mean([error(picture, source) for picture, source
                                   in zip(pictures, self.sources)]))
        self.assertEqual(parts[0], v8.PARTS)
        self.assertEqual(parts, sorted(parts, reverse=True))
        self.assertGreaterEqual(len(set(parts)), 5, parts)
        self.assertEqual(errors, sorted(errors))
        for packet in self.packets:
            self.assertIsNone(self._read(packet+rng.normal(0, .25, PACKET)))

    @staticmethod
    def _wiped(packet, share, seed):
        """Pieces of 2 ms at random places silent, this share of the body."""
        packet, order = packet.copy(), np.random.default_rng(seed).permutation(36)
        for piece in order[:round(share*36)]:
            packet[300+96*piece:396+96*piece] = 0
        return packet

    def test_random_holes_cost_only_some_detail(self):
        for share, least in ((.05, 3), (.1, 2), (.2, 1)):
            with self.subTest(share=share):
                for index, packet in enumerate(self.packets):
                    picture = self._read(self._wiped(packet, share, index))
                    self.assertIsNotNone(picture)
                    self.assertGreaterEqual(picture.parts, least)
                    self.assertLess(error(picture, self.sources[index]), 30)
        for index, packet in enumerate(self.packets):     # one long hole, a fifth
            packet = packet.copy()
            packet[600+400*index:1300+400*index] = 0
            self.assertIsNotNone(self._read(packet))

    def test_any_band_may_be_missing(self):
        """Low, middle or high. Some of these take the header with them, so
        the packets are found by the rest."""
        from scipy.signal import fftconvolve, firwin
        audio = np.concatenate([*self.packets[:3], np.zeros(400)])
        for low, high in ((60, 1500), (750, 2500), (1500, 5000), (5000, 8000),
                          (8000, 12000), (12000, 20000)):
            with self.subTest(low=low, high=high):
                band = firwin(1025, [low, high], fs=RATE, pass_zero='bandstop',
                              window=('kaiser', 4.5))
                heard = fftconvolve(audio, band, 'same')
                receiver = v8.Receiver()
                start, scale = receiver.find(heard)
                index = round(start/PACKET)
                self.assertAlmostEqual(start, index*PACKET, delta=3)
                picture = receiver.picture(heard, start, scale)
                self.assertEqual(picture.details.source_index, index)
                self.assertLess(error(picture, self.sources[index]), 30)

    def test_sound_that_ends_near_11_khz_still_gives_a_picture(self):
        """Six pictures at one frequency say little: a tone right on the edge
        costs about one picture in 300, whichever it happens to be."""
        from scipy.signal import fftconvolve, firwin
        read = 0
        for ends in (10700, 10850, 11000, 11150, 11300):
            lower = firwin(1025, ends, fs=48000, window=('kaiser', 8))
            read += self._through(lambda audio: fftconvolve(audio, lower, 'same'),
                                  least=4)
        self.assertGreaterEqual(read, 27)      # of 30

    def test_clocks_that_differ_cost_no_detail(self):
        sound = np.concatenate([np.zeros(600), self.packets[0], np.zeros(600)])
        spectrum = np.fft.rfft(sound, 1 << 13)
        turns = np.arange(len(spectrum))*2*np.pi/(1 << 13)
        weight = np.ones(len(spectrum))*2
        weight[[0, -1]] = 1
        for parts in (-200, 50, 200):          # in a million
            at = np.arange(len(sound))*(1+parts*1e-6)
            late = np.concatenate([
                (np.exp(1j*np.outer(some, turns))*spectrum*weight).real.sum(1)
                for some in np.array_split(at, 20)])/(1 << 13)
            got = v8.Receiver().picture(late, 600, 1.0)
            self.assertIsNotNone(got, parts)
            self.assertEqual(got.parts, v8.PARTS, parts)

    def test_nothing_is_sent_above_the_tones(self):
        """AAC spends bits on whatever there is up to 20 kHz and more, and has
        fewer left for the picture."""
        sound = np.tile(np.concatenate(self.packets), 2)
        power = np.abs(np.fft.rfft(sound*np.hanning(len(sound))))**2
        at = np.fft.rfftfreq(len(sound), 1/48000)
        self.assertLess(10*np.log10(power[at > 19500].sum()/power.sum()), -50)
        self.assertLess(10*np.log10(power[at > 21000].sum()/power.sum()), -60)

    def test_distortion_that_does_not_fold_back(self):
        """Tape and amplifiers leave the harmonics above the sound; samples cut
        off in a digital device fold them back into it. Both are taken off."""
        sound = np.concatenate([np.zeros(960), *self.packets, np.zeros(960)])
        most = 1.3*np.sqrt(np.mean(np.square(sound)))
        analogue = resample_poly(np.clip(resample_poly(sound, 8, 1), -most, most),
                                 1, 8)
        for name, heard in (('analogue', analogue),
                            ('digital', np.clip(sound, -most, most))):
            for i in range(len(self.packets)):
                picture = v8.Receiver().picture(heard, 960+PACKET*i, 1.)
                self.assertIsNotNone(picture, name)
                self.assertGreaterEqual(picture.parts, 5, name)

    def test_a_clean_line_gives_everything(self):
        """Also through 16 bits at half the level, a device that starts between
        two samples, and one that runs at 44.1 kHz."""
        rng = np.random.default_rng(8)
        packet = np.concatenate([np.zeros(960), self.packets[0], np.zeros(960)])
        turn = np.exp(-2j*np.pi*np.fft.rfftfreq(len(packet))*.37)
        ways = {'as it is': (packet, 1.),
                '16 bits': (np.round(packet*.5*32767+rng.random(len(packet)) -
                                     rng.random(len(packet)))/32767, 1.),
                'later': (np.fft.irfft(np.fft.rfft(packet)*turn, len(packet)), 1.),
                '44.1 kHz': (resample_poly(packet, 147, 160,
                                       window=('kaiser', 12.)), 147/160)}
        for name, (sound, scale) in ways.items():
            picture = v8.Receiver().picture(sound, 960*scale, scale)
            # (16 bits at half level, and another rate, leave a noise of their own
            # under the finest steps: of 72 pictures, 51 gave 12 parts at half level,
            # and 9 gave 10 or 11 at 44.1 kHz)
            self.assertGreaterEqual(
                picture.parts, v8.PARTS-{'16 bits': 2, '44.1 kHz': 4}.get(name, 0),
                name)
            self.assertEqual(picture.shapes[0], v8.full_size(1))

    def test_packets_in_a_row_arrive_whole_on_a_clean_line(self):
        """The cleaner the line, the harder a wrong idea of the levels hits:
        a few bits that are certain and wrong lose the whole picture."""
        sound = np.concatenate([np.zeros(960), *self.packets, *self.packets,
                                np.zeros(960)])
        receiver = v8.Receiver()
        for made in (sound, np.round(sound*32767)/32767):
            for i in range(2*len(self.packets)):
                picture = receiver.picture(made, 960+PACKET*i, 1.)
                self.assertIsNotNone(picture, i)
                self.assertEqual(picture.parts, v8.PARTS, i)

    def test_broken_samples_and_settings_do_no_harm(self):
        packet = self.packets[0].copy()
        packet[[700, 1900]] = np.nan, np.inf
        self.assertIsNotNone(self._read(packet))
        receiver = v8.Receiver()
        for start, scale in ((0., 0.), (0., 1e9), (1e12, 1.), (-1e12, 1.),
                             (np.nan, 1.), (0., np.inf)):
            self.assertIsNone(receiver.picture(packet, start, scale))
        rgb = np.zeros((240, 320, 3), np.uint8)
        for bright, gamma in ((np.nan, 1.), (1., 0.), (1., np.inf)):
            with self.assertRaises(ValueError):
                v8.Source(rgb, 1, bright, gamma)

    def test_a_start_that_is_a_little_off_costs_no_detail(self):
        """A packet is found to a fraction of a sample, sometimes only to a few."""
        sound = np.concatenate([np.zeros(600), self.packets[0], np.zeros(600)])
        for off in (.1, .5, 1., 2.2, 3.3):
            got = v8.Receiver().picture(sound, 600+off, 1.0)
            self.assertIsNotNone(got, off)
            self.assertEqual(got.parts, v8.PARTS, off)
            self.assertGreater(got.signal_db, 60, off)    # differs by picture

    def test_a_packet_is_found_without_its_header(self):
        from scipy.signal import resample
        audio = np.concatenate([*self.packets[:3], np.zeros(400)])
        for index in range(3):
            audio[index*PACKET:index*PACKET+288] = 0
        receiver = v8.Receiver()
        for speed in (1, .97, 1.025):
            heard = resample(audio, round(len(audio)*speed))
            for heard in (heard, -.2*heard):
                start, scale = receiver.find(heard)
                self.assertAlmostEqual(scale, speed, delta=.001)
                self.assertIsNotNone(receiver.picture(heard, start, scale))
        rng = np.random.default_rng(3)
        for other in (np.zeros(9000), rng.normal(0, .2, 9000), np.zeros(20),
                      np.sin(np.arange(9000)*.05), np.full(9000, np.nan)):
            self.assertIsNone(receiver.find(other))

    def _through(self, change, least=5, worst=45):
        """All packets as one recording, changed, then read. How many must
        be read, and the largest brightness error allowed. Says how many were."""
        audio = change(np.concatenate([np.zeros(600), *self.packets, np.zeros(3000)]))
        audio = .8*audio/np.abs(audio).max()
        seen, receiver = {}, v8.Receiver()
        for start, scale, _, direction, _ in wire.pulse_frame_profile_hits(
                np.asarray(audio, np.float32), direction='forward'):
            picture = receiver.picture(audio, start, scale)
            if picture is not None:
                index = picture.details.source_index
                seen[index] = error(picture, self.sources[index])
        self.assertGreaterEqual(len(seen), least)
        self.assertLess(max(seen.values()), worst)
        return len(seen)

    @staticmethod
    def _delayed(audio, delay):
        """``delay``: samples, a number or one for every sample."""
        place = np.arange(len(audio))-delay
        return np.interp(place, np.arange(len(audio)), audio, left=0)

    def test_a_chorus_leaves_a_picture(self):
        time = np.arange(PACKET*len(self.packets)+3600)/RATE
        for share, base, swing in ((.25, 240, 40), (.35, 240, 40), (.7, 240, 40),
                                   (.3, 24, 9)):
            with self.subTest(share=share, base=base):
                read = 0         # which pictures are lost depends on where it starts
                for turn in (0, 2, 4):
                    delay = base+swing*np.sin(2*np.pi*.7*time+turn)
                    read += self._through(
                        lambda x: (1-share)*x+share*self._delayed(x, delay), least=2)
                self.assertGreaterEqual(read, 9 if share > .5 else 15)     # of 18

    def test_warble_leaves_a_picture(self):
        """Speed swinging by some percent, several times a second."""
        time = np.arange(PACKET*len(self.packets)+3600)/RATE
        for percent, rate in ((1, 8), (3, 3), (.3, 40)):
            with self.subTest(percent=percent, rate=rate):
                depth = percent/100*RATE/(2*np.pi*rate)
                self._through(lambda x: self._delayed(
                    x, depth*(1+np.sin(2*np.pi*rate*time))), least=6)

    def test_dull_sound_and_pumping_leave_a_picture(self):
        from scipy.signal import butter, sosfilt
        time = np.arange(PACKET*len(self.packets)+3600)/RATE
        dull = butter(4, 6000, fs=RATE, output='sos')
        self._through(lambda x: sosfilt(dull, x), least=6)
        self._through(lambda x: x*(.7+.3*np.sin(2*np.pi*20*time)), least=6)

    def test_level_polarity_speed_and_rate(self):
        from scipy.signal import resample
        for gain, step in ((.3, 1), (-1, 1), (1, 1.06), (1, .94), (.5, 44100/48000)):
            with self.subTest(gain=gain, step=step):
                audio = np.concatenate([np.zeros(400), self.packets[1], np.zeros(400)])
                audio = gain*resample(audio, round(len(audio)*step))
                start, scale, mode = find(audio, step)
                self.assertEqual(mode, v8.V8_MODE)
                picture = v8.Receiver().picture(audio, start, scale)
                self.assertGreater(picture.signal_db, 25)
                self.assertEqual(picture.details.source_index, 1)

    def test_sound_that_is_no_packet_gives_nothing(self):
        rng = np.random.default_rng(1)
        receiver = v8.Receiver()
        for audio in (np.zeros(5000), rng.normal(0, .2, 5000), np.full(5000, np.nan),
                      self.packets[0][:600], np.zeros(3)):
            for start, scale in ((0., 1.), (-900., 1.), (4900., 1.), (0., 1e-9),
                                 (np.nan, 1.), (0., 50.)):
                self.assertIsNone(receiver.picture(audio, start, scale))
        self.assertIsNotNone(self._read(self.packets[0], receiver=receiver))

    def test_every_picture_fills_the_packet(self):
        """Plain, busy or nothing but noise: compressed once, cut to fit."""
        noise = np.random.default_rng(6).integers(0, 256, (240, 320, 3), np.uint8)
        for source in (*self.sources, np.zeros_like(noise), noise):
            packet = self.sender.packet(source, v8.pack_details(1, 0))
            self.assertEqual(self._read(packet).parts, v8.PARTS)

    def test_tall_pictures_stay_upright(self):
        tall = np.zeros((400, 300, 3), np.uint8)
        tall[:100, :75] = (255, 0, 0)               # red in the top left corner
        picture = self._read(self.sender.packet(tall, v8.pack_details(5, 0)))
        self.assertEqual(picture.shapes[0], v8.full_size(5))
        light = luma(picture)
        high, wide = light.shape                    # at 240 x 180, whatever was sent
        light = light[np.arange(240)*high//240][:, np.arange(180)*wide//180]
        self.assertGreater(light[5:55, 5:40].mean(), light.min()+.4)
        self.assertLess(light[70:].max(), -.8)
        self.assertLess(light[:, 55:].max(), -.8)

    def test_hard_and_odd_pictures_are_sent(self):
        rng = np.random.default_rng(2)
        noise = rng.integers(0, 256, (480, 640, 3), np.uint8)
        for source in (noise, np.zeros((64, 64, 3), np.uint8),
                       np.full((1080, 1920, 3), 255, np.uint8),
                       noise[:17, :9], scenery(0, 37, 911)):
            code = wire.aspect_wire_code(source.shape[1::-1])
            packet = self.sender.packet(source, v8.pack_details(code, 7))
            self.assertIsNotNone(self._read(packet))

    def test_flat_pictures_keep_their_tone(self):
        """The average is far stronger than anything else in a picture."""
        for level in (0, 60, 255):
            picture = self._read(self.sender.packet(
                np.full((480, 640, 3), level, np.uint8), v8.pack_details(1, 0)))
            self.assertAlmostEqual(127.5*(float(luma(picture).mean())+1), level, delta=2)

    def test_brightness_and_gamma(self):
        plain, lifted = (self.sender.packet(self.sources[0], v8.pack_details(1, 0),
                                            gamma=gamma) for gamma in (1., 1.6))
        self.assertGreater(luma(self._read(lifted)).mean(),
                           luma(self._read(plain)).mean()+.1)

    def test_an_overdriven_recording(self):
        """Clipped at 62% of its peak: the distortion is found and taken off."""
        noise = np.random.default_rng(5)
        for packet in self.packets:
            bent = np.clip(1.6*packet, -.7, .7)+noise.normal(0, .002, PACKET)
            picture = self._read(bent)
            self.assertGreater(picture.signal_db, 18)

    def test_how_loud_the_header_and_the_end_mark_are(self):
        """The receiver sets its gain from the header; a loud end mark is bent
        by a hot tape, which spoils the timing."""
        for packet in self.packets:
            self.assertAlmostEqual(float(np.max(np.abs(packet[:280]))),
                                   transport3.HEADER_ARRIVAL_PEAK, delta=.05)
            self.assertAlmostEqual(float(np.max(np.abs(packet[-90:]))), .55,
                                   delta=.05)

    def test_details_survive_packing(self):
        loop = wire.LoopInfo(300, 41, True)
        for direction in (-1, 1):
            for turn in (0, 1):
                raw = v8.pack_details(3 | wire.ASPECT_SCREEN, 32766, loop,
                                      direction, turn)
                details = v8.unpack_details(raw)
                self.assertEqual((details.aspect_code, details.screen_aspect,
                                  details.source_index, details.direction),
                                 (3, True, 32766, direction))
                self.assertEqual(details.loop_field, loop.phase_field if turn
                                 else loop.frames_field)
        with self.assertRaises(ValueError):
            v8.pack_details(0, 32767)

    def test_the_exact_shape_goes_along_when_there_is_no_loop(self):
        for ratio in (.42, 1.25, 2.4, 5.):
            details = v8.unpack_details(v8.pack_details(0, 5, ratio=ratio))
            self.assertAlmostEqual(details.ratio, ratio, delta=2e-4)
        self.assertIsNone(v8.unpack_details(v8.pack_details(0, 5)).ratio)
        looped = v8.unpack_details(v8.pack_details(
            0, 5, wire.LoopInfo(300, 41, True), ratio=2.4))
        self.assertIsNone(looped.ratio)
        self.assertEqual(looped.loop_field, 300)


@unittest.skipUnless(READY, WHY)
class LiveToolTests(unittest.TestCase):
    """The sender and receiver commands themselves, through a WAV file."""

    COUNT = 14

    @classmethod
    def setUpClass(cls):
        from scipy.io import wavfile
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.wav = Path(cls.folder.name)/'v8.wav'
        cls._run('send', '--profile', 'v8-mono', '--source', 'test',
                 '--frames', str(cls.COUNT), '--write', str(cls.wav))
        cls.rate, cls.audio = wavfile.read(cls.wav)

    @staticmethod
    def _run(*arguments):
        from tools import modem_live
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args = modem_live.parser().parse_args(list(arguments))
            (modem_live.run_send if args.mode == 'send' else
             modem_live.run_receive)(args)
        return out.getvalue()

    def _receive(self, audio):
        from scipy.io import wavfile
        path = Path(self.folder.name)/'changed.wav'
        wavfile.write(path, self.rate, np.asarray(audio, np.float32))
        text = self._run('receive', '--read', str(path), '--headless')
        return next(json.loads(line) for line in text.splitlines()
                    if '"wav_decoded"' in line)

    def test_the_picture_is_on_the_right_and_the_left_is_free(self):
        self.assertEqual(self.audio.shape, (self.COUNT*PACKET, 2))
        self.assertEqual(float(np.abs(self.audio[:, 0]).max()), 0)

    def test_received_forwards_backwards_and_on_the_other_channel(self):
        for name, audio in (('forwards', self.audio),
                            ('backwards', self.audio[::-1]),
                            ('swapped', self.audio[:, ::-1]),
                            ('inverted', -self.audio)):
            with self.subTest(name):
                report = self._receive(audio)
                self.assertGreaterEqual(report['verified'], self.COUNT-1)
                self.assertEqual(report['lost'], 0)

    def test_a_circle_stays_round(self):
        """Whatever the source's shape, in the receiver's window and in the
        sender's preview."""
        from tools import modem_live
        from tools.modem_gl_viewer import fit_viewport
        encoder = modem_live.build_send_encoder(modem_live.parser().parse_args(
            ['send', '--source', 'test']))
        loop = wire.LoopInfo(300, 41, True)

        def round_in(luma, wide, high):
            """How wide the bright disc is for its height, shown this large."""
            rows, cols = luma.shape
            luma = (luma-luma[2, 2])/(luma[rows//2, cols//2]-luma[2, 2])
            return (luma[rows//2].sum()/cols*wide)/(
                luma[:, cols//2].sum()/rows*high)

        for width, height in ((640, 480), (960, 400), (720, 576), (480, 854)):
            rows, cols = np.mgrid[:height, :width]
            disc = np.hypot(rows-height/2, cols-width/2) < .35*min(height, width)
            source = np.repeat(np.uint8(230*disc)[..., None], 3, 2)
            for looped in (None, loop):
                with self.subTest(size=(width, height), loop=bool(looped)):
                    for _ in range(2):      # the first tells there is a loop
                        value, aspect, preview = encoder.frame_values(
                            source, preview=True)
                        sound = encoder.wire_audio(
                            [value], [aspect], 1, [5],
                            {} if looped is None else {5: (looped, 1)})
                    heard = np.concatenate([np.zeros((600, 2)), sound,
                                            np.zeros((600, 2))])[:, 1]
                    got = v8.Receiver().picture(heard, 600, 1.0)
                    shape = (got.details.ratio or
                             wire.ASPECT_RATIOS[got.details.aspect_code])
                    window = fit_viewport((1200, 900), shape)[2:]
                    self.assertAlmostEqual(round_in(luma(got), *window), 1,
                                           delta=.03)
                    shown = np.asarray(preview.convert('L'), float)
                    self.assertAlmostEqual(round_in(shown, *preview.size), 1,
                                           delta=.03)

    def test_received_with_no_header_at_all(self):
        audio = self.audio.copy()
        for start in range(0, len(audio), PACKET):
            audio[start:start+288] = 0
        report = self._receive(audio)
        self.assertGreaterEqual(report['verified'], self.COUNT-4)

    def test_silence_does_not_put_off_the_search(self):
        """No header at all, silence first: found within some packets, not
        only after the two seconds between looks."""
        from types import SimpleNamespace
        from tools.v8_receiver import HeaderlessFinder
        signal = self.audio[:, 1].astype(np.float64)
        for start in range(0, len(signal), PACKET):
            signal[start:start+288] = 0
        audio = np.concatenate([np.zeros(self.rate//5), signal])
        source = SimpleNamespace(rate=self.rate, frame=PACKET, total=0, _sought=0,
                                 _sought_level=0.0, _profile_headers=[])
        finder = HeaderlessFinder()
        for source.total in range(1024, len(audio), 1024):
            heard = audio[max(0, source.total-4*PACKET):source.total]
            if finder.seek(source, heard, None, 0) is not None:
                break
        self.assertLess(source.total, self.rate//5+4*PACKET)

    def test_one_header_missing_costs_no_picture(self):
        audio = self.audio.copy()
        audio[6*PACKET:6*PACKET+288] = 0
        self.assertGreaterEqual(self._receive(audio)['verified'], self.COUNT-1)

    def test_the_sound_on_the_free_channel_is_played(self):
        """Live: a tone beside the picture reaches the speaker, and nothing
        of the picture's signal does, whichever channel carries it."""
        for side in (0, 1):
            with self.subTest(picture_channel=side):
                heard = self._listen(side)
                started = np.flatnonzero(np.abs(heard) > .02)
                self.assertGreater(len(started), 0, 'nothing was played')
                sound = heard[started[0]:]
                self.assertGreater(len(sound), self.rate//2)
                sound = sound[self.rate//10:]
                power = np.abs(np.fft.rfft(sound*np.hanning(len(sound))))**2
                pitch = np.fft.rfftfreq(len(sound), 1/self.rate)
                self.assertAlmostEqual(pitch[power.argmax()], 440, delta=5)
                self.assertLess(power[pitch > 1500].sum(), 1e-3*power.sum())

    def _listen(self, side, seconds=3.0):
        """What the live receiver plays, with stand-ins for both devices."""
        from tools import modem_live
        rate, played, stop = self.rate, [], threading.Event()
        picture = np.tile(self.audio[:, 1], 5)[:int(seconds*rate)]
        captured = np.empty((len(picture), 2), np.float32)
        captured[:, side] = picture
        captured[:, 1-side] = .2*np.sin(
            2*np.pi*440*np.arange(len(picture))/rate)

        class Stream:
            samplerate, channels, latency = float(rate), 2, .05
            active = closed = stopped = False

            def __init__(self, **_):
                pass

            def __enter__(self):
                self.start()
                return self

            def __exit__(self, *_):
                self.stop()

            def start(self):
                self.active, self.began = True, time.monotonic()

            def stop(self):
                self.active = False

            abort = close = stop

        class Input(Stream):
            def __init__(self, callback, **_):
                self.callback = callback

            def start(self):
                super().start()
                threading.Thread(target=self._feed, daemon=True).start()

            def _feed(self):
                for i in range(0, len(captured)-512, 512):
                    wait = self.began+i/rate-time.monotonic()
                    if not self.active or stop.wait(max(0, wait)):
                        return
                    self.callback(captured[i:i+512], 512, None, None)
                stop.set()

        class Output(Stream):
            written = 0

            @property
            def write_available(self):
                if not self.active:
                    return rate//5
                return max(0, int(rate/5+(time.monotonic()-self.began)*rate -
                                  self.written))

            def write(self, block):
                played.append(np.array(block[:, 0]))
                self.written += len(block)
                return False

        device = {'name': 'stand-in', 'hostapi': 0, 'index': 0,
                  'max_input_channels': 2, 'max_output_channels': 2,
                  'default_samplerate': float(rate)}
        audio = types.ModuleType('sounddevice')
        audio.query_devices = lambda which=None, kind=None: (
            [device] if which is None and kind is None else device)
        audio.query_hostapis = lambda index=None: (
            ({'name': 'stand-in'},) if index is None else {'name': 'stand-in'})
        audio.check_output_settings = lambda **_: None
        audio.check_input_settings = lambda **_: None
        audio.PortAudioError = OSError
        audio.InputStream, audio.OutputStream = Input, Output
        args = modem_live.parser().parse_args([
            'receive', '--device', '0', '--audio-output-device', '0',
            '--headless'])
        args.stop_event = stop
        with mock.patch.dict(sys.modules, {'sounddevice': audio}), \
                contextlib.redirect_stdout(io.StringIO()):
            modem_live.run_receive(args)
        return np.concatenate(played or [np.zeros(1)])

    def test_a_smaller_picture_keeps_letters_strong_and_has_no_halos(self):
        code = wire.aspect_wire_code((896, 672))
        rows, cols = v8.full_size(code)
        wide = 896/240                          # page pixels to a coded one
        k = cols/240                            # a page as much larger as the picture sent
        page = np.full((round(672*k), round(896*k), 3), 90, np.uint8)
        page[:, round(300*k):] = 200            # an edge
        left = round(160*k*wide+600-160*wide)   # as far into a coded pixel at every size
        page[round(100*k):round(500*k), left:left+round(wide)] = 20    # a stroke, one coded pixel wide
        luma = v8.Source(page, code).planes()[0]
        self.assertEqual(luma.shape, (rows, cols))
        self.assertGreaterEqual(float(luma.min()), 19)
        self.assertLessEqual(float(luma[:, :int(590*k/wide)].max()), 201)
        self.assertGreaterEqual(float(luma[:, :int(290*k/wide)].min()), 89)
        middle = luma[rows//2, int(580*k/wide):int(625*k/wide)]
        self.assertLess(float(middle.min()), 80)

    def test_a_hard_sharp_picture_is_sent_at_full_size(self):
        """Letters and charts are the hardest pictures to code."""
        rng = np.random.default_rng(0)
        chart = np.kron(rng.integers(0, 2, (60, 80, 3)),
                        np.ones((8, 8, 1))).astype(np.uint8)*255
        code = wire.aspect_wire_code((640, 480))
        sender, receiver = v8.Sender(), v8.Receiver()
        for number in range(3):
            sound = sender.packet(chart, v8.pack_details(code, number))
            got = receiver.picture(np.concatenate(
                [np.zeros(200), sound, np.zeros(200)]), 200, 1.0)
            self.assertEqual(got.shapes[0], v8.full_size(code))

    def test_the_preview_is_the_picture_that_is_coded(self):
        """The sender window's "Encoder input" has the size, the shape and the
        look of what the receiver gets over clean sound."""
        rows, cols = np.mgrid[:480, :640]
        rgb = np.stack([cols*255//639, rows*255//479,
                        128+100*np.sin(cols/40)], 2).astype(np.uint8)
        code = wire.aspect_wire_code((640, 480))
        sender, receiver = v8.Sender(), v8.Receiver()
        for tones in ((1.0, 1.0), (1.2, 1.4)):
            sent = v8.Source(rgb, code, *tones).planes()
            sound = sender.packet(rgb, v8.pack_details(code, 0), *tones)
            got = receiver.picture(np.concatenate(
                [np.zeros(200), sound, np.zeros(200)]), 200, 1.0)
            self.assertEqual(tuple(p.shape for p in sent), got.shapes)
            at = 0
            for plane in sent:
                part = got.values[at:at+plane.size].reshape(plane.shape)
                at += plane.size
                self.assertLess(np.abs((part+1)*127.5-plane).mean(), 4)

    def test_a_foreign_id_alone_is_not_an_old_version(self):
        """Compression garbles the ID of a V8 packet now and then."""
        from tools.modem_live import _PictureChannel
        channel = _PictureChannel()
        channel.start(2, 48000)
        def old(number, mode):
            return channel.observe([{'position': PACKET*number, 'scale': 1.,
                                     'side_index': 1, 'mode': mode}])[0]['old_wire']
        self.assertEqual([old(i+1, mode) for i, mode in enumerate(
            (v8.V8_MODE, 3, v8.V8_MODE, 3, 3))], [False]*4+[True])



if __name__ == '__main__':
    unittest.main()
