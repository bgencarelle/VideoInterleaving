"""V8: one picture per packet, through the compiled sender and receiver and
through the live tool's own paths."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from animation_modem import transport3, v7, v8

RATE, PACKET = v7.RATE, v7.PULSE_FRAME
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
        cls.sender = v8.Sender(1e6)          # no hurry: the same packets every time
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

    def test_every_packet_stands_alone(self):
        """A receiver that has seen others, in any order, reads each packet
        exactly as one that has seen nothing."""
        used = v8.Receiver()
        for index in (4, 0, 5, 5, 2, 1, 3):
            alone, among = (self._read(self.packets[index], receiver=receiver)
                            for receiver in (None, used))
            np.testing.assert_array_equal(alone.values, among.values)

    def test_damage_softens_the_picture_and_does_not_end_it(self):
        """No cliff: the error grows step by step, far into hopeless sound."""
        rng = np.random.default_rng(4)
        errors = []
        for noise in (0, .005, .02, .05, .1):
            pictures = [self._read(packet+rng.normal(0, noise, PACKET))
                        for packet in self.packets]
            self.assertTrue(all(pictures))
            errors.append(np.mean([error(picture, source) for picture, source
                                   in zip(pictures, self.sources)]))
        for better, worse in zip(errors, errors[1:]):
            self.assertLess(better, worse+.2)
            self.assertLess(worse, 2.2*better)

    def test_good_sound_brings_the_sharp_pictures(self):
        """Three of them on a clean copy, fewer with more noise, then the
        levels; and what is shown gets no worse than those alone."""
        rng = np.random.default_rng(6)
        for noise, least, most in ((0, 3, 3), (.004, 2, 2), (.012, 1, 1), (.05, 0, 0)):
            for packet in self.packets:
                picture = self._read(packet+rng.normal(0, noise, PACKET))
                self.assertTrue(least <= picture.sharp <= most, (noise, picture.sharp))
                self.assertEqual(picture.room is None, picture.sharp > 0)

    def _through(self, change, least=5, worst=45):
        """All packets as one recording, changed, then read. How many must
        be read, and the largest brightness error allowed."""
        audio = change(np.concatenate([np.zeros(600), *self.packets, np.zeros(3000)]))
        audio = .8*audio/np.abs(audio).max()
        seen, receiver = {}, v8.Receiver()
        for start, scale, _, direction, _ in v7.pulse_frame_profile_hits(
                np.asarray(audio, np.float32), direction='forward'):
            picture = receiver.picture(audio, start, scale)
            if picture is not None:
                index = picture.details.source_index
                seen[index] = error(picture, self.sources[index])
        self.assertGreaterEqual(len(seen), least)
        self.assertLess(max(seen.values()), worst)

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
                delay = base+swing*np.sin(2*np.pi*.7*time)
                self._through(lambda x: (1-share)*x+share*self._delayed(x, delay))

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
        dull = butter(4, 4000, fs=RATE, output='sos')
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

    def test_hard_and_odd_pictures_are_sent(self):
        rng = np.random.default_rng(2)
        noise = rng.integers(0, 256, (480, 640, 3), np.uint8)
        for source in (noise, np.zeros((64, 64, 3), np.uint8),
                       np.full((1080, 1920, 3), 255, np.uint8),
                       noise[:17, :9], scenery(0, 37, 911)):
            code = v7.aspect_wire_code(source.shape[1::-1])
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

    def test_header_is_as_loud_as_v7s_and_the_end_mark_is_not(self):
        """The receiver sets its gain from the header; a loud end mark is bent
        by a hot tape, which spoils the timing."""
        for packet in self.packets:
            self.assertAlmostEqual(float(np.max(np.abs(packet[:280]))),
                                   transport3.HEADER_ARRIVAL_PEAK, delta=.05)
            self.assertAlmostEqual(float(np.max(np.abs(packet[-90:]))), .55,
                                   delta=.05)

    def test_details_survive_packing(self):
        loop = v7.LoopInfo(300, 41, True)
        for direction in (-1, 1):
            for turn in (0, 1):
                raw = v8.pack_details(3 | v7.ASPECT_SCREEN, 32766, loop,
                                      direction, turn)
                details = v8.unpack_details(raw)
                self.assertEqual((details.aspect_code, details.screen_aspect,
                                  details.source_index, details.direction),
                                 (3, True, 32766, direction))
                self.assertEqual(details.loop_field, loop.phase_field if turn
                                 else loop.frames_field)
        with self.assertRaises(ValueError):
            v8.pack_details(0, 32767)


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
        from tools import v7_live
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args = v7_live.parser().parse_args(list(arguments))
            (v7_live.run_send if args.mode == 'send' else
             v7_live.run_receive)(args)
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

    def test_sender_window_shows_no_v7_encode_settings(self):
        from tools import v7_send_gui as gui
        devices = [gui.OutputDevice(0, 'Out', 2, 48000)]

        class Audio:
            @staticmethod
            def check_output_settings(**_):
                pass
        settings = {'device': 0, 'source': 'test', 'profile': 'v8-mono',
                    'dct_encode': False, 'pixel_encode': True,
                    'dct_kernel': 'no such kernel', 'source_audio': 'off'}
        command = gui.build_command(settings, devices, Audio)
        self.assertEqual(command[command.index('--profile')+1], 'v8-mono')
        self.assertIn('--mono-video-side', command)
        for word in command:
            self.assertNotRegex(word, r'^--(no-)?(dct|pixel|luma|clip|encode|'
                                      r'linear|perceptual|capture-filter)')

    def test_the_window_adds_no_ripples(self):
        """V8's sharp picture is pixels; reconstruction is not for them."""
        from tools.v7_gl_viewer import dct_reconstruct_planes
        edge = np.full((80, 104), -.9, np.float32)
        edge[:, 50:] = .9
        colour = np.zeros((40, 52), np.float32)
        for plane, shown in zip((edge, colour, colour), dct_reconstruct_planes(
                (edge, colour, colour), '4x', edge='on', chroma='guided',
                finished=True)):
            np.testing.assert_array_equal(shown, plane)
        hard = dct_reconstruct_planes((edge, colour, colour), 'pixel',
                                      finished=True)[0]
        np.testing.assert_allclose(hard[::8, ::8], edge, atol=1e-5)

    def test_sender_window_says_what_v8_uses(self):
        from tools import v7_send_gui as gui
        window = gui.SenderGui()
        for profile, count in (('v8-mono', 1), ('aspect-mono-500', 0)):
            window._assign('profile', profile)
            kinds = [kind for kind, _ in window._setup_items(1000)]
            self.assertEqual(kinds.count('hint'), count)
            titles = [title for title, _ in window._setup_sections()]
            self.assertEqual('Picture encode' in titles, not count)


if __name__ == '__main__':
    unittest.main()
