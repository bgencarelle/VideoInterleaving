"""The larger picture sizes (V8_RESOLUTION): each is a format of its own, in a
packet as long as the others. A process can hold one size, so each has its own."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from animation_modem import v8

READY, WHY = v8.available()
# name: size at 4:3, and the finest grating (cycles in a quarter of the width)
# that must keep half its contrast over clean sound
SIZES = {'': ((180, 240), 24), 'weighted-320': ((240, 320), 32),
         'weighted-480': ((360, 480), 48), 'weighted-640': ((480, 640), 64)}
CYCLES = (6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72)


def chart(tile=320):
    """Twelve gratings, upright and lying in turn, from coarse to fine."""
    along = np.arange(tile)
    out = np.empty((3*tile, 4*tile, 3), np.uint8)
    for p, cycles in enumerate(CYCLES):
        wave = np.round(127.5+96*np.cos(2*np.pi*cycles*along/tile))
        row, col = divmod(p, 4)
        out[row*tile:(row+1)*tile, col*tile:(col+1)*tile] = (
            wave[None, :, None] if p % 2 == 0 else wave[:, None, None])
    return out


def contrasts(luma):
    """What is left of every grating: 1 is all of it."""
    side = luma.shape[1]//4
    at = (np.arange(side)+.5)/side
    out = []
    for p, cycles in enumerate(CYCLES):
        row, col = divmod(p, 4)
        patch = luma[row*side:(row+1)*side, col*side:(col+1)*side]
        line = patch.mean(0 if p % 2 == 0 else 1)
        out.append(2*abs(np.mean((line-line.mean())
                                 * np.exp(-2j*np.pi*cycles*at)))*127.5/96)
    return np.array(out)


def make(folder, name):
    sender, receiver = v8.Sender(), v8.Receiver()
    sound = np.concatenate([np.zeros(200), sender.packet(
        chart(), v8.pack_details(1, 7)), np.zeros(200)]).astype(float)
    picture = receiver.picture(sound, 200, 1.)
    rows, cols = picture.shapes[0]
    np.savez(folder/f'{name or "standard"}.npz', sound=sound, parts=picture.parts,
             size=picture.shapes[0], version=v8.VERSION,
             contrasts=contrasts(picture.values[:rows*cols].reshape(rows, cols)))


def read(folder, name):
    """Which of the others' packets this size takes for its own."""
    taken = []
    for other in SIZES:
        receiver = v8.Receiver()
        sound = np.load(folder/f'{other or "standard"}.npz')['sound']
        if receiver.is_packet(sound, 200, 1.) or receiver.picture(
                sound, 200, 1.) is not None:
            taken.append(other or 'standard')
    (folder/f'{name or "standard"}.txt').write_text(' '.join(taken))


def start(name, *command):
    return subprocess.run([sys.executable, *command], cwd=ROOT, text=True,
                          env={**os.environ, 'V8_RESOLUTION': name, 'V8_PLACEMENT': ''},
                          capture_output=True)


@unittest.skipUnless(READY, WHY)
class ResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        place = tempfile.TemporaryDirectory()
        cls.addClassCleanup(place.cleanup)
        cls.folder, cls.made = Path(place.name), {}
        for step in ('make', 'read'):
            for name in SIZES:
                done = start(name, __file__, step, place.name, name)
                if done.returncode:
                    raise AssertionError(f'{name or "standard"}: {done.stderr[-2000:]}')
        for name in SIZES:
            with np.load(cls.folder/f'{name or "standard"}.npz') as data:
                cls.made[name] = dict(data)

    def test_every_size_arrives_whole_in_a_packet_of_the_same_length(self):
        for name, (size, _) in SIZES.items():
            with self.subTest(name or 'standard'):
                made = self.made[name]
                self.assertEqual(tuple(made['size']), size)
                self.assertEqual(int(made['parts']), v8.PARTS)
                self.assertEqual(len(made['sound']), v8.PACKET+400)

    def test_a_larger_size_shows_finer_detail(self):
        for name, (_, finest) in SIZES.items():
            with self.subTest(name or 'standard'):
                left = self.made[name]['contrasts'][CYCLES.index(finest)]
                self.assertGreater(left, .5)
        for small, large in zip([*SIZES][:-1], [*SIZES][1:]):
            at = CYCLES.index(SIZES[large][1])
            with self.subTest(f'{large} over {small or "standard"}'):
                self.assertGreater(self.made[large]['contrasts'][at],
                                   self.made[small]['contrasts'][at]+.1)

    def test_no_size_takes_the_packet_of_another(self):
        for name in SIZES:
            self.assertEqual((self.folder/f'{name or "standard"}.txt').read_text(),
                             name or 'standard')
        self.assertEqual(len({int(m['version']) for m in self.made.values()}),
                         len(SIZES))

    def test_everything_v8_promises_holds_at_every_size(self):
        for name in [*SIZES][1:]:
            with self.subTest(name):
                done = start(name, '-m', 'unittest', 'modem_tests.test_v8')
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])

    def test_one_receiver_reads_them_all(self):
        sounds = [self.made[name]['sound'] for name in SIZES]
        for first, size in zip(sounds, v8.SIZES):
            with self.subTest(size):
                receiver = v8.AnyReceiver()     # the first packet, whatever its size
                picture = receiver.picture(first, 200, 1.)
                self.assertEqual(picture.parts, v8.PARTS)
                self.assertEqual((receiver.size, picture.shapes[0]),
                                 (size, v8.full_size(1, size)))
        receiver = v8.AnyReceiver()             # and a sender that changes its size
        for sound, size in zip(sounds*2, [*v8.SIZES][:len(sounds)]*2):
            got = [receiver.picture(sound, 200, 1.) for _ in range(4)]
            self.assertLessEqual(sum(p is None for p in got), 2, size)
            self.assertIsNotNone(got[-1], size)
            self.assertEqual(receiver.size, size)

    def test_a_size_is_sent_as_chosen(self):
        for size in v8.SIZES:
            sender = v8.Sender(size)
            packet = sender.packet(chart(), v8.pack_details(1, 3))
            sound = np.concatenate([np.zeros(200), packet, np.zeros(200)])
            picture = v8.Receiver(size=size).picture(sound, 200, 1.)
            self.assertEqual(picture.shapes[0], v8.full_size(1, size))
        with self.assertRaises(ValueError):     # made ready for another size
            sender.send(v8.Source(chart(), 1, size='240x180'), v8.pack_details(1, 3))
        with self.assertRaises(ValueError):
            v8.Sender('800x600')

    def test_the_short_packets_arrive_whole_at_every_usual_rate(self):
        """Through the sender's WAV export and the live receiver: 30 pictures a
        second, found by their own ID, and a stream that changes its kind."""
        from scipy.io import wavfile
        from animation_modem import wire
        self.assertEqual(wire.packet_fps(v8.Sender('320x240-30fps').frame), 30)
        for rate in (44100, 48000, 96000):
            with self.subTest(rate=rate):
                wav = self.folder/f'fast{rate}.wav'
                self._export(wav, '320x240-30fps', rate)
                _, sound = wavfile.read(wav)
                self.assertEqual(len(sound), 12*rate//30)
                got = self._received(wav)
                self.assertEqual([shape for shape, _ in got], [(320, 240)]*12)
                self.assertGreaterEqual(min(parts for _, parts in got), 13)
        sounds = []
        for size in ('240x180', '320x240-30fps', '480x360'):
            self._export(self.folder/'one.wav', size, 48000)
            sounds.append(wavfile.read(self.folder/'one.wav')[1])
        wavfile.write(self.folder/'all.wav', 48000, np.concatenate(sounds))
        got = self._received(self.folder/'all.wav')
        for size in ((240, 180), (320, 240), (480, 360)):     # the test picture is upright
            self.assertGreaterEqual(sum(shape == size for shape, _ in got), 9, size)

    def _export(self, path, size, rate):
        done = start('', 'tools/modem_live.py', 'send', '--source', 'test',
                     '--picture-size', size, '--frames', '12', '--rate', str(rate),
                     '--write', str(path), '--no-log')
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])

    def _received(self, path):
        """(rows and columns, parts) of every picture the live receiver shows."""
        done = start('', '-c', """if True:
            import contextlib, io, json, sys
            from tools import modem_live, v8_receiver
            seen, decode = [], v8_receiver.V8PacketReader.decode
            def keep(self, *args):
                results, info = decode(self, *args)
                seen.extend((r.diag['display_grids'][0], r.diag['parts'])
                            for r in results if r.diag.get('displayable'))
                return results, info
            v8_receiver.V8PacketReader.decode = keep
            with contextlib.redirect_stdout(io.StringIO()):
                modem_live.run_receive(modem_live.parser().parse_args(
                    ['receive', '--headless', '--read', sys.argv[1]]))
            print(json.dumps(seen))""", str(path))
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return [(tuple(shape), parts) for shape, parts in json.loads(done.stdout)]

    def test_an_unknown_size_is_refused(self):
        done = start('weighted-123', '-c', 'import animation_modem.v8')
        self.assertIn('Unknown V8_RESOLUTION', done.stderr)


if __name__ == '__main__':
    {'make': make, 'read': read}[sys.argv[1]](Path(sys.argv[2]), sys.argv[3])
