"""``main.py --mode modem`` from the command line to a decoded recording."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np
from PIL import Image

from animation_modem import v8
from animation_modem import wire as P

REPO = Path(__file__).resolve().parents[1]
READY, WHY = v8.available()


def source_tree(root, count=3):
    for name, color in [
        ('face/0_rest', (0, 0, 0, 255)),
        ('face/2_face', (200, 40, 20, 128)),
        ('face/10_face', (20, 200, 40, 255)),
        ('float/255_overlay', (10, 30, 240, 128)),
    ]:
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(count):
            Image.new('RGBA', (80, 45), color).save(folder / f'frame_{i}.png')


def packets(path, speed=1.0):
    """What V8's receiver makes of each packet of a recording."""
    with wave.open(str(path), 'rb') as source:
        sound = np.frombuffer(source.readframes(source.getnframes()),
                              '<i2').reshape(-1, 2).astype(float)/32767
    if np.any(sound[:, 0]):
        raise AssertionError('the channel beside the picture is not silent')
    receiver, length = v8.Receiver(), round(P.PULSE_FRAME/speed)
    padded = np.concatenate([sound[:, 1], np.zeros(200)])
    return [receiver.picture(padded, start, 1/speed)
            for start in range(0, len(sound), length)]


@unittest.skipUnless(READY, WHY)
class ModemModeTests(unittest.TestCase):
    def _run(self, root, *options, blocked=()):
        script = ('import sys, runpy\n'
                  'class Block:\n'
                  '    def find_spec(self, name, path=None, target=None):\n'
                  f'        if name.split(".")[0] in {tuple(blocked)!r}:\n'
                  '            raise ImportError("blocked unused dependency "+name)\n'
                  'sys.meta_path.insert(0, Block())\n'
                  'target = sys.argv.pop(1)\n'
                  f'sys.path.insert(0, {str(REPO)!r})\n'
                  'runpy.run_path(target, run_name="__main__")\n')
        return subprocess.run(
            [sys.executable, '-c', script, str(REPO/'main.py'),
             '--mode', 'modem', '--dir', str(root/'images'),
             '--modem-pair', '1,0', *options],
            cwd=REPO, text=True, capture_output=True, timeout=60)

    def test_the_picture_folders_become_v8_packets(self):
        with tempfile.TemporaryDirectory() as temp:
            root, wav = Path(temp), Path(temp)/'test.wav'
            source_tree(root/'images')
            result = self._run(root, '--modem-wav', str(wav), '--modem-frames',
                               '5', '--modem-log-frames',
                               blocked=('glfw', 'OpenGL', 'moderngl',
                                        'sounddevice', 'mido'))
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            reports = [json.loads(line) for line in result.stdout.splitlines()
                       if line.startswith('{')]
            self.assertEqual([r['profile'] for r in reports], [v8.PROFILE]*5)
            self.assertTrue(all('fifo_hits' in report for report in reports))
            read = packets(wav)
            self.assertEqual(len(read), 5)
            self.assertEqual([p.details.source_index for p in read],
                             [r['source_index'] for r in reports])
            self.assertEqual([p.details.source_index for p in read[:4]],
                             [0, 2, 1, 1])
            # 80 x 45 is 16:9, and the layers are put together in full.
            face = np.array([200, 40, 20])*128/255+np.array([4, 4, 4])*127/255
            wanted = np.array([10, 30, 240])*128/255+face*127/255
            bright = wanted @ [.299, .587, .114]
            for picture in read:
                self.assertEqual(picture.details.aspect_code, 3)
                rows, cols = picture.shapes[0]
                got = 127.5*(np.mean(picture.values[:rows*cols])+1)
                self.assertLess(abs(got-bright), 4)

    def test_faster_playback_and_the_loop_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            root, wav = Path(temp), Path(temp)/'fast.wav'
            source_tree(root/'images')
            result = self._run(root, '--modem-wav', str(wav), '--modem-frames',
                               '6', '--modem-speed', '1.5')
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            details = [p.details for p in packets(wav, 1.5)]
            self.assertEqual([d.source_index for d in details[:4]], [0, 1, 2, 1])
            # The loop's length goes along in turn with its phase.
            self.assertEqual({d.loop_field & ~P.LOOP_ONE_WAY for d in details
                              if d.loop_kind == v8.LOOP_FRAMES}, {3})

    def test_wav_rejects_live_midi_clock_without_prompting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_tree(root/'images')
            result = self._run(root, '--modem-wav', str(root/'midi.wav'),
                               '--modem-clock', '0', '--modem-frames', '5')
            self.assertEqual(result.returncode, 2, result.stdout+result.stderr)
            self.assertIn('--modem-wav requires the free clock', result.stderr)

    def test_bakes_are_refused_with_the_way_out(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(
                [sys.executable, str(REPO/'main.py'), '--mode', 'modem',
                 '--bake-dir', temp], cwd=REPO, text=True,
                capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 2)
            self.assertIn('use --dir', result.stderr)


if __name__ == '__main__':
    unittest.main()
