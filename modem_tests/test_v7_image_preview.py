"""Source/resized stage preview checks for the standalone V7 sender."""
from argparse import Namespace
from io import BytesIO
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from animation_modem import v7                                      # noqa: E402
from tools import v7_live                                            # noqa: E402
from tools import v7_image_preview                                    # noqa: E402
from tools.v7_image_preview import ImagePreviewWorker                # noqa: E402
from tools.v7_preview_protocol import (Joiner, pack_preview_datagram,  # noqa: E402
                                       parse_preview_datagram, split_message)


TARGET = .1521/np.sqrt(1+10**(v7.CLOCK_REL_DB/10))


class ImagePreviewTests(unittest.TestCase):
    def test_resized_stage_is_the_rgb_input_used_to_create_encoder_values(self):
        model = v7.load_model(TARGET, 'nearest')
        yy, xx = np.mgrid[0:480, 0:640]
        source = np.stack((xx % 256, yy % 256, (xx+yy) % 256), axis=-1)
        source = source.astype(np.uint8)

        values, _aspect, resized = v7_live._values(
            model, source, encode_filter='nearest', brightness=1.0,
            gamma=1.0, return_resized=True)
        expected = v7.prepare_image(Image.fromarray(source), 'nearest')

        self.assertEqual(resized.size, (80, 96))
        np.testing.assert_array_equal(np.asarray(resized), np.asarray(expected))
        self.assertEqual(values.shape, (model.coder.source_count,))

    def test_dct_encode_preview_does_not_reconstruct_encoded_values(self):
        model = v7.load_model(TARGET, 'nearest')
        source = np.zeros((120, 160, 3), dtype=np.uint8)

        values, _aspect, resized = v7_live._values(
            model, source, brightness=1.0, gamma=1.0,
            dct_encode=True, return_resized=True)

        self.assertEqual(resized.size, (160, 120))
        self.assertEqual(values.shape, (model.coder.source_count,))

    def test_preview_datagram_identifies_the_image_stage(self):
        message = pack_preview_datagram(
            37, 6, 123456789, 'resized', b'jpeg-data')

        self.assertEqual(parse_preview_datagram(message),
                         (37, 6, 123456789, 'resized', b'jpeg-data'))
        self.assertIsNone(parse_preview_datagram(b'invalid'))
        with self.assertRaisesRegex(ValueError, 'unknown image preview stage'):
            pack_preview_datagram(1, 0, 1, 'encoded', b'jpeg-data')

    def test_preview_datagrams_fit_the_macos_udp_limit(self):
        # macOS rejects a UDP datagram over net.inet.udp.maxdgram (9216 by
        # default) with EMSGSIZE; the sender GUI showed "Errno 40".
        macos_default_limit = 9216
        rng = np.random.default_rng(5)
        for width, height in ((200, 112), (256, 320), (1280, 720)):
            noisy = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            with self.subTest(size=(width, height)):
                message = pack_preview_datagram(
                    1, 0, 1, 'source',
                    v7_image_preview._preview_bytes(Image.fromarray(noisy)))
                pieces = split_message(message)
                self.assertGreater(len(pieces), 1)
                self.assertLessEqual(max(map(len, pieces)), macos_default_limit)
                joiner = Joiner()
                rng.shuffle(pieces)
                *early, last = [joiner.feed(piece) for piece in pieces]
                self.assertEqual(set(early), {None})
                self.assertEqual(last, message)

    def test_a_message_with_a_lost_piece_is_dropped(self):
        joiner = Joiner()
        first, second = (split_message(bytes([mark])*20000) for mark in (1, 2))
        self.assertIsNone(joiner.feed(first[0]))
        self.assertIsNone(joiner.feed(first[2]))
        self.assertEqual([joiner.feed(piece) for piece in second][-1],
                         b'\2'*20000)
        self.assertEqual(joiner.feed(b'small'), b'small')

    def test_the_pictures_of_the_wire_arrive_without_loss(self):
        noisy = Image.fromarray(np.random.default_rng(73).integers(
            0, 256, (112, 200, 3), dtype=np.uint8))
        for exact in (False, True):
            if exact:
                noisy.info['exact'] = '1'
            with Image.open(BytesIO(
                    v7_image_preview._preview_bytes(noisy))) as image:
                image.load()
                shown = image.convert('RGB')
            np.testing.assert_array_equal(np.asarray(shown), np.asarray(noisy))
            large = v7_image_preview.fit_picture(shown, (650, 400))
            if exact:                       # squares of 3 x 3, nothing else
                self.assertEqual(large.size, (600, 336))
                np.testing.assert_array_equal(
                    np.asarray(large)[1::3, 1::3], np.asarray(noisy))
            else:
                self.assertEqual(large.size, (650, 364))

    def test_worker_publishes_latest_stage_image_over_loopback(self):
        source = Image.new('RGB', (640, 480), (90, 120, 150))
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(('127.0.0.1', 0))
        receiver.settimeout(.1)
        worker = ImagePreviewWorker(receiver.getsockname()[1])
        try:
            worker.start()
            worker.submit(41, 3, source, source)
            worker.submit(42, 4, source, source)
            deadline = time.monotonic()+4
            newest, joiner = {}, Joiner()
            while time.monotonic() < deadline:
                try:
                    packet = joiner.feed(receiver.recvfrom(65507)[0])
                except socket.timeout:
                    continue
                parsed = parse_preview_datagram(packet or b'')
                if parsed is not None and parsed[0] == 42:
                    newest[parsed[3]] = parsed
                    if set(newest) == {'source', 'resized'}:
                        break
            self.assertEqual(set(newest), {'source', 'resized'})
            for stage, parsed in newest.items():
                self.assertEqual(parsed[1], 4)
                self.assertGreater(parsed[2], 0)
                self.assertEqual(parsed[3], stage)
                with Image.open(BytesIO(parsed[4])) as image:
                    self.assertEqual(image.size, (640, 480))
        finally:
            worker.close()
            receiver.close()

    def test_worker_close_drains_latest_frame_for_short_sends(self):
        frame = Image.new('RGB', (80, 96), (50, 70, 90))
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(('127.0.0.1', 0))
        receiver.settimeout(.1)
        worker = ImagePreviewWorker(receiver.getsockname()[1])
        try:
            worker.start()
            worker.submit(73, 2, frame, frame)
            worker.close()

            stages = set()
            deadline = time.monotonic()+2
            while time.monotonic() < deadline and stages != {
                    'source', 'resized'}:
                try:
                    packet, _address = receiver.recvfrom(65507)
                except socket.timeout:
                    continue
                parsed = parse_preview_datagram(packet)
                if parsed is not None and parsed[0] == 73:
                    stages.add(parsed[3])
            self.assertEqual(stages, {'source', 'resized'})
        finally:
            worker.close()
            receiver.close()

    def test_slow_image_renderer_keeps_only_the_latest_bounded_job(self):
        entered = threading.Event()
        release = threading.Event()
        original = v7_image_preview._preview_bytes

        def slow_encode(frame):
            entered.set()
            if not release.wait(2):
                raise RuntimeError('slow preview test timed out')
            return original(frame)

        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(('127.0.0.1', 0))
        receiver.settimeout(.1)
        worker = ImagePreviewWorker(receiver.getsockname()[1])
        frame = Image.new('RGB', (80, 96), (20, 30, 40))
        try:
            with mock.patch.object(v7_image_preview, '_preview_bytes',
                                   slow_encode):
                worker.start()
                worker.submit(50, 1, frame, frame)
                self.assertTrue(entered.wait(2))
                began = time.monotonic()
                for counter in range(51, 61):
                    worker.submit(counter, counter % 8, frame, frame)
                self.assertLess(time.monotonic()-began, .25)
                self.assertLessEqual(worker.jobs.qsize(), 1)
                release.set()
                deadline = time.monotonic()+4
                newest = set()
                while time.monotonic() < deadline:
                    try:
                        packet, _address = receiver.recvfrom(65507)
                    except socket.timeout:
                        continue
                    parsed = parse_preview_datagram(packet)
                    if parsed is not None and parsed[0] == 60:
                        newest.add(parsed[3])
                        if newest == {'source', 'resized'}:
                            break
                self.assertEqual(newest, {'source', 'resized'})
        finally:
            release.set()
            worker.close()
            receiver.close()

    def test_image_preview_does_not_change_samples_handed_to_output(self):
        class OutputStream:
            samplerate = 48000
            writes = []

            def __init__(self, **_kwargs):
                pass

            def __enter__(self):
                type(self).writes = []
                return self

            def __exit__(self, *_exc):
                return False

            def write(self, samples):
                type(self).writes.append(np.array(samples, copy=True))

        sounddevice = type('SoundDevice', (), {'OutputStream': OutputStream})

        class OneFrame:
            def __init__(self):
                self.calls = 0
                self.ended = False

            def __call__(self):
                self.calls += 1
                if self.calls == 1:
                    return np.zeros((96, 80, 3), dtype=np.uint8)
                self.ended = True
                return None

            def close(self):
                pass

        def send(with_preview, port):
            args = Namespace(
                fixture=None, encode_filter='box', rate=None,
                source='test', capture_fps=None, screen_backend='mss',
                speed=1.0, batch_frames=1, seconds=0, mono_sum=False,
                device=0, no_log=True, log=False, brightness=1.0,
                gamma=1.0, profile='fold-500', preview=False,
                image_preview_port=port if with_preview else None,
                preview_stage='resized')
            with mock.patch.dict(sys.modules, {'sounddevice': sounddevice}), \
                    mock.patch('tools.v7_live._capture',
                               return_value=OneFrame()), \
                    mock.patch('tools.v7_capture.Throttled',
                               side_effect=lambda grab, _hz: grab):
                v7_live.run_send(args)
            return tuple(OutputStream.writes)

        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(('127.0.0.1', 0))
        try:
            without_preview = send(False, receiver.getsockname()[1])
            with_preview = send(True, receiver.getsockname()[1])
        finally:
            receiver.close()
        self.assertTrue(without_preview)
        self.assertEqual(len(with_preview), len(without_preview))
        for actual, expected in zip(with_preview, without_preview):
            np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
