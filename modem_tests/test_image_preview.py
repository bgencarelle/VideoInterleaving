"""The two pictures the sender window previews: the source and what is coded."""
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

from animation_modem import v8                                        # noqa: E402
from tools import modem_live                                            # noqa: E402
from tools import modem_image_preview                                    # noqa: E402
from tools.modem_image_preview import ImagePreviewWorker                # noqa: E402
from tools.modem_preview_protocol import (Joiner, pack_preview_datagram,  # noqa: E402
                                       parse_preview_datagram, split_message)



class ImagePreviewTests(unittest.TestCase):
    def test_the_coded_stage_is_the_size_and_shape_that_is_sent(self):
        encoder = modem_live.build_send_encoder(
            modem_live.parser().parse_args(['send', '--source', 'test']))
        source = np.zeros((480, 640, 3), np.uint8)
        source[:, 320:] = 200
        value, aspect, shown = encoder.frame_values(source, preview=True)
        rows, cols = v8.full_size(aspect)
        self.assertEqual(shown.size, (cols, rows))
        luma = np.asarray(shown.convert('L'), int)
        self.assertLess(np.abs(luma-value.planes()[0]).max(), 3)

    def test_the_largest_size_reaches_the_window_pixel_for_pixel(self):
        rng = np.random.default_rng(2)
        pixels = rng.integers(0, 256, (480, 640, 3), np.uint8)   # cannot be packed small
        exact = Image.fromarray(pixels)
        exact.info['exact'] = '1'
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as window:
            window.bind(('127.0.0.1', 0))
            window.settimeout(2)
            worker = ImagePreviewWorker(window.getsockname()[1])
            worker.start()
            self.addCleanup(worker.close)
            worker.submit(1, 0, pixels, exact, sent=exact)
            joiner, got = Joiner(), {}
            while 'sent' not in got:
                message = joiner.feed(window.recv(65507))
                if message is not None:
                    _, _, _, stage, data = parse_preview_datagram(message)
                    got[stage] = Image.open(BytesIO(data))
        for stage in ('resized', 'sent'):
            self.assertEqual(got[stage].info.get('exact'), '1')
            np.testing.assert_array_equal(np.asarray(got[stage]), pixels)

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
                    modem_image_preview._preview_bytes(Image.fromarray(noisy)))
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
                    modem_image_preview._preview_bytes(noisy))) as image:
                image.load()
                shown = image.convert('RGB')
            np.testing.assert_array_equal(np.asarray(shown), np.asarray(noisy))
            large = modem_image_preview.fit_picture(shown, (650, 400))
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
        original = modem_image_preview._preview_bytes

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
            with mock.patch.object(modem_image_preview, '_preview_bytes',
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
            args = modem_live.parser().parse_args([
                'send', '--source', 'test', '--device', '0', '--no-log',
                *(('--image-preview-port', str(port))
                  if with_preview else ())])
            with mock.patch.dict(sys.modules, {'sounddevice': sounddevice}), \
                    mock.patch('tools.modem_live._capture',
                               return_value=OneFrame()), \
                    mock.patch('animation_modem.v8.Sender',
                               wraps=v8.Sender), \
                    mock.patch('tools.modem_capture.Throttled',
                               side_effect=lambda grab, _hz: grab):
                modem_live.run_send(args)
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
