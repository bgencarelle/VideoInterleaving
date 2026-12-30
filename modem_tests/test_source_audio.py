"""Source-audio buffering and mono routing helpers stay device-independent."""
import functools
import http.server
import io
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from animation_modem import wire
from tools.modem_source_audio import (DeviceSourceAudio, FFmpegSourceAudio,
                                   ClockMatchedReader, PacketAudioDelay,
                                   SampleBuffer, SharedVideoAudioSource)

ROOT = Path(__file__).resolve().parents[1]


class StreamOpeningTests(unittest.TestCase):
    """Streams through the real FFmpeg, from a server on this machine."""

    @classmethod
    def setUpClass(cls):
        if not shutil.which('ffmpeg'):
            raise unittest.SkipTest('needs FFmpeg')
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        # The index comes first: this server cannot seek.
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        'testsrc=size=64x48:rate=25', '-t', '8', '-movflags',
                        '+faststart', cls.folder.name+'/mute.mp4'],
                       check=True, stdin=subprocess.DEVNULL)

        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *_args):
                pass

        cls.server = http.server.ThreadingHTTPServer(
            ('127.0.0.1', 0),
            functools.partial(Quiet, directory=cls.folder.name))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)
        cls.base = f'http://127.0.0.1:{cls.server.server_port}/'

    def _open(self, address):
        return SharedVideoAudioSource(address, 48000, preserve_size=True)

    def test_a_stream_without_sound_still_gives_pictures(self):
        source = self._open(self.base+'mute.mp4')
        try:
            self.assertFalse(source.has_audio)
            self.assertIsNotNone(source.video_grab())
        finally:
            source.close()

    def test_an_address_that_does_not_open_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, '404'):
            self._open(self.base+'missing.mp4').close()

    def test_a_stream_that_sends_nothing_is_reported(self):
        silent = socket.create_server(('127.0.0.1', 0))
        self.addCleanup(silent.close)
        with mock.patch('tools.modem_source_audio.STREAM_WAIT_SECONDS', 1.0), \
                self.assertRaisesRegex(RuntimeError, 'no picture for 1 s'):
            self._open(f'http://127.0.0.1:{silent.getsockname()[1]}/x').close()


class SourceAudioTests(unittest.TestCase):
    def test_bounded_fifo_returns_zeros_on_underflow_and_drops_oldest(self):
        fifo = SampleBuffer(5)
        fifo.push(np.arange(5, dtype=np.float32))
        fifo.push(np.arange(5, 8, dtype=np.float32))

        np.testing.assert_array_equal(fifo.read(5), np.arange(3, 8))
        np.testing.assert_array_equal(fifo.read(3), np.zeros(3))
        self.assertEqual(fifo.dropped, 3)

    def test_packet_delay_tracks_actual_packet_sample_count(self):
        delay = PacketAudioDelay(extra_delay_ms=1)
        source = np.arange(1, 13, dtype=np.float32)
        first = delay.apply(source[:4], packet_samples=4, sample_rate=1000)
        second = delay.apply(source[4:8], packet_samples=4, sample_rate=1000)
        third = delay.apply(source[8:], packet_samples=4, sample_rate=1000)

        np.testing.assert_array_equal(first, np.zeros(4))
        np.testing.assert_array_equal(second, np.zeros(1).tolist()+[1, 2, 3])
        np.testing.assert_array_equal(third, [4, 5, 6, 7])

    def test_packet_delay_does_not_reset_when_emitted_blocks_round_differently(self):
        delay = PacketAudioDelay()
        source = np.arange(1, 14, dtype=np.float32)
        blocks = (source[:4], source[4:9], source[9:])
        output = np.concatenate([
            delay.apply(block, packet_samples=len(block), sample_rate=1000)
            for block in blocks
        ])

        np.testing.assert_array_equal(output[:4], 0.0)
        np.testing.assert_array_equal(output[4:], source[:-4])

    def test_delay_uses_actual_packet_samples_at_rate_and_speed(self):
        counts = []
        for sample_rate, speed in ((44_100, 1.0), (48_000, 2.0),
                                   (96_000, .5)):
            packet_samples = len(wire.speed_pulse_stream(
                np.zeros(wire.PULSE_FRAME, dtype=np.float32), speed,
                rate=sample_rate))
            counts.append(packet_samples)
            delay = PacketAudioDelay()
            first = delay.apply(np.ones(packet_samples), packet_samples,
                                sample_rate)
            second = delay.apply(np.full(packet_samples, 2.0),
                                 packet_samples, sample_rate)
            self.assertEqual(delay.delay_samples, packet_samples)
            np.testing.assert_array_equal(first, 0.0)
            np.testing.assert_array_equal(second, 1.0)

        self.assertLess(counts[1], counts[0])
        self.assertLess(counts[0], counts[2])

    def test_clock_match_tracks_a_synthetic_external_clock_drift(self):
        target = 2000
        fifo = SampleBuffer(max_samples=target*2)
        initial = np.arange(target, dtype=np.float32)
        fifo.push(initial)
        reader = ClockMatchedReader(fifo, target)
        next_sample = target
        source_phase = 0.0
        levels = []

        # 40,000 x 100 samples models over 80 seconds at 48 kHz with a
        # persistent +500 ppm capture-clock error.
        for _ in range(40_000):
            output = reader.read(100)
            self.assertEqual(output.shape, (100,))
            self.assertTrue(np.all(np.isfinite(output)))
            source_phase += 100.05
            count = int(source_phase)
            source_phase -= count
            fifo.push(np.arange(next_sample, next_sample+count,
                                dtype=np.float32))
            next_sample += count
            levels.append(fifo.available+len(reader._pending))

        self.assertLess(max(levels)-min(levels), 40)
        self.assertEqual(fifo.dropped, 0)
        self.assertGreater(reader.max_correction, 0.0)
        self.assertLessEqual(reader.max_correction, 600e-6)
        self.assertLessEqual(reader.max_correction,
                             ClockMatchedReader.MAX_CORRECTION)

    def test_clock_match_exposes_current_and_peak_correction_separately(self):
        target = 100
        fifo = SampleBuffer(max_samples=500)
        fifo.push(np.arange(200, dtype=np.float32))
        reader = ClockMatchedReader(fifo, target)

        reader.read(10)
        peak = reader.max_correction
        self.assertEqual(reader.current_correction, peak)

        fifo.read(90)
        reader.read(1)

        self.assertEqual(reader.current_correction, 0.0)
        self.assertEqual(reader.max_correction, peak)

    def test_clock_match_tracks_drift_above_default_limit_when_configured(self):
        target = 2000
        fifo = SampleBuffer(max_samples=target*2)
        fifo.push(np.arange(target, dtype=np.float32))
        reader = ClockMatchedReader(
            fifo, target, correction_limit=0.005)
        next_sample = target
        source_phase = 0.0
        levels = []

        for _ in range(10_000):
            reader.read(100)
            source_phase += 100.2  # 2,000 ppm faster capture clock.
            count = int(source_phase)
            source_phase -= count
            fifo.push(np.arange(next_sample, next_sample+count,
                                dtype=np.float32))
            next_sample += count
            levels.append(fifo.available+len(reader._pending))

        self.assertEqual(fifo.dropped, 0)
        self.assertGreater(reader.max_correction, 1000e-6)
        self.assertLessEqual(reader.max_correction, 0.005)
        self.assertLess(max(levels)-min(levels), 100)

    def test_device_capture_selects_or_downmixes_input_channels(self):
        class InputStream:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def start(self):
                pass

            def stop(self):
                pass

            def close(self):
                pass

        SoundDevice = type('SoundDevice', (), {
            'InputStream': InputStream,
            'query_devices': staticmethod(
                lambda _device, _kind: {'max_input_channels': 2}),
        })

        for side, expected in (
                ('left', [1, 2]), ('right', [5, 6]), ('mix', [3, 4])):
            with self.subTest(side=side):
                source = DeviceSourceAudio(
                    7, 48_000, input_side=side,
                    target_samples=4, sounddevice_module=SoundDevice)
                source.stream.kwargs['callback'](
                    np.array([[1, 5], [2, 6], [3, 7], [4, 8]],
                             dtype=np.float32),
                    4, None, None)
                np.testing.assert_array_equal(source.read(2), expected)
                source.close()

    def test_device_source_audio_reopens_after_a_stable_native_rate_change(self):
        class SoundDevice:
            devices = [{
                'name': 'Source input', 'hostapi': 0,
                'max_input_channels': 2, 'max_output_channels': 0,
                'default_samplerate': 48000,
            }]
            streams = []

            @classmethod
            def query_devices(cls, device=None, _kind=None):
                if device is None:
                    return list(cls.devices)
                return cls.devices[int(device)]

            @staticmethod
            def query_hostapis():
                return [{'name': 'Test API'}]

            class InputStream:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs
                    self.samplerate = float(kwargs['samplerate'])
                    self.active = True
                    SoundDevice.streams.append(self)

                def start(self):
                    self.active = True

                def stop(self):
                    self.active = False

                def close(self):
                    self.active = False

        statuses = []
        source = DeviceSourceAudio(
            0, 48000, sounddevice_module=SoundDevice,
            status_callback=statuses.append)
        initial = source.stream
        SoundDevice.devices[0]['default_samplerate'] = 96000
        deadline = time.monotonic()+2
        while ((source.stream is initial or source.stream is None) and
               time.monotonic() < deadline):
            threading.Event().wait(.01)

        try:
            self.assertIsNot(source.stream, initial)
            self.assertIsNone(source.error)
            self.assertIn('sample rate changed', ' '.join(
                str(status) for status in statuses))
        finally:
            source.close()

    def test_embedded_audio_command_requests_optional_mono_f32le(self):
        class Process:
            def __init__(self):
                self.stdout = io.BytesIO()

            def poll(self):
                return 0

            def terminate(self):
                pass

        process = Process()
        with tempfile.NamedTemporaryFile(dir=ROOT/'tmp') as source, \
                mock.patch('subprocess.Popen', return_value=process) as popen:
            audio = FFmpegSourceAudio(source.name, 48_000)
            self.assertFalse(audio.wait_for_samples(1, .2))
            command = popen.call_args.args[0]
            audio.close()

        self.assertIn('-map', command)
        self.assertIn('0:a:0?', command)
        self.assertIn('pcm_f32le', command)
        self.assertIn('48000', command)
        self.assertIn('aresample=async=1:min_hard_comp=0.005:first_pts=0', command)
        self.assertIn('-re', command)
        self.assertIn('-stream_loop', command)

    def test_live_hls_audio_is_paced_to_its_source_timestamps(self):
        class Process:
            def __init__(self):
                self.stdout = io.BytesIO()

            def poll(self):
                return 0

            def terminate(self):
                pass

        process = Process()
        with mock.patch('subprocess.Popen', return_value=process) as popen:
            audio = FFmpegSourceAudio(
                'https://media.example/master.m3u8', 48_000, live=True)
            command = popen.call_args.args[0]
            audio.close()

        self.assertIn('-re', command)
        self.assertIn('-rw_timeout', command)
        self.assertNotIn('-stream_loop', command)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe') and
                         hasattr(os, 'mkfifo'),
                         'shared A/V smoke test needs POSIX FFmpeg and ffprobe')
    def test_shared_ffmpeg_video_preserves_audio_offset_and_no_track_silence(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp',
                                         prefix='modem-shared-av-test-') as folder:
            folder = Path(folder)
            with_audio = folder/'offset.mkv'
            without_audio = folder/'silent.mkv'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-f', 'lavfi', '-i',
                'color=c=black:s=64x64:r=10:d=0.5',
                '-itsoffset', '0.2', '-f', 'lavfi', '-i',
                'sine=frequency=1000:sample_rate=48000:duration=0.3',
                '-c:v', 'mpeg4', '-c:a', 'pcm_s16le', '-shortest',
                str(with_audio),
            ], check=True)
            source = SharedVideoAudioSource(
                str(with_audio), 48_000, width=64, target_samples=1024)
            try:
                frame = source.video_grab()
                self.assertEqual(frame.shape, (64, 64, 3))
                self.assertTrue(source.has_audio)
                self.assertTrue(source.wait_for_samples(12_000, 1.0))
                samples = source.read(12_000)
                rms = np.array([
                    np.sqrt(np.mean(samples[index:index+480]**2))
                    for index in range(0, len(samples), 480)
                ])
                self.assertTrue(np.all(rms[:19] < 1e-4), rms.tolist())
                self.assertTrue(np.all(rms[21:] > .05), rms.tolist())
            finally:
                source.close()

            source = SharedVideoAudioSource(
                str(with_audio), 48_000, width=32, target_samples=1024,
                preserve_size=True)
            try:
                self.assertEqual(source.video_grab().shape, (64, 64, 3))
            finally:
                source.close()

            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-f', 'lavfi', '-i',
                'color=c=black:s=64x64:r=10:d=0.5',
                '-c:v', 'mpeg4', str(without_audio),
            ], check=True)
            source = SharedVideoAudioSource(
                str(without_audio), 48_000, width=64, target_samples=1024)
            try:
                self.assertFalse(source.has_audio)
                self.assertEqual(source.video_grab().shape, (64, 64, 3))
                np.testing.assert_array_equal(source.read(1024), 0.0)
            finally:
                source.close()

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe') and
                         hasattr(os, 'mkfifo'),
                         'shared A/V smoke test needs POSIX FFmpeg and ffprobe')
    def test_a_stalled_output_does_not_pull_picture_and_sound_apart(self):
        """Bright and loud for the same 0.4 s; nothing is sent for 1.5 s first."""
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            clip = Path(directory)/'flash.mov'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-f', 'lavfi', '-i', 'color=c=black:s=64x64:r=30:d=4',
                '-f', 'lavfi', '-i',
                "aevalsrc='.5*sin(6283*t)*between(t,1,1.4)':s=48000:d=4",
                '-vf', "drawbox=t=fill:c=white:enable='between(t,1,1.4)'",
                '-c:v', 'mpeg4', '-c:a', 'pcm_s16le', str(clip)], check=True)
            packet = 3920
            source = SharedVideoAudioSource(str(clip), 48_000, width=64,
                                            target_samples=packet, loop=False)
            stop = threading.Event()

            def drain():
                try:
                    while not stop.is_set():
                        source.video_grab()
                except Exception:
                    pass

            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            try:
                time.sleep(1.5)                      # the output has stalled
                bright, loud = [], []
                for _ in range(22):
                    self.assertTrue(source.wait_for_samples(packet, 2))
                    bright.append(source.picture().mean() > 128)
                    loud.append(np.abs(source.read(packet)).max() > .1)
                    time.sleep(.03)
            finally:
                stop.set()
                source.close()
                reader.join(2)
            self.assertLessEqual(abs(bright.index(True)-loud.index(True)), 1)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe') and
                         hasattr(os, 'mkfifo'),
                         'shared A/V smoke test needs POSIX FFmpeg and ffprobe')
    def test_probe_output_is_read_in_every_form(self):
        from tools.modem_source_audio import _probe_stream_types
        self.assertEqual(_probe_stream_types(
            '{"programs": [], "streams": [{"codec_type": "video", '
            '"side_data_list": [{}]}, {"codec_type": "audio"}]}'),
            {'video', 'audio'})
        self.assertEqual(_probe_stream_types(
            '{"programs": [{"streams": [{"codec_type": "video"}]}], '
            '"streams": []}'), {'video'})
        self.assertEqual(_probe_stream_types('{"streams": []}'), set())
        for text in ('video\naudio\n', 'video,\naudio,\n',
                     'stream|video\nstream|audio', 'Video\r\nAudio\r\n'):
            self.assertEqual(_probe_stream_types(text), {'video', 'audio'})
        self.assertIsNone(_probe_stream_types('something else'))
        self.assertIsNone(_probe_stream_types(''))

    def test_video_with_side_data_is_still_a_video(self):
        # ffprobe lists a stream that carries side data (a phone clip's
        # rotation) as "video," -- that must not read as "no video stream".
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp',
                                         prefix='modem-shared-av-test-') as folder:
            folder = Path(folder)
            plain, rotated = folder/'plain.mp4', folder/'rotated.mp4'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-f', 'lavfi', '-i', 'color=c=black:s=64x48:r=10:d=0.5',
                '-c:v', 'mpeg4', str(plain),
            ], check=True)
            made = subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-display_rotation', '90', '-i', str(plain), '-c', 'copy',
                str(rotated),
            ], check=False)
            if made.returncode:
                self.skipTest('this FFmpeg cannot write a rotation tag')
            source = SharedVideoAudioSource(
                str(rotated), 48_000, width=64, target_samples=1024)
            try:
                self.assertFalse(source.has_audio)
                self.assertEqual(source.video_grab().ndim, 3)
            finally:
                source.close()


if __name__ == '__main__':
    unittest.main()
