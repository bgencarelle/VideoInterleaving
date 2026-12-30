"""Video-file/stream selection for the live sender."""
import io
import subprocess
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import sys
import threading
import unittest
from unittest import mock

import numpy as np

from animation_modem import wire
from tools.modem_capture import (_avfoundation_mode,
                              _expect_first_picture, _find_mac_camera,
                              camera_source,
                              CaptureEndOfStream, Throttled, ffmpeg_source,
                              video_source, video_source_loops)
from tools.modem_live import (_capture, _resolve_send_source,
                           _sender_queue_batches, run_send)
from modem_tests.packets import silent_encoder

ROOT = Path(__file__).resolve().parents[1]


class VideoSourceSelectionTests(unittest.TestCase):
    def test_live_sender_bounds_queue_by_startup_audio_duration(self):
        packet = wire.PULSE_FRAME/wire.RATE
        self.assertEqual(_sender_queue_batches(packet, 48000, 3920), 1)
        self.assertEqual(_sender_queue_batches(packet/4, 96000, 1960), 1)
        self.assertEqual(_sender_queue_batches(2.5*packet, 48000, 3920), 3)

    def test_missing_source_prompts_for_kind_then_video_path(self):
        args = Namespace(source=None, video_source=None)
        answers = iter(('video', 'rtsp://camera.example/live'))
        with redirect_stdout(io.StringIO()):
            _resolve_send_source(args, interactive=True,
                                 input_fn=lambda _prompt: next(answers))
        self.assertEqual(args.source, 'video')
        self.assertEqual(args.video_source, 'rtsp://camera.example/live')

    def test_video_argument_infers_source_kind(self):
        args = Namespace(source=None, video_source='clip.mp4')
        _resolve_send_source(args, interactive=False)
        self.assertEqual(args.source, 'video')

    def test_missing_video_argument_requires_interaction(self):
        args = Namespace(source='video', video_source=None)
        with self.assertRaisesRegex(ValueError, '--video-source PATH_OR_URL'):
            _resolve_send_source(args, interactive=False)

    def test_noninteractive_missing_source_fails_clearly(self):
        args = Namespace(source=None, video_source=None)
        with self.assertRaisesRegex(ValueError, 'specify --source'):
            _resolve_send_source(args, interactive=False)


class VideoSourceCommandTests(unittest.TestCase):
    class Process:
        def __init__(self):
            self.stdout = io.BytesIO()

        def poll(self):
            return 0

    def test_local_file_loops_and_is_realtime_paced(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
            path = Path(tmp) / 'clip.mp4'
            path.write_bytes(b'placeholder')
            process = self.Process()
            with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                    mock.patch('tools.modem_capture.subprocess.Popen',
                               return_value=process) as popen:
                grab = video_source(path, width=160,
                                    scale_flags='bicubic')
                cmd = popen.call_args.args[0]
                self.assertIn('-stream_loop', cmd)
                self.assertIn('-re', cmd)
                self.assertIn(str(path), cmd)
                self.assertIn('scale=160:-2:flags=bicubic', cmd)
                self.assertTrue(grab.paced)
                grab.close()

    def test_video_capture_keeps_the_decoded_frame_dimensions(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
            path = Path(tmp)/'source.mp4'
            path.write_bytes(b'placeholder')
            process = self.Process()
            with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                    mock.patch('tools.modem_capture.subprocess.Popen',
                               return_value=process) as popen:
                grab = video_source(path, width=160, preserve_size=True)
                command = popen.call_args.args[0]
                self.assertNotIn('-vf', command)
                self.assertEqual(command[command.index('-i')+1], str(path))
                grab.close()

    def test_untagged_hd_files_are_read_with_the_hd_colour_matrix(self):
        import shutil
        import subprocess
        import numpy as np
        from tools.modem_capture import untagged_hd_matrix, video_scale_filter
        if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:
            self.skipTest('ffmpeg/ffprobe not installed')
        colours = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255],
                            [255, 255, 0]], np.uint8)

        def encode(path, size, extra):
            frame = np.repeat(np.repeat(colours[None], size[1], 0),
                              size[0]//4, 1)
            made = subprocess.run(
                ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
                 '-pixel_format', 'rgb24', '-video_size',
                 f'{size[0]}x{size[1]}', '-framerate', '30', '-i', 'pipe:0',
                  '-vf', 'scale=out_color_matrix=bt709,setparams=colorspace=unknown',
                  '-pix_fmt', 'yuv420p',
                  '-c:v', 'libx264', '-crf', '10',
                  '-colorspace', 'unknown', *extra, str(path)],
                input=np.tile(frame[None], (3, 1, 1, 1)).tobytes())
            if made.returncode:
                self.skipTest('this ffmpeg cannot encode the test clip')

        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
            hd, tagged, sd = (Path(tmp)/name for name in
                              ('hd.mp4', 'tagged.mp4', 'sd.mp4'))
            encode(hd, (1280, 720), [])
            encode(tagged, (1280, 720), ['-colorspace', 'bt709'])
            encode(sd, (640, 480), [])
            self.assertEqual(untagged_hd_matrix(hd), 'bt709')
            self.assertIsNone(untagged_hd_matrix(tagged))
            self.assertIsNone(untagged_hd_matrix(sd))
            self.assertIsNone(untagged_hd_matrix('rtsp://camera.example/live'))
            self.assertEqual(video_scale_filter(hd, 160, 'bicubic', True),
                             'scale=in_color_matrix=bt709')
            self.assertEqual(video_scale_filter(hd, 160, 'bicubic', False),
                             'scale=160:-2:flags=bicubic:in_color_matrix=bt709')
            self.assertIsNone(video_scale_filter(sd, 160, 'bicubic', True))
            grab = video_source(hd, preserve_size=True, realtime=False,
                                loop=False)
            try:
                frame = np.asarray(grab())
            finally:
                grab.close()
            self.assertEqual(frame.shape, (720, 1280, 3))
            patches = np.array([frame[360, 160+320*i] for i in range(4)], int)
            # Within compression error of the source colours (the SD matrix
            # reads green as about (19, 255, 8)).
            self.assertLess(np.abs(patches-colours).max(), 8)

    def test_stream_url_is_neither_looped_nor_file_paced(self):
        process = self.Process()
        with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                mock.patch('tools.modem_capture.subprocess.Popen',
                           return_value=process) as popen:
            grab = video_source('rtsp://camera.example/live')
            cmd = popen.call_args.args[0]
            self.assertNotIn('-stream_loop', cmd)
            self.assertNotIn('-re', cmd)
            self.assertIn('-rw_timeout', cmd)
            self.assertIn('rtsp://camera.example/live', cmd)
            grab.close()

    def test_loop_policy_of_the_sender_source(self):
        self.assertTrue(video_source_loops('clip.mp4'))
        self.assertTrue(video_source_loops(
            'https://media.example/clip.mp4?token=x'))
        self.assertFalse(video_source_loops('rtsp://camera.example/live'))
        self.assertFalse(video_source_loops(
            'https://camera.example/live', live=True))

    def test_avfoundation_camera_opens_the_selected_device_name(self):
        process = self.Process()
        with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                mock.patch('tools.modem_capture.subprocess.Popen',
                           return_value=process) as popen:
            grab = ffmpeg_source(
                'avfoundation:HDMI Capture Card', 30)
            command = popen.call_args.args[0]
            grab.close()

        self.assertEqual(command[command.index('-i')+1],
                         'HDMI Capture Card')


    LISTING = (
        '[avfoundation @ 0x1] Selected framerate (1.234000) is not supported by '
        'the device.\n[avfoundation @ 0x1] Supported modes:\n'
        '[avfoundation @ 0x1]   1920x1080@[29.970030 29.970030]fps\n'
        '[avfoundation @ 0x1]   1920x1080@[59.940060 59.940060]fps\n')

    def test_a_mac_camera_is_opened_in_a_mode_it_has(self):
        process = self.Process()
        with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                mock.patch('tools.modem_capture.subprocess.run',
                           return_value=mock.Mock(stderr=self.LISTING)), \
                mock.patch('tools.modem_capture.subprocess.Popen',
                           return_value=process) as popen:
            grab = camera_source(fps=None, spec='avfoundation:HDMI Capture Card',
                                 preserve_size=True, negotiate=True)
            command = popen.call_args.args[0]
            grab.close()
        self.assertEqual(command[command.index('-video_size')+1], '1920x1080')
        self.assertLess(abs(float(command[command.index('-framerate')+1]) -
                            29.97003), .01)

    CAMERAS = ('[AVFoundation indev @ 0x1] AVFoundation video devices:\n'
               '[AVFoundation indev @ 0x1] [0] Card\n'
               '[AVFoundation indev @ 0x1] [1] Card 2\n'
               '[AVFoundation indev @ 0x1] [2] 4K Capture\n'
               '[AVFoundation indev @ 0x1] [3] \u00a0Ben\u2019s iPhone: Camera\n'
               '[AVFoundation indev @ 0x1] [4] Capture screen 0\n'
               '[AVFoundation indev @ 0x1] AVFoundation audio devices:\n'
               '[AVFoundation indev @ 0x1] [0] Microphone\n')

    def _find(self, name, listing=None):
        with mock.patch('tools.modem_capture.subprocess.run', return_value=mock.Mock(
                stderr=self.CAMERAS if listing is None else listing)), \
                mock.patch('tools.modem_capture.CAMERA_LOOK_SECONDS', 0):
            return _find_mac_camera('avfoundation:'+name)

    def test_a_mac_camera_is_looked_up_before_it_is_opened(self):
        self.assertEqual(self._find('Card'), ('avfoundation:Card', 0))
        self.assertEqual(self._find('Card:none'), ('avfoundation:Card', 0))
        self.assertEqual(self._find('Card 2'), ('avfoundation:Card 2', 1))
        # FFmpeg would read this name as camera number 4.
        self.assertEqual(self._find('4K Capture'), ('avfoundation:2', None))
        # The picker trims the name; FFmpeg compares it untrimmed.
        self.assertEqual(self._find('Ben\u2019s iPhone: Camera'), (
            'avfoundation:\u00a0Ben\u2019s iPhone: Camera', 3))
        self.assertEqual(self._find('1'), ('avfoundation:1', None))
        swapped = self.CAMERAS.replace('[0] Card\n', '[0] Card 2\n').replace(
            '[1] Card 2', '[1] Card')
        self.assertEqual(self._find('Card', swapped), ('avfoundation:1', None))

    def test_a_camera_that_is_gone_is_named_with_those_that_are_there(self):
        with self.assertRaisesRegex(
                RuntimeError, '"FaceTime HD" is not connected.*Card, Card 2'):
            self._find('FaceTime HD')
        with self.assertRaisesRegex(RuntimeError, 'lists no camera'):
            self._find('FaceTime HD', self.CAMERAS.split('[0] Card')[0])
        self.assertEqual(self._find('FaceTime HD', 'no list'),
                         ('avfoundation:FaceTime HD', None))

    def test_the_mode_chosen_is_landscape_near_720_lines_and_fast_enough(self):
        modes = ((640, 480, 30.), (1280, 720, 60.), (1280, 720, 30.),
                 (1920, 1080, 30.), (1080, 1920, 30.))
        self.assertEqual(_avfoundation_mode(modes, None), (1280, 720, 30.))
        self.assertEqual(_avfoundation_mode(modes, 60), (1280, 720, 60.))
        self.assertEqual(_avfoundation_mode(((1920, 1080, 5.), (640, 480, 30.)),
                                            None), (640, 480, 30.))
        self.assertIsNone(_avfoundation_mode((), None))

    def test_a_camera_that_sends_nothing_is_reported(self):
        silent = subprocess.Popen(['sleep', '30'], stdout=subprocess.PIPE)

        def blocked():
            silent.stdout.read()
            raise RuntimeError('FFmpeg output ended')

        blocked.proc, blocked.paced = silent, True
        blocked.close = silent.kill
        with mock.patch('tools.modem_capture.CAMERA_WAIT_SECONDS', .1):
            grab = _expect_first_picture([lambda: blocked],
                                         'avfoundation:Camera')
            with self.assertRaisesRegex(RuntimeError, 'Privacy & Security'):
                grab()
        silent.wait(2)
        silent.stdout.close()

    @staticmethod
    def _camera_way(error=None):
        def grab():
            if error:
                raise RuntimeError('FFmpeg capture ended:\n'+error)
            return 'picture'

        grab.proc, grab.paced, grab.close = mock.Mock(), True, mock.Mock()
        return grab

    def test_a_refused_camera_mode_is_followed_by_the_next(self):
        refused = self._camera_way('[avfoundation @ 0x1] Could not lock device '
                                   'for configuration.')
        good, unused = self._camera_way(), mock.Mock()
        grab = _expect_first_picture([lambda: refused, lambda: good, unused],
                                     'avfoundation:Camera')
        self.assertEqual((grab(), grab()), ('picture', 'picture'))
        refused.close.assert_called_once_with()
        unused.assert_not_called()
        grab.close()
        good.close.assert_called_once_with()

    def test_a_camera_that_is_not_allowed_is_not_tried_again(self):
        denied = self._camera_way(
            '[avfoundation @ 0x1] Failed to create AV capture input device: '
            'Cannot use Camera\nError opening input files: Input/output error')
        again = mock.Mock()
        grab = _expect_first_picture([lambda: denied, again],
                                     'avfoundation:Camera')
        with self.assertRaisesRegex(RuntimeError,
                                    'Cannot use Camera.*Privacy & Security'):
            grab()
        again.assert_not_called()
        grab.close()

    def test_https_vod_loops_unless_explicitly_marked_live(self):
        for live in (False, True):
            process = self.Process()
            with self.subTest(live=live), \
                    mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                    mock.patch('tools.modem_capture.subprocess.Popen',
                               return_value=process) as popen:
                grab = video_source('https://media.example/master.m3u8',
                                    live=live)
                cmd = popen.call_args.args[0]
                self.assertEqual('-stream_loop' in cmd, not live)
                self.assertIn('-re', cmd)
                self.assertIn('-rw_timeout', cmd)
                grab.close()

    def test_live_finite_mp4_url_is_paced_once(self):
        process = self.Process()
        with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                mock.patch('tools.modem_capture.subprocess.Popen',
                           return_value=process) as popen:
            grab = video_source(
                'https://media.example/flower.mp4?token=abc', live=True)
            command = popen.call_args.args[0]
            grab.close()

        self.assertNotIn('-stream_loop', command)
        self.assertIn('-re', command)

    def test_ffmpeg_screen_capture_applies_selected_windows_monitor_region(self):
        process = self.Process()
        with mock.patch('tools.modem_capture.shutil.which', return_value='ffmpeg'), \
                mock.patch('tools.modem_capture.subprocess.Popen',
                           return_value=process) as popen:
            grab = ffmpeg_source('gdigrab:desktop', 59.94,
                                 region=(-1920, 0, 1920, 1080))
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index('-framerate')+1], '59.94')
            self.assertEqual(cmd[cmd.index('-offset_x')+1], '-1920')
            self.assertEqual(cmd[cmd.index('-offset_y')+1], '0')
            self.assertEqual(cmd[cmd.index('-video_size')+1], '1920x1080')
            grab.close()


class ThrottledCleanupTests(unittest.TestCase):
    def test_clean_end_of_stream_is_not_a_capture_failure(self):
        class FiniteCapture:
            paced = True

            def __init__(self):
                self.calls = 0

            def __call__(self):
                self.calls += 1
                if self.calls > 1:
                    raise CaptureEndOfStream
                return np.zeros((2, 2, 3), dtype=np.uint8)

            def close(self):
                pass

        throttled = Throttled(FiniteCapture(), 30)
        throttled._thread.join(timeout=1)

        self.assertFalse(throttled._thread.is_alive())
        self.assertTrue(throttled.ended)
        self.assertIsNone(throttled())
        np.testing.assert_array_equal(throttled.first_frame, 0)

    def test_close_releases_a_blocked_source_without_a_process_handle(self):
        class Capture:
            paced = True

            def __init__(self):
                self.calls = 0
                self.release = threading.Event()
                self.closed = False

            def __call__(self):
                self.calls += 1
                if self.calls > 1:
                    self.release.wait(2)
                return np.zeros((2, 2, 3), dtype=np.uint8)

            def close(self):
                self.closed = True
                self.release.set()

        capture = Capture()
        throttled = Throttled(capture, 30)
        np.testing.assert_array_equal(throttled.first_frame, 0.0)

        throttled.close()

        self.assertTrue(capture.closed)
        self.assertFalse(throttled._thread.is_alive())


class SenderPreparationTests(unittest.TestCase):
    def test_avfoundation_picker_passes_camera_name_to_capture(self):
        args = Namespace(
            source='camera', camera=0, capture_fps=None,
            capture_width=160,
            ffmpeg_input='avfoundation:HDMI Capture Card', region=None)
        with mock.patch('tools.modem_capture.camera_source') as camera:
            _capture(args)

        self.assertEqual(camera.call_args.kwargs['spec'],
                         'avfoundation:HDMI Capture Card')
        self.assertTrue(camera.call_args.kwargs['preserve_size'])


class SenderFailureTests(unittest.TestCase):
    def test_producer_errors_return_to_the_sender_thread(self):
        class OutputStream:
            samplerate = 48000

            def __init__(self, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        class LatestGrab:
            def __init__(self, *_args):
                pass

            def __call__(self):
                return None

            def close(self):
                pass

        args = Namespace(
            rate=None, source='video',
            video_source='clip.mp4', video_live=True,
            capture_fps=None, screen_backend='mss', speed=1.0,
            batch_frames=1, seconds=0, device=0,
            no_log=True, log=False, brightness=1.0, gamma=1.0,
        )
        fake_sounddevice = type('SoundDevice', (), {'OutputStream': OutputStream})

        def broken(_frame):
            raise RuntimeError('broken test source')
        with mock.patch.dict(sys.modules, {'sounddevice': fake_sounddevice}), \
                mock.patch('tools.modem_live._capture', return_value=lambda: None), \
                mock.patch('tools.modem_capture.Throttled', LatestGrab), \
                mock.patch('tools.modem_live.build_send_encoder',
                           return_value=silent_encoder(on_picture=broken)):
            with self.assertRaisesRegex(RuntimeError, 'broken test source'):
                run_send(args)

    def test_finite_live_video_eof_stops_sender_without_producer_failure(self):
        class OutputStream:
            samplerate = 48000

            def __init__(self, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def write(self, _samples):
                pass

        class EndedGrab:
            ended = True
            first_frame = None

            def __init__(self, *_args):
                pass

            def __call__(self):
                return None

            def close(self):
                pass

        args = Namespace(
            rate=None, source='video',
            video_source='https://media.example/flower.mp4', video_live=True,
            capture_fps=None, screen_backend='mss', speed=1.0,
            batch_frames=1, seconds=0, device=0,
            no_log=True, log=False, brightness=1.0, gamma=1.0)
        fake_sounddevice = type('SoundDevice', (), {
            'OutputStream': OutputStream})

        with mock.patch.dict(sys.modules, {'sounddevice': fake_sounddevice}), \
                mock.patch('tools.modem_live._capture', return_value=lambda: None), \
                mock.patch('tools.modem_capture.Throttled', EndedGrab), \
                mock.patch('tools.modem_live.build_send_encoder',
                           return_value=silent_encoder()):
            run_send(args)

    def test_sender_reopens_selected_device_after_sample_rate_change(self):
        class SoundDevice:
            devices = [{
                'name': 'Recoverable loopback', 'hostapi': 0,
                'max_output_channels': 2, 'max_input_channels': 0,
                'default_samplerate': 48000,
            }]
            opened_rates = []
            writes = []
            lost_once = False

            @classmethod
            def query_devices(cls, device=None, _kind=None):
                if device is None:
                    return list(cls.devices)
                return cls.devices[int(device)]

            @staticmethod
            def query_hostapis():
                return [{'name': 'Test API'}]

            class OutputStream:
                def __init__(self, **_kwargs):
                    self.samplerate = float(
                        SoundDevice.devices[0]['default_samplerate'])
                    self.active = True
                    SoundDevice.opened_rates.append(self.samplerate)

                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    self.active = False

                def write(self, samples):
                    if not SoundDevice.lost_once:
                        SoundDevice.lost_once = True
                        SoundDevice.devices[0]['default_samplerate'] = 96000
                        raise RuntimeError('simulated output unplug')
                    SoundDevice.writes.append(samples.copy())

        args = Namespace(
            rate=None, source='test',
            video_source=None, video_live=False, preview=False,
            capture_fps=30, screen_backend='mss', speed=1.0,
            batch_frames=1, seconds=.65, device=0,
            no_log=True, log=False, brightness=1.0, gamma=1.0,
            camera=0, capture_width=160,
            ffmpeg_input=None, region=None, display=None,
        )

        with mock.patch.dict(sys.modules, {'sounddevice': SoundDevice}), \
                mock.patch('tools.modem_live._capture',
                           return_value=lambda: object()), \
                mock.patch('tools.modem_live.build_send_encoder',
                           return_value=silent_encoder()):
            run_send(args)

        self.assertGreaterEqual(len(SoundDevice.opened_rates), 2)
        self.assertEqual(SoundDevice.opened_rates[:2], [48000.0, 96000.0])
        self.assertTrue(SoundDevice.writes)


class SenderSchedulingTests(unittest.TestCase):
    class OutputStream:
        samplerate = 96000

        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def write(self, _audio):
            pass

    class Throttle:
        instances = []

        def __init__(self, grab, hz):
            self.grab = grab
            self.initial_hz = hz
            self.retuned_hz = None
            type(self).instances.append(self)

        def retune(self, hz):
            self.retuned_hz = hz

        def __call__(self):
            return self.grab()

        def close(self):
            pass

    def _run_for_speed(self, speed, source='camera'):
        grab_count = [0]

        def grab():
            grab_count[0] += 1
            return object()

        args = Namespace(
            rate=None, source=source,
            capture_fps=30, screen_backend='mss', speed=speed,
            batch_frames=1, seconds=.4, device=0,
            no_log=True, log=False, brightness=1.0, gamma=1.0, camera=0,
            capture_width=160, ffmpeg_input=None,
            region=None, display=None,
        )
        fake_sounddevice = type(
            'SoundDevice', (), {'OutputStream': self.OutputStream})
        self.Throttle.instances = []
        with mock.patch.dict(sys.modules, {'sounddevice': fake_sounddevice}), \
                mock.patch('tools.modem_live._capture', return_value=grab), \
                mock.patch('tools.modem_capture.Throttled', self.Throttle), \
                mock.patch('tools.modem_live.build_send_encoder',
                           return_value=silent_encoder()):
            run_send(args)
        self.assertEqual(len(self.Throttle.instances), 1)
        return grab_count[0], self.Throttle.instances[0].retuned_hz

    def test_capture_producer_tracks_accelerated_wire_rate(self):
        one_x, one_x_retune = self._run_for_speed(1.0)
        two_x, two_x_retune = self._run_for_speed(2.0)
        self.assertAlmostEqual(one_x_retune, wire.PULSE_FPS)
        self.assertAlmostEqual(two_x_retune, 2*wire.PULSE_FPS)
        self.assertGreaterEqual(two_x, 1.6*one_x)

    def test_screen_capture_producer_tracks_accelerated_wire_rate(self):
        one_x, _ = self._run_for_speed(1.0, source='screen')
        two_x, two_x_retune = self._run_for_speed(2.0, source='screen')
        self.assertAlmostEqual(two_x_retune, 2*wire.PULSE_FPS)
        self.assertGreaterEqual(two_x, 1.6*one_x)

    def test_playback_waits_for_encoded_startup_cushion(self):
        encoded = [0]
        writes = []

        class RecordingOutputStream:
            samplerate = 96000

            def __init__(self, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def write(self, _audio):
                writes.append(encoded[0])

        args = Namespace(
            rate=None, source='test',
            capture_fps=30, screen_backend='mss', speed=1.0,
            batch_frames=1, seconds=.35, device=0,
            no_log=True, log=False, brightness=1.0, gamma=1.0,
            camera=0, capture_width=160,
            ffmpeg_input=None, region=None, display=None,
        )
        fake_sounddevice = type(
            'SoundDevice', (), {'OutputStream': RecordingOutputStream})

        def encode(*_args, **_kwargs):
            encoded[0] += 1

        with mock.patch.dict(sys.modules, {'sounddevice': fake_sounddevice}), \
                mock.patch('tools.modem_live._capture',
                           return_value=lambda: object()), \
                mock.patch('tools.modem_capture.Throttled', self.Throttle), \
                mock.patch('tools.modem_live.build_send_encoder',
                           return_value=silent_encoder(on_packet=encode)):
            run_send(args)

        self.assertTrue(writes)
        # One call compiles the path before capture; the single startup packet
        # is enough to begin output.
        self.assertGreaterEqual(writes[0], 2)


class _TrickleStream(io.RawIOBase):
    """A raw pipe that returns at most ``chunk`` bytes per read."""

    def __init__(self, data, chunk):
        self.data, self.chunk, self.position = data, chunk, 0

    def readable(self):
        return True

    def readinto(self, buffer):
        piece = self.data[self.position:self.position+min(len(buffer),
                                                            self.chunk)]
        buffer[:len(piece)] = piece
        self.position += len(piece)
        return len(piece)


class PipeFrameReadTests(unittest.TestCase):
    def test_short_pipe_reads_assemble_one_writable_frame(self):
        from tools.modem_capture import _read_ppm
        pixels = np.arange(640*360*3, dtype=np.uint32).astype(np.uint8)
        stream = _TrickleStream(b'P6\n640 360\n255\n'+pixels.tobytes(),
                                65536)
        frame = _read_ppm(stream)
        self.assertEqual(frame.shape, (360, 640, 3))
        np.testing.assert_array_equal(frame.ravel(), pixels)
        self.assertTrue(frame.flags.writeable)

    def test_truncated_frame_is_an_error_not_zeros(self):
        from tools.modem_capture import _read_ppm
        stream = _TrickleStream(b'P6\n4 4\n255\n'+bytes(20), 7)
        with self.assertRaisesRegex(RuntimeError, 'partway'):
            _read_ppm(stream)



if __name__ == '__main__':
    unittest.main()
