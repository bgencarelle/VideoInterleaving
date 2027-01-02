"""The sender GUI builds valid CLI settings without opening an audio stream."""
import contextlib
import io
import unittest
import signal
import json
from io import BytesIO
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from tools import modem_live
from tools.modem_preview_protocol import pack_preview_datagram
from tools.modem_send_gui import (FIELD_HELP, SOURCE_CHOICES, InputDevice,
                                OutputDevice,
                                ScreenTarget, SenderGui,
                                build_command, enumerate_screen_targets,
                                enumerate_camera_sources, linux_camera_sources,
                                enumerate_capture_fps, parse_capture_fps,
                                input_devices, output_devices,
                                parse_avfoundation_screen_sources,
                                 parse_ffmpeg_camera_sources, pick_video_file,
                                 device_rate_text, validate_settings,
                                 _clipboard_text, _restore_sender_settings)


class OpenSenderGui(SenderGui):
    """The sender window with every section of the setup page open."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings['open_sections'] = [title for title, _ in self.SECTIONS]


def section_of(gui, dest):
    """The title of the setup section that holds a setting."""
    return next((title for title, group in gui.SECTIONS if dest in group),
                None)


class _Pipe:
    """A control pipe that remembers what the GUI writes to it."""

    def __init__(self):
        self.text = ''

    def write(self, text):
        self.text += text

    def flush(self):
        pass


class SenderKeyStub:
    PRESS = 1
    REPEAT = 2
    KEY_ESCAPE = 256
    KEY_ENTER = 257
    KEY_TAB = 258
    KEY_BACKSPACE = 259
    KEY_RIGHT = 262
    KEY_LEFT = 263
    KEY_DOWN = 264
    KEY_UP = 265
    KEY_C = 67
    KEY_I = 73
    KEY_R = 82
    KEY_SPACE = 32
    KEY_A = 65
    KEY_V = 86
    KEY_KP_ENTER = 335
    MOD_CONTROL = 2
    MOD_SHIFT = 1


class SenderGuiTests(unittest.TestCase):
    def setUp(self):
        self.device = OutputDevice(3, 'Test output', 2, 48000)
        self.devices = (self.device,)
        self.settings = {
            'device': 3,
            'source': 'screen',
            'rate': None,
            'mono_video_side': 'right',
            'source_audio': 'source',
            'source_audio_device': None,
            'source_audio_input_side': 'mix',
            'source_audio_gain': '1',
            'source_audio_delay_ms': '0',
            'speed': '1',
            'brightness': '',
            'gamma': '1',
            'capture_fps': '',
            'video_source': '',
            'video_live': False,
            'camera': None,
            'ffmpeg_input': '',
            'screen_backend': 'mss',
            'screen_target': ScreenTarget(
                'Display 1 · 1920×1080 · (0,0)', '0,0,1920,1080'),
            'region': '',
            'capture_width': '160',
        }
        self.sd = Mock()
        self.sd.check_output_settings.return_value = None

    def test_device_list_contains_only_output_devices_and_does_not_default(self):
        sd = Mock()
        sd.query_devices.return_value = [
            {'name': 'Input only', 'max_input_channels': 2,
             'max_output_channels': 0, 'default_samplerate': 48000},
            {'name': 'Output', 'max_input_channels': 0,
             'max_output_channels': 2, 'default_samplerate': 96000},
        ]

        devices = output_devices(sd)

        self.assertEqual([device.name for device in devices], ['Output'])
        self.assertEqual(devices[0].index, 1)
        gui = OpenSenderGui(devices)
        self.assertIsNone(gui.settings['device'])

    def test_input_device_picker_lists_only_input_capable_devices(self):
        sd = Mock()
        sd.query_devices.return_value = [
            {'name': 'Input', 'max_input_channels': 2,
             'max_output_channels': 0, 'default_samplerate': 48000},
            {'name': 'Output', 'max_input_channels': 0,
             'max_output_channels': 2, 'default_samplerate': 96000},
        ]

        devices = input_devices(sd)

        self.assertEqual([(item.index, item.channels) for item in devices],
                         [(0, 2)])
        self.assertIsInstance(devices[0], InputDevice)

    def test_sender_can_request_a_rate_or_follow_the_os_setting(self):
        self.settings['rate'] = '96000'
        command = build_command(self.settings, self.devices, self.sd)

        self.assertEqual(command[command.index('--rate')+1], '96000')
        kwargs = self.sd.check_output_settings.call_args.kwargs
        self.assertEqual(kwargs['device'], 3)
        self.assertEqual(kwargs['channels'], 2)
        self.assertEqual(kwargs['samplerate'], 96000)
        self.settings['rate'] = None
        command = build_command(self.settings, self.devices, self.sd)
        self.assertNotIn('--rate', command)
        self.assertEqual(self.sd.check_output_settings.call_args.kwargs['samplerate'],
                         self.device.default_rate)
        self.assertEqual(device_rate_text(self.device),
                         f'{self.device.default_rate/1000:g} kHz · OS setting')
        self.assertEqual(device_rate_text(None), 'OS setting')
        self.assertIn('rate', OpenSenderGui(self.devices)._visible_fields())

    def test_the_defaults_build_a_sender_cli_without_verbose_logging(self):
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])

        self.assertEqual(args.mode, 'send')
        self.assertEqual(args.device, 3)
        self.assertEqual(args.source, 'screen')
        self.assertEqual(args.profile, 'v8-mono')
        self.assertEqual(args.mono_video_side, 'right')
        self.assertEqual(args.aspect_layout, 'auto')
        self.assertEqual(args.source_audio, 'source')
        self.assertFalse(args.log)
        self.assertNotIn('--rate', command)

    def test_local_app_output_is_a_sender_capture_source(self):
        self.settings['source'] = 'local'
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])

        self.assertEqual(args.source, 'local')
        self.assertIn(('VideoInterleaving local output', 'local'),
                      SOURCE_CHOICES)

    def test_image_preview_port_is_forwarded_to_sender_cli(self):
        self.settings.update(preview='window', preview_stage='source')
        command = build_command(
            self.settings, self.devices, self.sd,
            image_preview_port=54321)

        position = command.index('--image-preview-port')
        self.assertEqual(command[position+1], '54321')
        self.assertNotIn('--image-preview-stage', command)

    def test_chosen_movie_file_is_not_live_capture(self):
        from tools.modem_capture import video_source_loops
        movie = str(Path(__file__).parent/'fixtures'/
                    'v7_robot_count_sync_test.mp4')
        # The 'Treat URL as live' toggle is saved; it may still be on.
        self.settings.update(source='video', video_source=movie,
                             video_live=True)

        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])

        self.assertEqual(args.video_source, movie)
        self.assertNotIn('--video-live', command)
        self.assertFalse(args.video_live)
        # The sender's own check accepts it as a looping file.
        self.assertTrue(video_source_loops(
            args.video_source, live=True if args.video_live else None))

        # A stream URL keeps live capture; asking for it on a file still fails.
        self.settings.update(video_source='rtsp://camera.example/stream')
        self.assertIn('--video-live',
                      build_command(self.settings, self.devices, self.sd))
        with self.assertRaisesRegex(ValueError, 'requires a stream URL'):
            video_source_loops(movie, live=True)

    def test_speed_and_video_path_reach_cli(self):
        self.settings.update(source='video',
                             video_source='https://media.example/a clip.mp4',
                             video_live=True, preview='popout',
                             speed='1.5')

        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])

        self.assertIsNone(args.rate)
        self.assertEqual(args.video_source,
                         'https://media.example/a clip.mp4')
        self.assertTrue(args.video_live)
        self.assertNotIn('--preview', command)     # no separate player
        self.assertEqual(args.speed, 1.5)

    def test_no_preview_choice_adds_a_player_flag(self):
        self.settings.update(source='screen', preview='popout')
        command = build_command(self.settings, self.devices, self.sd)
        self.assertNotIn('--preview', command)
        self.assertNotIn('--image-preview-port', command)   # no port given

    def test_mono_video_can_route_an_explicit_audio_input_device(self):
        audio_device = InputDevice(8, 'Loopback', 2, 48000)
        self.settings.update(
            source='video',
            video_source='clip.mp4', source_audio='device',
            source_audio_device=8, source_audio_input_side='left',
            source_audio_gain='0.7', source_audio_delay_ms='12')

        command = build_command(
            self.settings, self.devices, self.sd,
            audio_devices=(audio_device,))
        args = modem_live.parser().parse_args(command[2:])

        self.assertEqual(args.mono_video_side, 'right')
        self.assertEqual(args.source_audio, 'device')
        self.assertEqual(args.source_audio_device, 8)
        self.assertEqual(args.source_audio_input_side, 'left')
        self.assertEqual(args.source_audio_gain, .7)
        self.assertEqual(args.source_audio_delay_ms, 12)
        self.sd.check_input_settings.assert_called_once()

    def test_mono_video_audio_device_is_available_for_every_capture_source(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source_audio='device')
        for _label, source in (
                ('Camera', 'camera'), ('Screen', 'screen'),
                ('Video', 'video'), ('Test', 'test'),
                ('Mouse-follow', 'mouse-follow')):
            with self.subTest(source=source):
                gui.settings['source'] = source
                self.assertIn('source_audio', gui._visible_fields())
                self.assertIn('source_audio_device', gui._visible_fields())

    def test_video_audio_source_and_input_pickers_are_clickable(self):
        audio_device = InputDevice(8, 'Loopback', 2, 48000)
        gui = OpenSenderGui(self.devices, audio_devices=(audio_device,))
        gui.settings.update(source='video', video_source='clip.mp4')

        def click(key):
            rect = gui.hits[key]
            position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
            glfw = SimpleNamespace(
                MOUSE_BUTTON_LEFT=1, PRESS=1,
                get_cursor_pos=lambda _window: position)
            gui._on_mouse(glfw, None, 1, 1, 0)

        gui._canvas((960, 720))
        self.assertIn('field:source_audio', gui.hits)
        click('field:source_audio')
        self.assertEqual(gui.dropdown, 'source_audio')
        gui._canvas((960, 720))
        click('option:1')
        self.assertEqual(gui.settings['source_audio'], 'device')

        gui._canvas((960, 720))
        self.assertIn('field:source_audio_device', gui.hits)
        self.assertIn('field:source_audio_input_side', gui.hits)
        with patch('tools.modem_send_gui.input_devices',
                   return_value=(audio_device,)):
            click('field:source_audio_device')
        self.assertEqual(gui.dropdown, 'source_audio_device')
        gui._canvas((960, 720))
        click('option:0')
        self.assertEqual(gui.settings['source_audio_device'], 8)

        gui._canvas((960, 720))
        click('field:source_audio_input_side')
        self.assertEqual(gui.dropdown, 'source_audio_input_side')
        gui._canvas((960, 720))
        click('option:1')
        self.assertEqual(gui.settings['source_audio_input_side'], 'left')

    def test_output_picker_refreshes_hotplugged_devices_without_defaulting(self):
        gui = OpenSenderGui(())
        new_device = OutputDevice(7, 'New interface', 2, 48000)

        with patch('tools.modem_send_gui.output_devices',
                   return_value=(new_device,)), \
                patch.object(gui, '_sounddevice', return_value=object()):
            gui._open_dropdown('device')

        self.assertEqual(gui.devices, (new_device,))
        self.assertEqual(gui._choices('device'),
                         (('7: New interface · 2 out · 48 kHz', 7),))
        self.assertIsNone(gui.settings['device'])
        self.assertEqual(gui.dropdown, 'device')

    def test_background_device_refresh_adds_devices_without_fallback(self):
        gui = OpenSenderGui(())
        gui.settings.update(source='camera',
                            camera='avfoundation:Disconnected camera')
        output = OutputDevice(7, 'New interface', 2, 48000)
        audio_input = InputDevice(8, 'New loopback', 2, 48000)
        cameras = (('Capture card', 'avfoundation:Capture card'),)

        gui._apply_device_snapshot(((output,), '', (audio_input,), '',
                                    cameras, None))

        self.assertEqual(gui._choices('device'),
                         (('7: New interface · 2 out · 48 kHz', 7),))
        self.assertEqual(gui._choices('source_audio_device'),
                         (('8: New loopback · 2 in · 48 kHz', 8),))
        self.assertIsNone(gui.settings['device'])
        self.assertEqual(gui.settings['camera'],
                         'avfoundation:Disconnected camera')
        self.assertEqual(gui._choices('camera'), cameras)
        self.assertIn('unavailable', gui.notice)

    def test_ffmpeg_screen_input_is_forwarded_only_for_ffmpeg_capture(self):
        self.settings.update(source='screen', screen_backend='ffmpeg',
                             ffmpeg_input='x11grab::0.0')

        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])

        self.assertEqual(args.screen_backend, 'ffmpeg')
        self.assertEqual(args.ffmpeg_input, 'x11grab::0.0')

        self.settings['screen_target'] = ScreenTarget(
            'Capture screen 1', display=1)
        with self.assertRaisesRegex(ValueError, 'display from the picker'):
            build_command(self.settings, self.devices, self.sd)

    def test_camera_picker_values_and_screen_targets_map_to_sender_cli(self):
        self.settings.update(
            source='camera', camera='avfoundation:HDMI Capture Card',
            screen_target=None)
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])
        self.assertEqual(args.ffmpeg_input,
                         'avfoundation:HDMI Capture Card')
        self.assertNotIn('--camera', command)

        self.settings.update(source='camera', camera='v4l2:/dev/video2',
                             screen_target=None)
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])
        self.assertEqual(args.ffmpeg_input, 'v4l2:/dev/video2')
        self.assertNotIn('--camera', command)

        self.settings.update(source='screen', screen_backend='mss',
                             screen_target=ScreenTarget(
                                 'Display 2', '-1920,0,1920,1080'))
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])
        self.assertEqual(args.region, '-1920,0,1920,1080')

        self.settings.update(screen_backend='ffmpeg', ffmpeg_input='',
                             screen_target=ScreenTarget(
                                 'Capture screen 1', display=1))
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])
        self.assertEqual(args.display, 1)

    def test_custom_camera_input_cannot_silently_override_picker_selection(self):
        self.settings.update(
            source='camera', camera='avfoundation:HDMI Capture Card',
            ffmpeg_input='avfoundation:0')

        with self.assertRaisesRegex(ValueError, 'camera from the picker'):
            build_command(self.settings, self.devices, self.sd)

        self.settings['camera'] = None
        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])
        self.assertEqual(args.ffmpeg_input, 'avfoundation:0')

    def test_capture_device_discovery_parsers(self):
        cameras = linux_camera_sources(
            ['/dev/video10', '/dev/video2', '/dev/notvideo'],
            {'/dev/video2': 'USB Camera'})
        self.assertEqual(cameras, (
            ('USB Camera · /dev/video2', 'v4l2:/dev/video2'),
            ('video10 · /dev/video10', 'v4l2:/dev/video10'),
        ))

        listing = ('[AVFoundation indev @ 0x1] AVFoundation video devices:\n'
                   '[AVFoundation indev @ 0x1] [0] Face Camera\n'
                   '[AVFoundation indev @ 0x1] [1] Capture Screen Pro\n'
                   '[AVFoundation indev @ 0x1] [2] USB Screen Capture\n'
                   '[AVFoundation indev @ 0x1] [3] Capture screen 0\n'
                   '[AVFoundation indev @ 0x1] [4] HDMI Capture Card\n'
                   '[AVFoundation indev @ 0x1] AVFoundation audio devices:\n'
                   '[AVFoundation indev @ 0x1] [0] Microphone')
        self.assertEqual(parse_ffmpeg_camera_sources(listing, 'darwin'), (
            ('Face Camera · AVFoundation 0', 'avfoundation:Face Camera'),
            ('Capture Screen Pro · AVFoundation 1',
             'avfoundation:Capture Screen Pro'),
            ('USB Screen Capture · AVFoundation 2',
             'avfoundation:USB Screen Capture'),
            ('HDMI Capture Card · AVFoundation 4',
             'avfoundation:HDMI Capture Card')))
        self.assertEqual(parse_avfoundation_screen_sources(listing), (
            ScreenTarget('Capture screen 0', display=3),))

        directshow = ('[dshow @ 0x1] DirectShow video devices\n'
                      '[dshow @ 0x1] "USB Camera" (video)\n'
                      '[dshow @ 0x1]   Alternative name "@device_pnp_\\\\..."\n'
                      '[dshow @ 0x1] DirectShow audio devices\n'
                      '[dshow @ 0x1] "Microphone" (audio)')
        self.assertEqual(parse_ffmpeg_camera_sources(directshow, 'win32'), (
            ('USB Camera', 'dshow:video=USB Camera'),))

        # FFmpeg 7 on Windows (the owner's machine): no headings, each device
        # tagged (video) or (audio).
        newer = (
            '[dshow @ 000001eeb62dea80] "TANDBERG Video" (video)\n'
            '[dshow @ 000001eeb62dea80]   Alternative name "@device_pnp_\\\\?\\usb#vid_1f82&pid_0001&mi_00#8&14e796f9&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\\global"\n'
            '[dshow @ 000001eeb62dea80] "OBS Virtual Camera" (video)\n'
            '[dshow @ 000001eeb62dea80]   Alternative name "@device_sw_{860BB310-5D01-11D0-BD3B-00A0C911CE86}\\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"\n'
            '[dshow @ 000001eeb62dea80] "Microphone (TANDBERG Audio)" (audio)\n'
            '[dshow @ 000001eeb62dea80]   Alternative name "@device_cm_{33D9A762-90C8-11D0-BD43-00A0C911CE86}\\wave_{AB0C5EB9}"\n'
            '[dshow @ 000001eeb62dea80] "virtual-audio-capturer" (audio)\n'
            '[dshow @ 000001eeb62dea80] "Line In (Realtek(R) Audio)" (audio)\n'
            '[dshow @ 000001eeb62dea80] "Stereo Mix (Realtek(R) Audio)" (audio)\n'
            '[in#0 @ 000001eeb62de700] Error opening input: Immediate exit requested\n'
            'Error opening input file dummy.')
        self.assertEqual(parse_ffmpeg_camera_sources(newer, 'win32'), (
            ('TANDBERG Video', 'dshow:video=TANDBERG Video'),
            ('OBS Virtual Camera', 'dshow:video=OBS Virtual Camera')))

    def test_linux_camera_discovery_reads_device_names_without_consuming_nodes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dev_root = root/'dev'
            sys_root = root/'sys'
            dev_root.mkdir()
            (dev_root/'video0').touch()
            name_path = sys_root/'video0'/'name'
            name_path.parent.mkdir(parents=True)
            name_path.write_text('USB Capture', encoding='utf-8')

            choices = enumerate_camera_sources(
                platform='linux', dev_root=dev_root, sys_root=sys_root)

        self.assertEqual(choices, (
            ('USB Capture · '+str(dev_root/'video0'),
             'v4l2:'+str(dev_root/'video0')),
        ))

    def test_screen_enumeration_is_closed_after_listing_monitors(self):
        capture = SimpleNamespace(
            monitors=[{'left': 0, 'top': 0, 'width': 3000, 'height': 1080},
                      {'left': 0, 'top': 0, 'width': 1920, 'height': 1080},
                      {'left': 1920, 'top': 0, 'width': 1080, 'height': 1080}],
            close=Mock())
        module = SimpleNamespace(MSS=Mock(return_value=capture))

        targets = enumerate_screen_targets(mss_module=module, platform='linux')

        self.assertEqual(len(targets), 3)
        self.assertEqual(targets[0].region, '0,0,3000,1080')
        self.assertEqual(targets[2].region, '1920,0,1080,1080')
        capture.close.assert_called_once_with()

    def test_screen_target_picker_opens_and_selects_screen_targets(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'screen'
        targets = (
            ScreenTarget('Display 1 · 1920×1080 · (0,0)',
                         region='0,0,1920,1080'),
            ScreenTarget('Display 2 · 1280×720 · (1920,0)',
                         region='1920,0,1280,720'),
        )

        with patch('tools.modem_send_gui.enumerate_screen_targets',
                   return_value=targets):
            gui._open_dropdown('screen_target')
            self.assertEqual(gui.dropdown_scroll, 0)
            self.assertEqual(
                gui._choices('screen_target'),
                tuple((target.label, target) for target in targets))
            gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_DOWN, 0,
                        SenderKeyStub.PRESS, 0)
            gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_ENTER, 0,
                        SenderKeyStub.PRESS, 0)

        self.assertEqual(gui.settings['screen_target'], targets[1])
        self.assertEqual(gui._value_label('screen_target'), targets[1].label)

    def test_capture_picker_enumerates_only_when_opened(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='camera')
        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=(('USB camera', 'v4l2:/dev/video0'),)) as list_devices:
            self.assertEqual(gui._choices('camera'), ())
            list_devices.assert_not_called()
            gui._open_dropdown('camera')
            self.assertEqual(gui._choices('camera'),
                             (('USB camera', 'v4l2:/dev/video0'),))
            list_devices.assert_called_once_with()

    def test_empty_camera_picker_shows_a_notice_without_opening_blank_menu(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'camera'

        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=()):
            gui._open_dropdown('camera')

        self.assertIsNone(gui.dropdown)
        self.assertIn('No camera sources', gui.notice)

    def test_keyboard_camera_picker_starts_at_selected_item_and_moves_focus(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='camera', camera='avfoundation:Camera 1')
        choices = (('Camera 0', 'avfoundation:Camera 0'),
                   ('Camera 1', 'avfoundation:Camera 1'),
                   ('Capture card', 'avfoundation:Capture card'))

        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=choices):
            gui._open_dropdown('camera')
            self.assertEqual(gui.dropdown_scroll, 1)
            gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_ENTER, 0,
                        SenderKeyStub.PRESS, 0)
            self.assertEqual(gui.settings['camera'],
                             'avfoundation:Camera 1')

            gui._open_dropdown('camera')
            gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_DOWN, 0,
                        SenderKeyStub.PRESS, 0)
            gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_KP_ENTER, 0,
                        SenderKeyStub.PRESS, 0)

        self.assertEqual(gui.settings['camera'],
                         'avfoundation:Capture card')

    def test_camera_start_reenumerates_and_rejects_stale_picker_values(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='camera', camera='avfoundation:4')

        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=(('HDMI Capture Card · AVFoundation 4',
                                  'avfoundation:HDMI Capture Card'),)) as scan, \
                patch.object(gui, '_build_command') as build_command:
            gui._start()

        scan.assert_called_once_with()
        build_command.assert_not_called()
        self.assertIsNone(gui.process)
        self.assertIn('reopen the camera picker', gui.notice)

    def test_the_first_camera_is_taken_when_none_was_chosen(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='camera', camera=None)
        choices = (('Camera · AVFoundation 0', 'avfoundation:Camera'),
                   ('Card · AVFoundation 1', 'avfoundation:Card'))
        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=choices), \
                patch.object(gui, '_build_command',
                             side_effect=ValueError('stop here')):
            gui._start()
        self.assertEqual(gui.settings['camera'], 'avfoundation:Camera')
        self.assertEqual(gui.notice, 'stop here')

    def test_a_sender_that_fails_says_why(self):
        gui = OpenSenderGui(self.devices)
        for event in (('line', 'Sending failed: The camera did not start:'),
                      ('line', 'Video device not found'), ('exit', 1)):
            gui.events.put(event)
        gui._drain_events()
        self.assertEqual(gui.notice, 'The camera did not start: '
                                     'Video device not found')
        self.assertTrue(gui._footer_content()[2])        # wrapped, not cut

    def test_camera_start_uses_freshly_enumerated_name_selection(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='camera',
                            camera='avfoundation:HDMI Capture Card')
        child = Mock()
        child.poll.return_value = None

        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=(('HDMI Capture Card · AVFoundation 4',
                                  'avfoundation:HDMI Capture Card'),)) as scan, \
                patch.object(gui, '_build_command',
                             return_value=['python', 'send']) as build_command, \
                patch('tools.modem_send_gui.subprocess.Popen',
                      return_value=child), \
                patch('tools.modem_send_gui.threading.Thread') as thread:
            gui._start()

        scan.assert_called_once_with()
        build_command.assert_called_once_with()
        self.assertEqual(gui.page, 'live')
        thread.return_value.start.assert_called_once_with()

    def test_fractional_scroll_moves_sender_dropdown_and_zero_does_nothing(self):
        gui = OpenSenderGui(self.devices)
        gui.dropdown = 'source'
        gui.dropdown_scroll = 2

        gui._on_scroll(None, 1, 0)
        self.assertEqual(gui.dropdown_scroll, 2)
        gui._on_scroll(None, 0, 0.5)

        self.assertEqual(gui.dropdown_scroll, 1)

    def test_video_and_camera_pick_controls_are_visible_and_clickable(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='video')
        gui._canvas((960, 720))
        self.assertIn('browse:video_source', gui.hits)
        rect = gui.hits['browse:video_source']
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        glfw = SimpleNamespace(
            MOUSE_BUTTON_LEFT=1, PRESS=1,
            get_cursor_pos=lambda _window: position)
        with patch('tools.modem_send_gui.pick_video_file',
                   return_value='/media/clip.mp4'):
            gui._on_mouse(glfw, None, 1, 1, 0)
        self.assertEqual(gui.settings['video_source'], '/media/clip.mp4')

        gui.settings.update(source='camera')
        gui._canvas((960, 720))
        self.assertIn('field:camera', gui.hits)
        rect = gui.hits['field:camera']
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        with patch('tools.modem_send_gui.enumerate_camera_sources',
                   return_value=(('USB camera', 'v4l2:/dev/video0'),)):
            gui._on_mouse(glfw, None, 1, 1, 0)
        self.assertEqual(gui.dropdown, 'camera')
        self.assertEqual(gui._choices('camera'),
                         (('USB camera', 'v4l2:/dev/video0'),))
        gui._canvas((960, 720))
        rect = gui.hits['option:0']
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        gui._on_mouse(glfw, None, 1, 1, 0)
        self.assertEqual(gui.settings['camera'], 'v4l2:/dev/video0')

    def test_video_source_accepts_control_v_and_command_v_paste(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'video'
        gui.selected = 'video_source'
        gui.editing = True

        for modifier in (SenderKeyStub.MOD_CONTROL, 8):
            with self.subTest(modifier=modifier):
                gui.edit_buffer = 'old-path'
                clipboard = Mock(return_value='/films/clip.mp4')
                glfw = SimpleNamespace(
                    PRESS=SenderKeyStub.PRESS,
                    REPEAT=SenderKeyStub.REPEAT,
                    KEY_ENTER=SenderKeyStub.KEY_ENTER,
                    KEY_KP_ENTER=SenderKeyStub.KEY_KP_ENTER,
                    KEY_ESCAPE=SenderKeyStub.KEY_ESCAPE,
                    KEY_BACKSPACE=SenderKeyStub.KEY_BACKSPACE,
                    KEY_A=SenderKeyStub.KEY_A,
                    KEY_V=SenderKeyStub.KEY_V,
                    MOD_CONTROL=SenderKeyStub.MOD_CONTROL,
                    MOD_SUPER=8,
                    get_version=lambda: (3, 4, 0),
                    get_clipboard_string=clipboard)

                gui._on_key(glfw, None, glfw.KEY_A, 0, glfw.PRESS, modifier)
                self.assertEqual(gui.edit_buffer, '')
                window = object()
                gui._on_key(glfw, window, glfw.KEY_V, 0, glfw.PRESS, modifier)

                self.assertEqual(gui.edit_buffer,
                                 '/films/clip.mp4')
                clipboard.assert_called_once_with(None)
                gui._on_key(glfw, None, glfw.KEY_ENTER, 0,
                            glfw.PRESS, modifier)
                self.assertEqual(gui.settings['video_source'],
                                 '/films/clip.mp4')
                gui.editing = True

    def test_a_stream_has_its_own_source_and_field(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(device=3, source='video', video_source='/x.mp4')
        shown = gui._visible_fields()
        self.assertIn('video_source', shown)
        self.assertNotIn('stream_url', shown)
        gui._assign('source', 'stream')
        shown = gui._visible_fields()
        self.assertNotIn('video_source', shown)
        self.assertIn('stream_url', shown)
        self.assertIn('video_live', shown)
        with self.assertRaisesRegex(ValueError, 'Paste the address'):
            build_command(gui.settings, self.devices, self.sd)
        gui.settings['stream_url'] = 'example.test/x'
        with self.assertRaisesRegex(ValueError, 'starts with https'):
            build_command(gui.settings, self.devices, self.sd)
        gui.settings.update(stream_url=' rtsp://cam.test/1 ', video_live=True)
        command = build_command(gui.settings, self.devices, self.sd)
        self.assertEqual(command[command.index('--source')+1], 'video')
        self.assertEqual(command[command.index('--video-source')+1],
                         'rtsp://cam.test/1')
        self.assertIn('--video-live', command)
        # The file is still there when the source goes back to it.
        gui._assign('source', 'video')
        command = build_command(gui.settings, self.devices, self.sd)
        self.assertEqual(command[command.index('--video-source')+1], '/x.mp4')
        self.assertNotIn('--video-live', command)

    def test_an_address_in_the_file_field_becomes_the_stream(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(source='video', video_source='/x.mp4')
        gui.selected, gui.editing = 'video_source', True
        gui.edit_buffer = 'https://example.test/live.m3u8'
        gui._finish_edit()
        self.assertEqual((gui.settings['source'], gui.settings['stream_url'],
                          gui.settings['video_source']),
                         ('stream', 'https://example.test/live.m3u8', '/x.mp4'))

    def test_a_dropped_file_or_address_chooses_its_source(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'camera'
        gui._on_drop(None, ['/films/a.mp4'])
        self.assertEqual((gui.settings['source'], gui.settings['video_source']),
                         ('video', '/films/a.mp4'))
        gui._on_drop(None, ['https://example.test/a.m3u8'])
        self.assertEqual((gui.settings['source'], gui.settings['stream_url']),
                         ('stream', 'https://example.test/a.m3u8'))

    def test_a_saved_address_moves_to_the_stream_field(self):
        target = dict(OpenSenderGui(self.devices).settings)
        _restore_sender_settings(target, {
            'source': 'video', 'video_source': 'https://example.test/a.mp4',
            'video_live': True})
        self.assertEqual((target['source'], target['stream_url'],
                          target['video_source'], target['video_live']),
                         ('stream', 'https://example.test/a.mp4', '', True))

    def _click(self, gui, hit, glfw):
        rect = gui.hits[hit]
        glfw.get_cursor_pos = lambda _window: (rect[2]-3, (rect[1]+rect[3])/2)
        gui._on_mouse(glfw, None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)

    def test_paste_button_and_copying_the_whole_message(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'stream'
        copied = []
        glfw = SimpleNamespace(
            MOUSE_BUTTON_LEFT=1, MOUSE_BUTTON_RIGHT=2, PRESS=1, REPEAT=2,
            KEY_C=67, KEY_ESCAPE=256, MOD_CONTROL=2, MOD_SUPER=8,
            get_version=lambda: (3, 4, 0),
            get_clipboard_string=lambda _w: ' https://example.test/a.m3u8\n',
            set_clipboard_string=lambda _w, text: copied.append(text))
        gui._canvas((960, 720))
        self._click(gui, 'paste:stream_url', glfw)
        self.assertEqual(gui.settings['stream_url'],
                         'https://example.test/a.m3u8')
        gui.page = 'live'
        gui.notice = gui.failure = 'The camera did not start. '+'word '*200
        gui._canvas((960, 720))
        self.assertGreater(len(gui._footer_lines(960)[0]), 2)
        self._click(gui, 'copy_notice', glfw)
        gui._on_key(glfw, None, glfw.KEY_C, 0, glfw.PRESS, glfw.MOD_SUPER)
        self.assertEqual(copied, [gui.failure]*2)
        # The sender's load log goes to the terminal and along with a copy, and
        # leaves the message alone.
        gui.events.put(('line', json.dumps({
            'status': 'load', 'line': '12:00:00 sender: processor 40%'})))
        with contextlib.redirect_stdout(io.StringIO()) as terminal:
            gui._drain_events()
        self.assertIn('processor 40%', terminal.getvalue())
        self.assertEqual(gui.notice, gui.failure)
        gui._copy_notice(glfw, None)
        self.assertEqual(copied[-1],
                         gui.failure+'\n12:00:00 sender: processor 40%')
        self.assertEqual(gui.page, 'live')

    def test_right_click_pastes_into_video_source_field(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'video'
        gui._canvas((960, 720))
        rect = gui.hits['field:video_source']
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        clipboard = Mock(return_value=b'https://example.test/clip.mp4')
        glfw = SimpleNamespace(
            MOUSE_BUTTON_LEFT=1, MOUSE_BUTTON_RIGHT=2, PRESS=1,
            get_cursor_pos=lambda _window: position,
            get_version=lambda: (3, 4, 0),
            get_clipboard_string=clipboard)

        gui._on_mouse(glfw, object(), glfw.MOUSE_BUTTON_RIGHT,
                      glfw.PRESS, 0)

        self.assertTrue(gui.editing)
        self.assertEqual(gui.selected, 'video_source')
        self.assertEqual(gui.edit_buffer, 'https://example.test/clip.mp4')
        clipboard.assert_called_once_with(None)

    def test_clipboard_read_keeps_window_argument_for_legacy_glfw(self):
        window = object()
        clipboard = Mock(return_value='clipboard text')
        glfw = SimpleNamespace(
            get_version=lambda: (3, 3, 8),
            get_clipboard_string=clipboard)

        self.assertEqual(_clipboard_text(glfw, window), 'clipboard text')
        clipboard.assert_called_once_with(window)

    def test_clipboard_read_falls_back_to_window_when_null_lookup_is_empty(self):
        window = object()
        clipboard = Mock(side_effect=(None, 'clipboard text'))
        glfw = SimpleNamespace(
            get_version=lambda: (3, 4, 0),
            get_clipboard_string=clipboard)

        self.assertEqual(_clipboard_text(glfw, window), 'clipboard text')
        self.assertEqual(clipboard.call_args_list, [
            unittest.mock.call(None), unittest.mock.call(window)])

    def test_capture_fps_dropdown_uses_rates_reported_by_camera_driver(self):
        output = ('Interval: Discrete 0.033s (30.000 fps)\n'
                  'Interval: Discrete 0.017s (59.940 fps)\n')
        self.assertEqual(parse_capture_fps(output), (30.0, 59.94))
        run = Mock(return_value=SimpleNamespace(stdout=output, stderr=''))
        choices = enumerate_capture_fps(
            'camera', 'v4l2:/dev/video2', platform='linux',
            which=lambda name: '/usr/bin/v4l2-ctl'
            if name == 'v4l2-ctl' else None, run=run)
        self.assertEqual(choices, (
            ('Source default', ''), ('30 fps', '30.0'),
            ('59.94 fps', '59.94')))
        run.assert_called_once_with(
            ['/usr/bin/v4l2-ctl', '--list-formats-ext', '--device',
             '/dev/video2'], capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=10, check=False)

    def test_capture_fps_is_a_basic_gui_dropdown(self):
        gui = OpenSenderGui(self.devices)
        gui.settings['source'] = 'camera'
        gui.settings['camera'] = 'v4l2:/dev/video2'
        with patch('tools.modem_send_gui.enumerate_capture_fps', return_value=(
                ('Source default', ''), ('30 fps', '30'))):
            gui._open_dropdown('capture_fps')
        self.assertIn('capture_fps', gui._visible_fields())
        self.assertEqual(gui._choices('capture_fps'),
                         (('Source default', ''), ('30 fps', '30')))

        self.settings['capture_fps'] = '30'
        command = build_command(self.settings, self.devices, self.sd)
        self.assertEqual(command[command.index('--capture-fps')+1], '30.0')

    def test_native_video_picker_returns_selected_path(self):
        run = Mock(return_value=SimpleNamespace(
            returncode=0, stdout='/media/clips/a movie.mp4\n', stderr=''))
        which = lambda name: '/usr/bin/zenity' if name == 'zenity' else None

        selected = pick_video_file(platform='linux', which=which, run=run)

        self.assertEqual(selected, '/media/clips/a movie.mp4')
        args = run.call_args.args[0]
        self.assertEqual(args[0], '/usr/bin/zenity')
        self.assertIn('--file-selection', args)

    def test_native_video_picker_cancel_and_missing_picker_are_handled(self):
        cancel = Mock(return_value=SimpleNamespace(
            returncode=1, stdout='', stderr=''))
        which = lambda name: '/usr/bin/zenity' if name == 'zenity' else None
        self.assertIsNone(pick_video_file(platform='linux', which=which, run=cancel))

        with self.assertRaisesRegex(RuntimeError, 'Install zenity or kdialog'):
            pick_video_file(platform='linux', which=lambda _name: None,
                            run=cancel)

    def test_disabled_mono_audio_ignores_its_hidden_tuning_fields(self):
        self.settings.update(
            source='test', source_audio='off',
            source_audio_input_side='invalid', source_audio_gain='invalid',
            source_audio_delay_ms='invalid')

        command = build_command(self.settings, self.devices, self.sd)
        args = modem_live.parser().parse_args(command[2:])

        self.assertEqual(args.source_audio, 'off')
        self.assertNotIn('--source-audio-gain', command)
        self.assertNotIn('--source-audio-delay-ms', command)

    def test_missing_device_source_video_path_and_unsupported_output_are_errors(self):
        for update, message in (
                ({'device': None}, 'Select an audio output device'),
                ({'source': None}, 'Choose a capture source'),
                ({'source': 'video'}, 'Set a video file path')):
            settings = dict(self.settings)
            settings.update(update)
            with self.subTest(message=message), self.assertRaisesRegex(
                    ValueError, message):
                validate_settings(settings, self.devices, self.sd)

        self.sd.check_output_settings.side_effect = RuntimeError('unsupported')
        with self.assertRaisesRegex(ValueError, 'cannot open'):
            validate_settings(self.settings, self.devices, self.sd)

    def test_invalid_speed_and_screen_region_are_rejected(self):
        self.settings['speed'] = '5'
        with self.assertRaisesRegex(ValueError, 'Speed must be between'):
            validate_settings(self.settings, self.devices, self.sd)

        self.settings.update(speed='1', region='1,2,0,4')
        with self.assertRaisesRegex(ValueError, 'Screen region'):
            validate_settings(self.settings, self.devices, self.sd)

    def test_gui_hides_irrelevant_source_fields_and_renders_canvas(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(device=3, source='screen')
        visible = gui._visible_fields()
        self.assertEqual(section_of(gui, 'screen_backend'), 'Capture details')
        self.assertIn('screen_target', visible)
        self.assertNotIn('video_source', visible)
        self.assertIn('preview', visible)
        self.assertNotIn('video_preview', visible)
        self.assertNotIn('image_preview', visible)
        self.assertNotIn('camera', visible)
        self.assertIn('screen_backend', visible)        # advanced section
        gui.settings['source'] = 'camera'
        self.assertNotIn('screen_backend', gui._visible_fields())
        gui.settings['source'] = 'screen'

        image = gui._canvas((960, 720))
        self.assertEqual(image.size, (960, 720))
        self.assertIn('start_stop', gui.hits)

        gui.settings.update(source='video', video_source='clip.mp4')
        gui.page = 'setup'
        self.assertIn('video_source', gui._visible_fields())
        self.assertIn('preview', gui._visible_fields())
        self.assertNotIn('camera', gui._visible_fields())
        self.assertNotIn('screen_target', gui._visible_fields())
        gui._canvas((960, 720))
        self.assertIn('browse:video_source', gui.hits)
        gui.page = 'live'
        self.assertEqual(gui._canvas((960, 720)).size, (960, 720))
        self.assertEqual(gui._canvas((720, 480)).size, (720, 480))

    def test_live_canvas_renders_selected_source_or_resized_preview(self):
        gui = OpenSenderGui(self.devices)
        gui.page = 'live'
        gui.settings['preview'] = 'window'
        gui.settings['preview_stage'] = 'source'
        gui.preview_image = Image.new('RGB', (80, 96), (90, 120, 150))
        gui.preview_counter = 18
        gui.preview_aspect = 5
        gui.preview_stage = 'source'
        gui.preview_handoff_ns = 1
        source = Image.new('RGB', (640, 480), (30, 60, 90))
        resized = Image.new('RGB', (80, 96), (90, 120, 150))
        gui.preview_stage_frames = {
            'source': (source, 18, 5, 1),
            'resized': (resized, 18, 5, 1),
        }

        self.assertEqual(gui._canvas((960, 720)).size, (960, 720))
        self.assertIn('preview_stage:source', gui.hits)
        self.assertIn('preview_stage:resized', gui.hits)
        rect = gui.hits['preview_stage:source']
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        glfw = SimpleNamespace(
            MOUSE_BUTTON_LEFT=1, PRESS=1,
            get_cursor_pos=lambda _window: position)
        gui._on_mouse(glfw, None, 1, 1, 0)
        self.assertEqual(gui.settings['preview_stage'], 'source')
        self.assertIs(gui.preview_image, source)

    def test_the_sent_pixels_are_a_choice_of_the_preview(self):
        gui = OpenSenderGui(self.devices)
        gui.page = 'live'
        gui.settings.update(preview='window', preview_stage='sent')
        gui._canvas((960, 720))
        self.assertIn('preview_stage:sent', gui.hits)
        self.assertEqual(gui._stage(), 'sent')

    def test_preview_receiver_retains_both_stages_for_live_selection(self):
        gui = OpenSenderGui(self.devices)
        process = object()
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(('127.0.0.1', 0))
        receiver.settimeout(.1)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        gui.process = process
        gui._preview_socket = receiver
        reader = threading.Thread(
            target=gui._read_image_preview, args=(process, receiver),
            daemon=True)
        reader.start()
        try:
            for stage, color in (('source', (20, 40, 60)),
                                 ('resized', (120, 140, 160))):
                encoded = BytesIO()
                Image.new('RGB', (32, 24), color).save(
                    encoded, format='JPEG')
                sender.sendto(pack_preview_datagram(
                    42, 5, time.monotonic_ns(), stage, encoded.getvalue()),
                    receiver.getsockname())

            deadline = time.monotonic()+2
            while (time.monotonic() < deadline and
                   set(gui.preview_stage_frames) != {'source', 'resized'}):
                time.sleep(.01)

            self.assertEqual(set(gui.preview_stage_frames),
                             {'source', 'resized'})
            self.assertEqual(gui.preview_stage, 'resized')
            gui._assign('preview_stage', 'source')
            self.assertEqual(gui.preview_counter, 42)
            pixel = gui.preview_image.getpixel((0, 0))
            self.assertTrue(all(abs(actual-expected) <= 5
                                for actual, expected in
                                zip(pixel, (20, 40, 60))))
        finally:
            gui.process = None
            gui._close_preview_socket()
            reader.join(timeout=1)
            sender.close()

    def test_preview_worker_error_is_propagated_to_the_live_panel(self):
        gui = OpenSenderGui(self.devices)
        gui.events.put(('line', json.dumps({
            'status': 'image_preview_error',
            'message': 'ValueError: invalid frame',
        })))

        gui._drain_events()

        self.assertEqual(gui.preview_error, 'ValueError: invalid frame')

    def test_invalid_preview_jpeg_reports_decode_error_to_live_panel(self):
        gui = OpenSenderGui(self.devices)
        process = object()
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(('127.0.0.1', 0))
        receiver.settimeout(.1)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        gui.process = process
        gui._preview_socket = receiver
        reader = threading.Thread(
            target=gui._read_image_preview, args=(process, receiver),
            daemon=True)
        reader.start()
        try:
            sender.sendto(pack_preview_datagram(
                43, 2, time.monotonic_ns(), 'source', b'invalid jpeg'),
                receiver.getsockname())
            deadline = time.monotonic()+2
            while time.monotonic() < deadline and gui.events.empty():
                time.sleep(.01)
            gui._drain_events()
            self.assertIn('decoding source preview image', gui.preview_error)
        finally:
            gui.process = None
            gui._close_preview_socket()
            reader.join(timeout=1)
            sender.close()

    def test_image_preview_receiver_lifecycle_follows_sender_process(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(device=3, source='screen', preview='window',
                            preview_stage='resized')
        child = Mock()
        child.poll.return_value = None

        with patch.object(gui, '_build_command',
                          return_value=['python', 'send']) as build_command, \
                patch('tools.modem_send_gui.subprocess.Popen',
                      return_value=child), \
                patch('tools.modem_send_gui.threading.Thread'):
            gui._start()

        build_command.assert_called_once()
        port = build_command.call_args.kwargs['image_preview_port']
        self.assertIsNotNone(gui._preview_socket)
        self.assertEqual(gui._preview_socket.getsockname(),
                         ('127.0.0.1', port))
        gui.events.put(('exit', 0))
        gui._drain_events()
        self.assertIsNone(gui._preview_socket)

    def test_live_change_source_stops_then_opens_source_picker(self):
        gui = OpenSenderGui(self.devices)
        gui.page = 'live'
        gui.process = object()
        gui.settings.update(source='video', video_source='clip.mp4',
                            preview='popout', camera='camera-one')
        gui._canvas((960, 720))
        rect = gui.hits['change_source']
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        glfw = SimpleNamespace(
            MOUSE_BUTTON_LEFT=1, PRESS=1,
            get_cursor_pos=lambda _window: position)

        with patch.object(gui, '_stop') as stop:
            gui._on_mouse(glfw, None, 1, 1, 0)

        stop.assert_called_once()
        self.assertTrue(gui.change_source_after_stop)
        gui.events.put(('exit', 0))
        gui._drain_events()

        self.assertEqual(gui.page, 'setup')
        self.assertEqual(gui.selected, 'source')
        self.assertEqual(gui.dropdown, 'source')
        gui._assign('source', 'screen')
        self.assertEqual(gui.settings['video_source'], 'clip.mp4')
        self.assertEqual(gui.settings['preview'], 'popout')
        self.assertEqual(gui.settings['camera'], 'camera-one')

    def test_sender_preferences_restore_last_settings_and_stable_devices(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'sender.json'
            output = OutputDevice(3, 'Stable output', 2, 48000, 'Test API')
            audio = InputDevice(8, 'Stable input', 2, 44100, 'Test API')
            gui = OpenSenderGui((output,), audio_devices=(audio,),
                            preference_path=path)
            gui.settings.update(
                device=3, source='video', video_source='clip with spaces.mp4',
                preview='window', video_live=False,
                preview_stage='source',
                source_audio='device', source_audio_device=8,
                source_audio_input_side='right')
            gui._persist_preferences()

            restored = OpenSenderGui(
                (OutputDevice(17, 'Stable output', 2, 96000, 'Test API'),),
                audio_devices=(InputDevice(
                    23, 'Stable input', 2, 48000, 'Test API'),),
                preference_path=path, restore_preferences=True)

        self.assertEqual(restored.settings['device'], 17)
        self.assertEqual(restored.settings['source_audio_device'], 23)
        self.assertEqual(restored.settings['source'], 'video')
        self.assertEqual(restored.settings['video_source'],
                         'clip with spaces.mp4')
        self.assertEqual(restored.settings['preview'], 'window')
        self.assertFalse(restored.settings['video_live'])
        self.assertEqual(restored.settings['preview_stage'], 'source')
        self.assertIsNone(restored.process)

    def test_settings_from_before_v8_are_reset_once(self):
        untouched = SenderGui(self.devices)
        saved = {'profile': 'aspect-mono-500', 'source': 'video',
                 'video_source': 'clip.mp4', 'gamma': '1.4', 'speed': '2',
                 'dct_kernel': 'lanczos', 'mono_video_side': 'left',
                 'source_audio': 'off', 'channels': '3,4'}
        for version in range(1, 7):
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary)/'sender.json'
                path.write_text(json.dumps({
                    'version': version, 'settings': saved,
                    'output_device': {'name': 'Test output', 'hostapi': ''},
                }), encoding='utf-8')

                def opened():
                    return SenderGui(self.devices, preference_path=path,
                                     restore_preferences=True)
                gui = opened()
                # Only what the sound is wired to is kept.
                self.assertEqual(gui.settings, {
                    **untouched.settings, 'device': 3, 'channels': '3,4'})
                # Once: what is chosen from here on is remembered.
                gui.settings['gamma'] = '1.4'
                gui._persist_preferences()
                again = opened()
                self.assertEqual(again.settings['gamma'], '1.4')

    def test_unavailable_saved_output_is_not_replaced_by_a_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'sender.json'
            path.write_text(json.dumps({
                'version': 7,
                'settings': {'source': 'video',
                             'video_source': 'clip.mp4'},
                'output_device': {'name': 'Missing output',
                                  'hostapi': 'Missing API'},
                'source_audio_device': None,
            }), encoding='utf-8')
            gui = OpenSenderGui(self.devices, preference_path=path,
                            restore_preferences=True)

        self.assertIsNone(gui.settings['device'])
        self.assertIn('Missing output', gui.notice)
        self.assertEqual(gui.settings['source'], 'video')
        self.assertEqual(gui.settings['video_source'], 'clip.mp4')
        self.assertIsNone(gui.process)

    def test_malformed_saved_device_identity_is_ignored(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'sender.json'
            path.write_text(json.dumps({
                'version': 7, 'settings': {'source': 'test'},
                'output_device': 'not-a-device-identity',
            }), encoding='utf-8')
            gui = OpenSenderGui(self.devices, preference_path=path,
                            restore_preferences=True)

        self.assertIsNone(gui.settings['device'])
        self.assertEqual(gui.settings['source'], 'test')
        self.assertIsNone(gui.process)

    def test_corrupt_sender_preferences_fall_back_to_setup_defaults(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'sender.json'
            path.write_text('{broken', encoding='utf-8')
            gui = OpenSenderGui(self.devices, preference_path=path,
                            restore_preferences=True)

        self.assertIsNone(gui.settings['source'])
        self.assertEqual(gui.settings['preview'], 'off')
        self.assertIsNone(gui.process)

    def test_start_runs_cli_as_child_and_stop_requests_graceful_interrupt(self):
        gui = OpenSenderGui(self.devices)
        gui.settings.update(device=3, source='screen')
        child = Mock()
        child.poll.return_value = None

        with (patch.object(gui, '_build_command', return_value=['python', 'send']),
              patch('tools.modem_send_gui.subprocess.Popen', return_value=child) as popen,
              patch('tools.modem_send_gui.threading.Thread') as thread):
            gui._start()
            self.assertIs(gui.process, child)
            self.assertEqual(gui.page, 'live')
            self.assertEqual(popen.call_args.args[0], ['python', 'send'])
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            thread.return_value.start.assert_called_once()

            gui._stop()

        child.send_signal.assert_called_once_with(signal.SIGINT)
        self.assertTrue(gui.stop_requested)

    def test_sender_exit_updates_live_state_and_allows_another_start(self):
        gui = OpenSenderGui(self.devices)
        gui.process = Mock()
        gui.events.put(('line', 'Sending stopped after 12 frames'))
        gui.events.put(('exit', 0))

        gui._drain_events()

        self.assertIsNone(gui.process)
        self.assertEqual(gui.notice, 'Sender stopped.')
        self.assertEqual(gui.lines, ['Sending stopped after 12 frames'])

    def test_brightness_and_gamma_can_be_updated_while_sender_runs(self):
        gui = OpenSenderGui(self.devices)
        control = Mock()
        gui.process = SimpleNamespace(stdin=control)
        gui.selected = 'brightness'
        gui.settings['brightness'] = '1.25'
        gui.settings['gamma'] = '0.8'
        gui.edit_buffer = '1.25'
        gui.editing = True

        gui._finish_edit()

        payload = json.loads(control.write.call_args.args[0])
        self.assertEqual(payload, {'brightness': 1.25, 'gamma': 0.8})
        control.flush.assert_called_once_with()

    def test_live_sender_accepts_valid_tone_updates_and_rejects_bad_values(self):
        controls = modem_live.LiveToneControls(1.0, 1.0)
        self.assertTrue(controls.update('{"brightness":1.3,"gamma":0.9}'))
        self.assertEqual(controls.snapshot(),
                         {'brightness': 1.3, 'gamma': 0.9})
        self.assertFalse(controls.update('{"brightness":0}'))
        self.assertFalse(controls.update('not json'))
        self.assertEqual(controls.snapshot(),
                         {'brightness': 1.3, 'gamma': 0.9})


class SenderGuiButtonLayoutTests(unittest.TestCase):
    """On/off settings are buttons on a grid; the page is named sections."""

    SIZE = (960, 720)

    def setUp(self):
        self.devices = (OutputDevice(3, 'Test output', 2, 48000),)

    def _gui(self, **settings):
        gui = OpenSenderGui(self.devices)
        gui.settings.update({'device': 3, 'source': 'video',
                             'video_source': 'clip.mp4', **settings})
        return gui

    def _click(self, gui, key):
        rect = gui.hits[key]
        position = ((rect[0]+rect[2])/2, (rect[1]+rect[3])/2)
        glfw = SimpleNamespace(
            MOUSE_BUTTON_LEFT=1, PRESS=1,
            get_cursor_pos=lambda _window: position)
        gui._on_mouse(glfw, None, 1, 1, 0)

    def _all_hits(self, gui):
        """Every setting's hit rectangle, gathered by scrolling the page."""
        found = {}
        for scroll in range(len(gui._setup_items(self.SIZE[0]))):
            gui.scroll = scroll
            gui._canvas(self.SIZE)
            found.update((key, rect) for key, rect in gui.hits.items()
                         if key.startswith('field:'))
        gui.scroll = 0
        return found

    def test_every_boolean_setting_is_a_button_and_a_click_flips_only_it(self):
        from tools.modem_send_gui import BOOL_FIELDS
        seen = set()
        # Some switches hide others, so cover them over two states.
        for state in ({}, {'source': 'stream'}):
            for dest in BOOL_FIELDS:
                gui = self._gui(**state)
                if dest not in gui._visible_fields():
                    continue
                seen.add(dest)
                gui._scroll_to(dest, self.SIZE)
                gui._canvas(self.SIZE)
                rect = gui.hits[f'field:{dest}']
                # A button, not a full-width row: several share a line.
                self.assertLess(rect[2]-rect[0], self.SIZE[0]//2)
                self.assertGreaterEqual(rect[0], 0)
                self.assertLessEqual(rect[2], self.SIZE[0])
                before = dict(gui.settings)
                self._click(gui, f'field:{dest}')
                changed = {key for key in before
                           if gui.settings[key] != before[key]}
                self.assertEqual(changed, {dest}, dest)
                self.assertEqual(gui.settings[dest], not before[dest])
                self.assertIsNone(gui.dropdown)
                self.assertFalse(gui.editing)
                gui._canvas(self.SIZE)
                self._click(gui, f'field:{dest}')
                self.assertEqual(gui.settings, before)
        self.assertEqual(seen, set(BOOL_FIELDS))

    def test_cells_share_lines_and_do_not_overlap(self):
        gui = self._gui()
        items = gui._setup_items(self.SIZE[0])
        lines = [payload for kind, payload in items if kind == 'line']
        self.assertTrue(any(len(line) > 1 for line in lines))
        hits = self._all_hits(gui)
        gui._canvas(self.SIZE)
        rects = [rect for key, rect in gui.hits.items()
                 if key.startswith('field:')]
        for index, first in enumerate(rects):
            for second in rects[index+1:]:
                self.assertFalse(
                    first[0] < second[2] and second[0] < first[2] and
                    first[1] < second[3] and second[1] < first[3],
                    (first, second))
        self.assertEqual({key.split(':', 1)[1] for key in hits},
                         set(gui._visible_fields()))
        # A narrower window wraps to fewer cells per line.
        self.assertLess(gui._columns(640), gui._columns(960))

    def test_keyboard_still_reaches_and_flips_a_button(self):
        gui = self._gui()
        gui.selected = 'mirror'
        gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_ENTER, 0,
                    SenderKeyStub.PRESS, 0)
        self.assertTrue(gui.settings['mirror'])
        gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_RIGHT, 0,
                    SenderKeyStub.PRESS, 0)
        self.assertFalse(gui.settings['mirror'])
        # Down walks every setting in page order and keeps it on the page.
        gui.selected = gui._visible_fields()[0]
        for expected in gui._visible_fields()[1:]:
            gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_DOWN, 0,
                        SenderKeyStub.PRESS, 0)
            self.assertEqual(gui.selected, expected)
            gui._canvas(self.SIZE)
            self.assertIn(f'field:{expected}', gui.hits)

    def test_settings_are_named_sections_without_a_toggle(self):
        gui = self._gui()
        gui._canvas(self.SIZE)
        self.assertNotIn('advanced', gui.hits)
        items = gui._setup_items(self.SIZE[0])
        headers = [payload for kind, payload in items if kind == 'header']
        self.assertEqual(headers[0], 'Live controls')
        self.assertNotIn('Advanced', headers)
        self.assertEqual(headers[1], 'Send')
        self.assertEqual(headers, [title for title, _shown in
                                   gui._setup_sections()])
        shown = {dest for kind, payload in items if kind == 'line'
                 for dest, _column, _span in payload}
        self.assertEqual(shown, set(gui._visible_fields()))
        for dest in ('aspect_layout', 'mirror', 'gamma', 'speed'):
            self.assertIn(dest, shown)
        hits = self._all_hits(gui)
        for dest in shown:
            self.assertIn(f'field:{dest}', hits)
        # Non-boolean settings keep their control type.
        gui._scroll_to('aspect_layout', self.SIZE)
        gui._canvas(self.SIZE)
        self._click(gui, 'field:aspect_layout')
        self.assertEqual(gui.dropdown, 'aspect_layout')
        gui.dropdown = None
        gui._scroll_to('speed', self.SIZE)
        gui._canvas(self.SIZE)
        self._click(gui, 'field:speed')
        self.assertTrue(gui.editing)

    def test_setup_page_scrolls_by_line_when_it_does_not_fit(self):
        size = (720, 480)
        gui = self._gui()
        gui.width, gui.height = size
        items = gui._setup_items(size[0])
        room = gui._setup_room(size)
        top = gui._max_scroll(items, room)
        self.assertGreater(top, 0)
        gui._on_scroll(None, 0, -1)
        self.assertEqual(gui.scroll, 1)
        for _ in range(len(items)):
            gui._on_scroll(None, 0, -1)
        self.assertEqual(gui.scroll, top)
        gui._canvas(size)
        bottom = size[1]-gui._footer_height(size[0])
        for key, rect in gui.hits.items():
            if key.startswith('field:'):
                self.assertLessEqual(rect[3], bottom)

    def test_every_setting_is_in_exactly_one_section(self):
        names = [dest for _title, group in SenderGui.SECTIONS
                 for dest in group]
        self.assertEqual(len(names), len(set(names)))
        # Everything the page offered before the sections still has a place.
        before = (
            'output_mode', 'wav_path', 'channels', 'rate', 'frames', 'seconds',
            'source_passes', 'rotation', 'mirror', 'picture_size',
            'device', 'source', 'video_source', 'stream_url', 'preview',
            'video_live',
            'camera', 'screen_target', 'source_audio', 'source_audio_device',
            'source_audio_input_side', 'source_audio_gain',
            'source_audio_delay_ms', 'capture_fps',
            'aspect_layout', 'mono_video_side', 'brightness', 'gamma',
            'speed', 'screen_backend', 'region', 'ffmpeg_input',
            'capture_width')
        self.assertEqual(set(names), set(before))

    def test_grid_collapses_to_one_column_in_a_narrow_window(self):
        gui = self._gui()
        self.assertEqual(gui._columns(960), 3)
        self.assertEqual(gui._columns(720), 2)
        self.assertEqual(gui._columns(400), 1)
        for kind, payload in gui._setup_items(400):
            if kind == 'line':
                self.assertEqual(len(payload), 1)
                self.assertEqual(payload[0][2], 1)

    def test_live_section_holds_only_what_changes_while_sending(self):
        self.assertEqual(SenderGui.LIVE_FIELDS, ('brightness', 'gamma'))
        self.assertEqual(dict(SenderGui.SECTIONS)['Live controls'],
                         ('brightness', 'gamma'))
        gui = self._gui()
        self.assertEqual(gui._setup_sections()[0][0], 'Live controls')
        self.assertFalse(any(gui._locked(dest)
                             for dest in gui._visible_fields()))
        gui.process = SimpleNamespace(stdin=_Pipe())
        for dest in gui._visible_fields():
            self.assertEqual(gui._locked(dest),
                             dest not in ('brightness', 'gamma'))
        notes = [payload for kind, payload in gui._setup_items(self.SIZE[0])
                 if kind == 'note']
        self.assertEqual(notes, ['Stop to change the settings below'])

    def test_locked_settings_only_report_while_sending_and_live_ones_edit(self):
        gui = self._gui()
        gui.process = SimpleNamespace(stdin=_Pipe())
        gui._canvas(self.SIZE)
        self._click(gui, 'field:source')
        self.assertIsNone(gui.dropdown)
        self.assertIn('locked', gui.notice)
        gui._canvas(self.SIZE)
        gui._scroll_to('gamma', self.SIZE)
        gui._canvas(self.SIZE)
        self._click(gui, 'field:gamma')
        self.assertTrue(gui.editing)
        self.assertEqual(gui.selected, 'gamma')

    def test_live_page_edits_brightness_and_gamma_next_to_the_picture(self):
        pipe = _Pipe()
        gui = self._gui()
        gui.process = SimpleNamespace(stdin=pipe)
        gui.page = 'live'
        gui._canvas(self.SIZE)
        self.assertIn('field:brightness', gui.hits)
        self.assertIn('field:gamma', gui.hits)
        self._click(gui, 'field:gamma')
        self.assertTrue(gui.editing)
        gui.edit_buffer = ''
        for character in '1.2':
            gui._on_char(None, ord(character))
        gui._on_key(SenderKeyStub, None, SenderKeyStub.KEY_ENTER, 0,
                    SenderKeyStub.PRESS, 0)
        self.assertEqual(json.loads(pipe.text.splitlines()[-1]),
                         {'brightness': 1.0, 'gamma': 1.2})
        self.assertFalse(gui.editing)

    def test_footer_shows_the_selected_help_until_a_notice_needs_it(self):
        gui = self._gui()
        gui.selected = 'speed'
        self.assertEqual(gui._footer_content()[0], FIELD_HELP['speed'])
        gui.notice = 'Camera discovery failed'
        self.assertEqual(gui._footer_content()[0], 'Camera discovery failed')
        gui.selected = 'gamma'
        # a tweakable setting's help also names its default
        self.assertEqual(gui._footer_content()[0],
                         FIELD_HELP['gamma']+' Default: 1. Delete puts it back.')
        gui.sender_device_lost = True
        self.assertEqual(gui._footer_content()[0], gui.notice)
        gui.sender_device_lost = False
        gui.device_error = 'No audio output devices are available.'
        self.assertEqual(gui._footer_content()[0], gui.device_error)

    def test_a_tab_click_repaints_at_once(self):
        gui = self._gui()
        gui.page = 'live'
        for key, page in (('setup', 'setup'), ('live', 'live')):
            gui._canvas(self.SIZE)
            gui.dirty = False
            self._click(gui, key)
            self.assertEqual(gui.page, page)
            self.assertTrue(gui.dirty, key)

    def test_toolbar_has_start_beside_the_tabs_and_no_close_button(self):
        gui = self._gui()
        gui._canvas(self.SIZE)
        self.assertNotIn('close', gui.hits)
        self.assertEqual(gui.hits['setup'][0], 12)
        self.assertEqual(gui.hits['start_stop'][0], gui.hits['live'][2]+8)
        gui.page = 'live'
        gui._canvas(self.SIZE)
        self.assertIn('change_source', gui.hits)

    def test_picture_shape_is_a_dropdown_and_reaches_cli(self):
        sd = Mock()
        sd.check_output_settings.return_value = None
        gui = self._gui()
        self.assertEqual(section_of(gui, 'aspect_layout'), 'Capture details')
        gui._scroll_to('aspect_layout', self.SIZE)
        gui._canvas(self.SIZE)
        self._click(gui, 'field:aspect_layout')
        self.assertEqual(gui.dropdown, 'aspect_layout')
        choices = gui._choices('aspect_layout')
        self.assertEqual(
            tuple(value for _label, value in choices),
            ('auto', '1:1', '4:3', '3:2', '16:9', '3:4', '2:3', '9:16'))
        self.assertNotIn('--aspect-layout',
                         build_command(gui.settings, self.devices, sd))
        gui._canvas(self.SIZE)
        index = next(index for index, item in enumerate(choices)
                     if item[1] == '16:9')
        self._click(gui, f'option:{index}')
        command = build_command(gui.settings, self.devices, sd)
        self.assertEqual(command[command.index('--aspect-layout')+1], '16:9')

    def test_the_picture_size_reaches_the_sender(self):
        import tools.modem_send_gui as module
        from animation_modem import v8
        self.assertEqual([value for _label, value in module.PICTURE_SIZE_CHOICES],
                         list(v8.SIZES))
        gui = SenderGui()
        self.assertEqual(gui.settings['picture_size'], '240x180')
        gui._assign('picture_size', '640x480')
        self.assertIn('640 × 480', gui._plain_value_label('picture_size'))
        saved = module._serialize_sender_settings(gui.settings)
        self.assertEqual(saved['picture_size'], '640x480')
        devices = (module.OutputDevice(0, 'out', 2, 48000),)
        settings = {**gui.settings, 'output_mode': 'export', 'wav_path': 'a.wav',
                    'source': 'video', 'video_source': 'a.mp4'}
        with patch.object(v8, 'available', return_value=(True, '')) as ready:
            command = module.build_command(settings, devices)
            ready.assert_called_with('640x480')
            at = command.index('--picture-size')
            self.assertEqual(command[at+1], '640x480')
            settings['picture_size'] = '800x600'
            with self.assertRaisesRegex(ValueError, 'picture size'):
                module.build_command(settings, devices)

    def test_build_command_is_unchanged_for_a_fixed_settings_dict(self):
        settings = {
            'device': 3, 'source': 'screen', 'rate': None,
            'mono_video_side': 'right',
            'source_audio': 'source', 'source_audio_device': None,
            'source_audio_input_side': 'mix', 'source_audio_gain': '1',
            'source_audio_delay_ms': '0', 'speed': '1.25',
            'brightness': '1.1', 'gamma': '0.9',
            'capture_fps': '30', 'video_source': '', 'preview': 'window',
            'video_live': False, 'camera': None,
            'ffmpeg_input': '', 'screen_backend': 'mss',
            'screen_target': ScreenTarget(
                'Display 1 · 1920×1080 · (0,0)', '0,0,1920,1080'),
            'region': '', 'capture_width': '160',
            'aspect_layout': '16:9',
        }
        sd = Mock()
        sd.check_output_settings.return_value = None
        command = build_command(settings, self.devices, sd, python='python',
                                image_preview_port=5005)
        self.assertEqual(command[0], 'python')
        self.assertEqual(Path(command[1]).parts[-2:], ('tools', 'modem_live.py'))
        self.assertEqual(command[2:], [
            'send', '--device', '3', '--source', 'screen',
            '--aspect-layout', '16:9', '--mono-video-side', 'right',
            '--source-audio', 'source', '--speed', '1.25', '--brightness', '1.1', '--gamma',
            '0.9',
            '--capture-fps', '30.0', '--screen-backend', 'mss',
            '--region=0,0,1920,1080',
            '--gui-control', '--image-preview-port', '5005',
            '--device-name', 'Test output'])

    def test_old_preferences_still_load_without_their_v7_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            # (under the file's old name)
            path = Path(temporary)/'modem_send_gui.json'
            path.with_name('v7_send_gui.json').write_text(json.dumps({
                'version': 7,
                'advanced': True,
                'settings': {'advanced': True, 'source': 'video',
                             'profile': 'aspect-mono-500',
                             'aspect_layout': '4:3', 'clip_aware': True,
                             'video_source': 'clip.mp4'},
                'output_device': {'name': 'Test output', 'hostapi': ''},
            }), encoding='utf-8')
            gui = OpenSenderGui(self.devices, preference_path=path,
                            restore_preferences=True)
            self.assertEqual(gui.settings['device'], 3)
            for old in ('profile', 'dct_kernel', 'clip_aware'):
                self.assertNotIn(old, gui.settings)
            self.assertEqual(gui.settings['aspect_layout'], '4:3')
            self.assertNotIn('advanced', gui.settings)
            self.assertEqual(gui._canvas(self.SIZE).size, self.SIZE)
            gui._persist_preferences()
            saved = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(saved['version'], 7)
        self.assertNotIn('advanced', saved['settings'])
        self.assertEqual(saved['settings']['aspect_layout'], '4:3')


if __name__ == '__main__':
    unittest.main()
