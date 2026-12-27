"""Stable identity and sample-rate recovery primitives."""
import contextlib
import io
import unittest
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tools import v7_live
from tools.v7_device_recovery import (
    DEVICE_RATE_FRAME_INTERVAL, DEVICE_RATE_STABLE_FRAMES,
    DeviceRateDebouncer, device_identity, query_device_snapshot,
    resolve_device_index)
from tools.v7_receiver_audio import ReceiverRuntimeOptions


class FakeSoundDevice:
    def __init__(self, devices, hostapis=None):
        self.devices = list(devices)
        self.hostapis = hostapis or [{'name': 'Test API'}]

    def query_devices(self, device=None, kind=None):
        if device is None:
            return list(self.devices)
        if isinstance(device, str):
            matches = [(index, item) for index, item in enumerate(self.devices)
                       if item['name'] == device]
            if len(matches) != 1:
                raise ValueError('device name is missing or ambiguous')
            return matches[0][1]
        return self.devices[int(device)]

    def query_hostapis(self, _index=None):
        return self.hostapis


def _device(name, rate, inputs=2, outputs=2, hostapi=0):
    return {
        'name': name, 'hostapi': hostapi,
        'default_samplerate': rate,
        'max_input_channels': inputs,
        'max_output_channels': outputs,
    }


class SenderNamedDeviceTests(unittest.TestCase):
    """The sender GUI's index comes from another process's device list."""

    def _args(self, device, name='loopback', hostapi='Test API'):
        return SimpleNamespace(device=device, device_name=name,
                               device_hostapi=hostapi)

    def test_an_index_that_names_another_device_is_corrected_by_name(self):
        # The GUI saw loopback at 0; a device plugged in since moved it to 1.
        sd = FakeSoundDevice([_device('headphones', 48000),
                              _device('loopback', 48000)])
        args = self._args(0)
        v7_live._resolve_named_send_device(sd, args)
        self.assertEqual(args.device, 1)

    def test_a_matching_index_and_a_plain_cli_device_are_left_alone(self):
        sd = FakeSoundDevice([_device('headphones', 48000),
                              _device('loopback', 48000)])
        args = self._args(1)
        v7_live._resolve_named_send_device(sd, args)
        self.assertEqual(args.device, 1)
        for args in (self._args(0, name=None), self._args('memory')):
            before = args.device
            v7_live._resolve_named_send_device(sd, args)
            self.assertEqual(args.device, before)

    def test_a_missing_or_input_only_device_is_refused_not_substituted(self):
        sd = FakeSoundDevice([_device('headphones', 48000),
                              _device('loopback', 48000, outputs=0)])
        with self.assertRaisesRegex(RuntimeError, 'loopback'):
            v7_live._resolve_named_send_device(sd, self._args(0))


class DeviceIdentityTests(unittest.TestCase):
    def test_resolves_same_device_after_portaudio_index_changes(self):
        original = FakeSoundDevice([_device('loopback', 48000)])
        identity = device_identity(original, 0)
        changed = FakeSoundDevice([
            _device('unrelated', 44100), _device('loopback', 96000)])

        index = resolve_device_index(changed, 0, identity, 'output')
        snapshot = query_device_snapshot(changed, 0, identity, 'output')

        self.assertEqual(index, 1)
        self.assertEqual(snapshot[0], 1)
        self.assertEqual(snapshot[2], identity)
        self.assertEqual(snapshot[3], 96000)

    def test_does_not_fall_back_to_a_different_device(self):
        sd = FakeSoundDevice([_device('other', 48000)])
        with self.assertRaisesRegex(ValueError, 'loopback is unavailable'):
            resolve_device_index(
                sd, 0, {'name': 'loopback', 'hostapi': 'Test API'}, 'input')

    def test_debounce_requires_five_matching_device_rate_observations(self):
        self.assertEqual(DEVICE_RATE_STABLE_FRAMES, 5)
        self.assertAlmostEqual(DEVICE_RATE_FRAME_INTERVAL, 1/30)
        monitor = DeviceRateDebouncer()
        identity = {'name': 'loopback', 'hostapi': 'Test API'}

        self.assertEqual(
            [monitor.observe(identity, 96000) for _ in range(4)],
            [False]*4)
        self.assertTrue(monitor.observe(identity, 96000))

    def test_rate_or_identity_change_restarts_the_stability_count(self):
        monitor = DeviceRateDebouncer()
        identity = {'name': 'loopback', 'hostapi': 'Test API'}
        for _ in range(4):
            self.assertFalse(monitor.observe(identity, 48000))
        self.assertFalse(monitor.observe(identity, 96000))
        self.assertEqual(monitor.stable_count, 1)
        other = {'name': 'loopback', 'hostapi': 'Other API'}
        self.assertFalse(monitor.observe(other, 96000))
        self.assertEqual(monitor.stable_count, 1)

    def test_invalid_rate_resets_the_candidate(self):
        monitor = DeviceRateDebouncer()
        identity = {'name': 'loopback', 'hostapi': 'Test API'}
        monitor.observe(identity, 48000)
        self.assertFalse(monitor.observe(identity, 0))
        self.assertEqual(monitor.stable_count, 0)


class ReceiverReconnectTests(unittest.TestCase):
    def test_receiver_holds_last_picture_and_reopens_at_new_rate(self):
        stop_event = threading.Event()
        frame_buffer = v7_live.FRAME_BUFFER
        frame_buffer.publish(np.arange(4), ((2, 2),), 0)
        held_generation = frame_buffer.snapshot().generation

        class SoundDevice:
            devices = [_device('receiver input', 48000)]
            streams = []

            @classmethod
            def query_devices(cls, device=None, kind=None):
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
                    if len(SoundDevice.streams) == 1:
                        def change_rate():
                            time.sleep(.06)
                            SoundDevice.devices[0][
                                'default_samplerate'] = 96000
                        threading.Thread(target=change_rate, daemon=True).start()
                    else:
                        stop_event.set()

                def stop(self):
                    self.active = False

                def close(self):
                    self.active = False

        args = v7_live.parser().parse_args([
            'receive', '--device', '0', '--headless', '--experimental-fold', '0', '--no-log'])
        args.stop_event = stop_event
        model = SimpleNamespace(
            encoding_type=0,
            coder=SimpleNamespace(grids=((2, 2),), shapes=((2, 2),)))

        with mock.patch.dict('sys.modules', {'sounddevice': SoundDevice}), \
                mock.patch('tools.v7_live._model', return_value=model), \
                mock.patch.object(v7_live.P.PULSE, 'warmup_pulse_kernels'), \
                mock.patch.object(v7_live.P, 'warmup_leg_polarity'), \
                mock.patch.object(v7_live.P, 'warmup_equalizer'):
            v7_live.run_receive(args)

        self.assertGreaterEqual(len(SoundDevice.streams), 2)
        self.assertEqual([stream.samplerate for stream in SoundDevice.streams[:2]],
                         [48000.0, 96000.0])
        self.assertEqual(frame_buffer.snapshot().generation, held_generation)

    def test_receiver_freezes_and_reconnects_same_rate_device_return(self):
        stop_event = threading.Event()
        frame_buffer = v7_live.FRAME_BUFFER
        frame_buffer.publish(np.arange(4), ((2, 2),), 0)
        held_generation = frame_buffer.snapshot().generation

        class SoundDevice:
            device = _device('receiver input', 48000)
            devices = [device]
            streams = []

            @classmethod
            def query_devices(cls, device=None, kind=None):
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
                    if len(SoundDevice.streams) == 1:
                        def disconnect_then_return():
                            time.sleep(.05)
                            SoundDevice.streams[0].active = False
                            SoundDevice.devices = []
                            time.sleep(.12)
                            SoundDevice.devices = [SoundDevice.device]
                        threading.Thread(
                            target=disconnect_then_return,
                            daemon=True).start()
                    else:
                        stop_event.set()

                def stop(self):
                    self.active = False

                def close(self):
                    self.active = False

        args = v7_live.parser().parse_args([
            'receive', '--device', '0', '--headless', '--experimental-fold', '0', '--no-log'])
        args.stop_event = stop_event
        model = SimpleNamespace(
            encoding_type=0,
            coder=SimpleNamespace(grids=((2, 2),), shapes=((2, 2),)))

        with mock.patch.dict('sys.modules', {'sounddevice': SoundDevice}), \
                mock.patch('tools.v7_live._model', return_value=model), \
                mock.patch.object(v7_live.P.PULSE, 'warmup_pulse_kernels'), \
                mock.patch.object(v7_live.P, 'warmup_leg_polarity'), \
                mock.patch.object(v7_live.P, 'warmup_equalizer'):
            v7_live.run_receive(args)

        self.assertGreaterEqual(len(SoundDevice.streams), 2)
        self.assertEqual(frame_buffer.snapshot().generation, held_generation)

    def test_receiver_passthrough_reopens_after_stable_rate_change(self):
        stop_event = threading.Event()
        opened = threading.Event()

        class SoundDevice:
            devices = [
                _device('receiver input', 48000),
                _device('passthrough output', 48000),
            ]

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

                def start(self):
                    pass

                def stop(self):
                    self.active = False

                def close(self):
                    self.active = False

        class Passthrough:
            instances = []

            def __init__(self, input_rate, sounddevice_module=None,
                         status_callback=None, **_kwargs):
                self.sd = sounddevice_module
                self.status_callback = status_callback
                self.error = None
                self.device = None
                self.device_default_rate = None
                self.output_rate = None
                self.route = None
                self.stream = None
                self.active = False
                self.opens = []
                type(self).instances.append(self)

            @property
            def is_open(self):
                return self.active

            def open(self, device, expected_identity=None):
                index = resolve_device_index(
                    self.sd, device, expected_identity, 'output')
                info = self.sd.query_devices(index, 'output')
                rate = float(info['default_samplerate'])
                self.device = index
                self.device_default_rate = rate
                self.output_rate = rate
                self.active = True
                self.opens.append(rate)
                opened.set()
                if len(self.opens) == 2:
                    stop_event.set()

            def close(self):
                self.active = False

            def check_device(self, _identity=None):
                return self.active

            def native_device_sample_rate(self, _identity=None):
                return float(self.sd.query_devices(
                    self.device, 'output')['default_samplerate'])

            def set_input_rate(self, _rate):
                pass

            def follow(self, *_args):
                pass

            def set_volume(self, _volume):
                pass

            def set_noise_guard(self, _enabled):
                pass

            def set_muted(self, _muted):
                pass

            def note_input_status(self, _status):
                pass

            def queue_capture(self, _start, _block):
                pass

            def stats_snapshot(self):
                return {
                    'underflow_events': 0, 'input_status': {},
                    'output_status': {}, 'dropped_samples': 0,
                    'buffered_ms': 0.0,
                }

            def reset_report_peaks(self):
                pass

        output_identity = {'name': 'passthrough output',
                           'hostapi': 'Test API'}
        input_identity = {'name': 'receiver input', 'hostapi': 'Test API'}
        options = ReceiverRuntimeOptions(
            audio_output_device=1, audio_output_identity=output_identity,
            audio_input_identity=input_identity)
        args = v7_live.parser().parse_args([
            'receive', '--device', '0', '--audio-output-device', '1',
            '--headless', '--experimental-fold', '0', '--no-log'])
        args.stop_event = stop_event
        args.runtime_options = options
        model = SimpleNamespace(
            encoding_type=0,
            coder=SimpleNamespace(grids=((2, 2),), shapes=((2, 2),)))

        def change_rate():
            # Only once it is open at the old rate: on a slow start it would
            # open at the new one and never have a reason to reopen.
            opened.wait(20)
            SoundDevice.devices[1]['default_samplerate'] = 96000

        threading.Thread(target=change_rate, daemon=True).start()
        # A receiver that does not reopen fails below instead of hanging.
        watchdog = threading.Timer(30, stop_event.set)
        watchdog.daemon = True
        watchdog.start()
        self.addCleanup(watchdog.cancel)
        with mock.patch.dict('sys.modules', {'sounddevice': SoundDevice}), \
                mock.patch('tools.v7_live._model', return_value=model), \
                mock.patch.object(v7_live.P.PULSE, 'warmup_pulse_kernels'), \
                mock.patch.object(v7_live.P, 'warmup_leg_polarity'), \
                mock.patch.object(v7_live.P, 'warmup_equalizer'), \
                mock.patch('tools.v7_receiver_audio.AudioPassthrough',
                           Passthrough):
            v7_live.run_receive(args)

        self.assertTrue(Passthrough.instances)
        self.assertEqual(Passthrough.instances[0].opens[:2], [48000.0, 96000.0])


class InputGapTests(unittest.TestCase):
    def test_dropped_input_blocks_make_the_decoder_reacquire(self):
        stop_event = threading.Event()
        reported = threading.Event()

        class Log(io.StringIO):
            def write(self, text):
                if 'input_gap_reacquire' in text:
                    reported.set()
                return super().write(text)

        class SoundDevice(FakeSoundDevice):
            def __init__(self):
                super().__init__([_device('receiver input', 48000)])

            class InputStream:
                def __init__(self, **kwargs):
                    self.callback = kwargs['callback']
                    self.samplerate = float(kwargs['samplerate'])
                    self.active = True

                def start(self):
                    noise = np.random.default_rng(1).normal(
                        0, .1, (512, 2)).astype(np.float32)

                    def feed():
                        # Far faster than a one-block queue can be emptied.
                        for _ in range(50):
                            self.callback(noise, len(noise), None, None)
                        reported.wait(10)
                        stop_event.set()
                    threading.Thread(target=feed, daemon=True).start()

                def stop(self):
                    self.active = False

                def close(self):
                    self.active = False

        args = v7_live.parser().parse_args(
            ['receive', '--device', '0', '--headless',
             '--experimental-fold', '0'])
        args.stop_event = stop_event
        # First compile outside the patch: patch.dict drops every module that
        # is imported while it is active, and numba cannot be imported twice.
        v7_live.P.PULSE.warmup_pulse_kernels()
        with mock.patch.dict('sys.modules', {'sounddevice': SoundDevice()}), \
                mock.patch.object(v7_live, 'INPUT_AUDIO_QUEUE_BLOCKS', 1), \
                contextlib.redirect_stdout(Log()):
            v7_live.run_receive(args)
        self.assertTrue(reported.is_set())


class AdaptiveProfileTimelineTests(unittest.TestCase):
    def _decoder(self):
        # The real receiver's profile decoder (built by hand it went stale
        # each time the decoder gained a setting), on mono colour Fold 500.
        decoder = v7_live._make_auto_profile_decoder(
            v7_live.parser().parse_args(['receive', '--device', '0']),
            v7_live._experimental_fold(500))
        decoder.active_mode, decoder.active_side = 5, 1
        return decoder

    @staticmethod
    def _packet(position):
        return [{'position': float(position), 'scale': 1.0, 'mode': 5,
                 'side_index': 1}]

    def test_reopened_input_accepts_positions_from_zero_again(self):
        decoder = self._decoder()
        late = 2_000_000
        decision, = decoder.observe_packets(self._packet(late), now=1.0)
        self.assertTrue(decoder.claim(decision))
        # A reopened stream counts capture samples from zero: without a
        # reset every packet reads as already seen and nothing decodes.
        self.assertEqual(decoder.observe_packets(self._packet(5000), now=2.0), ())
        decoder.reset_capture_timeline()
        # Heard again from zero. A reopened input starts from the base
        # profile, so the profile is confirmed again by the usual streak.
        span = 3920
        for packet in range(decoder.REQUIRED_STREAK):
            decision, = decoder.observe_packets(
                self._packet(5000+packet*span), now=3.0+packet)
        self.assertTrue(decision['confirmed'])
        self.assertTrue(decoder.claim(decision))
        self.assertEqual((decoder.active_mode, decoder.active_side), (5, 1))


if __name__ == '__main__':
    unittest.main()
