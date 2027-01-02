#!/usr/bin/env python3
"""The live modem: sends pictures and sound over ordinary stereo audio, and
receives them. The picture (V8, docs/V8.md) travels on one channel and the
sound on the other; every packet is one complete picture.

The packets have a fixed 48 kHz geometry; the sender follows the output's own
clock, normally an audio loopback device such as BlackHole 2ch. Its local-app
source launches ``main.py --mode local`` and receives that process's composited
source images over a private loopback connection, before fullscreen display
scaling.

Examples::

    .venv/bin/python tools/modem_live.py send --source local --device 'BlackHole 2ch'
    .venv/bin/python tools/modem_live.py send --source camera --device 'BlackHole 2ch'
    .venv/bin/python tools/modem_live.py send --source screen --device 'BlackHole 2ch'
    .venv/bin/python tools/modem_live.py send --source video \\
        --video-source clip.mp4 --device 'BlackHole 2ch'
    .venv/bin/python tools/modem_live.py send --source video \\
        --video-source 'rtsp://camera.example/live' --device 'BlackHole 2ch'
    .venv/bin/python tools/modem_live.py receive --device 'BlackHole 2ch'
    .venv/bin/python tools/modem_live.py gui
"""
import argparse
from collections import deque
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from animation_modem import v8                                            # noqa: E402
from animation_modem import wire as P                                     # noqa: E402
from animation_modem.imaging import values_image                          # noqa: E402
from animation_modem.live_input import (DirectionStreak, LiveInput,       # noqa: E402
                                        select_packet_hit, windowed_rate)
from tools.modem_display import LatestFrame                               # noqa: E402


FPS = P.PULSE_FPS
CAMERA_CAPTURE_FPS = 15
# At 96 kHz and 1024-frame input blocks, 32 slots absorb about 341 ms of
# decoder scheduling stalls.
INPUT_AUDIO_QUEUE_BLOCKS = 32
DEVICE_RECOVERY_POLL_SECONDS = 1/P.PULSE_FPS
# The display stays independent of the modem decoder and can consume the latest
# frame without building a backlog.
FRAME_BUFFER = LatestFrame()
# Read-only bridge for an external configuration UI. The receiver does not
# depend on a GUI; an attached UI may poll the diagnostic callback.
RECEIVER_GUI_STATUS = {}


class SenderDeviceLost(RuntimeError):
    """The selected transmitter output stopped or changed its sample rate."""


def _wait_for_stable_send_device(sd, preferred, identity, stop):
    from tools.modem_device_recovery import (
        DEVICE_RATE_FRAME_INTERVAL, DeviceRateDebouncer,
        query_device_snapshot)

    stable = DeviceRateDebouncer()
    while not stop.is_set():
        try:
            snapshot = query_device_snapshot(
                sd, preferred, identity, 'output')
        except Exception:
            stable.reset()
        else:
            index, _info, observed_identity, rate = snapshot
            if stable.observe(observed_identity, rate):
                return index, rate
        stop.wait(DEVICE_RATE_FRAME_INTERVAL)
    return None


def _sender_queue_batches(startup_seconds, output_rate, packet_samples):
    if startup_seconds <= 0 or output_rate <= 0 or packet_samples <= 0:
        raise ValueError('startup duration and packet timing must be positive')
    return max(1, int(math.ceil(startup_seconds*output_rate/packet_samples)))


class LiveToneControls:
    """Thread-safe brightness/gamma values updated by the sender GUI pipe."""

    def __init__(self, brightness, gamma):
        self._values = {'brightness': float(brightness), 'gamma': float(gamma)}
        self._lock = threading.Lock()

    def update(self, line):
        try:
            update = json.loads(line)
        except (TypeError, ValueError):
            return False
        if not isinstance(update, dict):
            return False
        accepted = {}
        for key in ('brightness', 'gamma'):
            if key not in update:
                continue
            try:
                value = float(update[key])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0:
                accepted[key] = value
        if not accepted:
            return False
        with self._lock:
            self._values.update(accepted)
        return True

    def snapshot(self):
        with self._lock:
            return dict(self._values)


class LiveTransportControls:
    """Pause/play/seek/restart of a file source, from the sender GUI pipe.

    The same newline-delimited JSON channel as the tone controls carries
    {"transport": "pause" | "play" | "restart"} and
    {"transport": "seek", "position": seconds}. Commands apply to the attached
    tools.modem_capture.FilePlayback; with none attached (camera, screen, test or
    stream sources) they are ignored.
    """

    COMMANDS = ('pause', 'play', 'restart', 'seek')

    def __init__(self):
        self._playback = None
        self._lock = threading.Lock()

    def attach(self, playback):
        with self._lock:
            self._playback = playback

    def status(self):
        with self._lock:
            playback = self._playback
        return None if playback is None else playback.status()

    def update(self, line):
        try:
            update = json.loads(line)
        except (TypeError, ValueError):
            return False
        command = update.get('transport') if isinstance(update, dict) else None
        if command not in self.COMMANDS:
            return False
        with self._lock:
            playback = self._playback
        if playback is None:
            return False
        if command == 'seek':
            try:
                position = float(update.get('position'))
            except (TypeError, ValueError):
                return False
            if not np.isfinite(position) or position < 0:
                return False
            playback.seek(position)
        else:
            getattr(playback, command)()
        return True


# A sender run by the sender window stops once, cleanly: the first request
# (the window closing our control input, Ctrl+C, or Ctrl+Break on Windows)
# raises KeyboardInterrupt in the main thread, which closes FFmpeg and the
# audio stream on the way out; later requests are ignored so they cannot cut
# that cleanup short.
_STOP_REQUESTED = threading.Event()


def _stop_signal(_signum=None, _frame=None):
    if _STOP_REQUESTED.is_set():
        return
    _STOP_REQUESTED.set()
    raise KeyboardInterrupt


def _install_gui_stop_handlers():
    import signal
    signal.signal(signal.SIGINT, _stop_signal)
    if hasattr(signal, 'SIGBREAK'):                  # Windows Ctrl+Break
        signal.signal(signal.SIGBREAK, _stop_signal)


def _stop_from_gui():
    """The window closed our control input: stop as Ctrl+C does."""
    import _thread
    _thread.interrupt_main()                          # runs _stop_signal


def _read_live_tone_controls(stream, controls, stop, transport=None,
                             on_eof=None):
    """Consume newline-delimited GUI updates until EOF or shutdown. EOF means
    the window asked us to stop (``on_eof``)."""
    while not stop.is_set():
        line = stream.readline()
        if not line:
            if on_eof is not None and not stop.is_set():
                on_eof()
            return
        controls.update(line)
        if transport is not None:
            transport.update(line)


def _file_playback(args, start, open_reader, reader=None, on_close=None):
    """Transport wrapper for a local video file, or None for other sources."""
    from tools.modem_capture import (FilePlayback, is_file_video_source,
                                  probe_duration, probe_frames)

    if (args.source != 'video' or getattr(args, 'video_live', False) or
            not is_file_video_source(args.video_source)):
        return None
    fps, frames = probe_frames(args.video_source)
    duration = probe_duration(args.video_source)
    reader_fps = getattr(reader, 'fps', None)
    if isinstance(reader_fps, (int, float)) and reader_fps > 0:
        # Shared A/V capture emits a constant-rate picture stream rather than
        # the source file's frame cadence. Transport positions follow it.
        fps = reader_fps
        frames = round(duration*fps) if duration else None
    playback = FilePlayback(open_reader, duration=duration,
                         start=start, reader=reader, on_close=on_close,
                         fps=fps, loop_frames=frames,
                          passes=getattr(args, 'source_passes', 0))
    playback.completed_passes = getattr(args, '_sender_completed_passes', 0)
    playback.ended = bool(playback.passes and
                          playback.completed_passes >= playback.passes)
    return playback


def _device_arg(value):
    """Accept sounddevice names or numeric device indexes."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _audio_volume_arg(value):
    try:
        volume = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            'audio volume must be a number from 0 to 1') from exc
    if not np.isfinite(volume) or not 0.0 <= volume <= 1.0:
        raise argparse.ArgumentTypeError(
            'audio volume must be between 0 and 1')
    return volume


def _resolve_send_source(args, interactive=None, input_fn=None):
    """Resolve optional interactive source and video-file/stream prompts."""
    if interactive is None:
        interactive = sys.stdin.isatty()
    if input_fn is None:
        input_fn = input

    def ask(prompt):
        try:
            return input_fn(prompt)
        except EOFError as exc:
            raise ValueError(
                'interactive source selection ended before a choice') from exc

    if args.source is None and args.video_source:
        args.source = 'video'
    if args.source is None:
        if not interactive:
            raise ValueError(
                'specify --source, or run interactively to choose one')
        print('Capture source: local, camera, screen, video, test, or '
              'mouse-follow')
        while True:
            selected = ask('Source: ').strip().lower()
            if selected in ('local', 'camera', 'screen', 'video', 'test',
                            'mouse-follow'):
                args.source = selected
                break
            print('Choose local, camera, screen, video, test, or mouse-follow.')

    if args.source == 'video':
        if not args.video_source:
            if not interactive:
                raise ValueError(
                    'video source missing; pass --video-source PATH_OR_URL')
            args.video_source = ask(
                'Video file path or live stream URL: ').strip()
        args.video_source = args.video_source.strip()
        if (len(args.video_source) >= 2 and
                args.video_source[0] == args.video_source[-1] and
                args.video_source[0] in ('"', "'")):
            args.video_source = args.video_source[1:-1]
        if not args.video_source:
            raise ValueError('video file path or stream URL cannot be empty')
    elif args.video_source:
        raise ValueError('--video-source can only be used with --source video')
    return args


def _capture(args, start=0.0):
    """The chosen source, handing over pictures at their own size: V8 shrinks
    them itself."""
    from tools.modem_capture import (LocalModeSource, camera_source,
                                  mouse_follow_source, screen_capture_source,
                                  screen_source, test_source, video_source,
                                  Throttled, _region)

    region = _region(args.region)
    if args.source == 'local':
        return LocalModeSource(getattr(args, 'capture_fps', None) or FPS)
    if args.source == 'test':
        return test_source()
    if args.source == 'video':
        return video_source(args.video_source, width=args.capture_width,
                            **({'loop': False} if getattr(args, 'source_passes', 0) else {}),
                            live=True if args.video_live else None,
                            preserve_size=True,
                            **({'start': start} if start else {}))
    if args.source == 'mouse-follow':
        return mouse_follow_source(initial_width=args.capture_width)
    if args.source == 'camera':
        # A Mac camera only opens at the exact rate of one of its modes:
        # camera_source asks for its modes and takes a fitting one.
        return camera_source(args.camera, args.capture_fps,
                             width=args.capture_width, spec=args.ffmpeg_input,
                             preserve_size=True, negotiate=True)
    if args.screen_backend == 'mss':
        return screen_source(region)
    capture_fps = args.capture_fps
    # AVFoundation screen capture commonly exposes only the display's native
    # refresh rate (for example 60 fps), not the modem wire rate.
    if capture_fps is None and sys.platform == 'darwin':
        capture_fps = 60
    return screen_capture_source(capture_fps or FPS, region, args.display,
                                 args.capture_width, args.ffmpeg_input,
                                 preserve_size=True)


def _local_stamp(info):
    """(source index, LoopInfo, direction) for a frame from local mode, from
    the image it shows and local mode's clock (local_frame_bridge)."""
    frames = max(1, int(info['frames']))
    pingpong = bool(info['pingpong'])
    if info['clocked']:
        loop = P.LoopInfo.from_epoch(frames, int(info['launch_ns']), pingpong)
        direction = P.loop_direction(P.loop_ticks(int(info['shown_ns'])), loop)
    else:
        loop = P.LoopInfo(frames, P.LOOP_NO_CLOCK, pingpong)
        direction = 1
    return int(info['index']) % (P.MAX_SOURCE_INDEX+1), loop, direction


class _SenderIndex:
    """The index each packet carries when sending outside the app: the count
    of frames encoded, rolling over at the metadata's 15-bit field, sent with
    that roll-over as a one-way loop (no clock), so the receiver knows the
    count's range and where it wraps."""

    FIELD = P.MAX_SOURCE_INDEX+1          # 32767 index values: 0..32766
    LOOP = P.LoopInfo(FIELD, P.LOOP_NO_CLOCK, pingpong=False)

    def stamp(self, counter):
        """(source index, LoopInfo, direction) for packet ``counter`` (1-based)."""
        return (int(counter)-1) % self.FIELD, self.LOOP, 1


def _wire_index(counter):
    """Live source index for packet ``counter`` (1-based), wrapping at the
    metadata's 15-bit field instead of failing after about 44 minutes."""
    return (int(counter)-1) % (P.MAX_SOURCE_INDEX+1)


def _fit_to_aspect(frame, aspect_code):
    """Pillar- or letterbox ``frame`` into aspect ``aspect_code``.

    The result keeps the frame's pixel size (and capture metadata) but now
    stands for the target ratio: the picture keeps its own ratio inside a
    black frame. Used when the sender is set to one shape, and to send a
    picture in the nearest shape that has a code.
    """
    source_size = getattr(frame, 'source_size', None)
    rgb = frame.rgb if source_size is not None else frame
    image = (rgb.convert('RGB') if isinstance(rgb, Image.Image) else
             Image.fromarray(np.ascontiguousarray(np.asarray(rgb, np.uint8)),
                             'RGB'))
    width, height = image.size
    ratio = (source_size[0]/source_size[1] if source_size else width/height)
    target = float(P.ASPECT_RATIOS[int(aspect_code) & 7])
    box = (max(1, round(width*min(1.0, ratio/target))),
           max(1, round(height*min(1.0, target/ratio))))
    fitted = Image.new('RGB', (width, height))
    if box != (width, height):
        image = image.resize(box, Image.Resampling.BOX)
    fitted.paste(image, ((width-box[0])//2, (height-box[1])//2))
    out = fitted if isinstance(rgb, Image.Image) else np.asarray(fitted)
    if source_size is None:
        return out
    from dataclasses import replace
    return replace(frame, rgb=out)


def _frame_size(frame):
    """(width, height) the aspect code is named from, for any frame type."""
    size = getattr(frame, 'source_size', None)
    if size is not None:
        return size
    frame = getattr(frame, 'rgb', frame)
    return frame.size if isinstance(frame, Image.Image) else np.shape(frame)[1::-1]


def _validate_tone_controls(brightness, gamma):
    """Reject tone controls that could turn a frame into invalid/black data."""
    if not np.isfinite(brightness) or brightness <= 0:
        raise ValueError('--brightness must be finite and positive')
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('--gamma must be finite and positive')


def _mix_mono_video_audio(modem, frames, source, delay, video_side,
                          sample_rate, gain=1.0):
    """Put delayed source audio opposite the mono video carrier."""
    output = np.array(modem, dtype=np.float32, copy=True, order='C')
    if output.ndim != 2 or output.shape[1] != 2:
        raise ValueError('mono video plus source audio requires stereo output')
    frames = max(1, int(frames))
    audio_side = 1-int(video_side)
    base, extra = divmod(len(output), frames)
    offset = 0
    for frame in range(frames):
        count = base + (frame < extra)
        if count <= 0:
            continue
        samples = (source.read(count) if source is not None else
                   np.zeros(count, dtype=np.float32))
        samples = np.clip(np.asarray(samples, dtype=np.float32)*float(gain),
                          -1.0, 1.0)
        output[offset:offset+count, audio_side] = delay.apply(
            samples, count, sample_rate)
        offset += count
    return output


def _resolve_named_send_device(sd, args):
    """Make a numeric ``--device`` name the device ``--device-name`` says.

    A device index is only valid inside one PortAudio device list.  The
    sender GUI reads its list in another process, possibly before a device
    was plugged in or removed, so the index it passes can name a different
    device here.  With the name given, the index is checked against it and
    corrected; a device that is gone or ambiguous is an error, never a
    silent substitute.
    """
    from tools.modem_device_recovery import resolve_device_index

    expected_name = getattr(args, 'device_name', None)
    if not expected_name or not isinstance(args.device, int):
        return
    expected = {'name': str(expected_name),
                'hostapi': str(getattr(args, 'device_hostapi', None) or '')}
    try:
        resolved = resolve_device_index(sd, args.device, expected, 'output')
    except ValueError as exc:
        raise RuntimeError(f'Audio output device: {exc}') from exc
    if resolved != args.device:
        print(json.dumps({
            'status': 'sender_device_index_corrected',
            'device': expected['name'], 'requested_index': args.device,
            'index': resolved}), flush=True)
        args.device = resolved


def run_send(args):
    from tools.modem_runtime import blas_budget
    with blas_budget():
        return _run_send(args)


def _run_send(args):
    from tools.modem_file import validate_run_options
    validate_run_options(args)
    if getattr(args, 'write', None):
        from tools.modem_file import export_wav
        try:
            count = export_wav(args)
        except KeyboardInterrupt:
            if not args.no_log or getattr(args, 'gui_control', False):
                print(json.dumps({'status': 'wav_export_stopped',
                                  'path': str(args.write)}), flush=True)
            return
        if not args.no_log or getattr(args, 'gui_control', False):
            print(json.dumps({'status': 'wav_exported', 'packets': count,
                              'path': str(args.write)}), flush=True)
        return count
    if args.device is None:
        raise ValueError('Live sending requires --device (or use --write)')
    import sounddevice as sd
    from tools.modem_device_recovery import device_identity

    if getattr(args, 'gui_control', False):
        _install_gui_stop_handlers()

    _resolve_named_send_device(sd, args)
    try:
        identity = device_identity(sd, args.device, 'output')
        if not identity.get('name'):
            identity = None
    except Exception:
        identity = None
    args._sender_device_identity = identity
    args._sender_started_at = None
    args._sender_counter = 1
    args._sender_total = 0
    args._sender_transport = None
    args._sender_video_position = None
    args._sender_completed_passes = 0
    args._record_started = False
    stop = threading.Event()
    try:
        while not stop.is_set():
            try:
                _run_send_session(args)
                return
            except SenderDeviceLost as exc:
                if identity is None:
                    raise RuntimeError(
                        f'Transmitter device was lost and its identity cannot '
                        f'be resolved for recovery: {exc}') from exc
                print(json.dumps({
                    'status': 'sender_device_lost',
                    'device': identity.get('name'),
                    'message': str(exc),
                }), flush=True)
                recovered = _wait_for_stable_send_device(
                    sd, args.device, identity, stop)
                if recovered is None:
                    return
                args.device, recovered_rate = recovered
                print(json.dumps({
                    'status': 'sender_device_reconnected',
                    'device': identity.get('name'),
                    'sample_rate': recovered_rate,
                }), flush=True)
    except KeyboardInterrupt:
        stop.set()
        if not args.no_log:
            print('Sending stopped after interruption', flush=True)
    finally:
        stop.set()


def build_send_encoder(args):
    """The picture encoder and its packets, from send arguments
    (tools/v8_sender.py). The live sender, WAV export and ``main.py --mode
    modem`` all send what this builds."""
    from tools.v8_sender import build
    return build(args)


def _run_send_session(args):
    import sounddevice as sd
    from tools.modem_capture import Throttled
    from tools.modem_device_recovery import (
        DEVICE_RATE_FRAME_INTERVAL, DeviceRateDebouncer,
        query_device_snapshot)

    encoder = build_send_encoder(args)
    wire = encoder.wire
    source_audio_mode = encoder.source_audio_mode
    tone_controls = encoder.tone_controls
    # One transport for the whole send: a control reader left over from a
    # session before a device reconnect still reaches the current playback.
    transport = getattr(args, '_sender_transport', None)
    if transport is None:
        transport = args._sender_transport = LiveTransportControls()
    control_stop = threading.Event()
    if getattr(args, 'gui_control', False):
        threading.Thread(
            target=_read_live_tone_controls,
            args=(sys.stdin, tone_controls, control_stop, transport,
                  _stop_from_gui),
            name='modem-live-controls', daemon=True).start()
    # A file resumes where the GUI last left it, or where this send was when
    # its output device was lost.
    video_start = getattr(args, '_sender_video_position', None)
    if video_start is None:
        video_start = getattr(args, 'video_start', 0.0) or 0.0
    if not np.isfinite(video_start) or video_start < 0:
        raise ValueError('--video-start must be finite and non-negative')
    if video_start:
        from tools.modem_capture import is_file_video_source
        if (args.source != 'video' or getattr(args, 'video_live', False) or
                not is_file_video_source(args.video_source)):
            video_start = 0.0            # a position only means a file
    playback_reported = [None, 0.0]

    def report_playback():
        status = transport.status()
        if status is None:
            return
        args._sender_video_position = status['position']
        args._sender_completed_passes = status['passes']
        if not getattr(args, 'gui_control', False):
            return
        now = time.monotonic()
        if (not status.get('ended') and status['paused'] == playback_reported[0] and
                now-playback_reported[1] < .25):
            return
        playback_reported[:] = [status['paused'], now]
        print(json.dumps({
            'status': 'playback',
            'position': round(status['position'], 3),
            'duration': status['duration'],
            'paused': status['paused'],
            'passes': status['passes'], 'ended': status['ended'],
        }), flush=True)
    requested_rate = getattr(args, 'rate', None)
    output_rate = None
    capture_hz = args.capture_fps or (CAMERA_CAPTURE_FPS
                                      if args.source == 'camera' else
                                      (60 if args.screen_backend == 'ffmpeg' and
                                       sys.platform == 'darwin' else FPS))
    wire_fps = encoder.fps*args.speed
    if not args.capture_fps:
        capture_hz = max(capture_hz, encoder.fps)
    raw_grab = None
    playback = None
    grab = None
    source_audio = None
    audio_delay = None
    batches = None
    stop = threading.Event()
    device_monitor_stop = threading.Event()
    device_monitor_thread = None
    device_lost = threading.Event()
    device_lost_reason = ['selected output device stopped']
    producer_done = threading.Event()
    prebuffer_ready = threading.Event()
    buffered_audio_seconds = 0.0
    sentinel = object()
    producer_errors = []
    image_preview_port = getattr(args, 'image_preview_port', None)
    if (image_preview_port is not None and
            not 1 <= int(image_preview_port) <= 65535):
        raise ValueError('--image-preview-port must be between 1 and 65535')
    preview_worker = None
    batch_size = max(1, args.batch_frames)
    total = getattr(args, '_sender_total', 0)
    started = getattr(args, '_sender_started_at', None)
    if started is None:
        started = time.monotonic()

    def record_sound(audio, frames):
        """Like a VCR: put the sound beside the picture as the packet is made.

        The sound is read now, right after the picture was taken and encoded,
        so picture and sound of a packet come from the same moment; nothing
        is added at output time, where a queue could split them.
        """
        return _mix_mono_video_audio(
            audio, frames, source_audio, audio_delay,
            wire.carrier_index, output_rate, encoder.audio_gain)

    # What the receiver makes of a packet, for the preview.
    sent_picture = encoder.sent_picture

    def encode_batch(frames, aspects, counter, stamps=None):
        # The clocked index when stamped, else the packet count.
        indexes = ([_wire_index(counter+i) for i in range(len(frames))]
                   if stamps is None else [index for index, _, _ in stamps])
        audio = encoder.wire_audio(
            frames, aspects, counter, indexes,
            {} if stamps is None else
            {index: (loop, way) for index, loop, way in stamps})
        from tools.modem_load import LOAD
        LOAD.count('packets', len(frames))
        info = getattr(getattr(encoder, 'sender', None), 'info', None)
        if info:
            LOAD.took('encode', info['ms']/1000)
        output = encoder.pulse_stream(audio, args.speed, output_rate)
        stats = {'frames_encoded': len(frames)}
        if args.log and not args.no_log:
            for name, sound in (('encoded', audio), ('emitted', output)):
                stats[f'{name}_peak'] = float(np.max(np.abs(sound)))
                stats[f'{name}_rms'] = float(np.sqrt(np.mean(sound*sound)))
            stats.update(wire_profile=wire.wire_profile, mono_video_side=wire.side)
        return output, stats

    def produce():
        nonlocal total, buffered_audio_seconds, started
        from tools.modem_load import LOAD
        if getattr(args, '_sender_started_at', None) is None:
            started = time.monotonic()
            args._sender_started_at = started
        frames = []
        aspects = []
        preview_images = []
        counter = getattr(args, '_sender_counter', 1)
        first_audio_video_frame = (
            getattr(grab, 'first_frame', None) if source_audio is not None
            else None)
        next_capture = time.monotonic()
        failure = None
        # The frames-encoded count, rolling over, with its loop length (see
        # _SenderIndex).
        keeper = _SenderIndex()
        stamps = []
        from tools.modem_frame_cache import PreparedFrameCache, preparation_settings
        prepared = PreparedFrameCache()
        try:
            while not stop.is_set() and (not getattr(args, 'frames', 0) or
                                         total+len(frames) < args.frames) and (args.seconds <= 0 or
                                         time.monotonic()-started < args.seconds):
                delay = next_capture-time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                frame = first_audio_video_frame
                first_audio_video_frame = None
                capture_token = None
                if frame is None:
                    snapshot = getattr(grab, 'snapshot', None)
                    if snapshot is None:
                        frame = grab()
                    else:
                        frame, capture_token = snapshot()
                        capture_token = ('capture', capture_token)
                if frame is None and getattr(grab, 'ended', False):
                    report_playback()
                    break
                # A file soundtrack is the clock: take the picture for the
                # sound this packet will carry, chosen now, not on arrival.
                timed = getattr(source_audio, 'picture', None)
                timed = timed() if timed is not None else None
                if timed is not None:
                    frame = timed
                    # Shared A/V pictures are newly decoded arrays retained
                    # in its picture queue; preparation also holds this object.
                    capture_token = ('soundtrack', id(frame))
                report_playback()
                LOAD.mark('pictures')
                current_tones = tone_controls.snapshot()
                source_preview = (getattr(frame, 'rgb', frame)
                                   if image_preview_port is not None else None)
                if source_preview is not None:
                    from tools.modem_file import transform_frame
                    source_preview = transform_frame(
                        source_preview, getattr(args, 'rotation', 0),
                        getattr(args, 'mirror', False))
                settings_key = preparation_settings(
                    current_tones['brightness'], current_tones['gamma'],
                    getattr(args, 'rotation', 0), getattr(args, 'mirror', False),
                    image_preview_port is not None)
                processed = prepared.prepare(
                    frame, capture_token, settings_key,
                    lambda: encoder.frame_values(
                        frame, current_tones['brightness'], current_tones['gamma'],
                        preview=image_preview_port is not None))
                if image_preview_port is not None:
                    value, aspect, resized_preview = processed
                    preview_images.append((source_preview, resized_preview))
                else:
                    value, aspect = processed
                frames.append(value); aspects.append(aspect)
                # Local mode says which image this is and gives its clock:
                # the packet then carries the real index and loop, as
                # main.py --mode modem's do.
                local_info = getattr(raw_grab, 'info', None)
                if local_info is not None:
                    stamps.append(_local_stamp(local_info))
                else:
                    stamps.append(keeper.stamp(counter+len(frames)-1))
                # A compressed packet still needs a new source frame at the
                # faster wire cadence; otherwise the audio stream has gaps.
                next_capture += 1/wire_fps
                if len(frames) < batch_size:
                    continue
                audio, stats = encode_batch(frames, aspects, counter,
                                            stamps=(stamps if len(stamps) == len(frames)
                                                    else None))
                stamps = []
                preview_frames = (
                    tuple((counter+index, aspects[index],
                           (*images, sent_picture(counter+index)))
                          for index, images in enumerate(preview_images))
                    if image_preview_port is not None else ())
                batches.put((counter, record_sound(audio, len(frames)),
                             stats, preview_frames))
                buffered_audio_seconds += len(audio)/output_rate
                if buffered_audio_seconds >= startup_buffer_seconds:
                    prebuffer_ready.set()
                total += len(frames)
                counter += len(frames)
                frames = []
                aspects = []
                preview_images = []
        except Exception as exc:
            failure = exc

        if failure is None and frames and not stop.is_set():
            try:
                audio, stats = encode_batch(frames, aspects, counter,
                                            stamps=(stamps if len(stamps) == len(frames)
                                                    else None))
                preview_frames = (
                    tuple((counter+index, aspects[index],
                           (*images, sent_picture(counter+index)))
                          for index, images in enumerate(preview_images))
                    if image_preview_port is not None else ())
                batches.put((counter, record_sound(audio, len(frames)),
                             stats, preview_frames))
                buffered_audio_seconds += len(audio)/output_rate
                if buffered_audio_seconds >= startup_buffer_seconds:
                    prebuffer_ready.set()
                total += len(frames)
            except Exception as exc:
                failure = exc

        close = getattr(grab, 'close', None)
        try:
            if close is not None:
                close()
        except Exception as exc:
            if failure is None:
                failure = exc
        if failure is not None:
            producer_errors.append(failure)
        producer_done.set()
        batches.put(sentinel)

    worker = threading.Thread(target=produce, daemon=True)
    worker_started = False
    recording = None
    try:
        stream_args = {
            'channels': max(getattr(args, 'channels', (0, 1)))+1,
            'dtype': 'float32',
            'device': args.device,
            'blocksize': 0,
        }
        if requested_rate is not None:
            stream_args['samplerate'] = requested_rate
        with sd.OutputStream(**stream_args) as stream:
            # With no --rate, sounddevice opens the DAC at its native clock.
            # The producer must wait until that clock is known so its packet
            # resampling preserves 1x playback speed on any supported device.
            output_rate = float(stream.samplerate)
            if getattr(args, 'record', None):
                from tools.modem_wav_io import WavWriter
                recording = WavWriter(args.record, output_rate, 2,
                                      append=getattr(args, '_record_started', False))
                args._record_started = True
            if (not np.isfinite(args.speed) or
                    not P.MIN_PLAYBACK_SPEED <= args.speed <= P.MAX_PLAYBACK_SPEED):
                raise ValueError(
                    f'--speed must be between {P.MIN_PLAYBACK_SPEED:g} and '
                    f'{P.MAX_PLAYBACK_SPEED:g} (higher speeds may lose high-frequency detail)')
            first_packet_samples = len(encoder.pulse_stream(
                np.zeros(encoder.frame, dtype=np.float32), args.speed,
                output_rate))
            # Keep exactly one emitted packet as startup/queue headroom at the
            # actual DAC rate and speed. Packet duration shrinks at fast speed.
            startup_buffer_seconds = first_packet_samples/output_rate
            queue_batches = _sender_queue_batches(
                startup_buffer_seconds, output_rate, first_packet_samples)
            batches = queue.Queue(maxsize=queue_batches)
            if image_preview_port is not None:
                try:
                    from tools.modem_image_preview import ImagePreviewWorker
                    preview_worker = ImagePreviewWorker(image_preview_port)
                    preview_worker.start()
                except Exception as exc:
                    preview_worker = None
                    print(json.dumps({
                        'status': 'image_preview_unavailable',
                        'message': str(exc),
                    }), flush=True)

            if getattr(args, '_sender_device_identity', None) is not None:
                def monitor_output_device():
                    rate_stability = DeviceRateDebouncer()
                    while not device_monitor_stop.wait(
                            DEVICE_RATE_FRAME_INTERVAL):
                        try:
                            if not getattr(stream, 'active', True):
                                device_lost_reason[0] = (
                                    'PortAudio output stream stopped')
                                device_lost.set()
                                return
                            snapshot = query_device_snapshot(
                                sd, args.device, args._sender_device_identity,
                                'output')
                        except Exception as exc:
                            device_lost_reason[0] = str(exc)
                            device_lost.set()
                            return
                        resolved_index, _info, observed_identity, rate = snapshot
                        if (isinstance(args.device, int) and
                                resolved_index != args.device):
                            device_lost_reason[0] = (
                                'PortAudio device index changed')
                            device_lost.set()
                            return
                        if (requested_rate is None and
                                abs(rate-output_rate) > .5):
                            if rate_stability.observe(observed_identity, rate):
                                device_lost_reason[0] = (
                                    f'output sample rate changed from '
                                    f'{output_rate:g}Hz to {rate:g}Hz')
                                device_lost.set()
                                return
                        else:
                            rate_stability.reset()

                device_monitor_thread = threading.Thread(
                    target=monitor_output_device, daemon=True,
                    name='modem-send-output-monitor')
                device_monitor_thread.start()
            # Compile the per-frame image and pulse encoder path before the
            # first real packet. Numba's first-call work must not become a gap
            # in the recorded modem waveform.
            encoder.warmup()
            # Start picture and soundtrack capture only after the output clock
            # is known, and close together so file/stream timelines begin near
            # the same source time.
            if (source_audio_mode == 'source' and
                    args.source == 'video' and hasattr(os, 'mkfifo')):
                from tools.modem_source_audio import SharedVideoAudioSource
                capture = SharedVideoAudioSource(
                    args.video_source, output_rate, width=args.capture_width,
                    live=True if args.video_live else None,
                    target_samples=first_packet_samples,
                    preserve_size=True,
                    loop=not bool(getattr(args, 'source_passes', 0)),
                    **({'start': video_start} if video_start else {}))
                raw_grab = capture.video_grab
                source_audio = capture if capture.has_audio else None
                # Picture and soundtrack stop and reopen as one process.
                playback = _file_playback(
                    args, video_start, lambda start: capture.reopen(start),
                    reader=getattr(capture, 'playback_reader',
                                   lambda: raw_grab)(),
                    on_close=capture.close)
            else:
                def open_file_reader(start):
                    reader = _capture(args, start)
                    if separate_audio[0] is None:
                        return reader
                    # No shared process here: stop and restart the separate
                    # soundtrack reader with the picture.
                    close_video = reader.close

                    def close_both():
                        separate_audio[0].halt()
                        close_video()

                    reader.close = close_both
                    separate_audio[0].restart(start)
                    return reader

                separate_audio = [None]
                raw_grab = (_capture(args, video_start) if video_start
                            else _capture(args))
                playback = _file_playback(
                    args, video_start, open_file_reader, reader=raw_grab)
            if (source_audio_mode == 'source' and
                    args.source == 'video' and not hasattr(os, 'mkfifo')):
                from tools.modem_source_audio import FFmpegSourceAudio
                source_audio = FFmpegSourceAudio(
                    args.video_source, output_rate,
                    live=True if args.video_live else None,
                    target_samples=first_packet_samples,
                    loop=not bool(getattr(args, 'source_passes', 0)),
                    **({'start': video_start} if video_start else {}))
                if playback is not None:
                    separate_audio[0] = source_audio
                    close_first_video = raw_grab.close

                    def close_first_reader():
                        source_audio.halt()
                        close_first_video()

                    raw_grab.close = close_first_reader
            if playback is not None:
                raw_grab = playback
                transport.attach(playback)
            elif source_audio_mode == 'device':
                from tools.modem_source_audio import DeviceSourceAudio

                def source_audio_status(error):
                    print(json.dumps({
                        'status': ('sender_source_audio_lost' if error else
                                   'sender_source_audio_restored'),
                        'device': str(args.source_audio_device),
                        'message': error,
                    }), flush=True)

                try:
                    source_audio = DeviceSourceAudio(
                        args.source_audio_device, output_rate,
                        input_side=getattr(
                            args, 'source_audio_input_side', 'mix'),
                        target_samples=first_packet_samples,
                        status_callback=source_audio_status)
                except Exception as exc:
                    source_audio = None
                    source_audio_status(str(exc))
            from tools.modem_source_audio import PacketAudioDelay
            audio_delay = PacketAudioDelay(encoder.extra_audio_delay_ms)
            # Drain paced FFmpeg capture continuously and expose the newest
            # frame; reading once per encoded frame creates stale-video lag.
            grab = Throttled(raw_grab, capture_hz)
            if hasattr(grab, 'retune'):
                grab.retune(wire_fps)
            if source_audio is not None:
                # Preserve the soundtrack beginning by waiting for up to one
                # packet of samples. No-track sources end immediately; startup
                # underflow remains zero-filled rather than discarding audio.
                source_audio.wait_for_samples(
                    first_packet_samples,
                    first_packet_samples/output_rate+.2)
            worker.start()
            worker_started = True
            if args.log or getattr(args, 'gui_control', False):
                from tools.modem_load import LOAD

                def describe(counts, seconds):
                    return [f'{counts["packets"]} pictures '
                            f'({counts["packets"]/seconds:.1f}/s)',
                            f'{batches.qsize()} packets waiting']

                def write(line):
                    print(json.dumps({'status': 'load', 'line': line})
                          if getattr(args, 'gui_control', False) else line,
                          flush=True)
                LOAD.run('sender', ('pictures', 'preview', 'sound out'),
                         ('encode',), describe, stop, write)
            # Start playback only after a small encoded cushion exists. This
            # absorbs transient frame/encoder stalls; the bounded queue limits
            # latency and memory if capture runs faster than the output clock.
            while (not prebuffer_ready.is_set() and
                   not producer_done.wait(.02)):
                if stop.is_set():
                    break
            if not args.no_log:
                camera_text = (f'camera={args.ffmpeg_input or args.camera} '
                               if args.source == 'camera' else '')
                audio_side = 'right' if wire.side == 'left' else 'left'
                audio_label = source_audio_mode
                if source_audio_mode == 'source' and source_audio is None:
                    audio_label += '/no-track'
                if source_audio_mode == 'device':
                    audio_label += (
                        f'/{getattr(args, "source_audio_input_side", "mix")}')
                print(f'Sending: source={args.source} device={args.device!r} '
                      f'rate={output_rate:g}Hz wire={wire_fps:.3f}fps '
                      f'speed={args.speed:g}x {camera_text}'
                      f'mode={wire.wire_profile} video={wire.side} '
                      f'audio={audio_label}->{audio_side}', flush=True)

            def write_output(audio):
                if device_lost.is_set():
                    raise SenderDeviceLost(device_lost_reason[0])
                try:
                    from animation_modem.audio_common import route
                    output = route(audio, getattr(args, 'channels', (0, 1)))
                    stream.write(np.ascontiguousarray(output, dtype=np.float32))
                except Exception as exc:
                    raise SenderDeviceLost(
                        f'output write failed: {exc}') from exc
                if recording is not None:
                    recording.write(audio)

            from tools.modem_load import LOAD
            while True:
                LOAD.mark('sound out')
                if device_lost.is_set():
                    raise SenderDeviceLost(device_lost_reason[0])
                try:
                    item = batches.get(timeout=DEVICE_RECOVERY_POLL_SECONDS)
                except queue.Empty:
                    continue
                if item is sentinel:
                    break
                counter, audio, stats, preview_frames = item
                frames = max(1, int(stats['frames_encoded']))
                base, extra = divmod(len(audio), frames)
                offset = 0
                for index in range(frames):
                    count = base + (index < extra)
                    # The sound was recorded beside the picture at encode.
                    packet = audio[offset:offset+count]
                    # One packet per blocking write lets paced soundtrack
                    # capture advance while the DAC plays this video frame.
                    write_output(packet)
                    args._sender_counter = counter+index+1
                    args._sender_total = getattr(args, '_sender_total', 0)+1
                    if preview_worker is not None:
                        handoff_ns = time.monotonic_ns()
                        frame_counter, aspect, values = preview_frames[index]
                        source_image, resized_image, sent_image = values
                        preview_worker.submit(
                            frame_counter, aspect, source_image,
                            resized_image, handoff_ns, sent_image)
                    offset += count
                if args.log and not args.no_log:
                    print({
                        'sent_through_frame': (
                            counter+stats['frames_encoded']-1),
                        **{key: value for key, value in stats.items()
                           if key != 'frames_encoded'},
                    }, flush=True)
    except KeyboardInterrupt:
        raise
    finally:
        if recording is not None:
            recording.close()
        device_monitor_stop.set()
        if device_monitor_thread is not None:
            device_monitor_thread.join(timeout=1)
        control_stop.set()
        transport.attach(None)
        stop.set()
        if worker_started:
            deadline = time.monotonic()+2
            while worker.is_alive() and time.monotonic() < deadline:
                try:
                    batches.get_nowait()
                except queue.Empty:
                    pass
                worker.join(timeout=.02)
        else:
            close = getattr(grab, 'close', None)
            if close is None:
                close = getattr(raw_grab, 'close', None)
            if close is not None:
                close()
        if preview_worker is not None:
            preview_worker.close()
        if source_audio is not None:
            source_audio.close()
            if args.log and not args.no_log:
                buffer = getattr(source_audio, 'buffer', None)
                clock = getattr(source_audio, 'clock_match', None)
                print({
                    'source_audio_dropped_samples': getattr(buffer, 'dropped', 0),
                    'source_audio_max_clock_correction_ppm': round(
                        getattr(clock, 'max_correction', 0.0)*1_000_000, 1),
                }, flush=True)
    if producer_errors:
        failure = producer_errors[0]
        raise RuntimeError(f'Sending pictures failed: {failure}') from failure
    if args.log and not args.no_log:
        print(f'Sending stopped after {total} frames', flush=True)


# Capture at the device's own rate, like the sender's PacketOutput: forcing
# 48 kHz made PortAudio resample behind our back, and on a 96 kHz device a 2x
# wire (carriers up to 25.5 kHz) lost its top carriers to that converter.  The
# decoder uses the actual capture rate to normalize the frame scale measured
# from each preamble. The raw sample scale is capture rate/(48 kHz x speed),
# so a higher-rate capture provides more timing samples without changing the
# accepted playback-speed range. Above 96 kHz capture is capped at 96 kHz.
MAX_CAPTURE_RATE = 96_000


def capture_rate_for(device_info):
    rate = float(device_info.get('default_samplerate') or P.RATE)
    return min(rate, MAX_CAPTURE_RATE)


def _picture_packet(hits, length, start, scale, direction,
                    frame=P.PULSE_FRAME):
    """(start, scale) of the packet a forward decode reads: the last one that
    is whole. The newest header may belong to one that is still arriving."""
    if direction > 0:
        for hit in reversed(hits):
            if hit[3] > 0 and hit[0]+frame*hit[1] <= length+1.0:
                return hit[0], hit[1]
    return start, scale


class _ChannelProbe:
    """Finds the complete packets on one input channel."""

    MIN_CONFIDENCE = .45

    def __init__(self, rate, side_index, direction='auto', decode_history=1,
                 decode_batch=1, finder=None):
        self.input = LiveInput(decode_history, decode_batch, rate=rate,
                               direction=direction)
        self.input.finder = finder       # for packets with a damaged header
        self.side_index = int(side_index)
        self.last_position = None
        self.audio = None
        self._v8 = None                 # made when a damaged V8 packet is met
        self._v8_heard = False

    def add(self, block):
        self.input.add(block)

    def reset(self):
        self.input.reset()
        self.last_position = None
        self.audio = None

    def _v8_packet(self, mono, position, scale, direction, mode=None):
        """A V8 packet whose end mark or ID is damaged is known by its details.
        With no ID it is looked at only once V8 was heard on this leg."""
        from tools import v8_receiver
        if mode is None and not self._v8_heard:
            return False
        if self._v8 is None:
            self._v8 = v8_receiver.V8PacketReader()
        return self._v8.is_packet(mono, position, scale, direction,
                                  P.packet_length(mode, self.input.frame))

    def scan(self, now):
        """One observation per distinct complete packet: its place, its size and
        the kind of packet its header names (V8_MODE, another number for an old
        V7 packet, None when the header is damaged)."""
        self.audio = self.input.take(now)
        if self.audio is None:
            return ()
        audio_start = self.input.total-len(self.audio)
        hits = self.input.pulse_hits(self.audio)
        profile_by_position = {
            int(round(position)): mode
            for position, mode in self.input.pulse_profile_hits(self.audio)}
        events = []
        for position, scale, confidence, direction in hits:
            absolute = int(round(audio_start+position))
            if (self.last_position is not None and
                    absolute <= self.last_position):
                continue
            profile = profile_by_position.get(int(round(position)))
            frame = P.packet_length(profile, self.input.frame)
            # A header arrives before the profile chips. Leave it pending until
            # its complete packet region is in the rolling input buffer.
            if position+frame*scale > len(self.audio)+1.0:
                continue
            if confidence < self.MIN_CONFIDENCE:
                self.last_position = absolute
                events.append({'position': absolute, 'scale': scale,
                               'side_index': self.side_index, 'mode': None,
                               'frame': frame})
                continue
            self.last_position = absolute
            # A packet runs from its header to its end: a header with no end
            # where its own scale puts it (no mark, no steady timing tone)
            # is something in the picture data that looked like one.
            mono = np.asarray(self.audio, np.float32)
            if mono.ndim == 2:
                mono = mono.mean(axis=1)
            mode = profile
            if (mode not in v8.MODES.values() and
                    self._v8_packet(mono, position, scale, direction, mode)):
                mode = v8.MODES[frame]  # an echo smeared its ID, or a coder bent it
            elif (P._measure_eof_marker(mono, position, scale,
                                        frame=frame) is None and
                    not self._v8_packet(mono, position, scale, direction, mode)):
                continue
            self._v8_heard |= mode in v8.MODES.values()
            # A whole packet (header to end marker): the audio gate cuts it.
            events.append({'position': absolute, 'scale': scale,
                           'side_index': self.side_index, 'mode': mode,
                           'frame': frame, 'packet': True})
        self.input.decoded()
        return tuple(events)


class _PictureChannel:
    """Which input channel carries the picture, packet by packet, and the reader
    of its packets. Every packet stands alone: each says for itself what it is."""

    def __init__(self, preferred_side='auto'):
        from tools.v8_receiver import V8PacketReader
        self.reader = V8PacketReader()
        self.preferred = {'left': 0, 'right': 1}.get(preferred_side)
        self.side = None               # channel of the last picture packet
        self.input_channels = 2
        self.reset()

    def start(self, input_channels, capture_rate):
        """A new input stream: its positions count from zero again."""
        self.input_channels = int(input_channels)
        self.capture_rate = float(capture_rate)
        self.reset()

    def reset(self):
        self.reader.reset()
        self._seen = self._claimed = None
        self._old = 0                  # packets in a row with an old version's ID

    def input(self, probes):
        """The input whose level the window shows between packets."""
        return probes[self.side if self.side in range(len(probes)) else 0].input

    def observe(self, events):
        """Join what the two channels heard at about the same moment. One
        decision for each packet: is there a picture in it, and where."""
        groups = []
        for event in sorted(events, key=lambda item: item['position']):
            near = next((group for group in reversed(groups) if abs(
                event['position']-group[0]['position']) <= max(
                    32.0, .25*event.get('frame', P.PULSE_FRAME) *
                    min(event['scale'], group[0]['scale']))),
                None)
            if near is None:
                groups.append([event])
            else:
                near.append(event)
        decisions = []
        for group in groups:
            position, scale = int(round(group[0]['position'])), float(group[0]['scale'])
            frame = group[0].get('frame', P.PULSE_FRAME)
            if (self._seen is not None and
                    position <= self._seen+.5*frame*scale):
                continue
            self._seen = position
            modes = [None, None]
            for event in group:
                if event['mode'] is not None:
                    modes[event['side_index']] = int(event['mode'])
            sides = [side for side in (0, 1) if modes[side] in v8.MODES.values()]
            if self.input_channels > 1 and self.preferred is not None:
                sides = [side for side in sides if side == self.preferred]
            if sides:
                self.side = sides[-1]          # right, when both carry it
            # one alone may be a V8 packet too damaged to know
            if any(mode in v8.MODES.values() for mode in modes):
                self._old = 0
            elif any(mode is not None for mode in modes):
                self._old += 1
            decisions.append({
                'position': position, 'scale': scale, 'frame': frame,
                'side_index': sides[-1] if sides else None,
                'confirmed': any(mode is not None for mode in modes),
                'old_wire': self._old > 1,
                'channel_modes': tuple(modes)})
        return decisions

    def claim(self, decision):
        """Whether to read this packet now: it has a picture, and a rolling
        window has not already shown it."""
        if decision['side_index'] is None:
            return False
        position = decision['position']
        if (self._claimed is not None and
                position <= self._claimed+.5*decision.get('frame', P.PULSE_FRAME) *
                decision['scale']):
            return False
        self._claimed = position
        return True


def run_receive(args):
    from tools.modem_runtime import blas_budget
    with blas_budget():
        return _run_receive(args)


def _run_receive(args):
    if getattr(args, 'image_only', False) and getattr(args, 'headless', False):
        raise ValueError('--image-only cannot be combined with --headless')
    pictures = _PictureChannel(getattr(args, 'mono_video_side', 'auto'))
    if getattr(args, 'read', None):
        return _run_receive_session(args, pictures,
                                    user_stop=getattr(args, 'stop_event', None))
    if args.device is None:
        raise ValueError('Receiving requires --device or --read recording.wav')
    import sounddevice as sd
    from tools.modem_device_recovery import device_identity

    user_stop = getattr(args, 'stop_event', None) or threading.Event()
    runtime_options = getattr(args, 'runtime_options', None)
    identity = (runtime_options.snapshot().get('audio_input_identity')
                if runtime_options is not None else None)
    if identity is None:
        identity = device_identity(sd, args.device)
    else:
        from tools.modem_receiver_audio import resolve_device_index
        args.device = resolve_device_index(sd, args.device, identity, 'input')

    while not user_stop.is_set():
        recovery = _run_receive_session(args, pictures, user_stop=user_stop,
                                        input_identity=identity)
        if recovery is None or user_stop.is_set():
            return
        device, rate, reason = recovery
        args.device = device
        print(json.dumps({
            'status': 'receiver_input_reconnected',
            'device': identity.get('name'),
            'sample_rate': rate,
            'after': reason,
        }), flush=True)


def _run_receive_session(args, pictures, user_stop=None, input_identity=None):
    import sounddevice as sd
    from tools.modem_receiver_audio import (AudioPassthrough,
                                         ReceiverChannelRouter,
                                         ReceiverRuntimeOptions,
                                         passthrough_audio_side)
    from tools.v8_receiver import HeaderlessFinder
    from tools.modem_device_recovery import (
        DEVICE_RATE_FRAME_INTERVAL, DeviceRateDebouncer,
        query_device_snapshot)

    from animation_modem.audio_common import input_pair
    file_input = getattr(args, 'read', None)
    if file_input:
        if getattr(args, 'audio_output_device', None) is not None:
            raise ValueError('WAV decoding does not open a soundtrack output device')
        from tools.modem_wav_io import wav_info
        file_rate, file_channels, _ = wav_info(file_input)
        device_info = {'default_samplerate': file_rate,
                       'max_input_channels': file_channels}
    else:
        device_info = sd.query_devices(args.device, 'input')
    selected_channels = input_pair(getattr(args, 'channels', None),
                                   device_info['max_input_channels'])
    from animation_modem.input_kernels import select_and_measure
    # Compile for this stream's channel count before PortAudio can call us.
    select_and_measure(np.zeros((1, max(selected_channels)+1), np.float32),
                       selected_channels)
    RECEIVER_GUI_STATUS.clear()
    from tools.modem_load import LOAD
    # The standalone configuration GUI can cancel setup before the capture
    # stream is opened. The CLI keeps the original self-owned lifecycle.
    stop = threading.Event()
    # Compile the header search before opening audio.
    P.PULSE.warmup_pulse_kernels()
    P.warmup_input_kernels()
    input_channels = len(selected_channels)
    capture_rate = float(file_rate) if file_input else capture_rate_for(device_info)
    pictures.start(input_channels, capture_rate)
    finder = HeaderlessFinder()
    probes = [_ChannelProbe(
        capture_rate, index, getattr(args, 'direction', 'auto'),
        args.decode_history, args.decode_batch, finder)
        for index in range(input_channels)]
    blocks = queue.Queue(maxsize=INPUT_AUDIO_QUEUE_BLOCKS)
    # (probe sample count, capture position, length) of recent decoder blocks:
    # turns a packet's probe position into the capture position the audio
    # gate works in.
    probe_blocks = deque(maxlen=256)

    def capture_position(position):
        for start, capture, length in reversed(probe_blocks):
            if position >= start:
                return capture+(position-start)
        return position if not probe_blocks else probe_blocks[0][1]+(
            position-probe_blocks[0][0])
    input_gap = threading.Event()
    input_ready = threading.Event()
    input_paused = threading.Event()
    input_stream = [None]
    recovery = [None]
    last_input_device_error = [None]
    capture_sample_cursor = [0]
    direction_streak = DirectionStreak()
    # Absolute capture arrival of the last header handed to the picture reader.
    # The sample clock never rewinds, so an input gap needs no reset here.
    decoded_through = None
    lag_ticks = deque(maxlen=32)        # recent picture lags, loop ticks
    decode_times = deque(maxlen=64)     # wall time of every decode cycle
    decode_cpu_times = deque(maxlen=512)  # (completion time, thread CPU seconds)
    shown_times = deque(maxlen=64)      # wall time of every published picture
    latest = None
    latest_grids = None
    display_frames = FRAME_BUFFER
    auto_gain = 1.0
    # A V8 packet leaves the other channel free for sound. The headers of old V7
    # packets are still known: this version cannot read them, and none of the
    # channels is played while they arrive.
    receiver_router = ReceiverChannelRouter(
        tuple(v8.MODES.values()), tuple(
            code for code in P.PULSE.PROFILE_PREAMBLE_BITS
            if code not in v8.MODES.values()))
    runtime_options = getattr(args, 'runtime_options', None)
    if runtime_options is None:
        runtime_options = ReceiverRuntimeOptions(
            audio_output_device=getattr(args, 'audio_output_device', None),
            audio_muted=getattr(args, 'audio_muted', False),
            noise_guard=getattr(args, 'noise_guard', True),
            freewheel_seconds=getattr(args, 'freewheel_seconds', 2.0),
            show_sync_warning=getattr(args, 'show_sync_warning', True),
            audio_volume=getattr(args, 'audio_volume', 1.0),
            audio_diagnostics=getattr(args, 'audio_diagnostics', False))
    audio_bridge_enabled = bool(
        getattr(args, 'runtime_options', None) is not None or
        runtime_options.snapshot()['audio_output_device'] is not None)
    meter = {'peak': np.zeros(input_channels),
             'rms': np.zeros(input_channels), 'blocks': 0,
             'dropped': 0, 'decoded': 0, 'verified': 0, 'lost': 0,
             'status': 'acquiring', 'counter': None, 'decode_ms': None,
              'decode_cpu_ms': None, 'decode_cpu_percent': 0.0,
             'quality': '--',
             'timing_delta': None, 'playback_speed': None, 'source_index': None,
             # Largest source index (N-1) and the picture's lag behind the live
             # loop, both from the loop constants in the rotating CRC field;
             # '--' until learned (about a second) or if the sender has none.
             'max_index': None, 'lag_ms': None, 'loop': None,
             'shown_index': None, 'shown_direction': None,
             'playback_direction': None, 'direction_candidate': None,
             'direction_streak': 0,
             'pulse': None, 'aspect': 0, 'aspect_candidate': 0,
             'aspect_screen': False,
              'aspect_streak': 0, 'input_samples': 0, 'started': time.monotonic(),
              'wire_profile': v8.PROFILE, 'auto_gain': 1.0,
              'input_fps': 0., 'decode_fps': 0., 'shown_fps': 0.,
               'channel_hint': '',
               'route_state': receiver_router.state,
               'detected_mode': receiver_router.state,
               'channel_modes': (None, None),
               'video_side': receiver_router.video_side,
              'audio_side': receiver_router.audio_side,
              'sync_state': 'acquiring',
              'sync_age': None,
              'sync_warning': bool(runtime_options.snapshot().get(
                  'show_sync_warning', True)),
              'audio_muted': bool(runtime_options.snapshot().get(
                  'audio_muted', False)),
              'audio_volume': runtime_options.snapshot().get(
                  'audio_volume', 1.0),
               'audio_output_device': runtime_options.snapshot().get(
                   'audio_output_device'),
                'audio_output_identity': runtime_options.snapshot().get(
                    'audio_output_identity'),
                 'audio_device_error': None,
                 'input_device_error': None,
                'audio_runtime': {
                    'buffered_ms': 0.0,
                    'underflow_events': 0,
                    'dropped_samples': 0,
                    'current_clock_correction_ppm': 0.0,
                    'max_clock_correction_ppm': 0.0,
                    'input_status': {},
                    'output_status': {},
                },
             'device': str(args.device), 'capture_rate': capture_rate,
             'input_channels': input_channels}

    def callback(indata, frames, timing, status):
        if input_paused.is_set():
            return
        LOAD.mark('sound in')
        block, peak, rms, has_data = select_and_measure(indata, selected_channels)
        if status and passthrough is not None:
            passthrough.note_input_status(status)
        capture_start = capture_sample_cursor[0]
        capture_sample_cursor[0] += len(block)
        if passthrough is not None and passthrough.stream is not None:
            # On every device callback, including silence. Audio delivery
            # must not depend on frame decoding. No output, no work.
            passthrough.queue_capture(capture_start, block)
        meter['peak'] = np.maximum(meter['peak'], peak)
        meter['rms'] = rms
        if has_data:
            meter['blocks'] += 1
            meter['input_samples'] += len(block)
        if status:
            print(f'input: {status}', file=sys.stderr, flush=True)
        if not has_data:
            return
        try:
            # With its capture position: silent blocks are not sent, so the
            # decoder's own sample count is not the capture count.
            blocks.put_nowait((capture_start, block))
        except queue.Full:
            # Dropping an input block is an explicit discontinuity; keeping
            # stale audio would make the clock appear to run backward.
            meter['dropped'] += 1
            input_gap.set()
        input_ready.set()

    def report_input_device_error(message):
        if message == last_input_device_error[0]:
            return
        last_input_device_error[0] = message
        meter['input_device_error'] = message
        meter['status'] = 'input device lost'
        print(json.dumps({
            'status': 'receiver_input_device_lost',
            'device': (input_identity or {}).get('name'),
            'message': message,
        }), flush=True)

    def clear_input_device_error():
        if last_input_device_error[0] is None:
            return
        previous = last_input_device_error[0]
        last_input_device_error[0] = None
        meter['input_device_error'] = None
        meter['status'] = 'reacquiring'
        if not args.no_log:
            print(json.dumps({
                'status': 'receiver_input_device_restored',
                'device': (input_identity or {}).get('name'),
                'previous_error': previous,
            }), flush=True)

    def monitor_input_device():
        stable = DeviceRateDebouncer()
        temporarily_unavailable = False
        while not stop.wait(DEVICE_RATE_FRAME_INTERVAL):
            stream = input_stream[0]
            try:
                stream_active = bool(stream is not None and stream.active)
            except Exception:
                stream_active = False
            try:
                index, info, observed_identity, _reported_rate = (
                    query_device_snapshot(
                        sd, args.device, input_identity, 'input'))
            except Exception as exc:
                input_paused.set()
                temporarily_unavailable = True
                stable.reset()
                report_input_device_error(str(exc))
                continue

            next_rate = capture_rate_for(info)
            index_changed = (isinstance(args.device, int) and
                             index != args.device)
            rate_changed = abs(next_rate-capture_rate) > .5
            needs_reopen = not stream_active or index_changed or rate_changed
            if needs_reopen:
                input_paused.set()
                if not stream_active:
                    reason = 'input stream stopped'
                elif index_changed:
                    reason = 'input device index changed'
                else:
                    reason = (f'input sample rate changed from '
                              f'{capture_rate:g}Hz to {next_rate:g}Hz')
                report_input_device_error(reason)
                if stable.observe(observed_identity, next_rate):
                    recovery[0] = (index, next_rate, reason)
                    input_ready.set()
                    stop.set()
                    return
                continue

            if temporarily_unavailable:
                input_paused.set()
                if stable.observe(observed_identity, next_rate):
                    temporarily_unavailable = False
                    input_paused.clear()
                    stable.reset()
                    clear_input_device_error()
                continue

            stable.reset()
            if input_paused.is_set():
                input_paused.clear()
            clear_input_device_error()

    def live_loop_position():
        """(calculated index now, its direction, picture index minus it).

        The calculated index is where the loop is right now on this machine's
        clock, from the received N and p.  The offset is plain index
        arithmetic against it -- no timing state -- so it is exactly what the
        two numbers on screen differ by, and one index step is 1/30 s.  It
        grows between pictures and drops as each new one arrives.  Its sign
        follows the ping-pong direction: a late picture reads negative while
        the loop counts up and positive while it counts down.  (None,
        None) until the loop constants are known, or if the sender's index
        does not follow the clock.
        """
        loop = meter['loop']
        if loop is None or not loop.clocked:
            return None, 0, None
        ticks = P.loop_ticks(time.time_ns())
        ideal = P.loop_index(ticks, loop)
        way = P.loop_direction(ticks, loop)
        if meter['shown_index'] is None:
            return ideal, way, None
        return ideal, way, meter['shown_index'] - ideal

    def display_diagnostics():
        """Keep the full receiver readout, sampled at the viewer's UI rate."""
        now = time.monotonic()
        meter['decode_fps'] = windowed_rate(decode_times, now)
        meter['shown_fps'] = windowed_rate(shown_times, now)
        decode_cpu_seconds = sum(
            cpu_seconds for completed, cpu_seconds in decode_cpu_times
            if completed >= now-2.0)
        cpu_window = min(2.0, max(0.0, now-meter['started']))
        meter['decode_cpu_percent'] = (
            100.0*decode_cpu_seconds/cpu_window if cpu_window > 0 else 0.0)
        incoming = pictures.input(probes).incoming_fps(now)
        meter['input_fps'] = incoming
        shown = meter['shown_index']
        ideal, ideal_way, diff = live_loop_position()
        direction = {1: '+', -1: '-'}
        shown_text = ('--' if shown is None else
                      f'{shown}{direction.get(meter["shown_direction"], "")}')
        ideal_text = ('--' if ideal is None else
                      f'{ideal}{direction.get(ideal_way, "")}')
        diff_text = ('--' if diff is None else
                     f'{diff:+d} frames ({diff*1000/P.LOOP_IPS:+.0f} ms)')
        max_index = '--' if meter['max_index'] is None else str(meter['max_index'])
        decode_ms = ('--' if meter['decode_ms'] is None else
                     f'{meter["decode_ms"]:.1f} ms')
        pulse = meter['pulse']
        pulse_text = '--' if pulse is None else f'{pulse:.3f}'
        timing = meter['timing_delta']
        timing_text = '--' if timing is None else f'{timing:+.1f} ppm'
        speed = meter['playback_speed']
        speed_text = '--' if speed is None else f'{speed:.3f}×'
        playback_direction = meter['playback_direction']
        playback_text = {1: 'forward', -1: 'reverse'}.get(
            playback_direction, 'acquiring')
        if meter['direction_candidate'] in (-1, 1):
            playback_text += ('; candidate ' +
                              ('forward' if meter['direction_candidate'] > 0
                               else 'reverse') +
                              f' ×{meter["direction_streak"]}')
        aspect = P.ASPECT_NAMES[int(meter['aspect']) & 7]
        candidate = P.ASPECT_NAMES[int(meter['aspect_candidate']) & 7]
        peak = 20*np.log10(np.maximum(meter['peak'], 1e-9))
        rms = 20*np.log10(np.maximum(meter['rms'], 1e-9))
        if input_channels > 1:
            channel_levels = (f'peak L/R  {peak[0]:6.1f} / {peak[1]:6.1f} dBFS',
                              f'RMS  L/R  {rms[0]:6.1f} / {rms[1]:6.1f} dBFS')
        else:
            channel_levels = (f'peak mono {peak[0]:6.1f} dBFS',
                              f'RMS  mono {rms[0]:6.1f} dBFS')
        return {
            'status': (str(meter['status']),),
            'sync': (
                f'shown      {shown_text} / {max_index}',
                f'calculated {ideal_text}',
                f'offset     {diff_text}'),
            'decode': (
                f'frame {meter["counter"] if meter["counter"] is not None else "--"}   '
                f'good {meter["verified"]}   lost {meter["lost"]}',
                f'incoming {incoming:5.2f} fps   '
                f'decode {meter["decode_fps"]:5.2f}/s   '
                f'shown {meter["shown_fps"]:5.2f} fps',
                f'decode time {decode_ms}',
                f'input blocks {meter["blocks"]}   dropped {meter["dropped"]}'),
            'decode_cpu': (
                ('last -- ms/frame' if meter['decode_cpu_ms'] is None else
                 f'last {meter["decode_cpu_ms"]:.1f} ms/frame'),
                f'2s avg {meter["decode_cpu_percent"]:.0f}% / core'),
            'input': (*channel_levels,
                      f'auto gain {meter["auto_gain"]:5.2f}×'),
            'device': ((meter['input_device_error'] or
                        f'input {meter["device"]} · '
                        f'{meter["capture_rate"]:g}Hz'),),
            'audio': (
                f'q{meter["audio_runtime"]["buffered_ms"]:.0f}ms · '
                f'under {meter["audio_runtime"]["underflow_events"]}',
                f'in/out xrun '
                f'{sum(meter["audio_runtime"]["input_status"].values())}/'
                f'{sum(meter["audio_runtime"]["output_status"].values())}',
                f'clk {meter["audio_runtime"]["current_clock_correction_ppm"]:+.0f}/'
                f'{meter["audio_runtime"]["max_clock_correction_ppm"]:.0f}ppm · '
                f'drop {meter["audio_runtime"]["dropped_samples"]}',
                f'{meter["audio_output_device"] or "output off"} · '
                f'volume {meter["audio_volume"]:.2f}'),
            'signal': (
                f'aspect {aspect}'
                f'{" (sender layout)" if meter.get("aspect_screen") else ""}'
                f'  ·  candidate {candidate} ×{meter["aspect_streak"]}',
                f'wire {meter["wire_profile"]}',
                meter['quality'],
                f'pulse {pulse_text}   speed {speed_text}',
                f'audio {playback_text}',
                f'timing {timing_text}',
                f'route {meter["route_state"]} · '
                f'video {meter["video_side"] or "--"} · '
                f'audio {meter["audio_side"] or "--"}',
                f'passthrough {"muted" if meter["audio_muted"] else "live"} · '
                f'output {meter["audio_output_device"] or "not selected"} · '
                f'volume {meter["audio_volume"]:.2f}' +
                ('' if not meter['audio_device_error'] else
                 f' · {meter["audio_device_error"]}'),
                f'sync {meter["sync_state"]}' +
                ('' if meter['sync_age'] is None else
                 f' · {meter["sync_age"]:.1f}s since valid packet'),
                meter['channel_hint'] or 'channel route not independently flagged'),
        }

    RECEIVER_GUI_STATUS.update(meter=meter,
                               diagnostics=display_diagnostics)

    def refresh_runtime_state(now=None):
        now = time.monotonic() if now is None else float(now)
        options = runtime_options.snapshot()
        route = receiver_router.snapshot(now)
        meter['route_state'] = route['state']
        meter['detected_mode'] = route['state']
        meter['channel_modes'] = route['channel_modes']
        meter['video_side'] = route['video_side']
        sync_state = receiver_router.sync_state(
            now, options['freewheel_seconds'])
        if (sync_state == 'acquiring' and
                now-meter['started'] > options['freewheel_seconds']):
            sync_state = 'sync-lost'
        meter['sync_state'] = sync_state
        previous_audio_side = meter['audio_side']
        meter['audio_side'] = (passthrough.route if passthrough is not None
                               else passthrough_audio_side(route, input_channels))
        meter['sync_age'] = (None if route['last_packet'] is None else
                             max(0.0, now-route['last_packet']))
        meter['sync_warning'] = bool(
            meter['sync_state'] == 'sync-lost' and
            options['show_sync_warning'])
        meter['audio_muted'] = options['audio_muted']
        meter['audio_volume'] = options['audio_volume']
        identity = options['audio_output_identity']
        meter['audio_output_identity'] = identity
        meter['audio_output_device'] = (
            identity.get('name') if identity is not None else
            options['audio_output_device'])
        if passthrough is not None:
            passthrough.set_muted(options['audio_muted'])
            passthrough.follow(receiver_router.picture_format)
            passthrough.set_volume(options['audio_volume'])
            passthrough.set_noise_guard(options['noise_guard'])
            meter['audio_device_error'] = passthrough.error
            if previous_audio_side != meter['audio_side'] and not args.no_log:
                print({'status': 'audio_route_change',
                       'audio_side': meter['audio_side'],
                       'route_state': route['state'],
                       'sync_state': sync_state,
                       'sync_age': meter['sync_age'],
                       'channel_modes': route['channel_modes']}, flush=True)

    # Output overrides for diagnosing stalls: MODEM_AUDIO_OUTPUT_MODE =
    # 'blocking' (default: PortAudio plays from its own buffer, Python only
    # refills it) or 'callback' (Python output callback); MODEM_AUDIO_OUTPUT_
    # LATENCY = PortAudio suggested latency in seconds, 'low' or 'high';
    # MODEM_AUDIO_OUTPUT_BLOCKSIZE = frames per write or callback (callback mode
    # only: 0 lets the host choose). Unset, AudioPassthrough's defaults apply.
    output_latency = os.environ.get('MODEM_AUDIO_OUTPUT_LATENCY') or None
    if output_latency not in (None, 'low', 'high'):
        output_latency = float(output_latency)
    output_blocksize = os.environ.get('MODEM_AUDIO_OUTPUT_BLOCKSIZE')
    output_blocksize = (None if output_blocksize in (None, '')
                        else int(output_blocksize))
    passthrough = (AudioPassthrough(
        capture_rate, sounddevice_module=sd,
        status_callback=lambda error: meter.__setitem__(
            'audio_device_error', error),
        output_latency=output_latency,
        output_blocksize=output_blocksize,
        output_mode=os.environ.get('MODEM_AUDIO_OUTPUT_MODE') or None,
        noise_guard=runtime_options.snapshot()['noise_guard'])
        if audio_bridge_enabled else None)

    def audio_output_monitor():
        current_device = object()
        last_health_check = 0.0
        last_audio_report = 0.0
        last_audio_error_signature = None
        rate_stability = DeviceRateDebouncer()
        last_device_error = None
        last_passthrough_error = None
        while not stop.is_set():
            options = runtime_options.snapshot()
            device = options['audio_output_device']
            identity = options['audio_output_identity']
            selection = (device, identity)
            now = time.monotonic()
            selection_changed = selection != current_device
            reopen = False
            if passthrough is not None and selection_changed:
                passthrough.close()
                current_device = selection
                rate_stability.reset()
                if device is not None or identity is not None:
                    passthrough.open(device, identity)
                    reopen = passthrough.is_open
            elif (passthrough is not None and
                  (device is not None or identity is not None) and
                  now-last_health_check >= DEVICE_RATE_FRAME_INTERVAL):
                last_health_check = now
                if passthrough.is_open:
                    if not passthrough.check_device(identity):
                        passthrough.close()
                        rate_stability.reset()
                    else:
                        try:
                            index, _info, observed_identity, reported_rate = (
                                query_device_snapshot(
                                    sd, device, identity, 'output'))
                        except Exception as exc:
                            if str(exc) != last_device_error:
                                passthrough._report(
                                    f'Audio output unavailable; waiting to '
                                    f'reconnect: {exc}')
                                last_device_error = str(exc)
                            passthrough.close()
                            rate_stability.reset()
                        else:
                            current_rate = passthrough.device_default_rate
                            if (current_rate is not None and
                                    abs(reported_rate-current_rate) > 0.5):
                                if rate_stability.observe(
                                        observed_identity, reported_rate):
                                    passthrough.close()
                                    passthrough.open(index, identity)
                                    rate_stability.reset()
                                    reopen = passthrough.is_open
                            else:
                                rate_stability.reset()
                else:
                    try:
                        index, _info, observed_identity, reported_rate = (
                            query_device_snapshot(
                                sd, device, identity, 'output'))
                    except Exception as exc:
                        if str(exc) != last_device_error:
                            passthrough._report(
                                f'Audio output unavailable; waiting to '
                                f'reconnect: {exc}')
                            last_device_error = str(exc)
                        rate_stability.reset()
                    else:
                        if rate_stability.observe(observed_identity,
                                                  reported_rate):
                            passthrough.open(index, identity)
                            rate_stability.reset()
                            reopen = passthrough.is_open
            if reopen:
                last_device_error = None
                print(json.dumps({
                    'status': 'audio_output_reconnected',
                    'device': (identity or {}).get('name', device),
                    'sample_rate': passthrough.output_rate,
                }), flush=True)
            if passthrough is not None:
                passthrough.set_muted(options['audio_muted'])
                audio_stats = passthrough.stats_snapshot()
                meter['audio_runtime'] = audio_stats
                current_error = passthrough.error
                if current_error != last_passthrough_error:
                    print(json.dumps({
                        'status': ('receiver_passthrough_unavailable'
                                   if current_error else
                                   'receiver_passthrough_restored'),
                        'message': current_error,
                        'device': (identity or {}).get('name', device),
                    }), flush=True)
                    last_passthrough_error = current_error
                signature = (
                    audio_stats['underflow_events'],
                    tuple(sorted(audio_stats['input_status'].items())),
                    tuple(sorted(audio_stats['output_status'].items())),
                    audio_stats['dropped_samples'])
                has_audio_errors = any((
                    signature[0], signature[1], signature[2], signature[3]))
                audio_diagnostics = bool(options.get(
                    'audio_diagnostics', False))
                passthrough.diagnostics = bool(
                    args.diagnostics or audio_diagnostics)
                error_changed = (
                    signature != last_audio_error_signature and
                    has_audio_errors and
                    (args.log or args.diagnostics or audio_diagnostics))
                periodic_report = (
                    (args.diagnostics or audio_diagnostics) and
                    now-last_audio_report >= 1.0)
                if ((not args.no_log or audio_diagnostics) and
                        (error_changed or periodic_report)):
                    report_stream = getattr(
                        args, 'audio_diagnostics_stream', None) or sys.stdout
                    print({'status': 'audio_runtime', **audio_stats},
                          file=report_stream, flush=True)
                    passthrough.reset_report_peaks()
                    last_audio_report = now
                last_audio_error_signature = signature
            refresh_runtime_state(now)
            stop.wait(DEVICE_RATE_FRAME_INTERVAL)

    audio_threads = [threading.Thread(
        target=audio_output_monitor, daemon=True,
        name='modem-receiver-runtime-monitor')]
    if passthrough is not None:
        refresh_runtime_state()

    def update_channel_hint(old_wire=False):
        side = pictures.side
        hint = ('V7 sound: this version reads only V8 (V7 is in the version '
                'tagged v7-final)' if old_wire else
                '' if side is None else
                f'picture on {"mono" if input_channels == 1 else ("left", "right")[side]}')
        if hint != meter['channel_hint']:
            meter['channel_hint'] = hint
            if hint and not args.no_log:
                print({'status': 'channel_hint', 'hint': hint}, flush=True)

    def decode_available():
        nonlocal latest, latest_grids, auto_gain, direction_streak
        nonlocal decoded_through
        if input_gap.is_set():
            # Never stitch samples across a callback drop.  Keep displaying
            # the last good image while pulse acquisition starts over.
            input_gap.clear()
            receiver_router.reset()
            for probe in probes:
                probe.reset()
            pictures.reset()
            direction_streak = DirectionStreak()
            meter['channel_hint'] = ''
            meter['playback_direction'] = None
            meter['direction_candidate'] = None
            meter['direction_streak'] = 0
            # Discard stale decoder blocks so video reacquires at the live
            # edge. Audio is queued independently in the input callback.
            while True:
                try:
                    blocks.get_nowait()
                except queue.Empty:
                    break
            if not args.no_log:
                print({'status': 'input_gap_reacquire',
                       'dropped': meter['dropped']}, flush=True)
            return
        added = False
        while True:
            try:
                # Blocks are private copies of the callback data.
                block_capture_start, block = blocks.get_nowait()
            except queue.Empty:
                break
            probe_blocks.append((probes[0].input.total,
                                 block_capture_start, len(block)))
            for index, probe in enumerate(probes):
                probe.add(block[:, index:index+1].copy())
            added = True
        if not added:
            return
        # Each channel is searched by itself: scan() looks only at new audio for
        # packet headers and trims to the minimal buffer (two packets at the
        # current speed plus a guard; see animation_modem/live_input.py). It
        # reports a packet when it is complete (its end mark is in), so decode
        # cycles follow the packets, not the capture block size, and an idle or
        # signal-free input never reaches the picture reader.
        now = time.monotonic()
        events = [event for probe in probes for event in probe.scan(now)]
        if passthrough is not None:
            # Every packet found is evidence against playing its channel
            # (tools/modem_sound_guard.py).
            for event in events:
                if event.get('packet'):
                    start = event['position']
                    passthrough.gate_packet(
                        event['side_index'], capture_position(start),
                        capture_position(start+event['frame']*event['scale']),
                        event['scale'])
        decisions = pictures.observe(events)
        for decision in decisions:
            receiver_router.observe_profile_decision(decision, now=now)
        route = receiver_router.observe(now=now)
        meter['route_state'] = route['state']
        meter['video_side'] = route['video_side']
        if passthrough is None:
            meter['audio_side'] = route['audio_side']
        decision = decisions[-1] if decisions else None
        old_wire = decision is not None and decision['old_wire']
        if decision is None or not pictures.claim(decision):
            metered = pictures.input(probes)
            decode_audio = None
        else:
            metered = probes[decision['side_index']].input
            decode_audio = probes[decision['side_index']].audio
        meter['input_fps'] = metered.incoming_fps(now)
        meter['auto_gain'] = metered.gain
        if old_wire:
            meter['status'] = 'V7 sound: not readable by this version'
        if decision is not None:
            update_channel_hint(old_wire)
        pulse_hits = (() if decode_audio is None else
                      metered.pulse_hits(decode_audio))
        if not pulse_hits:
            return
        audio_start = metered.total-len(decode_audio)
        # Normally the newest hit; at a reverse-to-forward turn-around, the
        # last reversed packet (see select_packet_hit).
        chosen = select_packet_hit(pulse_hits, audio_start, decoded_through)
        packet_start, packet_scale, _, packet_direction = chosen
        absolute_arrival = int(round(audio_start+packet_start))
        picture_start, picture_scale = _picture_packet(
            pulse_hits, len(decode_audio), packet_start, packet_scale,
            packet_direction, metered.frame)
        picture_end = capture_position(
            int(round(audio_start+picture_start))+metered.frame*picture_scale)
        decoded_through = absolute_arrival
        auto_gain = metered.gain
        decode_times.append(time.monotonic())
        decode_cpu_start = time.thread_time()
        try:
            results, info = pictures.reader.decode(
                decode_audio, pulse_hits, chosen, capture_rate, metered.frame)
        except Exception as exc:
            # Drop the damaged window and let the next packet reacquire.
            # A single bad packet must not stop the live receiver.
            results, info = [], {'words': 0,
                                 'recovery_error': type(exc).__name__}
        decode_cpu_seconds = time.thread_time()-decode_cpu_start
        decode_cpu_times.append((time.monotonic(), decode_cpu_seconds))
        meter['decode_cpu_ms'] = decode_cpu_seconds*1000.0
        LOAD.took('read', decode_cpu_seconds)
        if results:
            result = results[-1]
            validated = bool(
                result.diag.get('metadata_valid') and
                (packet_direction < 0 or
                 result.diag.get('eof_marker') is not None))
            if validated and result.status == 'received':
                # A picture read is also evidence of sync. Probe scheduling
                # must not expire the sound while pictures arrive.
                receiver_router.last_packet = time.monotonic()
            confirmed_direction, direction_switched = direction_streak.observe(
                absolute_arrival, packet_direction, validated)
            meter['playback_direction'] = confirmed_direction
            meter['direction_candidate'] = direction_streak.candidate
            meter['direction_streak'] = direction_streak.streak
            if direction_switched and not args.no_log:
                print({'status': 'playback_direction_switch',
                       'playback_direction': confirmed_direction,
                       'capture_position': absolute_arrival}, flush=True)
            meter['decoded'] += 1
            displayable = bool(result.diag.get('displayable', False))
            meter['status'] = ('degraded' if displayable and result.status == 'lost'
                               else result.status)
            meter['counter'] = meter['decoded']
            if result.diag.get('source_index') is not None:
                meter['source_index'] = int(result.diag['source_index'])
            meter['pulse'] = result.diag.get('pulse_confidence')
            meter['timing_delta'] = result.diag.get('timing_delta_ppm')
            speed = result.diag.get('playback_speed')
            incoming_fps = metered.incoming_fps(time.monotonic())
            meter['playback_speed'] = (
                incoming_fps/P.packet_fps(metered.frame)
                if incoming_fps > 0 else speed)
            meter['quality'] = result.diag.get('v8_quality', '--')
            loop = result.diag.get('loop')
            if loop is not None and loop.frames > 0:
                meter['max_index'] = loop.frames - 1
                meter['loop'] = loop
            candidate = result.diag.get('aspect_code', meter['aspect'])
            if result.diag.get('metadata_valid'):
                meter['aspect_screen'] = bool(
                    result.diag.get('aspect_screen', False))
            if (result.status == 'received' and
                    (result.diag.get('pulse_confidence') or 0) >= .45):
                if candidate == meter['aspect']:
                    meter['aspect_streak'] = 0
                elif candidate == meter['aspect_candidate']:
                    meter['aspect_streak'] += 1
                else:
                    meter['aspect_candidate'] = candidate
                    meter['aspect_streak'] = 1
                if meter['aspect_streak'] >= 3:
                    meter['aspect'] = meter['aspect_candidate']
                    meter['aspect_streak'] = 0
            meter['decode_ms'] = (info.get('diagnostics') or {}).get(
                'last_elapsed_ms')
            LOAD.count('packets')
            LOAD.count('parts', result.diag.get('parts') or 0)
            if displayable:
                LOAD.count('pictures')
                LOAD.count('signal', result.diag.get('signal_db') or 0.0)
                values = result.coeffs
                if values is not None:
                    latest = values
                    latest_grids = result.diag['display_grids']
                    due = (None if passthrough is None else
                           passthrough.picture_due(picture_end))
                    display_frames.publish(
                        latest, latest_grids, meter['aspect'],
                        ratio=result.diag.get('picture_ratio'),
                        capture_end=picture_end, due=due)
                    shown_times.append(time.monotonic())
                    if args.headless and passthrough is not None:
                        # Without a viewer, publication is the presentation
                        # boundary. A window reports its actual buffer swap.
                        passthrough.picture_shown(
                            picture_end, 0.0 if due is None else
                            max(0.0, due-time.monotonic()))
                    meter['shown_index'] = result.diag.get('source_index')
                    meter['shown_direction'] = result.diag.get('direction')
                    # Lag: where the live loop is now (this machine's clock and
                    # the received N, p) against the index just put on screen.
                    if (loop is not None and loop.clocked and
                            result.diag.get('source_index') is not None):
                        # The recent median resolves ping-pong turns (see
                        # loop_lag_ticks); the mean of recent readings gives
                        # sub-tick resolution, since pictures fall at varying
                        # points within a 33 ms tick.
                        lag_ticks.append(P.loop_lag_ticks(
                            result.diag['source_index'],
                            P.loop_ticks(time.time_ns()), loop,
                            expected=round(float(np.median(lag_ticks)))
                            if lag_ticks else 0,
                            direction=result.diag.get('direction')))
                        meter['lag_ms'] = (float(np.mean(lag_ticks)) *
                                           1000/P.LOOP_IPS)
            if result.status == 'received':
                meter['verified'] += 1
            if result.status == 'lost' and not displayable:
                meter['lost'] += 1
            report = {'counter': meter['decoded'], 'wire_counter': result.counter,
                      'source_index': result.diag.get('source_index'),
                      'status': meter['status'], 'displayable': displayable,
                      'pulse_frames': info.get('pulse_frames'),
                      'max_index': meter['max_index'],
                      'lag_ms': meter['lag_ms'],
                      'ideal_index': live_loop_position()[0],
                      'direction': result.diag.get('direction'),
                      'source_direction': result.diag.get('direction'),
                      'playback_direction': packet_direction,
                      'confirmed_playback_direction': confirmed_direction,
                      'input_gain': round(meter['auto_gain'], 3),
                      'incoming_fps': round(meter['input_fps'], 3),
                      'decode_cycles_per_s': round(windowed_rate(decode_times, time.monotonic()), 3),
                      'sound_quality_db': result.diag.get('signal_db'),
                      'timing_delta_ppm': result.diag.get('timing_delta_ppm'),
                      'playback_speed': meter['playback_speed'],
                      'capture_rate_hz': capture_rate,
                      'metadata_valid': result.diag.get('metadata_valid'),
                      'skipped_frames': len(info.get('skipped_frames', [])),
                      'recovered': info.get('recovered', False)}
            if args.diagnostics:
                report['diagnostics'] = info.get('diagnostics')
            RECEIVER_GUI_STATUS.update(latest_packet=report,
                                       decode_info=info)
            if (args.log or args.diagnostics) and not args.no_log:
                print(report, flush=True)
            if args.save_dir and latest is not None:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                values_image(latest, latest_grids).save(
                    args.save_dir/f'picture_{meter["decoded"]:08d}.png')
        else:
            confirmed_direction, _ = direction_streak.observe(
                absolute_arrival, packet_direction, False)
            meter['playback_direction'] = confirmed_direction
            meter['direction_candidate'] = direction_streak.candidate
            meter['direction_streak'] = direction_streak.streak
            if args.diagnostics and not args.no_log:
                print({'status': 'reacquiring', **info}, flush=True)

    if file_input:
        from tools.modem_wav_io import wav_blocks
        try:
            for block in wav_blocks(file_input):
                if user_stop is not None and user_stop.is_set():
                    break
                callback(block, len(block), None, None)
                decode_available()
            # EOF is framing: allow the last packet to finish acquisition.
            padding = np.zeros((1024, device_info['max_input_channels']), np.float32)
            for _ in range(4):
                callback(padding, len(padding), None, None)
                decode_available()
            if not args.no_log:
                print(json.dumps({'status': 'wav_decoded', 'path': str(file_input),
                                  'decoded': meter['decoded'],
                                  'verified': meter['verified'],
                                  'lost': meter['lost']}), flush=True)
            return dict(meter)
        finally:
            if passthrough is not None:
                passthrough.close()

    try:
        stream = sd.InputStream(samplerate=capture_rate, channels=max(selected_channels)+1,
                                dtype='float32',
                                device=args.device, blocksize=1024,
                                callback=callback)
        input_stream[0] = stream
        if passthrough is not None:
            passthrough.set_input_rate(float(stream.samplerate))
        stream.start()
        if not args.no_log:
            print(f'Receiving: input={args.device!r} '
                  f'rate={float(stream.samplerate):g}Hz (device {float(device_info["default_samplerate"]):g}Hz) '
                  f'channels={input_channels} ui={"headless" if args.headless else "window"} '
                  f'mode={v8.PROFILE}', flush=True)
    except Exception:
        stop.set()
        raise

    def decode_worker():
        while True:
            input_ready.wait()
            input_ready.clear()
            if stop.is_set():
                break
            try:
                decode_available()
                LOAD.mark('decoder')
            except Exception as exc:
                # A damaged window must not terminate either the decoder or
                # the UI.  The next retained pulse history can reacquire.
                meter['status'] = f'decoder error: {type(exc).__name__}'
                if not args.no_log:
                    print({'status': 'decoder_exception',
                           'error': repr(exc)}, flush=True)

    decoder_thread = threading.Thread(target=decode_worker, daemon=True)
    audio_threads.append(threading.Thread(
        target=monitor_input_device, daemon=True,
        name='modem-receiver-input-monitor'))

    def watch_user_stop():
        while not stop.wait(.05):
            if user_stop is not None and user_stop.is_set():
                input_ready.set()
                stop.set()
                return

    audio_threads.append(threading.Thread(
        target=watch_user_stop, daemon=True,
        name='modem-receiver-stop-monitor'))
    for thread in audio_threads:
        thread.start()
    decoder_thread.start()

    # The window redirects this session's output to its own message line; the
    # load log goes to the terminal it was started from.
    log_stream = getattr(args, 'audio_diagnostics_stream', None)
    if log_stream is not None or args.log:
        from animation_modem.v8 import PARTS as v8_parts
        dropped = [0, 0]

        def describe(counts, seconds):
            audio = meter['audio_runtime']
            now = (meter['dropped'], audio['underflow_events'])
            lost = [new-old for new, old in zip(now, dropped)]
            dropped[:] = now
            view = getattr(args, 'load_view', None)
            fields = [
                f'{counts["pictures"]} pictures of {counts["packets"]} packets '
                f'({counts["pictures"]/seconds:.1f}/s), '
                f'{counts["parts"]/max(1, counts["pictures"]):.1f} of '
                f'{v8_parts} parts each, sound quality '
                f'{counts["signal"]/max(1, counts["pictures"]):.0f} dB',
                f'input {20*np.log10(max(1e-9, float(np.max(meter["rms"])))):.0f} dB, '
                f'{capture_rate:g} Hz, {lost[0]} blocks dropped',
                f'sound {"on" if passthrough is not None and passthrough.is_open else "off"}'
                f', guard {"on" if runtime_options.snapshot()["noise_guard"] else "off"}'
                f', {audio["buffered_ms"]:.0f} ms waiting, {lost[1]} gaps']
            if view is not None:
                fields.append(f'{view()}, {counts["drawn"]} pictures and '
                              f'{counts["panels"]} panels drawn')
            return fields

        LOAD.run('receiver', ('window', 'decoder', 'sound in', 'sound out'),
                 ('read', 'enlarge', 'panels'), describe, stop,
                 lambda line: print(line, file=log_stream or sys.stdout,
                                    flush=True))

    def picture_presented(frame):
        if passthrough is not None and frame.capture_end is not None:
            passthrough.picture_shown(frame.capture_end)

    try:
        if args.headless:
            while not stop.wait(.1):
                pass
        else:
            from tools.modem_gl_viewer import run as run_gl_viewer
            run_gl_viewer(
                display_frames.snapshot, lambda: meter,
                P.ASPECT_RATIOS, fullscreen=args.fullscreen,
                show_diagnostics=args.show_diagnostics,
                diagnostics_source=display_diagnostics,
                profile_cpu=args.profile_ui,
                image_only=getattr(args, 'image_only', False),
                stop_event=stop, on_present=picture_presented)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        input_ready.set()
        decoder_thread.join(timeout=2)
        for thread in audio_threads:
            thread.join(timeout=2)
        if passthrough is not None:
            passthrough.close()
        stream = input_stream[0]
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
    return recovery[0]


ASPECT_LAYOUT_CHOICES = ('auto', '1:1', '4:3', '3:2', '16:9', '3:4', '2:3',
                         '9:16')
def parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    send = sub.add_parser('send', help='send pictures and sound')
    send.add_argument('--source', choices=('local', 'camera', 'screen', 'video',
                                           'test', 'mouse-follow'),
                      help='capture source; omitted interactively prompts for one')
    from animation_modem.audio_common import pair
    send.add_argument('--device', type=_device_arg,
                       help='explicit sounddevice output, e.g. BlackHole 2ch')
    send.add_argument('--channels', type=pair, default=(0, 1),
                      help='1-based output pair, e.g. 3,4 (default 1,2)')
    send.add_argument('--write', type=Path,
                      help='export a video/test source to WAV without an audio device')
    send.add_argument('--record', type=Path,
                      help='record logical modem samples while sending live')
    send.add_argument('--frames', type=int, default=0,
                      help='exact packet limit; 0 means unlimited')
    send.add_argument('--source-passes', type=int, default=0,
                      help='video passes before stopping; 0 loops indefinitely')
    send.add_argument('--no-loop', dest='source_passes', action='store_const', const=1,
                      help='play the video once and stop')
    send.add_argument('--rotation', '--rotate', type=int, choices=(0, 90, 180, 270),
                      default=0, help='clockwise source rotation')
    send.add_argument('--mirror', action='store_true', help='mirror source horizontally')
    send.add_argument('--device-name', default=None,
                      help='expected name of a numeric --device; when the '
                           'index names another device, the device with this '
                           'name is used instead')
    send.add_argument('--device-hostapi', default=None,
                      help='audio backend of --device-name, e.g. Core Audio')
    send.add_argument('--brightness', type=float, default=None,
                      help='source brightness multiplier (default: 1.0)')
    send.add_argument('--gamma', type=float, default=1.0,
                      help='source gamma; >1 lifts midtones (default: 1.0)')
    send.add_argument('--mono-video-side', choices=('left', 'right'),
                      default='right',
                      help='channel for the picture; the sound goes on the '
                           'other (default: right)')
    send.add_argument('--source-audio', choices=('source', 'device', 'off'),
                      default=None,
                      help=('sound for the other channel: the video\'s own '
                            '(default), an input device, or off'))
    send.add_argument('--source-audio-device', type=_device_arg,
                      help='explicit input device for --source-audio device')
    send.add_argument('--source-audio-input-side',
                      choices=('mix', 'left', 'right'), default='mix',
                      help='downmix both input legs or choose one (default: mix)')
    send.add_argument('--source-audio-gain', type=float, default=1.0,
                      help='independent source-audio gain, 0..4 (default: 1)')
    send.add_argument('--source-audio-delay-ms', type=float, default=0.0,
                      help='additional audio delay beyond one emitted video packet')
    send.add_argument(
        '--aspect-layout', choices=ASPECT_LAYOUT_CHOICES, default='auto',
        help='picture shape: auto sends every picture in its own (default); a '
             'fixed one boxes the picture into it')
    send.add_argument('--picture-size', choices=tuple(v8.SIZES), default=None,
                      help='size of a 4:3 picture as sent (default: '
                           f'{v8.SIZE}); larger shows finer lines over clean '
                           'sound, 320x240-30fps moves smoothly and is softer. '
                           'The receiver finds out by itself')
    send.add_argument('--profile', choices=(v8.PROFILE,), default=v8.PROFILE,
                      help=argparse.SUPPRESS)
    send.add_argument('--camera', type=int, default=0)
    send.add_argument('--video-source', '--video', dest='video_source',
                      help='local video file or FFmpeg-supported live stream URL')
    send.add_argument('--video-live', action='store_true',
                      help='treat an HTTP(S) source as live instead of looping it')
    send.add_argument('--video-start', type=float, default=0.0,
                      metavar='SECONDS',
                      help='start a video file at this position (default: 0); '
                           'it still repeats from the beginning')
    send.add_argument('--image-preview-port', type=int, metavar='PORT',
                      help=argparse.SUPPRESS)
    send.add_argument('--display', type=int)
    send.add_argument('--ffmpeg-input')
    send.add_argument('--screen-backend', choices=('mss', 'ffmpeg'), default='mss',
                      help='screen capture backend; mss avoids an FFmpeg child')
    send.add_argument('--region')
    send.add_argument('--capture-width', type=int, default=160,
                      help='initial width of the mouse-follow crop')
    send.add_argument('--capture-fps', '--fps', dest='capture_fps', type=float)
    send.add_argument('--batch-frames', type=int, default=1,
                      help=argparse.SUPPRESS)
    send.add_argument('--speed', type=float, default=1.0,
                       help='pitch-shifted playback speed, 0.25..4.0; speeds '
                       'above the DAC Nyquist limit lose high-frequency detail')
    send.add_argument('--rate', type=int,
                      help='request an output sample rate (default: the DAC '
                           'native rate)')
    send.add_argument('--seconds', type=float, default=0,
                      help='0 means until Ctrl-C')
    send.add_argument('--no-log', dest='no_log', action='store_true',
                      default=False, help=argparse.SUPPRESS)
    send.add_argument('--gui-control', action='store_true',
                      help=argparse.SUPPRESS)
    send.add_argument('--log', dest='log', action='store_true',
                      default=False,
                      help='enable routine status output')
    recv = sub.add_parser('receive', help='receive and show the pictures')
    recv.add_argument('--device', type=_device_arg,
                       help='explicit sounddevice input, e.g. BlackHole 2ch')
    recv.add_argument('--channels', type=pair, default=None,
                      help='1-based input pair (default first pair, or mono input)')
    recv.add_argument('--read', type=Path,
                      help='decode a recorded WAV without opening an audio device')
    recv.add_argument('--audio-output-device', type=_device_arg,
                      help='explicit output device for the non-video input leg')
    recv.add_argument('--audio-muted', action='store_true',
                      help='mute receiver audio passthrough')
    recv.add_argument('--no-noise-guard', dest='noise_guard',
                      action='store_false', default=True,
                      help='play sound as close to the picture as possible, '
                           'without the delay (0.15 s or more) that keeps '
                           'modem noise out of it when the sender swaps '
                           'channels or starts')
    recv.add_argument('--audio-volume', type=_audio_volume_arg, default=1.0,
                      help='passthrough volume from 0 to 1 (default: 1.0, VLC unity gain)')
    recv.add_argument('--freewheel-seconds', type=float, default=2.0,
                      help='time without valid video packets before sync-loss status')
    recv.add_argument('--no-sync-warning', dest='show_sync_warning',
                      action='store_false', default=True,
                      help='show the optional on-screen sync-loss warning')
    recv.add_argument('--direction', choices=('auto', 'forward', 'reverse'),
                      default='auto',
                      help='pulse direction detection (default: auto)')
    recv.add_argument('--headless', action='store_true')
    recv.add_argument('--fullscreen', action='store_true',
                      help='start fullscreen; F toggles, Escape exits fullscreen')
    recv.add_argument('--image-only', action='store_true',
                      help='show only the decoded picture fullscreen; Esc exits')
    recv.add_argument('--no-diagnostics', dest='show_diagnostics',
                      action='store_false',
                      help='hide the diagnostic overlay (I toggles it)')
    recv.add_argument('--profile-ui', action='store_true',
                      help='report viewer-thread and total process CPU every 5 s')
    recv.add_argument('--mono-video-side', choices=('auto', 'left', 'right'),
                      default='auto',
                      help=('the channel that carries the '
                            'picture; the other is played as sound. auto '
                            '(default) finds it from the packets, preferring '
                            'right if both work'))
    recv.set_defaults(show_diagnostics=True)
    recv.add_argument('--no-log', dest='no_log', action='store_true',
                      default=False, help=argparse.SUPPRESS)
    recv.add_argument('--log', dest='log', action='store_true',
                      default=False,
                      help='enable routine status output')
    recv.add_argument('--save-dir', type=Path)
    recv.add_argument('--diagnostics', action='store_true',
                      help='print decoder stage timing and counters')
    recv.add_argument('--decode-batch', type=int, default=1,
                      help='new frame headers required before each decode (default: 1)')
    recv.add_argument('--decode-history', type=int, default=1,
                      help='frames kept after a decode; the buffer holds this '
                           'plus one frame and a small guard (default: 1)')
    receiver_tuners = {'direction', 'profile_ui', 'mono_video_side',
                       'decode_batch', 'decode_history'}
    for action in recv._actions:
        if action.dest in receiver_tuners:
            action.help = argparse.SUPPRESS
    sub.add_parser('gui', help='open the receiver configuration and information GUI')
    return ap


if __name__ == '__main__':
    ap = parser()
    args = ap.parse_args()
    if args.mode == 'send':
        try:
            _resolve_send_source(args)
        except ValueError as exc:
            ap.error(str(exc))
        if args.rate is not None and args.rate <= 0:
            ap.error('--rate must be positive')
        if (not np.isfinite(args.speed) or
                not P.MIN_PLAYBACK_SPEED <= args.speed <= P.MAX_PLAYBACK_SPEED):
            ap.error(f'--speed must be between {P.MIN_PLAYBACK_SPEED:g} and '
                     f'{P.MAX_PLAYBACK_SPEED:g}')
        try:
            run_send(args)
        except Exception as exc:
            ap.exit(1, f'Sending failed: {exc}\n')
    elif args.mode == 'gui':
        from tools.modem_receiver_gui import main as gui_main
        gui_main(sys.modules[__name__])
    else:
        run_receive(args)
