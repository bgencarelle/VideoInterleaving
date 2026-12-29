"""V8 for the live sender and WAV export: the same parts as V7's encoder.

``build(args, live)`` returns what ``tools.v7_live.build_send_encoder`` does
for a V7 profile, so capture, sound, queues, previews and recovery are shared
and stay as they are. V8 is a mono wire: picture on one channel, sound on the
other.
"""
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image

from animation_modem import v7 as P
from animation_modem import v8


PREVIEW_SCALE = 3


class V8Wire:
    """The mono-wire facts the live sender asks for."""

    wire_profile = v8.PROFILE
    fold_slots = 0
    status_mode = pulse_profile_code = v8.V8_MODE

    def __init__(self, side='right', layout='auto'):
        if side not in ('left', 'right', 'both'):
            raise ValueError('mono video side must be left, right or both')
        self.side = side
        self.layout = layout
        self.carrier_index = 0 if side == 'left' else 1

    def stereo(self, packet):
        out = np.zeros((len(packet), 2), np.float32, order='C')
        if self.side == 'both':
            out[:] = packet[:, None]
        else:
            out[:, self.carrier_index] = packet
        return out


def _refuse(args):
    for name, text in (('mono_sum', '--mono-sum'),
                       ('clip_aware_encode', '--clip-aware-encode'),
                       ('pixel_encode', '--pixel-encode')):
        if getattr(args, name, False):
            raise ValueError(f'{text} does not apply to V8')


def _preview(source):
    """What goes into V8's coder, enlarged for the sender's window: the same
    size of picture the receiver gets, so the two can be compared."""
    planes = [Image.fromarray(plane) for plane in
              source.planes()]
    size = tuple(PREVIEW_SCALE*side for side in planes[0].size)
    return Image.merge('YCbCr', [plane.resize(size, Image.Resampling.LANCZOS)
                                 for plane in planes]).convert('RGB')


def build(args, live):
    _refuse(args)
    # V8 shrinks the full-size source itself; V7's picture encodes are off.
    args.dct_encode = True                   # capture hands over full-size frames
    args.luma_adjust = False
    args.encode_filter = 'box'
    if getattr(args, 'brightness', None) is None:
        args.brightness = 1.0
    live._validate_tone_controls(args.brightness, args.gamma)
    source_audio_mode = getattr(args, 'source_audio', None) or 'source'
    if (source_audio_mode == 'device' and
            getattr(args, 'source_audio_device', None) is None):
        raise ValueError('--source-audio device requires --source-audio-device')
    audio_gain = float(getattr(args, 'source_audio_gain', 1.0))
    delay = float(getattr(args, 'source_audio_delay_ms', 0.0))
    if not np.isfinite(audio_gain) or not 0.0 <= audio_gain <= 4.0:
        raise ValueError('--source-audio-gain must be between 0 and 4')
    if not np.isfinite(delay) or delay < 0:
        raise ValueError('--source-audio-delay-ms must be finite and non-negative')
    wire = V8Wire(getattr(args, 'mono_video_side', 'right') or 'right',
                  getattr(args, 'aspect_layout', 'auto') or 'auto')
    fit_aspect = (None if wire.layout == 'auto' else
                  P.V7_ASPECT_NAMES.index(wire.layout))
    speed = float(getattr(args, 'speed', 1.0) or 1.0)
    # Time for one picture. A file is never late: it always gets the full search.
    budget = 1e6 if getattr(args, 'write', None) else .5*1000/(P.PULSE_FPS*speed)
    sender = v8.Sender(budget)
    lock = threading.Lock()                  # the producer; warm-up before it
    tone_controls = live.LiveToneControls(args.brightness, args.gamma)
    registry = live.K.open_registry(())
    kernel_controls = live.LiveKernelControls(registry, live.K.REFERENCE, {})

    def frame_values(frame, brightness=None, gamma=None, return_resized=False,
                     deferred_gains_out=None, kernel=None):
        from tools.v7_file import transform_frame
        frame = transform_frame(frame, getattr(args, 'rotation', 0),
                                getattr(args, 'mirror', False))
        tones = tone_controls.snapshot()
        brightness = tones['brightness'] if brightness is None else brightness
        gamma = tones['gamma'] if gamma is None else gamma
        if fit_aspect is None:
            size = (getattr(frame, 'source_size', None) or
                    live._frame_size(frame))
            aspect = P.aspect_wire_code(size)
        else:
            frame = live._fit_to_aspect(frame, fit_aspect)
            aspect = fit_aspect | P.ASPECT_SCREEN
        rgb = getattr(frame, 'rgb', frame)
        if isinstance(rgb, Image.Image):
            rgb = rgb.convert('RGB')
        rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8))
        value = v8.Source(rgb, aspect, float(brightness), float(gamma))
        if return_resized:
            return value, aspect, _preview(value)
        return value, aspect

    def wire_audio(values, aspects, counter, source_indices, deferred_gains=None):
        packets = []
        stamps = getattr(P._SEND_STAMPS, 'by_index', {})
        for offset, (value, aspect, index) in enumerate(
                zip(values, aspects, source_indices)):
            loop, direction = stamps.get(int(index)) or (None, 1)
            details = v8.pack_details(aspect, index, loop, direction,
                                      turn=counter+offset)
            with lock:
                packets.append(wire.stereo(sender.send(
                    value, details)))
        return np.concatenate(packets)

    def warmup():
        """Prepare every aspect and run once, so the first pictures are on time."""
        with lock:
            for code in range(8) if fit_aspect is None else (fit_aspect,):
                sender.open(code)
        blank = np.zeros((480, 640, 3), np.uint8)
        value, aspect = frame_values(blank)
        wire_audio([value], [aspect], 1, [0])

    return SimpleNamespace(
        v8=True, sender=sender, frame_values=frame_values,
        wire_audio=wire_audio, warmup=warmup, aspect_wire=None,
        audio_gain=audio_gain, chroma_sent_for=lambda code: None,
        clip_aware=False, clip_aware_values=None, dct_options={},
        extra_audio_delay_ms=delay, fit_aspect=fit_aspect, fold=None,
        kernel_masks_for=lambda code: [None]*3, kernel_profile=None,
        kernel_registry=registry, kernel_controls=kernel_controls,
        luma_adjusted=False, model=None, mono_fold_profile=True,
        mono_wire=wire, slice_wire=None, slots=0,
        source_audio_mode=source_audio_mode, tone_controls=tone_controls,
        codec_for=lambda code: None, profile_slots=0, aspect_profile=False)
