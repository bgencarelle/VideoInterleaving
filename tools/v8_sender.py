"""The picture encoder of the live sender, WAV export and ``main.py --mode
modem``: captured pictures in, V8 packets out. V8 uses one channel; the sound
travels on the other.
"""
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image

from animation_modem import v8
from animation_modem import wire as P


class V8Wire:
    """Which channel carries the picture."""

    wire_profile = v8.PROFILE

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


def _picture(planes, aspect, ratio=None):
    """Brightness and half-size colour as the receiver's "Exact pixels" shows
    them: each value a square, nothing smoothed. Marked, so that the preview
    keeps it that way. ``aspect``: its shape code, ``ratio``: the exact shape,
    when that is another one. Where the pixels' grid is not shaped like the
    picture (it always is for 4:3) the squares become a little wide or tall."""
    planes = [Image.fromarray(plane) for plane in planes]
    image = Image.merge('YCbCr', [
        plane.resize(planes[0].size, Image.Resampling.NEAREST)
        for plane in planes]).convert('RGB')
    cols, rows = image.size
    ratio = ratio or P.ASPECT_RATIOS[aspect & 7]
    if abs(ratio*rows/cols-1) > .005:
        image = image.resize((round(4*rows*ratio), 4*rows),
                             Image.Resampling.NEAREST)
    image.info['exact'] = '1'
    return image


def build(args):
    from tools import modem_live as live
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
                  P.ASPECT_NAMES.index(wire.layout))
    speed = float(getattr(args, 'speed', 1.0) or 1.0)
    sender = v8.Sender(getattr(args, 'picture_size', None))
    lock = threading.Lock()                  # the producer; warm-up before it
    previewing = threading.Event()
    sent = {}                                # packet number: its picture
    looping = threading.Event()              # packets carry a loop: no room for a shape
    tone_controls = live.LiveToneControls(args.brightness, args.gamma)

    def frame_values(frame, brightness=None, gamma=None, preview=False):
        """(picture ready to encode, shape code[, preview image])"""
        from tools.modem_file import transform_frame
        frame = transform_frame(frame, getattr(args, 'rotation', 0),
                                getattr(args, 'mirror', False))
        tones = tone_controls.snapshot()
        brightness = tones['brightness'] if brightness is None else brightness
        gamma = tones['gamma'] if gamma is None else gamma
        if fit_aspect is None:
            size = (getattr(frame, 'source_size', None) or
                    live._frame_size(frame))
            aspect = P.aspect_wire_code(size)
            # Eight shapes have a code. Any other picture is sent stretched to
            # the nearest one, and its true shape along with it.
            ratio = size[0]/size[1]
            if abs(ratio/P.ASPECT_RATIOS[aspect & 7]-1) < .005:
                ratio = None
            elif looping.is_set():
                frame, ratio = live._fit_to_aspect(frame, aspect), None
        else:
            ratio = None
            frame = live._fit_to_aspect(frame, fit_aspect)
            aspect = fit_aspect | P.ASPECT_SCREEN
        rgb = getattr(frame, 'rgb', frame)
        if isinstance(rgb, Image.Image):
            rgb = rgb.convert('RGB')
        rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8))
        value = v8.Source(rgb, aspect, float(brightness), float(gamma), sender.size)
        value.ratio = ratio
        if preview:
            sender.keep_shown()
            previewing.set()
            return value, aspect, _picture(value.planes(), aspect, ratio)
        return value, aspect

    def wire_audio(values, aspects, counter, source_indices, stamps=None):
        """The packets of ``frame_values`` pictures. ``stamps``: for a picture's
        index, the (LoopInfo, direction) it belongs to."""
        packets = []
        stamps = stamps or {}
        for offset, (value, aspect, index) in enumerate(
                zip(values, aspects, source_indices)):
            loop, direction = stamps.get(int(index)) or (None, 1)
            (looping.set if loop is not None else looping.clear)()
            details = v8.pack_details(aspect, index, loop, direction,
                                      turn=counter+offset,
                                      ratio=getattr(value, 'ratio', None))
            with lock:
                packets.append(wire.stereo(sender.send(
                    value, details)))
                if previewing.is_set():
                    planes = sender.shown()
                    if planes is not None:
                        sent[counter+offset] = _picture(
                            planes, aspect, getattr(value, 'ratio', None))
                        while len(sent) > 64:       # nobody took them
                            sent.pop(next(iter(sent)))
        return np.concatenate(packets)

    def warmup():
        """Run once, so the first picture is on time."""
        blank = np.zeros((480, 640, 3), np.uint8)
        value, aspect = frame_values(blank)
        wire_audio([value], [aspect], 1, [0])

    return SimpleNamespace(
        frame_values=frame_values, wire_audio=wire_audio, warmup=warmup,
        wire=wire, frame=sender.frame, fps=P.packet_fps(sender.frame),
        pulse_stream=lambda audio, speed, rate: P.speed_pulse_stream(
            audio, speed, rate, sender.frame),
        sent_picture=lambda counter: sent.pop(counter, None),
        sender=sender, fit_aspect=fit_aspect, tone_controls=tone_controls,
        source_audio_mode=source_audio_mode, audio_gain=audio_gain,
        extra_audio_delay_ms=delay)
