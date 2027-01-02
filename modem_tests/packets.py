"""V8 packets for the tests of what carries them: finding, timing, direction."""
from functools import lru_cache

import numpy as np

from animation_modem import v8
from animation_modem import wire as P


@lru_cache(maxsize=None)
def _packet(index, loop, direction, turn):
    """One packet: its picture depends on ``index``. No time limit, so the
    same every time."""
    rows, cols = np.mgrid[0:120, 0:160]
    picture = np.stack([
        120+90*np.sin(rows/(7+2*k)+index)*np.cos(cols/(11-k)-index/3)
        for k in range(3)], 2).astype(np.uint8)
    return _sender().packet(picture, v8.pack_details(1, index, loop, direction,
                                                     turn=turn))


@lru_cache(maxsize=None)
def _sender():
    return v8.Sender()


def stream(indices, loop=None, directions=None):
    """Packets numbered ``indices`` one after another, one channel, float32."""
    indices = list(indices)
    directions = directions or [1]*len(indices)
    return np.concatenate([
        _packet(int(index), loop, way, turn % 2 if loop else 0)
        for turn, (index, way) in enumerate(zip(indices, directions))]
        ).astype(np.float32)


def played(live, audio, rate=P.RATE, block=1024):
    """``audio`` through a LiveInput and the packet reader, as the receiver
    does it: [(source index or None, direction, playback speed)]."""
    from animation_modem.live_input import select_packet_hit
    from tools.v8_receiver import V8PacketReader
    reader, through, got = V8PacketReader(), None, []
    for start in range(0, len(audio), block):
        live.add(np.array(audio[start:start+block], np.float32))
        chunk = live.take(start/rate)
        if chunk is None:
            continue
        hits = live.pulse_hits(chunk)
        origin = live.total-len(chunk)
        chosen = select_packet_hit(hits, origin, through)
        if chosen is not None:
            through = round(origin+chosen[0])
            for result in reader.decode(np.ascontiguousarray(chunk), hits,
                                        chosen, rate)[0]:
                got.append((result.diag.get('source_index'), chosen[3],
                            result.diag['playback_speed']))
        live.decoded()
    return got


def silent_encoder(on_picture=None, on_packet=None):
    """Stands in for tools/v8_sender.build: silent packets, and calls to see
    what the sender asks for."""
    from types import SimpleNamespace
    from tools.modem_live import LiveToneControls
    from tools.v8_sender import V8Wire

    def frame_values(frame, *_tones, **_options):
        if on_picture is not None:
            on_picture(frame)
        return np.zeros(1), 0

    def wire_audio(values, aspects, counter, source_indices, stamps=None):
        if on_packet is not None:
            on_packet(counter, source_indices)
        return np.zeros((len(values)*P.PULSE_FRAME, 2), np.float32)
    return SimpleNamespace(
        frame=P.PULSE_FRAME, fps=P.PULSE_FPS, pulse_stream=P.speed_pulse_stream,
        frame_values=frame_values, wire_audio=wire_audio,
        warmup=lambda: wire_audio([None], [0], 1, [0]), wire=V8Wire(),
        sent_picture=lambda counter: None, sender=None, fit_aspect=None,
        tone_controls=LiveToneControls(1.0, 1.0), source_audio_mode='off',
        audio_gain=1.0, extra_audio_delay_ms=0.0)
