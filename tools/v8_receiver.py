"""V8 packets for the live receiver: finding one whose header is damaged, and
reading its picture.
"""
import time

import numpy as np

from animation_modem import v8
from animation_modem import wire as P


class HeaderlessFinder:
    """Finds V8 packets whose header is damaged or filtered away, for the
    inputs (LiveInput) that share it. It looks only where a header should have
    been and was not: one packet after the last V8 header of the same input, or
    now and then on an input where nothing was heard for a while."""

    MISSED = 1.12                # packets after a header with none following
    QUIET = 2.0                  # seconds between looks at an unknown input
    LONG = 2.15                  # packets of sound a look takes
    LOUDER = 4.0                 # so much louder than at the last look: look now

    def __init__(self):
        self._receivers = {}     # by packet length
        self._heard = 0          # sample at which any input last had a header

    def heard(self, source, position, profile_code):
        self._heard = max(self._heard, position)

    def _open(self, frame):
        if frame not in self._receivers:
            try:
                self._receivers[frame] = v8.AnyReceiver(frame=frame)
            except (v8.V8Unavailable, OSError):
                self._receivers[frame] = None
        return self._receivers[frame]

    @staticmethod
    def _quietest(audio, parts=8):
        """Loudness of the quietest of some equal parts."""
        long = len(audio)//parts
        return min(float(np.sqrt(np.vdot(part, part)/part.size)) for part in
                   (audio[k*long:(k+1)*long] for k in range(parts)))

    def seek(self, source, audio, last, scanned):
        """-> (absolute start, scale, profile code) or None."""
        # On an input where nothing was heard yet only the usual packets are
        # looked for; the short ones once one of them was heard.
        frame = source.frame
        nominal = source.rate/P.PACKET_RATES[frame]
        code = source._profile_headers[-1][1] if last is not None else None
        locked = (last is not None and last[3] > 0 and code in v8.MODES.values() and
                  source.total-last[0] < 8*frame*last[1])
        if locked:
            packet = frame*last[1]
            due = last[0]+packet
            if (scanned < due+.12*packet or
                    source.total < due+self.MISSED*packet or
                    source._sought >= due+self.MISSED*packet):
                return None
            scale, begin = last[1], due-.04*packet
        else:
            packet = frame*nominal
            rate, since = source.rate, source.total-max(self._heard, source._sought)
            if len(audio) < self.LONG*packet or since < packet:
                return None
            # The first look is due as soon as there is enough to look at.
            due = not source._sought or since >= self.QUIET*rate
            if not due and self._heard and source.total-self._heard < self.QUIET*rate:
                return None
            # One into the silence before a signal must not put off the next.
            level = self._quietest(audio[-int(self.LONG*packet):])
            if level == 0 or not due and level < self.LOUDER*source._sought_level:
                return None
            scale, begin = nominal, source.total-self.LONG*packet
            source._sought_level = level
        source._sought = source.total
        receiver = self._open(frame)
        if receiver is None:
            return None
        origin = source.total-len(audio)
        cut = max(int(begin)-origin, 0)
        mono = np.asarray(audio[cut:], np.float64)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        found = receiver.find(mono, scale)
        if found is None:
            return None
        position = origin+cut+found[0]
        self._heard = max(self._heard, position)
        return max(position, 0.0), found[1], v8.MODES[frame]


class V8PacketReader:
    """Reads one packet per wake and remembers only the loop clock."""

    status_mode = v8.V8_MODE

    def __init__(self):
        self._receivers = {}         # by packet length
        self.problem = None          # why V8 cannot be read on this machine
        self.reset()

    def reset(self):
        self._frames = self._phase = None
        self.loop = None

    def _loop(self, details):
        # Length and phase take turns; a change of length ends the old clock.
        if details.loop_kind == v8.LOOP_FRAMES:
            if details.loop_field != self._frames:
                self._phase = None
            self._frames = details.loop_field
        elif details.loop_kind == v8.LOOP_PHASE:
            self._phase = details.loop_field
        else:
            self._frames = self._phase = None
        self.loop = (None if self._frames is None else P.LoopInfo.from_fields(
            self._frames, P.LOOP_NO_CLOCK if self._phase is None else self._phase))
        return self.loop

    def _open(self, frame=P.PULSE_FRAME):
        if frame not in self._receivers:
            self._receivers[frame] = None
            try:
                self._receivers[frame] = v8.AnyReceiver(frame=frame)
            except (v8.V8Unavailable, OSError) as exc:
                self.problem = str(exc)
                print({'status': 'v8_unavailable', 'reason': self.problem}, flush=True)
        return self._receivers[frame]

    @staticmethod
    def _reversed(audio, start, scale, frame=P.PULSE_FRAME):
        """A packet played backwards, turned round: (samples, its start)."""
        region = P.reverse_packet_region(audio, start, scale, frame=frame)
        if region is None:
            return None
        samples, origin = region
        return samples, len(samples)+origin-(start+frame*scale)

    def is_packet(self, audio, start, scale, direction, frame=P.PULSE_FRAME):
        """Does a V8 packet that can be read begin at this header hit?"""
        found = ((audio, start) if direction > 0 else
                 self._reversed(audio, start, scale, frame))
        receiver = self._open(frame) if found is not None else None
        return receiver is not None and receiver.is_packet(*found, scale)

    def decode(self, audio, hits, chosen, sample_rate, frame=P.PULSE_FRAME):
        """``hits``/``chosen``: LiveInput.pulse_hits tuples. -> results, info
        (a list of wire.Result, a dict of facts for the display); no results when
        no packet is complete yet. ``frame``: nominal samples in a packet."""
        start, scale, confidence, direction = chosen
        info = {'frames': 0, 'pulse_frames': 0, 'recovered': False,
                'playback_direction': direction}
        if direction < 0:
            found = self._reversed(audio, start, scale, frame)
            if found is None:
                return [], {**info, 'reverse_rejected': 'incomplete_candidate'}
            samples, start = found
        else:
            complete = [hit for hit in hits if hit[3] > 0 and
                        hit[0]+frame*hit[1] <= len(audio)+1.0]
            if not complete:
                return [], info
            start, scale, confidence, _ = max(complete, key=lambda hit: hit[0])
            samples = audio
        receiver = self._open(frame)
        if receiver is None:
            return [P.Result(0, 'lost', np.empty(0, np.float32), {
                'coded_status_mode': self.status_mode, 'displayable': False,
                'wire_profile': v8.PROFILE, 'v8_unavailable': self.problem})], info
        began = time.perf_counter()
        picture = receiver.picture(samples, start, scale)
        elapsed = (time.perf_counter()-began)*1000
        found = receiver.info
        diag = {
            'coded_status_mode': self.status_mode, 'wire_profile': v8.PROFILE,
            'pulse_confidence': float(confidence),
            'pulse_scale': float(scale), 'frame_scale': found['scale'],
            'frame_start': found['start'],
            'playback_direction': direction,
            'playback_speed': float(
                sample_rate/(P.PACKET_RATES[frame]*max(found['scale'], 1e-9))),
            'timing_delta_ppm': float((found['scale']/scale-1)*1e6),
            # The channel search saw this packet's end mark before it came here.
            'eof_marker': {'confirmed_by': 'status probe'},
            'v8_quality': 'V8 nothing readable',
            'metadata_valid': picture is not None, 'displayable': False}
        info.update(frames=1, pulse_frames=1,
                    diagnostics={'last_elapsed_ms': elapsed})
        if picture is None:
            return [P.Result(0, 'lost', np.empty(0, np.float32), diag)], info
        details = picture.details
        rows, cols = picture.shapes[0]
        shown = f'{cols} × {rows}, ' + (
            'everything arrived' if picture.parts == v8.PARTS else
            f'{picture.parts} of {v8.PARTS} parts arrived')
        diag.update(displayable=True,
                    v8_quality=(f'V8 {shown} · '
                                f'sound quality {picture.signal_db:.0f} dB'),
                    signal_db=picture.signal_db, source_index=details.source_index,
                    aspect_code=details.aspect_code,
                    aspect_screen=details.screen_aspect,
                    picture_ratio=details.ratio,
                    direction=details.direction, loop=self._loop(details),
                    parts=picture.parts,
                    display_grids=picture.shapes)
        return [P.Result(details.source_index+1, 'received', picture.values,
                         diag)], info
