"""V8 packets for the live receiver, in the shape its V7 results have.

The header search, the choice of channel, the sound guard, the viewer and the
meters are shared with V7; only reading the packet itself is different.
"""
import time

import numpy as np

from animation_modem import v7 as P
from animation_modem import v8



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
        self._receiver = None
        self._broken = False
        self._heard = 0          # sample at which any input last had a header

    def heard(self, source, position, profile_code):
        self._heard = max(self._heard, position)

    def _open(self):
        if self._receiver is None and not self._broken:
            try:
                v8.library(may_build=False)
                self._receiver = v8.Receiver()
            except (v8.V8Unavailable, OSError):
                self._broken = True
        return not self._broken

    @staticmethod
    def _quietest(audio, parts=8):
        """Loudness of the quietest of some equal parts."""
        long = len(audio)//parts
        return min(float(np.sqrt(np.vdot(part, part)/part.size)) for part in
                   (audio[k*long:(k+1)*long] for k in range(parts)))

    def seek(self, source, audio, last, scanned):
        """-> (absolute start, scale, profile code) or None."""
        nominal = source.rate/P.RATE
        code = source._profile_headers[-1][1] if last is not None else None
        locked = (last is not None and last[3] > 0 and code == v8.V8_MODE and
                  source.total-last[0] < 8*P.PULSE_FRAME*last[1])
        if locked:
            packet = P.PULSE_FRAME*last[1]
            due = last[0]+packet
            if (scanned < due+.12*packet or
                    source.total < due+self.MISSED*packet or
                    source._sought >= due+self.MISSED*packet):
                return None
            scale, begin = last[1], due-.04*packet
        else:
            packet = P.PULSE_FRAME*nominal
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
        if not self._open():
            return None
        origin = source.total-len(audio)
        cut = max(int(begin)-origin, 0)
        mono = np.asarray(audio[cut:], np.float64)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        found = self._receiver.find(mono, scale)
        if found is None:
            return None
        position = origin+cut+found[0]
        self._heard = max(self._heard, position)
        return max(position, 0.0), found[1], v8.V8_MODE


class V8PacketReader:
    """Reads one packet per wake and remembers only the loop clock."""

    status_mode = v8.V8_MODE

    def __init__(self):
        self._receiver = None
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

    def _open(self):
        if self._receiver is None and self.problem is None:
            try:
                v8.library(may_build=False)
                self._receiver = v8.Receiver()
            except (v8.V8Unavailable, OSError) as exc:
                self.problem = str(exc)
                print({'status': 'v8_unavailable', 'reason': self.problem}, flush=True)
        return self._receiver is not None

    @staticmethod
    def _reversed(audio, start, scale):
        """A packet played backwards, turned round: (samples, its start)."""
        region = P.reverse_packet_region(audio, start, scale)
        if region is None:
            return None
        samples, origin = region
        return samples, len(samples)+origin-(start+P.PULSE_FRAME*scale)

    def is_packet(self, audio, start, scale, direction):
        """Does a V8 packet that can be read begin at this header hit?"""
        found = (audio, start) if direction > 0 else self._reversed(audio, start, scale)
        return (found is not None and self._open() and
                self._receiver.is_packet(*found, scale))

    def decode(self, audio, hits, chosen, sample_rate):
        """``hits``/``chosen``: LiveInput.pulse_hits tuples. -> results, info
        as P.decode_pulse_stream gives them; no results when no packet is
        complete yet."""
        start, scale, confidence, direction = chosen
        info = {'frames': 0, 'pulse_frames': 0, 'recovered': False,
                'playback_direction': direction}
        if direction < 0:
            found = self._reversed(audio, start, scale)
            if found is None:
                return [], {**info, 'reverse_rejected': 'incomplete_candidate'}
            samples, start = found
        else:
            complete = [hit for hit in hits if hit[3] > 0 and
                        hit[0]+P.PULSE_FRAME*hit[1] <= len(audio)+1.0]
            if not complete:
                return [], info
            start, scale, confidence, _ = max(complete, key=lambda hit: hit[0])
            samples = audio
        self._open()
        if self.problem is not None:
            return [P.Result(0, 'lost', np.empty(0, np.float32), {
                'coded_status_mode': self.status_mode, 'displayable': False,
                'wire_profile': v8.PROFILE, 'v8_unavailable': self.problem})], info
        began = time.perf_counter()
        picture = self._receiver.picture(samples, start, scale)
        elapsed = (time.perf_counter()-began)*1000
        found = self._receiver.info
        diag = {
            'coded_status_mode': self.status_mode, 'profile_mode': self.status_mode,
            'wire_profile': v8.PROFILE, 'slices': False,
            'pulse_confidence': float(confidence),
            'pulse_scale': float(scale), 'frame_scale': found['scale'],
            'frame_start': found['start'],
            'playback_direction': direction,
            'playback_speed': float(sample_rate/(P.RATE*max(found['scale'], 1e-9))),
            'timing_delta_ppm': float((found['scale']/scale-1)*1e6),
            # The channel search saw this packet's end mark before it came here.
            'eof_marker': {'confirmed_by': 'status probe'},
            'head_confidence': 0.0, 'head_coverage': 0.0,
            'v8_quality': 'V8 nothing readable',
            'encoding_name': 'v8', 'noise': None,
            'metadata_valid': picture is not None, 'displayable': False}
        info.update(frames=1, pulse_frames=1,
                    diagnostics={'last_elapsed_ms': elapsed})
        if picture is None:
            return [P.Result(0, 'lost', np.empty(0, np.float32), diag)], info
        details = picture.details
        # 0 dB is noise only, 30 dB a good tape; the picture shrinks in between.
        quality = min(max(picture.signal_db/30, 0.0), 1.0)
        rows, cols = picture.shapes[0]
        shown = f'{cols} × {rows}, ' + (
            'everything arrived' if picture.finest else
            f'finest detail lost, {round(100*picture.detail)} % of the rest')
        diag.update(displayable=True, head_confidence=quality, head_coverage=quality,
                    v8_quality=(f'V8 {shown} · '
                                f'sound quality {picture.signal_db:.0f} dB'),
                    signal_db=picture.signal_db, source_index=details.source_index,
                    aspect_code=details.aspect_code,
                    aspect_screen=details.screen_aspect,
                    picture_ratio=details.ratio,
                    direction=details.direction, loop=self._loop(details),
                    display_grids=picture.shapes, v8_detail=round(picture.detail+picture.finest, 2),
                    finished_pixels=True)
        return [P.Result(details.source_index+1, 'received', picture.values,
                         diag)], info
