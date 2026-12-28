"""V8 packets for the live receiver, in the shape its V7 results have.

The header search, the choice of channel, the sound guard, the viewer and the
meters are shared with V7; only reading the packet itself is different.
"""
import time

import numpy as np

from animation_modem import v7 as P
from animation_modem import v8

# Coded grids on each side: 1-2 basic picture, 3-5 what tape carries, and the
# quiet set for clean copies.
GRIDS = 5
STAGE_TEXT = ('nothing readable', 'basic picture', 'tape picture', 'full picture')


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

    def decode(self, audio, hits, chosen, sample_rate):
        """``hits``/``chosen``: LiveInput.pulse_hits tuples. -> results, info
        as P.decode_pulse_stream gives them; no results when no packet is
        complete yet."""
        start, scale, confidence, direction = chosen
        info = {'frames': 0, 'pulse_frames': 0, 'recovered': False,
                'playback_direction': direction}
        if direction < 0:
            region = P.reverse_packet_region(audio, start, scale)
            if region is None:
                return [], {**info, 'reverse_rejected': 'incomplete_candidate'}
            samples, origin = region
            start = len(samples)+origin-(start+P.PULSE_FRAME*scale)
        else:
            complete = [hit for hit in hits if hit[3] > 0 and
                        hit[0]+P.PULSE_FRAME*hit[1] <= len(audio)+1.0]
            if not complete:
                return [], info
            start, scale, confidence, _ = max(complete, key=lambda hit: hit[0])
            samples = audio
        if self._receiver is None and self.problem is None:
            try:
                v8.library(may_build=False)
                self._receiver = v8.Receiver()
            except (v8.V8Unavailable, OSError) as exc:
                self.problem = str(exc)
                print({'status': 'v8_unavailable', 'reason': self.problem}, flush=True)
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
            'head_confidence': found['main_grids']/GRIDS,
            'head_coverage': found['main_grids']/GRIDS,
            'v8_grids': (found['main_grids'], found['quiet_grids']),
            'v8_quality': (f'V8 {STAGE_TEXT[picture.stages if picture else 0]} · '
                           f'{found["main_grids"]}+{found["quiet_grids"]} of 5+5'),
            'encoding_name': 'v8', 'noise': None,
            'metadata_valid': picture is not None, 'displayable': False}
        info.update(frames=1, pulse_frames=1,
                    diagnostics={'last_elapsed_ms': elapsed})
        if picture is None:
            return [P.Result(0, 'lost', np.empty(0, np.float32), diag)], info
        details = picture.details
        diag.update(displayable=True, source_index=details.source_index,
                    aspect_code=details.aspect_code,
                    aspect_screen=details.screen_aspect,
                    direction=details.direction, loop=self._loop(details),
                    display_grids=picture.shapes, v8_stage=picture.stages,
                    finished_pixels=True)
        return [P.Result(details.source_index+1, 'received', picture.values,
                         diag)], info
