"""Live V7 receive input: polarity-corrected storage, a minimal rolling
buffer, and an honest incoming frame rate.

No audio device, threads or UI live here; tools/v7_live.py feeds captured
blocks in and decodes what take() hands back.  Keeping the policy here makes
it testable without sounddevice.

Sample rate. Everything here is measured in captured samples. The scale read
from a header is capture_rate / (48 kHz x playback_speed); its accepted bounds
are multiplied by capture_rate / 48 kHz, preserving the same playback-speed
range on every device. Frame-sized lengths below use the raw captured-sample
scale. Only incoming_fps() needs the real rate to convert samples to seconds.

Buffer policy.  A packet is decoded when its own end marker is in, so one
complete packet is all a decode needs; two frames of audio at the current
playback speed plus a small guard always hold it.  Display latency is set by
the packet's own length, not by how much history is kept, so keeping more
only costs CPU.  While unlocked (start-up, after repeated failures) the frame
length is unknown, so the buffer allows the slowest accepted speed instead.
"""
from collections import deque

import numpy as np

from animation_modem import transport3 as PULSE
from animation_modem.v7 import (EOF_MARKER_LENGTH, EOF_MARKER_OFFSET,
                                EOF_SEARCH_FRACTION, META_SYMBOL, PULSE_FRAME,
                                RATE, _magnitude_peak, _magnitude_percentile,
                                _measure_eof_marker, _mono_gain,
                                leg_polarity, pulse_frame_profile_hits,
                                pulse_sample_scale_bounds)

GUARD_FRAMES = .25          # header, timing tolerance and block granularity
UNLOCK_AFTER = 3            # failed decodes before the frame length is forgotten
RATE_WINDOW_S = 2.0         # averaging window for displayed rates
RATE_STALE_S = 1.0          # a rate with no event this long reads 0
# A header is found only if SYNC_LEN + META_SYMBOL + 32 samples follow its
# scan point; successive incoming scans overlap by a little more than that.
_HEADER_OVERLAP = PULSE.SYNC_LEN + META_SYMBOL + 64
# A forward packet is complete when its end marker is in.  The marker starts
# EOF_MARKER_OFFSET after the header and the decoder looks for it within
# _EOF_RADIUS either side of that, all in units of the packet's own scale.
_EOF_RADIUS = max(12.0, EOF_SEARCH_FRACTION*PULSE_FRAME)
# A forward header closer than this fraction of a packet after the last one
# lies inside that packet (see LiveInput._inside_previous_packet).
_PACKET_SPAN_MARGIN = .9
# While packets keep coming, a header less clear than this whose speed or
# direction is another one is taken for picture data (see _is_stray), until no
# packet has begun for this many. Real headers read .9 and more, stray ones
# about half; one that is only damaged still has its stream's speed.
_CLEAR_HEADER = .75
_STREAM_GOES_ON = 2.3
_SAME_SPEED = .1
# The audio by which a marker anywhere in that search must have arrived: a
# packet with no marker found by then is handed over all the same.
_PACKET_DEADLINE = EOF_MARKER_OFFSET + EOF_MARKER_LENGTH + _EOF_RADIUS + 1.0
# Samples (at the packet's scale) kept before a decoded packet's end: the
# next packet starts there, and its header is re-measured from 8 samples
# ahead of that. In warbling sound a header can read 2% slower than its packet
# runs, which puts that end as far into the next packet.
_FLUSH_LEAD = 16.0 + .02*PULSE_FRAME
# A header this close to where the last packet ended, at this nearly the same
# scale, continues a steady stream (see LiveInput._mid_packet).
_STEADY_START = 8.0         # samples at the packet's scale
_STEADY_SCALE = .02
# Input leveler. Once packets are found, the gain is set from each complete
# packet's own header and EOF: their peak is put LEVEL_TARGET under full
# scale, so they are never pushed into clipping, and nothing else (picture
# data, saturation, noise) steers it. Until a header is found, the loudest
# LEVEL_PERCENTILE of the newest frame is put where the data's peaks would
# sit under that framing, so a quiet input is raised far enough for its
# headers to be detected.
LEVEL_TARGET = PULSE.HEADER_ARRIVAL_PEAK   # header/EOF peak, -1 dBFS
LEVEL_SEARCH_TARGET = LEVEL_TARGET*10**(-1.5/20)
LEVEL_PERCENTILE = 99.5
LEVEL_FRAMED_FRAMES = 4     # frames without a framed packet: search again
GAIN_MIN, GAIN_MAX = .5, 32.0
GAIN_RISE = 1.5                           # per frame; reductions are immediate


def windowed_rate(times, now, window=RATE_WINDOW_S, stale=RATE_STALE_S):
    """Events per second over the last `window` seconds of `times`.

    Uses the span between the first and last event in the window, so it is
    exact for a steady stream, and reads 0 once no event arrived for `stale`
    seconds (instead of freezing at the last value).
    """
    times = list(times)          # one atomic copy: another thread may append
    if not times or now - times[-1] > stale:
        return 0.0
    recent = [t for t in times if times[-1] - t <= window]
    if len(recent) < 2 or recent[-1] <= recent[0]:
        return 0.0
    return (len(recent)-1)/(recent[-1]-recent[0])


def select_packet_hit(hits, audio_start=0, decoded_through=None):
    """The pulse hit whose packet a wake should decode, or None.

    `hits` are LiveInput.pulse_hits() tuples ``(start, scale, confidence,
    direction)`` with `start` relative to the audio that begins at absolute
    sample `audio_start`; `decoded_through` is the absolute arrival of the
    last hit already handed to a decoder.

    The newest hit is normally right. A reversed hit marks a packet that is
    already complete, since its preamble arrives last. A forward hit marks a
    packet that has only begun, and the forward decoder then decodes the
    forward packet before it. At a reverse-to-forward turn-around the last
    reversed preamble and the first forward preamble are adjacent, so both
    usually arrive in the same wake. The forward hit then has no complete
    forward packet before it, and choosing it would skip the intact reversed
    packet. Choose that reversed packet instead, unless it was already
    decoded.
    """
    if not hits:
        return None
    ordered = sorted(hits, key=lambda hit: hit[0])
    newest = ordered[-1]
    if newest[3] > 0 and len(ordered) > 1:
        previous = ordered[-2]
        arrival = int(round(audio_start+previous[0]))
        if previous[3] < 0 and (decoded_through is None or
                                arrival > decoded_through):
            return previous
    return newest


class DirectionStreak:
    """Confirm playback direction after two distinct validated arrivals."""

    def __init__(self, confirmed=None):
        if confirmed not in (None, -1, 1):
            raise ValueError('confirmed direction must be +1, -1 or None')
        self.confirmed = confirmed
        self.candidate = None
        self.streak = 0
        self.last_arrival = None

    def observe(self, arrival, direction, validated):
        """Return ``(confirmed_direction, switched)`` for an arrival.

        Capture position is the identity: seeing the same region in an
        overlapping rolling window does not advance the streak, while a replay
        at a later capture position is a new arrival even with the same source
        index.
        """
        arrival, direction = int(arrival), int(direction)
        if direction not in (-1, 1):
            raise ValueError('direction must be +1 or -1')
        if self.last_arrival is not None and arrival <= self.last_arrival:
            return self.confirmed, False
        self.last_arrival = arrival
        if not validated:
            self.candidate = None
            self.streak = 0
            return self.confirmed, False
        if direction == self.confirmed:
            self.candidate = None
            self.streak = 0
            return self.confirmed, False
        if direction == self.candidate:
            self.streak += 1
        else:
            self.candidate = direction
            self.streak = 1
        if self.streak >= 2:
            self.confirmed = direction
            self.candidate = None
            self.streak = 0
            return self.confirmed, True
        return self.confirmed, False


class LiveInput:
    """Rolling live input.  Feed blocks with add(); take() returns audio to
    decode exactly when a packet is complete: its header and its end marker
    are both in.  Nothing after the end marker is waited for, so the last
    packet of an input is decoded like any other and decode cycles follow
    the wire rather than the capture block size; call decoded() after each
    decode."""

    def __init__(self, decode_history=1, decode_batch=1, rate=RATE,
                 direction='auto'):
        if direction not in ('auto', 'forward', 'reverse'):
            raise ValueError(f'unknown playback direction {direction!r}')
        self.decode_history = max(1, int(decode_history))
        self.decode_batch = max(1, int(decode_batch))
        self.rate = float(rate)
        self.direction = direction
        self.min_scale, self.max_scale = pulse_sample_scale_bounds(self.rate)
        # Two hits closer than half the shortest accepted frame are the same.
        self._same_header = PULSE_FRAME*self.min_scale/2
        self.polarity = 1          # right-leg sign applied to stored input
        # Raw captured-sample scale: capture_rate/(48 kHz x playback speed).
        self.scale = None
        self.total = 0             # samples ever stored (absolute clock)
        self._blocks = []
        self._judged_to = 0        # absolute sample up to which polarity was judged
        self._scan_from = 0        # absolute sample where the next header scan starts
        self._pending = 0          # packets completed since the last take()
        # Forward headers whose packets are not complete yet: (start, scale).
        self._awaiting = deque()
        # Absolute sample where the newest packet handed over ended (its end
        # marker was found): once it is decoded, nothing before this is kept.
        self._flush_to = None
        # (end, scale) of the last packet whose end marker was found, and the
        # absolute sample the packet now arriving ends at when it follows on.
        self._last_end = None
        self._packet_until = None
        # Where the last end marker found really ends (absolute).
        self._mark_end = None
        self._whole = None         # start of a packet already seen to be whole
        # Absolute frame start, measured scale, pulse confidence and playback
        # direction. The live
        # decoder consumes these anchors so it need not scan this same window
        # for headers a second time.
        self._headers = deque(maxlen=256)
        self._profile_headers = deque(maxlen=256)
        self._header_walls = deque(maxlen=256)
        # Leveler gain applied to header scans; the receiver decodes with the
        # same gain so its own anchor re-check sees the same levels.
        self.gain = 1.0
        self._leveled_to = 0       # absolute sample of the last level update
        self._framed_to = None     # absolute end of the last packet levelled
        # Optional: finds a packet whose header is damaged by the rest of it
        # (tools/v8_receiver.py HeaderlessFinder). V7 has none.
        self.finder = None
        self._sought = 0           # absolute sample of the last such search
        self._sought_level = 0.0   # and how loud its quietest part was

    # ------------------------------------------------------------ buffer
    def span(self):
        """Samples in one frame at the current speed (slowest speed if unknown)."""
        return PULSE_FRAME*(self.scale if self.scale else self.max_scale)

    def _scaled(self, samples):
        """A nominal (48 kHz, 1x) length at the current frame scale."""
        return samples*(self.scale if self.scale else self.max_scale)

    def cap(self):
        return int(self.span()*(1 + self.decode_history + GUARD_FRAMES))

    def buffered(self):
        return sum(len(block) for block in self._blocks)

    def audio_snapshot(self):
        """Return the current rolling samples without advancing packet state."""
        if not self._blocks:
            return None
        if len(self._blocks) == 1:
            return self._blocks[0]
        return np.concatenate(self._blocks)

    def reset(self):
        """Discontinuity (dropped input block): never stitch across it."""
        self._blocks.clear()
        self._judged_to = self._scan_from = self.total
        self._pending = 0
        self._awaiting.clear()
        self._flush_to = None
        self._last_end = self._packet_until = None
        self.scale = None
        self._headers.clear()
        self._profile_headers.clear()
        self._header_walls.clear()

    def add(self, block):
        """Store one captured block (a private copy), polarity-corrected."""
        if self.polarity < 0 and block.ndim == 2 and block.shape[1] == 2:
            block[:, 1] *= -1
        self._blocks.append(block)
        self.total += len(block)

    def take(self, now):
        """Audio to decode now, or None until a packet is complete.

        Mid-packet in a steady stream there is nothing to do (_mid_packet).
        Otherwise a call judges polarity on the newest audio, scans only the audio
        not scanned yet for headers, and trims the buffer to two frames plus
        the guard, so memory and per-call work stay bounded with no signal.
        """
        if not self._blocks or self._mid_packet():
            return None
        audio = (self._blocks[0] if len(self._blocks) == 1
                 else np.concatenate(self._blocks))
        self._judge_polarity(audio)
        self._update_level(audio)
        self._skip_whole_packet(audio)
        self._pending += self._count_headers(audio, now)
        self._pending += self._count_complete(audio)
        if (self._headers and
                self.total - self._headers[-1][0] >
                2*self._scaled(PULSE_FRAME)):
            self.scale = None                  # lost the stream: unlock
        cap = self.cap()
        if len(audio) > cap:
            audio = audio[-cap:]
        self._blocks = [audio]
        if self._pending < self.decode_batch:
            self._follow_on()
            return None
        self._pending = 0
        self._follow_on()
        return audio

    def _mid_packet(self):
        """True while a steady stream's next packet is still arriving.

        Its header has been read, it starts where the last whole packet ended
        and at the same scale, so nothing can be complete before its own
        length is in (_marker_in asks for exactly that). Until then a call
        would only look at picture data: the blocks wait and are examined
        together. Anything else (first packets, a dropout, a splice, a speed
        change, reversed play) is looked at block by block."""
        return (self._packet_until is not None and
                self.total+1.0 < self._packet_until)

    def _skip_whole_packet(self, audio):
        """When the packet waited for has arrived with its end marker, its
        body holds no header: search on from its end. Otherwise all of it is
        searched, since a splice may have put another packet's header there."""
        if self._packet_until is None:
            return
        start, scale = self._awaiting[0]
        if self._marker_in(audio, start-(self.total-len(audio)), scale):
            self._whole = start
            self._scan_from = max(self._scan_from,
                                  int(min(self._packet_until, self._mark_end) -
                                      _FLUSH_LEAD*scale))

    def _follow_on(self):
        """Whether the packet now arriving continues a steady stream."""
        self._packet_until = None
        if len(self._awaiting) != 1 or self._last_end is None or self._pending:
            return
        start, scale = self._awaiting[0]
        end, last_scale = self._last_end
        if (abs(start-end) <= _STEADY_START*scale and
                abs(scale/last_scale-1) <= _STEADY_SCALE):
            self._packet_until = start+PULSE_FRAME*scale

    def decoded(self):
        """After a decode drop the packet that was decoded: a packet is its
        header to its end marker, and nothing of it is needed for the next
        one.  What is kept starts where that packet ended (less the few
        samples the next header's first edge is measured from).  When no
        end marker was found, or the packet was reversed, keep one frame
        plus the guard as before."""
        if not self._blocks:
            return
        audio = self._blocks[-1] if len(self._blocks) == 1 else np.concatenate(self._blocks)
        if self._flush_to is not None:
            lead = _FLUSH_LEAD*(self.scale if self.scale else 1.0)
            cut = int(self._flush_to-lead-(self.total-len(audio)))
            self._flush_to = None
            self._blocks = [audio[max(cut, 0):]]
            return
        keep = int(self.span()*(self.decode_history + GUARD_FRAMES))
        self._blocks = [audio[-keep:]] if len(audio) > keep else [audio]

    def pulse_hits(self, audio):
        """Pulse anchors as ``(start, scale, confidence, direction)``."""
        start = self.total-len(audio)
        return tuple((position-start, scale, confidence, direction)
                     for position, scale, confidence, direction in self._headers
                     if start <= position < self.total)

    def pulse_profile_hits(self, audio):
        """Pulse anchors as ``(start, profile_code)`` within `audio`."""
        start = self.total-len(audio)
        return tuple((position-start, profile_code)
                     for position, profile_code in self._profile_headers
                     if start <= position < self.total)

    def pulse_starts(self, audio):
        """Pulse anchors in `audio`, as ``(start, scale, confidence)``.

        Keep the legacy forward-only interface for the existing decoder.
        """
        return tuple((position, scale, confidence)
                     for position, scale, confidence, direction
                     in self.pulse_hits(audio) if direction > 0)

    # ------------------------------------------------------------ polarity
    def _judge_polarity(self, audio):
        """Stored audio is already corrected, so a strongly negative L/R
        correlation over the newest frame means the correction is now wrong
        (a rewire or new tape): toggle it and re-flip the audio not judged
        before -- all of it at start-up, at least that newest frame.  Audio
        already judged correct is left alone."""
        # Before pulse acquisition, use a one-wire-frame-sized observation at
        # the device clock. Waiting for the maximum allowed slow frame would
        # postpone polarity detection by up to 8.2 seconds and cancel the M-only
        # acquisition signal on a reversed stereo leg.
        frame_scale = self.scale if self.scale else self.rate/RATE
        frame = int(PULSE_FRAME*frame_scale)
        if len(audio) >= frame//2 and leg_polarity(audio[-frame:], 1) < 0:
            self.polarity = -self.polarity
            judged = self._judged_to - (self.total - len(audio))
            audio[max(min(judged, len(audio) - frame), 0):, 1] *= -1
        self._judged_to = self.total

    # ------------------------------------------------------------ level
    def _update_level(self, audio):
        """Before packets are found (or when they have stopped), once per frame
        of new audio, move the gain toward putting the loudest 0.5% of the
        newest frame where the data's peaks sit: slow rise, immediate
        reduction. This is what lets a quiet input be raised far enough for
        its headers to become detectable. Once packets are found,
        _level_from_packet sets the gain instead. A reset keeps the gain: an
        input gap does not change the input level."""
        frame = int(self._scaled(PULSE_FRAME) if self.scale
                    else PULSE_FRAME*self.rate/RATE)
        if self.total-self._leveled_to < frame or len(audio) < frame:
            return
        self._leveled_to = self.total
        if (self._framed_to is not None and
                self.total-self._framed_to < LEVEL_FRAMED_FRAMES*frame):
            return
        peak = _magnitude_percentile(audio[-frame:], LEVEL_PERCENTILE)
        self._set_gain(LEVEL_SEARCH_TARGET/max(peak, 1e-6))

    def _set_gain(self, desired):
        desired = float(np.clip(desired, GAIN_MIN, GAIN_MAX))
        self.gain = (min(desired, self.gain*GAIN_RISE)
                     if desired > self.gain else desired)

    def _level_from_packet(self, audio, start, scale, marker_found):
        """Set the gain from one complete packet's own header and EOF: their
        peak goes to LEVEL_TARGET. `start` is the packet's start in `audio`,
        which is the raw (unlevelled) capture."""
        header_lo = int(np.ceil(start+16*scale))
        header_hi = int(np.floor(start+(16+len(PULSE.PREAMBLE))*scale))
        if header_lo < 0 or header_hi > len(audio):
            return
        peak = _magnitude_peak(_mono_gain(audio[header_lo:header_hi],
                                          np.float32(1.0)))
        if marker_found:
            eof_lo = int(np.floor(start+EOF_MARKER_OFFSET*scale))
            eof_hi = min(len(audio),
                         int(np.ceil(start+PULSE_FRAME*scale))+1)
            if 0 <= eof_lo < eof_hi:
                peak = max(peak, _magnitude_peak(_mono_gain(
                    audio[eof_lo:eof_hi], np.float32(1.0))))
        if peak <= 0:
            return
        self._set_gain(LEVEL_TARGET/peak)
        self._framed_to = self.total

    # ------------------------------------------------------------ incoming
    def _count_headers(self, audio, now):
        """New headers in the audio not scanned yet.  A header is accepted
        only once enough audio follows it for the decoder to use it; one
        closer to the end is left for the next (overlapping) scan."""
        start = self.total - len(audio)
        begin = max(self._scan_from - start, 0)
        # The decoder's own header scan needs SYNC_LEN + META_SYMBOL + 32
        # samples after a header's scan point regardless of scale, and the
        # header itself grows with scale: honour whichever is longer.
        overlap = max(self._scaled(_HEADER_OVERLAP), _HEADER_OVERLAP)
        if self.finder is not None and self.direction != 'reverse':
            self._seek(audio, now)
        found = 0
        pulse_mono = _mono_gain(audio[begin:], np.float32(self.gain))
        for frame_start, scale, confidence, direction, profile_code in self._hits(
                pulse_mono, start+begin):
            position = start + begin + frame_start
            if position < 0 and position >= -scale:
                # The shaped packet's first measured crossing can extrapolate
                # a fraction of one capture sample before sample zero.
                position = 0.0
            if direction > 0:
                # Keep the scan history sized for the slowest possible
                # preamble, but don't make ordinary-speed forward packets
                # wait for that worst-case duration before they become
                # decodable. The pulse fit has already measured this packet's
                # actual scale.
                ready_overlap = max(float(scale)*_HEADER_OVERLAP,
                                    float(_HEADER_OVERLAP))
                if position > self.total-ready_overlap:
                    break
            elif position+PULSE_FRAME*scale > self.total+1.0:
                # A reversed header arrives at the packet's trailing edge.
                # Wait until its complete predicted interval is retained.
                continue
            if (self._headers and
                    position - self._headers[-1][0] < self._same_header):
                continue
            self._headers.append((position, float(scale), float(confidence),
                                  int(direction)))
            self._profile_headers.append((position, profile_code))
            self._header_walls.append(now)
            self.scale = float(scale)
            if self.finder is not None and confidence >= _CLEAR_HEADER:
                self.finder.heard(self, position, profile_code)
            if direction > 0:
                # A forward header starts a packet: it is decoded when its
                # end marker has arrived (_count_complete).
                self._awaiting.append((float(position), float(scale)))
            else:
                # A reversed header arrives last: its packet is complete.
                found += 1
        self._scan_from = max(self._scan_from, int(self.total - overlap))
        return found

    def _seek(self, audio, now):
        """A packet with no readable header, found by what else is in it."""
        last = self._headers[-1] if self._headers else None
        found = self.finder.seek(self, audio, last, self._scan_from)
        if found is None:
            return
        position, scale, profile_code = found
        if last is not None and position-last[0] < self._same_header:
            return
        self._headers.append((position, scale, .9, 1))
        self._profile_headers.append((position, profile_code))
        self._header_walls.append(now)
        self.scale = scale
        self._awaiting.append((position, scale))

    def _hits(self, mono, origin):
        """Header hits in ``mono`` (absolute sample ``origin`` onward).

        The search skips one packet ahead after each hit. A hit that is only
        picture data (_inside_previous_packet) must not hide the real header
        behind it, so the search resumes right after such a hit instead."""
        offset = 0
        while True:
            for hit in pulse_frame_profile_hits(
                    mono[offset:], sample_rate=self.rate,
                    direction=self.direction):
                position = offset+hit[0]
                stray = self._is_stray(origin+position, *hit[1:4])
                if stray or self._inside_previous_packet(origin+position, hit[2], hit[3]):
                    # A reversed header is at the end of its packet.
                    header = position+(16 if hit[3] > 0 else
                                       PULSE_FRAME-PULSE.SYNC_LEN//2)*hit[1]
                    offset = max(offset+1, int(header)+1)
                    break
                yield (position, *hit[1:])
            else:
                return

    def _is_stray(self, position, hit_scale, confidence, direction):
        """True for an unclear header at another speed or in the other
        direction than the packets that are arriving. Taken for real, it would
        end a stream whose own headers a filter has damaged and whose packets
        are found without them (HeaderlessFinder)."""
        if confidence >= _CLEAR_HEADER or not self._headers:
            return False
        last, scale, last_confidence, last_direction = self._headers[-1]
        if last_confidence < _CLEAR_HEADER:
            return False
        if direction <= 0:
            position += PULSE_FRAME*hit_scale      # where its header is
        return (abs(position-last) < _STREAM_GOES_ON*PULSE_FRAME*scale and
                ((direction > 0) != (last_direction > 0) or
                 abs(hit_scale/scale-1) > _SAME_SPEED))

    def _inside_previous_packet(self, position, confidence, direction):
        """True for a weaker forward header inside the packet the last
        forward header started. A rescan that begins mid-packet can read a
        stretch of picture data as a preamble (a confidence of about 0.5,
        where real ones read 0.99); the real next header can only come a
        whole packet later. Tape speed drift is far inside the margin.
        A stronger header there is kept: then the earlier one was false."""
        if direction <= 0 or not self._headers:
            return False
        last, scale, last_confidence, last_direction = self._headers[-1]
        if last_direction <= 0:
            return False
        inside = position-last < PULSE_FRAME*scale*_PACKET_SPAN_MARGIN
        return inside and confidence < last_confidence

    def _count_complete(self, audio):
        """Forward packets whose end marker has arrived since the last call.

        A packet is complete when its own end marker is found in the audio,
        looked for where the decoder will look, at the packet's own scale;
        nothing after the marker is waited for, at any playback speed.  A
        packet whose marker has not appeared by the far edge of that search
        (a dropout took it), or whose successor's header has arrived first
        (a splice cut it short), is handed over all the same: the decoder
        has its own ways to end such a packet."""
        ready = 0
        origin = self.total-len(audio)
        while self._awaiting:
            start, scale = self._awaiting[0]
            found = (start == self._whole or
                     self._marker_in(audio, start-origin, scale))
            if (not found and len(self._awaiting) == 1 and
                    self.total < start+_PACKET_DEADLINE*scale):
                break
            self._awaiting.popleft()
            # Only a packet whose own marker was found has a known end.
            end = start+PULSE_FRAME*scale
            self._last_end = (end, scale) if found else None
            # On tape whose speed drifts, the packet can end well before its
            # header's speed says; the next one starts where it really ends.
            self._flush_to = min(end, self._mark_end) if found else None
            self._level_from_packet(audio, start-origin, scale, found)
            ready += 1
        return ready

    def _marker_in(self, audio, start, scale):
        """Whether the end marker of the packet at `start` in `audio` is in."""
        first = start+(EOF_MARKER_OFFSET-_EOF_RADIUS)*scale
        # Too early to hold a marker, or the packet's own last samples (by
        # its header's scale) are not all in yet: the marker's final run
        # is counted from its last edge, a few samples before the packet
        # ends, and everything that reads the packet wants the whole of it.
        if (len(audio) < first+EOF_MARKER_LENGTH*scale or
                len(audio)+1.0 < start+PULSE_FRAME*scale):
            return False
        # Only the stretch the search covers is levelled and examined.
        # From the packet's header on: the mark is judged against it.
        cut = max(0, int(start)-8)
        window = _mono_gain(audio[cut:], np.float32(self.gain))
        mark = _measure_eof_marker(window, start-cut, scale)
        if mark is None:
            return False
        self._mark_end = self.total-len(audio)+cut+mark['end']
        return True

    def incoming_fps(self, now):
        """Readable frames per second arriving on the input.

        Measured on the audio sample clock between detected headers, so it
        is the wire rate as captured (12.245 fps at 1x, scaled by playback
        speed) and drops when headers are unreadable.  Reads 0 once no header
        was seen for RATE_STALE_S of wall time.
        """
        walls = list(self._header_walls)
        headers = [header[0] for header in self._headers]
        if not walls or not headers or now - walls[-1] > RATE_STALE_S:
            return 0.0
        return windowed_rate([p/self.rate for p in headers], headers[-1]/self.rate)
