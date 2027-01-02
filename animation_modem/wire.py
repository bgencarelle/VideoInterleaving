"""What every packet has around its picture: the timing, the header search, the
end mark, the picture shapes that have a code, the loop clock, and the change of
speed. The picture itself is V8's (animation_modem/v8.py, docs/V8.md).

No display, settings or audio device is imported here.
"""
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numba import njit

from animation_modem import transport3 as PULSE
from animation_modem.resampling import shape_emission, speed_resample
from animation_modem.input_kernels import (_magnitude_peak, _magnitude_percentile,
                                           _mono_gain)

# ------------------------------------------------------------------ timing
RATE = 48000
# One packet: the header (288 samples), then the picture's sound with the end mark
# at the start of its last 32 samples. 12.245 packets, so pictures, a second.
PULSE_FRAME = 3920
PULSE_FPS = RATE/PULSE_FRAME
# What the header's ID says: a packet's length, and the sample rate it is made for.
# Any other ID, or none, goes by what was heard before.
FAST_FRAME, FAST_RATE = 1470, 44100       # exactly 30 a second
PACKET_LENGTHS = {PULSE.V8_MODE: PULSE_FRAME, PULSE.V8_FAST_MODE: FAST_FRAME}
PACKET_RATES = {PULSE_FRAME: RATE, FAST_FRAME: FAST_RATE}


def packet_length(mode, otherwise=PULSE_FRAME):
    return PACKET_LENGTHS.get(mode, otherwise)


def packet_fps(frame=PULSE_FRAME):
    """Packets, so pictures, a second at 1x."""
    return PACKET_RATES[frame]/frame


EOF_MARKER_RUNS = (4, 8, 6, 6)
EOF_MARKER_LENGTH = sum(EOF_MARKER_RUNS)
EOF_MARKER_PREFIX = 0           # its edges are round: the last 8 samples are their tail


def eof_marker_offset(frame=PULSE_FRAME):
    return frame-32+EOF_MARKER_PREFIX


EOF_MARKER_OFFSET = eof_marker_offset()

EOF_MARKER_LEVELS = (1, -1, 1, -1)
EOF_MARKER_EDGES = np.cumsum(EOF_MARKER_RUNS[:-1], dtype=float)-.5

# Fractions of the level the packet's header arrived at (_header_level).
EOF_MARKER_MIN_LEVEL = .6       # every run of the mark must reach this
EOF_HEADER_PERCENTILE = 90      # of the header word's magnitude: its plateau
EOF_MARKER_RUNS_ARRAY = np.asarray(EOF_MARKER_RUNS, dtype=np.float64)
EOF_SEARCH_FRACTION = .012

# Pulse scale bounds are relative to the 48 kHz reference geometry. A capture
# at another sample rate observes raw sample scales multiplied by rate/RATE.
PULSE_MIN_SCALE = .25
PULSE_MAX_SCALE = 100.0   # 0.01x playback; inverse scale sets LiveInput's bound
MIN_PLAYBACK_SPEED = .25
MAX_PLAYBACK_SPEED = 4.0


def pulse_sample_scale_bounds(sample_rate=RATE):
    """Bounds for pulse scales measured in the capture's sample coordinates.

    The scale limits describe playback relative to the 48 kHz wire geometry.
    A different capture rate changes the number of input samples per packet,
    not the admissible playback-speed range. The current range is 0.01x--4x.
    """
    sample_rate = float(sample_rate)
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError('sample_rate must be finite and positive')
    factor = sample_rate/RATE
    return PULSE_MIN_SCALE*factor, PULSE_MAX_SCALE*factor


def speed_pulse_stream(audio, speed=1.0, rate=RATE, frame=PULSE_FRAME):
    """Speed each pulse packet independently, preserving preamble boundaries."""
    audio = np.asarray(audio, np.float32)
    if len(audio) % frame:
        raise ValueError('pulse stream length must contain complete packets')
    return np.concatenate([
        speed_resample(audio[start:start+frame], rate, speed, PACKET_RATES[frame])
        for start in range(0, len(audio), frame)
    ])

# The high bit of each pair is orientation; square ignores it.
ASPECT_RATIOS = (1., 4/3, 3/2, 16/9, 1., 3/4, 2/3, 9/16)
ASPECT_NAMES = ('1:1', '4:3', '3:2', '16:9',
                '1:1', '3:4', '2:3', '9:16')
INDEX_DOWN = 0x8000             # index field flag: the loop is counting down
MAX_SOURCE_INDEX = 0x7ffe       # 32766: the index field keeps 15 bits
LOOP_ONE_WAY = 0x8000           # loop field flag: 0,1..N-1,0,1.. (no ping-pong)
LOOP_NO_CLOCK = 0xFFFF          # p value: the index does not follow the clock
# Sender-side aspect codes may carry this flag above the 3-bit code: the sender
# was set to one shape and boxed the picture into it. Receivers use ``code & 7`` for ratios.
ASPECT_SCREEN = 8

# ------------------------------------------------------------------ loop clock
# The installation's image index is a pure function of wall time (see
# index_calculator.calculate_free_clock_index): ticks since an epoch at
# LOOP_IPS, folded ping-pong over N images.  Only the epoch modulo the loop
# matters, so it collapses to one small constant, the loop phase p:
#
#     ticks = unix_ns * 30 // 1e9            (any correct clock, no epoch)
#     index = fold((ticks - p) mod period)   period = 2N ping-pong, N one-way
#
# For an epoch on a whole second this is exactly the application's formula.
# The packets carry N and p in turn, so a receiver that shares
# nothing with the sender but a correct clock knows where the loop is and how
# late the picture on screen is.
LOOP_IPS = 30


@dataclass(frozen=True)
class LoopInfo:
    frames: int                 # N, 1..32767 (0: no loop information)
    phase: int = LOOP_NO_CLOCK  # p, 0..period-1, or LOOP_NO_CLOCK
    pingpong: bool = True

    @classmethod
    def from_epoch(cls, frames, epoch_ns, pingpong=True):
        frames = int(frames)
        return cls(frames, loop_ticks(epoch_ns) % loop_period(frames, pingpong),
                   bool(pingpong))

    @classmethod
    def from_fields(cls, frames_field, phase_field):
        frames = int(frames_field) & ~LOOP_ONE_WAY
        return cls(frames, int(phase_field), not frames_field & LOOP_ONE_WAY)

    @property
    def frames_field(self):
        if not 0 <= self.frames < LOOP_ONE_WAY:
            raise ValueError('loop length must fit 15 bits')
        return self.frames | (0 if self.pingpong else LOOP_ONE_WAY)

    @property
    def phase_field(self):
        return int(self.phase) & 0xFFFF

    @property
    def clocked(self):
        return (self.frames > 0 and self.phase != LOOP_NO_CLOCK and
                self.phase < loop_period(self.frames, self.pingpong))


def loop_ticks(time_ns):
    return int(time_ns)*LOOP_IPS//1_000_000_000


def loop_period(frames, pingpong=True):
    return 2*frames if pingpong and frames > 1 else max(int(frames), 1)


def loop_index(ticks, loop):
    """The index the loop shows at ``ticks`` (index_calculator's fold)."""
    period = loop_period(loop.frames, loop.pingpong)
    raw = (int(ticks) - loop.phase) % period
    if loop.pingpong and loop.frames > 1 and raw >= loop.frames:
        return period - 1 - raw
    return raw


def loop_direction(ticks, loop):
    """+1 while the loop counts up at ``ticks``, -1 while it counts down."""
    if not (loop.pingpong and loop.frames > 1):
        return 1
    raw = (int(ticks) - loop.phase) % loop_period(loop.frames, loop.pingpong)
    return 1 if raw < loop.frames else -1


def loop_lag_ticks(index, ticks, loop, expected=0, direction=None):
    """How many loop ticks the picture showing ``index`` is behind the live
    loop at ``ticks`` (negative: ahead).

    A ping-pong index occurs twice per period, and near a turn the two
    occurrences are close together, so a single reading can be ambiguous.
    ``direction`` (from the wire) settles it outright.  Otherwise the
    occurrence whose lag is nearest ``expected`` is taken: a receiver
    passes its recent lag, and since lag changes slowly this follows the
    true branch through the turns (and recovers from a wrong first guess as
    soon as the loop moves away from a turn)."""
    period = loop_period(loop.frames, loop.pingpong)
    live = (int(ticks) - loop.phase) % period
    if loop.pingpong and loop.frames > 1 and direction is not None:
        # The wire says which way the loop was going, so the occurrence is
        # known: no guessing at the turns.
        raws = [int(index) if direction > 0 else period - 1 - int(index)]
    else:
        raws = [int(index)]
        if loop.pingpong and loop.frames > 1:
            raws.append(period - 1 - int(index))
    lags = [(live - raw - expected + period//2) % period - period//2 + expected
            for raw in raws]
    return min(lags, key=lambda lag: abs(lag - expected))


def aspect_wire_code(size):
    """Return the 3-bit family/orientation code for a source size."""
    width, height = size
    ratio = width/height
    families = (1., 4/3, 3/2, 16/9)
    family = min(range(4), key=lambda i: min(
        abs(np.log(ratio/families[i])),
        abs(np.log(ratio/(1/families[i])))))
    return family | (4 if ratio < 1 and family else 0)


# The end mark's pulses are band-limited here.
EMISSION_EDGE_HZ = 14000

# The header's and the end mark's peak below full scale. They are the loudest
# part of a packet; the receiver levels its input by them.
HEADER_PEAK_DB = 1.75
HEADER_PEAK = 10**(-HEADER_PEAK_DB/20)


@lru_cache(maxsize=1)
def _shaped_eof_marker():
    """The band-limited EOF mark, alone at the end of an empty packet, its
    shaped peak at the header's (HEADER_PEAK). Shaped like the header, so it
    keeps its level through any later rate conversion instead of
    overshooting (a square mark rang 1.5 dB over at 96 kHz, and the sender's
    resampler then turned the whole packet down to hold it)."""
    out = np.zeros((PULSE_FRAME, 2), np.float32)
    marker = np.concatenate([
        np.full(run, level, np.float32)
        for run, level in zip(EOF_MARKER_RUNS, EOF_MARKER_LEVELS)])
    out[EOF_MARKER_OFFSET:EOF_MARKER_OFFSET+EOF_MARKER_LENGTH, :] = marker[:, None]
    shaped = shape_emission(out, EMISSION_EDGE_HZ, RATE)
    shaped = (shaped*np.float32(HEADER_PEAK/float(np.max(np.abs(shaped)))))
    shaped = shaped.astype(np.float32)
    shaped.setflags(write=False)
    return shaped


def _shaped_eof_edges():
    """Where the shaped mark's three edges cross zero, in samples from the
    mark's start: the shaping moves them a little off the square mark's run
    boundaries, and the mark is measured against these."""
    from scipy.signal import resample_poly
    fine = 32     # the shaped mark is continuous; find its true crossings
    wave = resample_poly(np.asarray(_shaped_eof_marker()[:, 0], np.float64),
                         fine, 1)
    edges = []
    for nominal in EOF_MARKER_EDGES:
        base = (EOF_MARKER_OFFSET+int(np.floor(nominal)))*fine
        for i in sorted(range(base-3*fine, base+4*fine),
                        key=lambda i: abs(i-base)):
            if np.signbit(wave[i]) != np.signbit(wave[i+1]):
                crossing = i+wave[i]/(wave[i]-wave[i+1])
                edges.append(crossing/fine-EOF_MARKER_OFFSET)
                break
        else:
            raise RuntimeError('shaped EOF mark lost an edge')
    return np.asarray(edges, np.float64)

SHAPED_EOF_EDGES = _shaped_eof_edges()

# ------------------------------------------------------------------ receiver
@dataclass
class Result:
    counter: int
    status: str
    coeffs: np.ndarray = field(repr=False)
    diag: dict = field(default_factory=dict)


def warmup_input_kernels():
    """Compile the input kernels before capture starts.

    These kernels use Numba's disk cache, so compatible subsequent processes
    can load the compiled signatures rather than compile them again.
    """
    _mono_gain(np.zeros((PULSE_FRAME, 2), dtype=np.float32), np.float32(1.0))
    _mono_gain(np.zeros((PULSE_FRAME, 1), dtype=np.float32), np.float32(1.0))
    _mono_gain(np.zeros(PULSE_FRAME, dtype=np.float32), np.float32(1.0))
    for shape in ((64,), (64, 1), (64, 2)):
        _magnitude_percentile(np.zeros(shape, dtype=np.float32), 90.0)
    _magnitude_peak(np.zeros(64, dtype=np.float32))


def _mono(samples):
    """Mean of the capture's channels, bit-identical to samples.mean(axis=1)
    for one or two channels (the average of two floats is (a+b)*0.5 in their
    own precision) but without NumPy's slow short-axis reduction, which cost
    ~0.15 ms on every live window."""
    samples = np.asarray(samples)
    if samples.ndim == 1:
        return samples
    if samples.ndim == 2 and samples.shape[1] == 2 and samples.dtype in (
            np.float32, np.float64):
        return (samples[:, 0]+samples[:, 1])*samples.dtype.type(.5)
    if samples.ndim == 2 and samples.shape[1] == 1:
        return samples[:, 0].copy()
    return samples.mean(axis=1)

HEADER_SKIP = .95               # of a packet, from one header to the next search


def pulse_frame_profile_hits(samples, sample_rate=RATE, direction='auto',
                             frame=PULSE_FRAME):
    """Find packet starts and Schmitt-coded profile IDs in either direction.

    Returns ``(packet_start, scale, confidence, direction, profile_code)``.
    A missing profile code is an ambiguous/unsupported edge word, while the
    timing hit remains useful to the ordinary packet decoder.
    ``frame``: the length of a packet whose ID does not say it.
    """
    if direction not in ('auto', 'forward', 'reverse'):
        raise ValueError(f'unknown pulse direction {direction!r}')
    min_scale, max_scale = pulse_sample_scale_bounds(sample_rate)
    mono = _mono(samples)
    hits = []
    scan = 0
    minimum = len(PULSE.PREAMBLE)+16
    while scan+minimum <= len(mono):
        hit = PULSE.measure_pulses_profile_both(
            mono[scan:], min_scale=min_scale, max_scale=max_scale,
            direction=direction)
        if hit is None:
            break
        template_start, scale, confidence, way, profile_code = hit
        template_start += scan
        length = packet_length(profile_code, frame)
        reverse_offset = length-16-len(PULSE.PREAMBLE)
        packet_start = (template_start-16*scale if way > 0 else
                        template_start-reverse_offset*scale)
        if confidence >= .45:
            hits.append((float(packet_start), float(scale),
                         float(confidence), int(way), profile_code))
        # Keep enough room before the following packet's template. Both wire
        # orientations have one preamble per packet, though their offsets
        # within that packet differ. In warbling sound a header can read a few
        # percent faster or slower than its packet runs.
        scan = max(scan+1, int(packet_start+HEADER_SKIP*length*scale))
    return hits

REVERSE_PACKET_MARGIN = 64


def reverse_packet_region(samples, packet_start, scale,
                          margin=REVERSE_PACKET_MARGIN, frame=PULSE_FRAME):
    """Return a bounded candidate region reversed into forward time.

    The predicted packet bounds must be present in the capture. Margins may be
    clipped at a recording edge; the decoder still has to reacquire the
    preamble and validate the EOF marker before publishing a result.
    Returns ``(region, region_start)`` or ``None`` for an incomplete packet.
    """
    audio = np.asarray(samples)
    packet_start, scale = float(packet_start), float(scale)
    if (audio.ndim not in (1, 2) or not np.isfinite(packet_start+scale) or
            scale <= 0 or margin < 0):
        return None
    packet_end = packet_start+frame*scale
    if packet_start < -1.0 or packet_end > len(audio)+1.0:
        return None
    lo = max(0, int(np.floor(packet_start-margin*scale)))
    hi = min(len(audio), int(np.ceil(packet_end+margin*scale)))
    if hi <= lo:
        return None
    # Keep the bounded reverse view; the decoder's sample readers honor its
    # stride, and non-unity input gain materializes it only when needed.
    return audio[lo:hi][::-1], lo

EOF_EDGE_HYSTERESIS = .35    # Schmitt band, as a fraction of header level


def _header_level(mono, frame_start, scale, fallback=None):
    """The level a packet's header word arrived at: the plateau of its
    runs. When the header is not in the samples given, ``fallback`` (or the
    level it is sent at)."""
    lo = int(np.ceil(frame_start+16*scale))
    hi = int(np.floor(frame_start+(16+len(PULSE.PREAMBLE))*scale))
    if lo < 0 or hi > len(mono) or hi-lo < 32:
        return HEADER_PEAK if fallback is None else float(fallback)
    return _magnitude_percentile(mono[lo:hi], float(EOF_HEADER_PERCENTILE))


@njit(cache=True)
def _crossing_fraction(mono, left):
    """Where a band-limited signal crosses zero between samples left and
    left+1, from the cubic through the four samples around it (a straight
    line between the two is biased on a shaped edge)."""
    y1 = mono[left]
    y2 = mono[left+1]
    t = y1/(y1-y2)
    if left < 1 or left+2 >= mono.shape[0]:
        return t
    y0 = mono[left-1]
    y3 = mono[left+2]
    a = -.5*y0+1.5*y1-1.5*y2+.5*y3
    b = y0-2.5*y1+2*y2-.5*y3
    c = -.5*y0+.5*y2
    for _ in range(4):
        value = ((a*t+b)*t+c)*t+y1
        slope = (3*a*t+2*b)*t+c
        if slope == 0:
            break
        t -= value/slope
    if not 0.0 <= t <= 1.0:
        return y1/(y1-y2)
    return t


@njit(cache=True, fastmath=False)
def _eof_marker_kernel(mono, lo, hi, expected_start, radius, start_scale,
                       hysteresis, min_level, edges_nominal, runs, out):
    """Schmitt trigger + run counter for the EOF mark (+, -, +, -).

    Walks [lo, hi) once. Each Schmitt state change is an edge, timed at the
    last zero crossing before it (as the preamble edges are). Three
    consecutive edges -, +, - (or the inverted pattern) whose spacing counts
    8 and 6 samples at one scale, whose runs each peak past min_level, and
    whose fitted start lies inside the search window make a marker. The
    best is the one closest to the packet-clock prediction.

    out receives [found, start, scale, confidence, residual, gap_error,
    min_level, polarity, prediction_error].
    """
    out[0] = 0.0
    times = np.empty(hi-lo)
    signs = np.empty(hi-lo, np.int64)
    peaks = np.empty(hi-lo)          # peak of the run that ends at this edge
    edges = 0
    state = 0
    run_peak = 0.0
    last_crossing = -1
    previous_negative = math.copysign(1.0, mono[lo]) < 0
    for i in range(lo, hi):
        value = mono[i]
        negative = math.copysign(1.0, value) < 0
        if i > lo and negative != previous_negative:
            last_crossing = i-1
        previous_negative = negative
        now = 1 if value > hysteresis else (-1 if value < -hysteresis else 0)
        if now != 0 and state != 0 and now != state and last_crossing >= lo:
            left = last_crossing
            times[edges] = left + _crossing_fraction(mono, left)
            signs[edges] = now
            peaks[edges] = run_peak
            edges += 1
            run_peak = 0.0
        if now != 0:
            state = now
        if state != 0:
            run_peak = max(run_peak, state*value)
    # Peak of the last run after each edge's successor is the next edge's peak;
    # the final run (after the third marker edge) only has to cross the band,
    # which its Schmitt state change already proves.
    nominal_mean = (edges_nominal[0]+edges_nominal[1]+edges_nominal[2])/3
    spread = 0.0
    for k in range(3):
        spread += (edges_nominal[k]-nominal_mean)**2
    best_error = np.inf
    best_quality = np.inf
    for k in range(edges-2):
        first = signs[k]
        if signs[k+1] != -first or signs[k+2] != first:
            continue
        polarity = -first            # (+,-,+,-) marker: first edge enters -
        level = min(peaks[k], peaks[k+1], peaks[k+2])
        if level < min_level:
            continue
        g1 = times[k+1]-times[k]
        g2 = times[k+2]-times[k+1]
        n1 = edges_nominal[1]-edges_nominal[0]
        n2 = edges_nominal[2]-edges_nominal[1]
        marker_scale = .5*(g1/n1+g2/n2)
        if not (.7*start_scale <= marker_scale <= 1.3*start_scale):
            continue
        gap_error = max(abs(g1-n1*marker_scale), abs(g2-n2*marker_scale))
        if gap_error > max(1.5, .40*min(n1, n2)*marker_scale):
            continue
        t_mean = (times[k]+times[k+1]+times[k+2])/3
        cov = 0.0
        for m in range(3):
            cov += (edges_nominal[m]-nominal_mean)*(times[k+m]-t_mean)
        fitted = cov/spread
        if fitted <= 0 or abs(fitted/marker_scale-1) > .08:
            continue
        offset = t_mean-fitted*nominal_mean
        sq = 0.0
        for m in range(3):
            sq += (times[k+m]-offset-fitted*edges_nominal[m])**2
        residual = math.sqrt(sq/3)
        confidence = min(max(1-residual/max(1.5, .45*fitted), 0.0), 1.0)
        if confidence < .45:
            continue
        error = offset-expected_start
        if abs(error) > radius:
            continue
        quality = residual+gap_error*.25
        if (abs(error) < best_error or
                (abs(error) == best_error and quality < best_quality)):
            best_error, best_quality = abs(error), quality
            out[0] = 1.0
            out[1] = offset
            out[2] = fitted
            out[3] = confidence
            out[4] = residual
            out[5] = gap_error
            out[6] = level
            out[7] = polarity
            out[8] = error


def _measure_eof_marker(samples, frame_start, start_scale, radius=None,
                        frame=PULSE_FRAME):
    """Find a packet's EOF mark with a Schmitt trigger and a run counter.

    The mark is a known four-run pattern at preamble level, so like the
    header it is counted, not fitted: see _eof_marker_kernel. The search is
    gated around the packet-clock prediction. Returns the marker's measured
    start, end and scale and the packet scale they imply, or None.
    """
    mono = np.asarray(samples)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if mono.ndim != 1 or start_scale <= 0 or mono.dtype not in (
            np.float32, np.float64):
        return None
    start_scale = float(start_scale)
    offset = eof_marker_offset(frame)
    expected_start = float(frame_start)+offset*start_scale
    if radius is None:
        radius = max(12*start_scale,
                     EOF_SEARCH_FRACTION*frame*start_scale)
    lo = max(0, int(np.floor(expected_start-radius)))
    hi = min(len(mono), int(np.ceil(expected_start+
                                    EOF_MARKER_LENGTH*start_scale+radius)))
    if hi-lo < EOF_MARKER_LENGTH*start_scale:
        return None
    # The mark is sent at the header's level, so it is judged against the
    # level this packet's header arrived at, not against fixed numbers.
    # Without the header, the loudest sample near the mark stands in: the
    # mark is the loudest thing at the end of a packet.
    level = _header_level(mono, float(frame_start), start_scale,
                          fallback=_magnitude_peak(mono[lo:hi]))
    out = np.zeros(9)
    _eof_marker_kernel(mono, lo, hi, expected_start, radius, start_scale,
                       EOF_EDGE_HYSTERESIS*level, EOF_MARKER_MIN_LEVEL*level,
                       SHAPED_EOF_EDGES, EOF_MARKER_RUNS_ARRAY, out)
    if not out[0]:
        return None
    marker_start, fitted_scale = float(out[1]), float(out[2])
    # the packet's end: the mark's last run, and the tail of its round edge
    marker_end = marker_start+(frame-offset)*fitted_scale
    return {
        'start': marker_start,
        'end': marker_end,
        'scale': fitted_scale,
        'packet_scale': (marker_end-float(frame_start))/frame,
        'confidence': float(out[3]),
        'edge_residual': float(out[4]),
        'gap_error': float(out[5]),
        'min_level': float(out[6]),
        'polarity': int(out[7]),
        'prediction_error': float(out[8]),
    }
