"""Changing the sample rate or the speed of a packet, and limiting its band."""
import math
from fractions import Fraction
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.signal import resample_poly, firwin, filtfilt, lfilter_zi
from scipy.signal._arraytools import odd_ext

REFERENCE_RATE = 48000


@lru_cache(maxsize=8)
def _sinc_weight_table(taps=8, phases=4096):
    """Quantized windowed-sinc weights for the live packet path.

    Built once per (taps, phases): rebuilding the 4096-row table on every
    _sample_at call was about a third of the decode time. The cached array is
    shared, so it is read-only.
    """
    offsets = np.arange(-taps+1, taps+1, dtype=float)
    fraction = np.arange(phases, dtype=float)[:, None]/phases
    weights = (np.sinc(fraction-offsets[None, :]) *
               np.sinc((fraction-offsets[None, :])/taps))
    weights /= weights.sum(axis=1, keepdims=True)
    weights.setflags(write=False)
    return weights


def _sample_walk(length, taps):
    return np.arange(length, dtype=np.float64), np.arange(-taps+1, taps+1)


@njit(cache=True, fastmath=False)
def _sample_at_kernel(samples, position, table, taps, out):
    """Compiled fractional-delay read; same arithmetic as _sample_at_numpy."""
    count, channels = samples.shape
    phases = table.shape[0]
    for i in range(position.shape[0]):
        base = math.floor(position[i])
        phase = min(int((position[i]-base)*phases), phases-1)
        first = int(base)-taps+1
        for c in range(channels):
            acc = 0.0
            for k in range(2*taps):
                index = min(max(first+k, 0), count-1)
                acc += table[phase, k]*samples[index, c]
            out[i, c] = acc


def _sample_at(samples, position, taps=8):
    """Read a recovered-clock sample walk using fixed fractional-delay weights."""
    samples = np.asarray(samples)
    position = np.ascontiguousarray(position, dtype=np.float64)
    if samples.ndim != 2 or samples.dtype not in (np.float32, np.float64):
        return _sample_at_numpy(samples, position, taps)
    out = np.empty((len(position), samples.shape[1]), np.float32)
    _sample_at_kernel(samples, position, _sinc_weight_table(taps), taps, out)
    return out


def _sample_at_numpy(samples, position, taps=8):
    """Reference/fallback for the compiled fractional-delay read."""
    _, offsets = _sample_walk(0, taps)
    base = np.floor(position).astype(np.intp)
    table = _sinc_weight_table(taps)
    phase = np.minimum(((position-base)*len(table)).astype(np.intp), len(table)-1)
    index = np.clip(base[:, None]+offsets, 0, len(samples)-1)
    return np.einsum('ij,ijc->ic', table[phase], samples[index]).astype(np.float32)


EMIT_TAPS = 63


@lru_cache(maxsize=8)
def _emission_design(taps, ceiling_hz, rate):
    """The emission FIR and its step-response steady state (filtfilt's zi).

    Both are fixed per (taps, ceiling, rate); designing them for every packet
    was about a third of the whole encode.
    """
    window = firwin(int(taps) | 1, ceiling_hz, fs=rate, window=('kaiser', 8.6))
    zi = lfilter_zi(window, [1.0])
    window.setflags(write=False)
    zi.setflags(write=False)
    return window, zi


def _fir_filtfilt(b, zi, x):
    """scipy.signal.filtfilt(b, [1], x, axis=0) for an FIR with a cached zi.

    The same steps in the same arithmetic -- odd extension by 3*len(b), then a
    forward and a backward np.convolve seeded with zi times the first sample --
    so the result is bit-identical, without redesigning zi or going through
    apply_along_axis on every call.
    """
    edge = 3*len(b)
    ext = odd_ext(x, edge, axis=0)
    n, keep = ext.shape[0], len(b)-1
    dtype = np.result_type(b, ext, zi)
    out = np.empty(ext.shape, dtype)
    for channel in range(ext.shape[1]):
        column = ext[:, channel].astype(dtype)
        forward = np.convolve(b, column)
        forward[:keep] += zi*column[0]
        reverse = forward[n-1::-1]
        backward = np.convolve(b, reverse)
        backward[:keep] += zi*reverse[0]
        out[:, channel] = backward[n-1::-1]
    return out[edge:-edge]


def shape_emission(packet, ceiling_hz, rate=REFERENCE_RATE, taps=EMIT_TAPS):
    """bound_emission's filter alone: the level is left as the filter gives
    it, so parts shaped separately keep their levels relative to each other."""
    packet = np.asarray(packet, np.float32)
    if not ceiling_hz or ceiling_hz >= rate/2:
        return packet
    window, zi = _emission_design(int(taps), float(ceiling_hz), float(rate))
    if packet.ndim == 2 and len(packet) > 3*len(window):
        return np.asarray(_fir_filtfilt(window, zi, packet), np.float32)
    return np.asarray(filtfilt(window, [1.0], packet, axis=0), np.float32)


def speed_length(samples, rate, speed=1.0, reference=REFERENCE_RATE):
    """Output length for a reference packet played at ``speed``."""
    speed = float(speed)
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('speed must be finite and positive')
    return max(1, int(round(float(samples)*float(rate)/(reference*speed))))


@lru_cache(maxsize=32)
def _speed_filter(up, down, dtype):
    """resample_poly's own default filter for (up, down), designed once.

    Passing it back as `window` gives bit-identical output: resample_poly
    copies it, scales it by `up` and pads it exactly as it does the filter it
    would otherwise design -- a 20*max(up, down)+1-tap firwin on every packet.
    """
    max_rate = max(up, down)
    window = np.asarray(firwin(20*max_rate + 1, 1./max_rate,
                               window=('kaiser', 5.0)), dtype=np.dtype(dtype))
    window.setflags(write=False)
    return window


def speed_resample(samples, rate, speed=1.0, reference=REFERENCE_RATE):
    """Time-compress a reference packet for a real output sample clock.

    At ``speed`` 2 the same packet takes half the time.
    The output is exact-length so PacketOutput can schedule it safely.
    """
    samples = np.asarray(samples, np.float32)
    target = speed_length(len(samples), rate, speed, reference)
    if target == len(samples):
        return np.ascontiguousarray(samples)
    ratio = Fraction(target, len(samples)).limit_denominator(256)
    out = resample_poly(samples, ratio.numerator, ratio.denominator, axis=0,
                        window=_speed_filter(ratio.numerator, ratio.denominator,
                                             samples.dtype.str))
    if len(out) < target:
        out = np.concatenate((out, np.zeros((target-len(out), *out.shape[1:]),
                                             dtype=out.dtype)))
    elif len(out) > target:
        out = out[:target]
    src_peak = float(np.max(np.abs(samples)))
    out_peak = float(np.max(np.abs(out)))
    if src_peak > 0 and out_peak > src_peak:
        out = out*(src_peak/out_peak)
    return np.ascontiguousarray(out, dtype=np.float32)
