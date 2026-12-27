"""Persistent Numba kernels for V7's live audio-input path."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def select_and_measure(samples, channels):
    """One owned logical-channel copy and float64 meters in one input pass."""
    count = len(samples)
    block = np.empty((count, len(channels)), dtype=samples.dtype)
    peaks = np.zeros(len(channels), np.float64)
    powers = np.zeros(len(channels), np.float64)
    has_nan = False
    for i in range(count):
        for j in range(len(channels)):
            sample = samples[i, channels[j]]
            block[i, j] = sample
            value = np.float64(sample)
            magnitude = abs(value)
            if np.isnan(magnitude):
                peaks[j] = np.nan
                has_nan = True
            elif magnitude > peaks[j]:
                peaks[j] = magnitude
            powers[j] += value*value
    active = False
    for j in range(len(channels)):
        powers[j] = np.sqrt(powers[j]/count) if count else 0.0
        if peaks[j] > 1e-5:
            active = True
    return block, peaks, powers, active and not has_nan


@njit(cache=True, fastmath=False)
def _leg_correlation_sums(x):
    """Mean-removed left/right powers and cross product of a stereo block."""
    count = x.shape[0]
    left_mean = 0.0
    right_mean = 0.0
    for i in range(count):
        left_mean += x[i, 0]
        right_mean += x[i, 1]
    left_mean /= count
    right_mean /= count
    left_power = 0.0
    right_power = 0.0
    cross = 0.0
    for i in range(count):
        left = x[i, 0]-left_mean
        right = x[i, 1]-right_mean
        left_power += left*left
        right_power += right*right
        cross += left*right
    return left_power, right_power, cross


@njit(cache=True, fastmath=False)
def _mono_gain(samples, gain):
    """Apply capture gain and mono-mix a one- or two-channel scan window."""
    out = np.empty(samples.shape[0], dtype=samples.dtype)
    scale = samples.dtype.type(gain)
    half = samples.dtype.type(.5)
    for i in range(samples.shape[0]):
        if samples.ndim == 1:
            out[i] = samples[i]*scale
        elif samples.shape[1] == 1:
            out[i] = samples[i, 0]*scale
        else:
            left = samples[i, 0]*scale
            right = samples[i, 1]*scale
            out[i] = (left+right)*half
    return out


@njit(cache=True, fastmath=False)
def _magnitude_percentile(samples, percent):
    """``np.percentile(np.abs(samples), percent)`` of a one-dimensional
    window (or of all values of a two-dimensional one), linear rule."""
    count = samples.size
    if count == 0:
        return np.nan
    values = np.empty(count, dtype=samples.dtype)
    if samples.ndim == 1:
        for i in range(count):
            values[i] = abs(samples[i])
    else:
        index = 0
        for i in range(samples.shape[0]):
            for j in range(samples.shape[1]):
                values[index] = abs(samples[i, j])
                index += 1
    for i in range(count):
        if np.isnan(values[i]):
            return np.nan
    position = percent/100.0*(count-1)
    rank = min(int(position), count-1)
    # Quickselect: values[rank] in place, nothing smaller after it.
    lo, hi = 0, count-1
    while lo < hi:
        pivot = values[(lo+hi)//2]
        i, j = lo, hi
        while i <= j:
            while values[i] < pivot:
                i += 1
            while values[j] > pivot:
                j -= 1
            if i <= j:
                values[i], values[j] = values[j], values[i]
                i += 1
                j -= 1
        if rank <= j:
            hi = j
        elif rank >= i:
            lo = i
        else:
            break
    low = np.float64(values[rank])
    if rank+1 >= count:
        return low
    high = np.inf
    for i in range(rank+1, count):
        if values[i] < high:
            high = np.float64(values[i])
    return low+(high-low)*(position-rank)


@njit(cache=True, fastmath=False)
def _magnitude_peak(samples):
    """Largest magnitude in a one-dimensional window."""
    peak = 0.0
    for i in range(samples.shape[0]):
        value = abs(np.float64(samples[i]))
        if value > peak or np.isnan(value):
            peak = value
            if np.isnan(value):
                break
    return peak


@njit(cache=True, nogil=True, fastmath=False)
def resample_linear(source, phase, step, count):
    """``count`` float32 samples read from ``source`` at ``phase + i*step``,
    on a straight line between neighbours. The caller supplies every sample
    the last position needs."""
    out = np.empty(count, dtype=np.float32)
    one = np.float32(1.0)
    for i in range(count):
        position = phase+i*step
        index = int(position)
        fraction = np.float32(position-index)
        out[i] = source[index]*(one-fraction)+source[index+1]*fraction
    return out


@njit(cache=True, nogil=True, fastmath=False)
def write_output(samples, volume, outdata):
    """Volume, limit to full scale, and the same sound to every channel."""
    one = np.float32(1.0)
    for i in range(samples.shape[0]):
        value = samples[i]*volume
        if value > one:
            value = one
        elif value < -one:
            value = -one
        for channel in range(outdata.shape[1]):
            outdata[i, channel] = value


@njit(cache=True, nogil=True)
def any_sound(samples):
    for i in range(samples.shape[0]):
        if samples[i] != 0:
            return True
    return False
