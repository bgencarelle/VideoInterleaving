"""Simulated damage as an input for tests: tape, hiss, wow, hum, one channel gone.

``impair(sound, case)`` with one of ``CASES`` is what the tests of the sound
guard, of reverse playback and of the nested fold feed to the receiver, and
some older V7 benches. How well pictures come through damaged sound is judged
with tools/audio_damage.py, not with this.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from animation_modem import v7

RATE = 96_000
TARGET = .1521 / np.sqrt(1 + 10**(v7.CLOCK_REL_DB / 10))


@dataclass(frozen=True)
class Case:
    name: str
    lowpass: float = 0
    highpass: float = 0
    noise_dbfs: float | None = None
    wow: float = 0
    flutter: float = 0
    azimuth_us: float = 0
    crosstalk: float = 0
    right_gain_db: float = 0
    dc: float = 0
    hum_dbfs: float | None = None
    bias_hz: float = 0
    bias_dbfs: float | None = None
    dropout_ms: float = 0
    dropout_every: float = 0
    nr_pump: float = 0
    fast_flutter_25: float = 0
    fast_flutter_60: float = 0
    mains_buzz_dbfs: float | None = None
    mono_sum: bool = False
    one_leg_only: bool = False
    tape: str | None = None          # a deck in tools/v7_tape.DECKS
    digital_overdrive_db: float | None = None


CASES = (
    Case('clean-96k'),
    Case('lowpass-18k', lowpass=18000),
    Case('lowpass-15k', lowpass=15000),
    Case('lowpass-12k', lowpass=12000),
    Case('lowpass-10k', lowpass=10000),
    Case('hiss-45', noise_dbfs=-45),
    Case('hiss-40', noise_dbfs=-40),
    Case('hiss-35', noise_dbfs=-35),
    Case('wow-flutter', wow=.45, flutter=.12),
    Case('azimuth-12us', azimuth_us=12),
    Case('crosstalk-10pct', crosstalk=.10),
    Case('right-minus-4db', right_gain_db=-4),
    Case('dc-hum', dc=.025, hum_dbfs=-38),
    Case('bias-leak-30k', bias_hz=30000, bias_dbfs=-30),
    # Tape chains (tools/v7_tape.py): record EQ, saturation that starts
    # under the tape's maximum and hits the highs first, playback EQ and
    # head losses. They replace the old flat soft-saturation curve.
    Case('cassette-i', tape='cassette-i'),
    Case('cassette-ii', tape='cassette-ii'),
    Case('cassette-i-hot', tape='cassette-i-hot'),
    Case('reel-15ips', tape='reel-15ips'),
    Case('digital-clip-3db', digital_overdrive_db=3),
    Case('dropouts', dropout_ms=12, dropout_every=.7),
    Case('nr-pumping', nr_pump=.55),
    # Whole worn cassette chains: the tape deck plus its hiss, speed wobble,
    # head azimuth, crosstalk and channel imbalance.
    Case('type-i', highpass=70, noise_dbfs=-39,
         wow=.35, flutter=.10, azimuth_us=7, crosstalk=.08,
         right_gain_db=-2, tape='cassette-i'),
    Case('type-ii', highpass=50, noise_dbfs=-44,
         wow=.22, flutter=.07, azimuth_us=4, crosstalk=.05,
         right_gain_db=-1, tape='cassette-ii'),
    Case('fast-flutter', wow=.45, flutter=.12,
         fast_flutter_25=.001, fast_flutter_60=.0005),
    Case('mains-buzz', mains_buzz_dbfs=-26),
    Case('highpass-300', highpass=300),
    Case('lowpass-4k', lowpass=4000),
    Case('mono-sum', mono_sum=True),
    Case('one-leg-only', one_leg_only=True),
)


def delay_channel(x, delay):
    at = np.arange(len(x), dtype=float) - delay
    return np.interp(at, np.arange(len(x)), x, left=0, right=0)


def time_warp(x, case):
    if not case.wow and not case.flutter:
        return x
    t = np.arange(len(x)) / RATE
    speed = ((case.wow / 100) * np.sin(2*np.pi*.55*t + .4) +
             (case.flutter / 100) * np.sin(2*np.pi*7.3*t + 1.1) +
             case.fast_flutter_25*np.sin(2*np.pi*25*t) +
             case.fast_flutter_60*np.sin(2*np.pi*60*t+.4))
    position = np.arange(len(x), dtype=float) + np.cumsum(speed)
    base = np.arange(len(x), dtype=float)
    return np.column_stack([np.interp(position, base, x[:, c])
                            for c in range(2)])


def tape_noise(count, dbfs, rng):
    noise = rng.standard_normal((count, 2))
    high = sosfilt(butter(2, 1800, btype='highpass', fs=RATE, output='sos'),
                   noise, axis=0)
    high /= max(np.sqrt(np.mean(high * high)), 1e-12)
    return high * 10**(dbfs / 20)


def nr_pump(x, amount):
    low = sosfilt(butter(2, 2500, fs=RATE, output='sos'), x, axis=0)
    high = x - low
    envelope = np.maximum(np.abs(low[:, 0]), np.abs(low[:, 1]))
    alpha = math.exp(-1 / (.060 * RATE))
    tracked = np.empty_like(envelope)
    state = 0.0
    for i, value in enumerate(envelope):
        state = max(value, alpha * state + (1 - alpha) * value)
        tracked[i] = state
    reference = max(np.percentile(tracked, 90), 1e-6)
    gain = 1 - amount * (1 - np.clip(tracked / reference, 0, 1))
    return low + high * gain[:, None]


def impair(source, case, seed=2026):
    rng = np.random.default_rng(seed)
    x = np.asarray(source, float).copy()
    x[:, 1] *= 10**(case.right_gain_db / 20)
    if case.crosstalk:
        left, right = x[:, 0].copy(), x[:, 1].copy()
        x[:, 0] = (1-case.crosstalk)*left + case.crosstalk*right
        x[:, 1] = case.crosstalk*left + (1-case.crosstalk)*right
    deck = None
    if case.tape:
        from tools.v7_tape import DECKS, record
        deck = DECKS[case.tape]
        x = record(x, deck, RATE)
    x = time_warp(x, case)
    if case.azimuth_us:
        x[:, 1] = delay_channel(x[:, 1], case.azimuth_us * RATE / 1e6)
    if deck is not None:
        # Hiss is on the tape: it goes through playback with the signal.
        from tools.v7_tape import playback
        hiss = case.noise_dbfs if case.noise_dbfs is not None else deck.hiss_dbfs
        if hiss is not None:
            x += tape_noise(len(x), hiss, rng)
        x = playback(x, deck, RATE)
    filters = []
    if case.highpass:
        filters.append(butter(4, case.highpass, btype='highpass', fs=RATE, output='sos'))
    if case.lowpass:
        filters.append(butter(4, case.lowpass, fs=RATE, output='sos'))
    if filters:
        x = sosfilt(np.concatenate(filters), x, axis=0)
    if case.nr_pump:
        x = nr_pump(x, case.nr_pump)
    t = np.arange(len(x)) / RATE
    if case.dc:
        x += case.dc
    if case.hum_dbfs is not None:
        x += (10**(case.hum_dbfs / 20) * np.sin(2*np.pi*60*t + .2))[:, None]
    if case.mains_buzz_dbfs is not None:
        buzz = np.zeros(len(x))
        for fundamental in (50, 60):
            harmonic = 1
            while fundamental*harmonic <= 1500:
                phase = 2*np.pi*((harmonic*13+fundamental) % 97)/97
                buzz += np.sin(2*np.pi*fundamental*harmonic*t+phase)/harmonic
                harmonic += 1
        buzz *= (10**(case.mains_buzz_dbfs/20) /
                 max(float(np.sqrt(np.mean(buzz*buzz))), 1e-12))
        x += buzz[:, None]
    if case.bias_hz and case.bias_dbfs is not None:
        x += (10**(case.bias_dbfs / 20) *
              np.sin(2*np.pi*case.bias_hz*t))[:, None]
    if case.noise_dbfs is not None and deck is None:
        x += tape_noise(len(x), case.noise_dbfs, rng)
    if case.digital_overdrive_db is not None:
        from tools.v7_tape import digital_clip
        x = digital_clip(x, case.digital_overdrive_db)
    if case.dropout_ms and case.dropout_every:
        duration = max(1, round(case.dropout_ms * RATE / 1000))
        period = max(duration + 1, round(case.dropout_every * RATE))
        fade = min(duration // 3, round(.002 * RATE))
        for start in range(period, len(x), period):
            stop = min(len(x), start + duration)
            x[start:stop] = 0
            if fade:
                before = max(0, start-fade)
                x[before:start] *= np.linspace(1, 0, start-before)[:, None]
                after = min(len(x), stop+fade)
                x[stop:after] *= np.linspace(0, 1, after-stop)[:, None]
    if case.mono_sum:
        x = ((x[:, 0]+x[:, 1])/np.sqrt(2))[:, None]
    elif case.one_leg_only:
        x[:, 1] = 0
    return np.clip(x, -1, 1).astype(np.float32)
