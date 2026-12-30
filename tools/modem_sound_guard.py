"""Which input channel, if any, is ordinary sound that may be played?

The receiver plays the channel that does not carry the picture. Playing modem
signal by mistake is a loud buzz, so the choice rests on the signal itself and
not on what the picture decoder last managed to read: this runs in the capture
callback and does not wait for, or depend on, decoding.

A packet is made of blocks whose first 16 samples come again at the block's end:
256 samples later in V8's blocks of 272, 128 samples later in the 144 of V7's
(a tape of those can still be put in). ``listen`` measures that repeat: one block (symbol) at a
time, a fixed amount of work each, over a sliding window of WINDOW symbols. Ordinary sound has no such
repeat at one single phase; a steady tone repeats at every phase alike. A
voice can come close for a moment, but then it repeats a few samples earlier
or later almost as well, and the modem's wide-band signal does not: a score
worth a second look is limited to how much 128 beats its neighbours. Music in
step with the symbols comes close too, but then it is much the same from one
symbol to the next, and modem symbols, each with its own data, are not.

On tape the picture channel also leaks faintly into the sound channel, where
it shows in every pause of the sound. ``judge`` therefore compares levels: a
repeat much weaker than the modem signal in the other channel is leakage, no
reason to stop the sound.
"""

import threading
from collections import deque

import numpy as np
from numba import njit

SYMBOL, PREFIX, LAG = 144, 16, 128  # V7's
V8_SYMBOL, V8_LAG = 272, 256      # V8's
V8_WINDOW, V8_BACKDATE = 8, 18    # only 13 in a row, so fewer judged together. Some
                                  # pictures are recognised after 14 blocks, some later
TREBLE = .95                      # share of the last sample taken off each: lifts the
V8_TREBLE = .6                    # treble, where sound repeats least (V8 has less of it)
NEAR = (4, 7, 10)                 # neighbours of LAG it is compared with
WINDOW = 12                       # symbols judged together: 36 ms at 1x
CLEAR_OF_PEAK = 20                # phases around the peak that belong to it
SLOW = 1/64                       # smoothing per symbol of the slow score
MODEM_SCORE = 0.3                 # over this, in ENOUGH of the last 8 symbols:
ENOUGH = 3                        # modem signal
SECOND_LOOK = 0.15                # scores over this are compared with NEAR and
LATER = 3                         # with this many symbols before: likeness
ALIKE = 0.4                       # over this is music (modem signal: 0.33 at
                                  # most, over all profiles and plain pictures)
CLEAR_SCORE = 0.12                # slow score of a channel that may be played
WORN_SCORE = 0.15                 # slow score of modem signal under heavy noise
BACKDATE = 28                     # symbols from a signal's start until it is
                                  # recognised, at worst (84 ms)
LEAK = -2.3                       # log power against the other channel's
                                  # (-10 dB): below this it is leakage
BLOCK_SLACK = 1024                # a block ending this far past a packet counts
_HISTORY = 16


@njit(cache=True, nogil=True)
def second_look(lines, newest, phase, asides, phases, repeat):
    """Return the best repeat, at this phase, of the lags NEAR to either side
    of ``repeat``, and the greatest likeness between symbols 1 to LATER apart.

    The phase of modem signal stays put, so each symbol's part is kept in
    ``asides`` with the phase it is for (``phases``) and computed once.
    """
    lags = 2*len(NEAR)
    window = len(lines)
    for age in range(window):
        w = (newest-age) % window
        if phases[w] == phase:
            continue
        phases[w] = phase
        for k in range(lags):
            lag = repeat+(NEAR[k//2] if k % 2 else -NEAR[k//2])
            same = 0.
            size = 1.6e-7
            for i in range(phase, phase+PREFIX):
                a, b = lines[w, i], lines[w, i+lag]
                same += a*b
                size += .5*(a*a+b*b)
            asides[w, k] = same/size
        for g in range(1, min(LATER, window-1-age)+1):
            before = (w-g) % window
            same = 0.
            size = 1.6e-7
            for i in range(phase, phase+PREFIX):
                a, b = lines[w, i], lines[before, i]
                c, d = lines[w, i+repeat], lines[before, i+repeat]
                same += a*b+c*d
                size += .5*(a*a+b*b+c*c+d*d)
            asides[w, lags+g-1] = same/size
    aside = alike = 0.
    for k in range(lags+LATER):
        g = max(0, k-lags+1)                 # the oldest have no such symbol
        total = 0.
        for age in range(window-g):
            total += asides[(newest-age) % window, k]
        if k < lags:
            aside = max(aside, abs(total)/window)
        else:
            alike = max(alike, total/(window-g))
    return aside, alike


@njit(cache=True, nogil=True)
def listen(block, channel, scale, history, line, lines, asides, phases, votes,
           powers, total, work, count, state, scores, levels, symbol,
           repeat, treble):
    """Feed one channel of a block; return the symbols judged from it.

    ``scale`` is captured samples per nominal sample. ``scores`` receives one
    score per symbol: near 1 for clean modem signal, near 0 for sound;
    ``levels`` the log power over the same window. All arrays are the caller's,
    so nothing is allocated here.
    count: samples waiting, oldest vote. state: position of the next nominal
    sample in this block, last sample.
    """
    span = symbol+PREFIX+repeat+NEAR[-1]
    window = len(votes)
    n = len(block)
    waiting, oldest = count[0], count[1]
    at, last = state[0], state[1]
    judged = 0
    limit = len(scores)
    products, energy, sames, sizes = work[0], work[1], work[2], work[3]
    while True:
        while waiting < span and at < n:
            value = 0.
            for tap in range(2):
                place = at-(.5*scale if tap else 0.)
                left = int(np.floor(place))
                part = place-left
                a = block[left, channel] if left >= 0 else history[_HISTORY+left]
                right = left+1
                if right >= n:
                    b = a
                else:
                    b = block[right, channel] if right >= 0 else history[_HISTORY+right]
                value += a+(b-a)*part
            value *= .5
            line[waiting] = value-treble*last
            last = value
            waiting += 1
            at += scale
        if waiting < span or judged >= limit:
            break
        for i in range(span):
            lines[oldest, i] = line[i]
        phases[oldest] = -1
        for i in range(symbol+PREFIX):
            a, b = line[i], line[i+repeat]
            products[i] = a*b
            energy[i] = .5*(a*a+b*b)
        same = 0.
        size = 1.6e-7
        for i in range(PREFIX):
            same += products[i]
            size += energy[i]
        for p in range(symbol):
            sames[p] = same
            sizes[p] = size
            same += products[p+PREFIX]-products[p]
            size += energy[p+PREFIX]-energy[p]
        for p in range(symbol):
            vote = sames[p]/sizes[p]
            total[p] += vote-votes[oldest, p]
            votes[oldest, p] = vote
        power = 0.
        for i in range(symbol):
            power += line[i]*line[i]
        # Averaged as logarithms, so that a drum beat in one symbol does not
        # hide the leakage in the others: each has one vote, as in the score.
        powers[oldest] = np.log(power+1e-12)
        oldest += 1
        if oldest == window:
            oldest = 0
            total[:] = 0.                  # no rounding error builds up
            for w in range(window):
                for p in range(symbol):
                    total[p] += votes[w, p]
        peak = 0
        for p in range(1, symbol):
            if total[p] > total[peak]:
                peak = p
        rest = 0.
        for p in range(max(0, peak+CLEAR_OF_PEAK+1-symbol),
                       peak-CLEAR_OF_PEAK):
            rest = max(rest, abs(total[p]))
        for p in range(peak+CLEAR_OF_PEAK+1,
                       min(symbol, peak-CLEAR_OF_PEAK+symbol)):
            rest = max(rest, abs(total[p]))
        score = max(0., (total[peak]-rest)/window)
        if score > SECOND_LOOK:
            aside, alike = second_look(
                lines, (oldest-1) % window, peak, asides, phases,
                repeat)
            score = (0. if alike > ALIKE else
                     max(0., min(score, total[peak]/window-aside)))
        scores[judged] = score
        power = 0.
        for w in range(window):
            power += powers[w]
        levels[judged] = power/window
        judged += 1
        for i in range(span-symbol):
            line[i] = line[i+symbol]
        waiting = span-symbol
    keep = min(n, _HISTORY)
    for i in range(_HISTORY-keep):
        history[i] = history[i+keep]
    for i in range(keep):
        history[_HISTORY-keep+i] = block[n-keep+i, channel]
    count[0], count[1] = waiting, oldest
    state[0], state[1] = at-n, last
    return judged


@njit(cache=True, nogil=True)
def judge(scores, levels, powers, symbols, slow, recent, hits, pace):
    """Turn both channels' scores into evidence of modem signal.

    ``slow``: each channel's running average score, and ``recent``: which of
    its last 8 symbols scored over MODEM_SCORE, both updated. ``hits``: first
    and last symbol of each channel that is modem signal (-1: none).
    ``powers``: each channel's summed level. ``pace``: smoothing of ``slow``.
    """
    hits[:] = -1
    for j in range(symbols):
        for c in range(2):
            o = 1-c
            score = scores[c, j]
            if (max(slow[o], scores[o, j]) >= WORN_SCORE and
                    levels[c, j] < levels[o, j]+LEAK):
                score = 0.                       # leakage from the other
            slow[c] += pace*(score-slow[c])
            recent[c] = (recent[c] << 1 | (score > MODEM_SCORE)) & 0xff
            enough = 0
            for bit in range(8):
                enough += recent[c] >> bit & 1
            if enough >= ENOUGH and recent[c] & 1:
                hits[c, 1] = j
                if hits[c, 0] < 0:
                    hits[c, 0] = j
    for c in range(2):
        powers[c] = 0.
        for j in range(symbols):
            powers[c] += levels[c, j]


class Listener:
    """The running measurement of both channels of a stereo capture, for the
    blocks of one format (V7's unless told otherwise)."""

    def __init__(self, symbol=SYMBOL, lag=LAG, window=WINDOW,
                 backdate=BACKDATE, treble=TREBLE):
        self.symbol, self.lag, self.backdate = symbol, lag, backdate
        self.treble = treble
        self.pace = SLOW*symbol/SYMBOL
        span = symbol+PREFIX+lag+NEAR[-1]  # samples one measurement needs
        self.history = np.zeros((2, _HISTORY))
        self.line = np.zeros((2, span))
        self.lines = np.zeros((2, window, span))
        self.asides = np.zeros((2, window, 2*len(NEAR)+LATER))
        self.phases = np.full((2, window), -1, np.int64)
        self.work = np.zeros((4, symbol+PREFIX))
        self.votes = np.zeros((2, window, symbol))
        self.window = np.zeros((2, window))
        self.total = np.zeros((2, symbol))
        self.count = np.zeros((2, 2), np.int64)
        self.state = np.zeros((2, 2))
        self.scores = np.zeros((2, 1024))
        self.levels = np.zeros((2, 1024))
        self.symbols = 0
        self.slow = np.zeros(2)
        self.recent = np.zeros(2, np.int64)
        self.powers = np.zeros(2)
        self.hits = np.full((2, 2), -1, np.int64)

    def reset(self):
        for array in (self.history, self.line, self.lines, self.votes, self.window,
                      self.total, self.count, self.state, self.slow, self.recent):
            array[...] = 0
        self.phases[...] = -1

    def feed(self, block, scale):
        """Judge the symbols completed by a C-ordered stereo block; return
        how many. ``scores`` holds them, one row per channel."""
        for c in range(2):
            symbols = listen(block, c, scale, self.history[c], self.line[c],
                             self.lines[c], self.asides[c], self.phases[c],
                             self.votes[c], self.window[c], self.total[c],
                             self.work, self.count[c], self.state[c],
                             self.scores[c], self.levels[c], self.symbol,
                             self.lag, self.treble)
        judge(self.scores, self.levels, self.powers, symbols, self.slow,
              self.recent, self.hits, self.pace)
        self.symbols = symbols
        return symbols

    def heard(self, block, end, scale):
        """Feed a block ending at capture position ``end``; return for each
        channel the capture span (start, end) in which modem signal was
        recognised, or None."""
        judged = self.feed(block, scale)
        newest = (end+float(self.state[0, 0]) -
                  (int(self.count[0, 0])-(self.symbol-1))*scale)
        symbol = self.symbol*scale
        spans = [None, None]
        for c in range(2):
            first, last = int(self.hits[c, 0]), int(self.hits[c, 1])
            if first < 0:
                if not judged or self.slow[c] < WORN_SCORE:
                    continue
                first = last = judged-1  # too noisy to be sure at once, but it adds up
            spans[c] = (newest-(judged-1-first+self.backdate)*symbol,
                        newest-(judged-1-last)*symbol)
        return spans


@njit(cache=True, nogil=True)
def render(block, start, spans, count, fade, out):
    """Mix the playable spans [(start, end, channel)] of a stereo block.

    Outside every span the output is silent; each span fades in after its
    start and out before its end.
    """
    n = len(block)
    out[:n] = 0.
    for s in range(count):
        first, last, channel = spans[s, 0], spans[s, 1], int(spans[s, 2])
        a = max(0, int(np.ceil(first-start)))
        b = min(n, int(np.ceil(last-start))) if last-start < n else n
        for i in range(a, b):
            edge = min(start+i-first, last-(start+i))/fade
            if edge >= 1.:
                out[i] = block[i, channel]
            else:
                edge = max(edge, 0.)
                out[i] = block[i, channel]*edge*edge*(3.-2.*edge)


class _Leg:
    """What is known of one input channel. Positions are capture samples."""

    __slots__ = ('open', 'proven', 'known', 'first', 'last', 'reported',
                 'heard')

    def __init__(self, now):
        self.open = False            # may be played
        self.proven = False          # was sound before the current closure
        self.known = False           # has carried modem signal
        self.first = self.last = self.reported = now
        self.heard = -np.inf         # end of what the audio itself gave away


class SoundGuard:
    """Choose the channel to play, from evidence about each channel alone.

    One rule: a channel is played only while it is open. Evidence of modem
    signal (recognised in the audio, or a packet found by the decoder) closes
    it at once, from the evidence's start; it opens again after a stretch
    with none. Nothing else is remembered about how the present state came
    about, so channels may drop, swap, change format or be damaged in any
    order. ``spans`` lists what may be played, in capture positions.
    """

    # Quiet needed to open: longer than the longest gap in the evidence from
    # steady modem signal (72 ms, 100 ms with dropouts).
    BLIP_CLEAR_SECONDS = 0.15        # sound, briefly taken for modem signal
    CLEAR_SECONDS = 0.5              # a channel that carried modem signal
    SUSTAINED_SECONDS = 0.25         # evidence this long is no blip
    MARGIN_SECONDS = 0.003
    FADE_SECONDS = 0.002

    def __init__(self, rate):
        self.lock = threading.Lock()
        self.pinned = None
        self.format = None
        self.set_rate(rate)
        # Compile now: never inside the capture callback.
        silent = np.zeros((4, 2), np.float32)
        Listener().feed(silent, 1.)
        render(silent, 0, self._table, 0, 1., np.zeros(4, np.float32))

    def set_rate(self, rate):
        """Start over for a capture rate. What is pinned or known of the
        format is kept."""
        self.rate = float(rate)
        self.scale = self.rate/48000.
        self.fade = max(1., self.FADE_SECONDS*self.rate)
        self.margin = self.MARGIN_SECONDS*self.rate
        self.listener = Listener()
        self.v8_listener = Listener(V8_SYMBOL, V8_LAG, V8_WINDOW, V8_BACKDATE,
                                    V8_TREBLE)
        self._levels = deque(maxlen=256)  # (end, symbols, left, right) of each block
        self.legs = None
        self.side = None
        self.spans = []
        self._table = np.zeros((8, 3))
        self._next = None                # capture position expected next

    # -- evidence ---------------------------------------------------------

    def listen(self, start, block):
        """Judge a captured stereo block and update the choice."""
        end = int(start)+len(block)
        if self._next is not None and self._next != start:
            # Audio is missing: nothing is known across the gap.
            with self.lock:
                self.listener.reset()
                self.v8_listener.reset()
                self._levels.clear()
                self.legs = self.side = None
                self.spans = []
        self._next = end
        scale = self.scale
        heard = (*enumerate(self.listener.heard(block, end, scale)),
                 *enumerate(self.v8_listener.heard(block, end, scale)))
        with self.lock:
            self._levels.append((
                end, self.listener.symbols, *self.listener.powers.tolist()))
            self._legs(int(start))
            for leg, span in heard:
                if span is not None:
                    self._evidence(leg, span[0], span[1], end)
                    self.legs[leg].heard = max(self.legs[leg].heard, span[1])
            self._choose(end)

    def packet(self, leg, start, end, now, scale=None):
        """A modem packet was decoded on channel ``leg``, reported at ``now``.

        Returns whether the audio had already given it away.
        """
        with self.lock:
            if scale is not None and .05 < scale < 30.:
                self.scale = float(scale)
            self._legs(now)
            if self._leaked(leg, start, end):
                return True
            known = self.legs[leg].heard >= start
            self._evidence(leg, start-self.margin, end, now)
            self._choose(now)
            return known

    def active(self, leg, now):
        """The decoder says ``leg`` is carrying the picture now."""
        with self.lock:
            self._legs(now)
            if self._leaked(leg, now-3920*self.scale, now):
                return
            self._evidence(leg, now, now, now)
            self._choose(now)

    def set_format(self, name, now, played):
        """What the packets say: 'mono' (one channel is free for sound),
        'stereo' or 'other' (neither is), or None (nothing new)."""
        with self.lock:
            if name is None or name == self.format:
                return
            self.format = name
            self._legs(now)
            if name != 'mono' and self.pinned is None and self.side is not None:
                self._cut(None, played+self.fade)
                self.side = None
            self._choose(now)

    def pin(self, side, now):
        """Play ``side`` whatever the format; None hands the choice back."""
        with self.lock:
            self._legs(now)
            self.pinned = side
            self._cut(None, now)
            self.side = None
            if side is not None:
                self.legs[side].open = self.legs[side].proven = True
                self.legs[side].last = min(self.legs[side].last, now)
            self._choose(now)

    @property
    def need(self):
        """Hold, in samples, that lets the audio's own evidence cut in time."""
        return max(BACKDATE*SYMBOL, V8_BACKDATE*V8_SYMBOL)*self.scale

    def _slow(self, leg):
        """The running score of a channel, as whichever format fits it best."""
        return max(self.listener.slow[leg], self.v8_listener.slow[leg])

    # -- the rule -----------------------------------------------------------

    def _legs(self, now):
        if self.legs is None:
            self.legs = (_Leg(now), _Leg(now))
            if self.pinned is not None:
                self.legs[self.pinned].open = True

    def _stretch(self, seconds, packets):
        """Seconds, or this many packets at the present speed if longer."""
        return max(seconds*self.rate, packets*3920*self.scale)

    def _leaked(self, leg, start, end):
        """Whether what the decoder read on ``leg`` is the other channel's
        signal, leaking. The decoder reads leakage in the sound's pauses."""
        if self._slow(1-leg) < WORN_SCORE:
            return False
        own = other = 0.
        symbols = 0
        for block_end, block_symbols, *levels in reversed(self._levels):
            if block_end <= start:
                break
            if block_end <= end+BLOCK_SLACK*self.scale:
                own += levels[leg]
                other += levels[1-leg]
                symbols += block_symbols
        return own < other+LEAK*symbols

    def _evidence(self, leg, start, end, now):
        item = self.legs[leg]
        if start > item.last+self._stretch(self.BLIP_CLEAR_SECONDS, 1.5):
            item.first = start
        item.last = max(item.last, end)
        item.reported = max(item.reported, now)
        item.known = True
        item.open = False
        if item.last-item.first > self._stretch(self.SUSTAINED_SECONDS, 2.5):
            item.proven = False
        self._cut(leg, start)
        if self.side == leg:
            self.side = None

    def _cut(self, leg, at):
        kept = []
        for span in self.spans:
            if (leg is None or span[2] == leg) and span[1] > at:
                span = (span[0], at, span[2])
            if span[1] > span[0]:
                kept.append(span)
        self.spans = kept

    def _choose(self, now):
        for leg, item in enumerate(self.legs):
            if not item.open:
                quiet = now-max(item.last, item.reported)
                needed = (self._stretch(self.BLIP_CLEAR_SECONDS, 1.5)
                          if item.proven else
                          self._stretch(self.CLEAR_SECONDS, 4))
                if (quiet >= needed and
                        self._slow(leg) < CLEAR_SCORE):
                    item.open = item.proven = True
        if self.side is not None and self.legs[self.side].open:
            return                   # keep playing what is playing
        left, right = self.legs
        if self.pinned is not None:
            wanted = self.pinned
        elif self.format == 'mono' and (left.known or right.known):
            # Beside the channel that carried the picture last.
            picture = (0 if not right.known or
                       (left.known and left.last > right.last) else 1)
            wanted = 1-picture
        else:
            return
        if not self.legs[wanted].open:
            return
        self.side = wanted
        item = self.legs[wanted]
        start = item.last+self.margin if item.known else -np.inf
        if self.spans:
            start = max(start, self.spans[-1][1])
        self.spans.append((start, np.inf, wanted))

    # -- playing ------------------------------------------------------------

    def play(self, start, block, out):
        """Write what may be played of ``block`` (from capture position
        ``start``) to ``out``; return the channel heard, or None."""
        end = start+len(block)
        with self.lock:
            self.spans = [span for span in self.spans if span[1] > start]
            spans = [span for span in self.spans if span[0] < end]
        if not spans:
            out[:len(block)] = 0.
            return None
        spans = spans[:len(self._table)]
        for index, span in enumerate(spans):
            self._table[index] = span
        render(block, start, self._table, len(spans), self.fade, out)
        return spans[-1][2]
