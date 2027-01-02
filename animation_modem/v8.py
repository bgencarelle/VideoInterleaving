"""V8 picture packets: the Python side of the compiled library in native/v8.

``Sender`` turns an RGB picture into one 3,920-sample packet; ``Receiver``
turns the sound of one packet back into brightness and colour planes. Each
packet is a complete picture. All arithmetic is compiled; this file finds (or
builds) the library, packs the packet's details and hands arrays over.
"""
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import numpy as np

from animation_modem.transport3 import V8_FAST_MODE, V8_MODE
from animation_modem.wire import FAST_FRAME, PULSE_FRAME

PROFILE = 'v8-mono'
FOLDER = Path(__file__).resolve().parents[1]/'native'/'v8'
# Separate builds keep study packets out of normal V8 sessions.
_STUDY = os.environ.get('V8_PLACEMENT', '')
_RESOLUTION = os.environ.get('V8_RESOLUTION', '')
# Larger pictures in the same packet, and the library version of each.
RESOLUTIONS = {'weighted-320': 23, 'weighted-480': 24, 'weighted-640': 25,
               'fast-30': 26}
# The same by the size of a 4:3 picture, as people choose it.
SIZES = {'240x180': '', '320x240': 'weighted-320', '480x360': 'weighted-480',
         '640x480': 'weighted-640', '320x240-30fps': 'fast-30'}
# Samples in a packet, where it is not the usual one; and the IDs headers have.
FRAMES = {'320x240-30fps': FAST_FRAME}
MODES = {PULSE_FRAME: V8_MODE, FAST_FRAME: V8_FAST_MODE}
if _STUDY not in ('', 'shuffle', 'spread', 'high', 'low', 'split', 'deep', 'stair',
                  'light-whole', 'light-split', 'light-deep', 'light-stair'):
    raise ValueError(f'Unknown V8_PLACEMENT study {_STUDY!r}')
if _RESOLUTION and _RESOLUTION not in RESOLUTIONS:
    raise ValueError(f'Unknown V8_RESOLUTION study {_RESOLUTION!r}')
if _RESOLUTION and _STUDY:
    raise ValueError('Select either V8_RESOLUTION or V8_PLACEMENT')
# The size where none is asked for. A placement study exists at this one only.
SIZE = next(size for size, name in SIZES.items() if name == _RESOLUTION)
VERSION = RESOLUTIONS.get(_RESOLUTION, 22)
PARTS = 14                         # GRIDS in native/v8/src/format.rs
PACKET = 3920
META = 5
# Loop details take turns, one kind per packet (the length, then the phase).
LOOP_NONE, LOOP_FRAMES, LOOP_PHASE = 0, 1, 2
INDEX_DOWN = 0x8000

_lock = threading.Lock()
_libraries = {}                     # by size: each is a library of its own


class V8Unavailable(RuntimeError):
    """The compiled library is missing and could not be built."""


def _target(size):
    if size not in SIZES:
        raise ValueError(f'Picture size must be one of {", ".join(SIZES)}')
    target = FOLDER/'target'
    if _STUDY:
        if size != SIZE:
            raise V8Unavailable('A V8_PLACEMENT study has one picture size')
        return target/'study'/_STUDY
    return target/'resolution'/SIZES[size] if SIZES[size] else target


def library_path(size=None):
    name = {'darwin': 'libv8modem.dylib', 'win32': 'v8modem.dll'}.get(
        sys.platform, 'libv8modem.so')
    return _target(size or SIZE)/'release'/name


def _stale(path):
    if not path.exists():
        return True
    built = path.stat().st_mtime
    sources = [FOLDER/'Cargo.toml', FOLDER/'build.rs',
               *(FOLDER/'src').iterdir(), *(FOLDER/'csrc').iterdir()]
    return any(source.stat().st_mtime > built for source in sources)


def build(quiet=True, size=None):
    """Compile the library for this machine. Nothing is downloaded."""
    cargo = shutil.which('cargo')
    if cargo is None:
        raise V8Unavailable('V8 needs Rust: run '
                            './scripts/setup_modem.sh, then ./scripts/build_v8.sh')
    target, name = _target(size or SIZE), SIZES[size or SIZE]
    environment = dict(os.environ)
    environment['RUSTFLAGS'] = (environment.get('RUSTFLAGS', '')+
                                ' -C target-cpu=native').strip()
    command = [cargo, 'build', '--release', '--offline']
    if _STUDY:
        environment['V8_PLACEMENT'] = _STUDY
        feature = 'lighter-fifth' if _STUDY.startswith('light-') else 'placement-study'
        command.extend(['--no-default-features', '--features', feature, '--target-dir', str(target)])
    if name:
        command.extend(['--features', name, '--target-dir', str(target)])
    done = subprocess.run(command,
                          cwd=FOLDER, env=environment, text=True,
                          capture_output=quiet)
    if done.returncode:
        detail = (done.stderr or '').strip().splitlines()[-12:]
        raise V8Unavailable('V8 did not build:\n'+'\n'.join(detail))
    return library_path(size)


def library(may_build=True, size=None):
    """The loaded library, built first when missing or older than its source.
    With ``may_build`` false (a receiver that is running) it must be there."""
    chosen = size or SIZE
    with _lock:
        if chosen not in _libraries:
            path = library_path(chosen)
            if not may_build and not path.exists():
                raise V8Unavailable('This is a V8 signal and the V8 library is '
                                    'not built here: run ./scripts/build_v8.sh')
            if may_build and _stale(path):
                try:
                    build(size=chosen)
                except V8Unavailable:
                    if not path.exists():
                        raise
            lib = ctypes.CDLL(str(path))
            lib.v8_version.restype = ctypes.c_uint32
            if lib.v8_version() != RESOLUTIONS.get(SIZES[chosen], 22):
                raise V8Unavailable('The V8 library is from another version: '
                                    'run ./scripts/build_v8.sh')
            pointer, size, real = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float
            for name, result, arguments in (
                    ('v8_version', ctypes.c_uint32, ()),
                    ('v8_sender_new', pointer, ()),
                    ('v8_sender_free', None, (pointer,)),
                    ('v8_send', ctypes.c_int32,
                     (pointer, pointer, pointer, pointer, pointer)),
                    ('v8_source_new', pointer,
                     (pointer, size, size, real, real, ctypes.c_uint32)),
                    ('v8_source_free', None, (pointer,)),
                    ('v8_source_planes', ctypes.c_int32,
                     (pointer, ctypes.c_uint32, pointer, pointer)),
                    ('v8_sender_error', size, (pointer, pointer, size)),
                    ('v8_sender_shown', ctypes.c_int32,
                     (pointer, ctypes.c_int32, pointer, pointer)),
                    ('v8_receiver_new', pointer, ()),
                    ('v8_receiver_free', None, (pointer,)),
                    ('v8_most_pixels', size, ()),
                    ('v8_picture_size', ctypes.c_uint32, (size,)),
                    ('v8_receive', ctypes.c_int32,
                     (pointer, pointer, size, ctypes.c_double, ctypes.c_double,
                      size, pointer, pointer, pointer)),
                    ('v8_find', ctypes.c_int32,
                     (pointer, pointer, size, ctypes.c_double, pointer))):
                if (name in ('v8_sender_shown', 'v8_picture_size') and
                        not hasattr(lib, name)):
                    continue            # built before the windows used it
                function = getattr(lib, name)
                function.restype, function.argtypes = result, arguments
            _libraries[chosen] = lib
        return _libraries[chosen]


def available(size=None):
    """(True, '') or (False, why not)."""
    try:
        library(size=size)
    except (V8Unavailable, OSError) as exc:
        return False, str(exc)
    return True, ''


def full_size(aspect_code, size=None):
    """(rows, columns) of a picture when everything arrives, or None."""
    lib = library(may_build=False, size=size)
    if not hasattr(lib, 'v8_picture_size'):
        return None
    size = lib.v8_picture_size(int(aspect_code) & 7)
    return size >> 16, size & 0xffff


def _address(array):
    return array.ctypes.data_as(ctypes.c_void_p)


# A picture's exact width over height goes in the loop field, when there is no loop.
RATIO_UNIT = 8192


def pack_details(aspect_code, source_index, loop=None, direction=1, turn=0,
                 ratio=None):
    """The five bytes in front of the picture: aspect (3 bits), screen bit,
    two bits that are 0, loop kind (2 bits),
    direction and index + 1, the loop length or phase.
    ``ratio``: the picture's exact width over height; not sent with a loop."""
    kind, field = LOOP_NONE, 0
    if ratio is not None and loop is None:
        field = min(max(round(float(ratio)*RATIO_UNIT), 1), 0xffff)
    if loop is not None:
        kind, field = ((LOOP_PHASE, loop.phase_field) if turn % 2 else
                       (LOOP_FRAMES, loop.frames_field))
    index = int(source_index)+1
    if not 1 <= index <= 0x7fff:
        raise ValueError('source_index must be 0..32766')
    if int(direction) < 0:
        index |= INDEX_DOWN
    return bytes([(int(aspect_code) & 7) << 5 | (int(aspect_code) >> 3 & 1) << 4 | kind,
                  index >> 8, index & 255, field >> 8, field & 255])


@dataclass(frozen=True)
class Details:
    aspect_code: int
    screen_aspect: bool
    source_index: int
    direction: int
    loop_kind: int
    loop_field: int

    @property
    def ratio(self):
        """The picture's exact width over height, or None: the aspect's own."""
        return (self.loop_field/RATIO_UNIT
                if self.loop_kind == LOOP_NONE and self.loop_field else None)


def unpack_details(raw):
    index = raw[1] << 8 | raw[2]
    return Details(raw[0] >> 5, bool(raw[0] >> 4 & 1), (index & 0x7fff)-1,
                   -1 if index & INDEX_DOWN else 1, raw[0] & 3,
                   raw[3] << 8 | raw[4])


def _split(room, rows, cols):
    planes, at = [], 0
    for _ in range(3):
        planes.append(room[at:at+rows*cols].reshape(rows, cols))
        at += rows*cols
    return planes


class Source:
    """A picture made ready for one aspect's packets: shrunk most of the way,
    toned, in YCbCr. Never changes, so threads may share it."""

    def __init__(self, rgb, aspect_code, brightness=1.0, gamma=1.0, size=None):
        self._source = None
        rgb = np.ascontiguousarray(rgb, np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8:
            raise ValueError('V8 needs an RGB picture of at least 8x8')
        if not (np.isfinite(brightness) and np.isfinite(gamma) and gamma > 0):
            raise ValueError('brightness and gamma must be numbers, gamma above 0')
        self._lib = library(size=size)
        self.aspect = int(aspect_code) & 7
        self._source = self._lib.v8_source_new(
            _address(rgb), rgb.shape[0], rgb.shape[1], brightness, gamma, self.aspect)
        if not self._source:
            raise RuntimeError('V8 could not shrink the picture')

    def __del__(self):
        if self._source:
            self._lib.v8_source_free(self._source)
            self._source = None

    def planes(self):
        """The picture that is coded, before any coding: brightness and two
        colour planes, bytes, YCbCr as in JPEG."""
        room = np.empty(self._lib.v8_most_pixels(), np.uint8)
        shape = np.zeros(2, np.uint32)
        if self._lib.v8_source_planes(self._source, self.aspect, _address(room),
                                      _address(shape)):
            raise RuntimeError('V8 could not shrink the picture')
        rows, cols = (int(n) for n in shape)
        return _split(room, rows, cols)


class Sender:
    """Pictures in, packets out. Not for two threads at once."""

    _sender = None

    def __init__(self, size=None):
        self.size = size or SIZE
        self.frame = FRAMES.get(self.size, PACKET)
        self._lib = library(size=self.size)
        self._sender = self._lib.v8_sender_new()
        self.info = {}

    def close(self):
        if self._sender:
            self._lib.v8_sender_free(self._sender)
            self._sender = None

    __del__ = close

    def _fail(self):
        room = np.zeros(300, np.uint8)
        count = self._lib.v8_sender_error(self._sender, _address(room), room.size)
        raise RuntimeError('V8 sender: '+bytes(room[:count]).decode(errors='replace'))

    def keep_shown(self, keep=True):
        """Hold on to what ``shown`` gives, from the next packet on."""
        if hasattr(self._lib, 'v8_sender_shown'):
            self._lib.v8_sender_shown(self._sender, bool(keep), None, None)

    def shown(self):
        """The last packet's picture as a receiver has it when everything
        arrives, as ``Source.planes`` gives the one before coding. None
        without ``keep_shown``."""
        room = np.empty(self._lib.v8_most_pixels(), np.uint8)
        shape = np.zeros(2, np.uint32)
        if (not hasattr(self._lib, 'v8_sender_shown') or
                self._lib.v8_sender_shown(self._sender, True, _address(room),
                                          _address(shape))):
            return None
        return _split(room, *(int(n) for n in shape))

    def packet(self, rgb, details, brightness=1.0, gamma=1.0):
        return self.send(Source(rgb, details[0] >> 5, brightness, gamma, self.size),
                         details)

    def send(self, source, details):
        """``packet`` for a Source made for the aspect in ``details``."""
        meta = np.frombuffer(details, np.uint8)
        if source.aspect != details[0] >> 5:
            raise ValueError('the picture was made ready for another aspect')
        if source._lib is not self._lib:
            raise ValueError('the picture was made ready for another size')
        audio, took = np.empty(self.frame, np.float32), np.zeros(1, np.float32)
        if self._lib.v8_send(self._sender, source._source, _address(meta),
                             _address(audio), _address(took)):
            self._fail()
        self.info = {'ms': float(took[0])}
        return audio


@dataclass(frozen=True)
class Picture:
    values: np.ndarray            # brightness, then two colour planes, -1..1
    shapes: tuple                 # their (rows, columns)
    parts: int                    # how many of the PARTS arrived, the first ones
    signal_db: float              # sound quality: signal over noise in the values
    details: Details
    info: dict


class Receiver:
    """The sound of one packet in, one picture out. Not for two threads at once."""

    def __init__(self, looks=3, size=None, may_build=True):
        self.size = size or SIZE
        self._lib = library(may_build, self.size)
        self._receiver = self._lib.v8_receiver_new()
        self._planes = np.empty(self._lib.v8_most_pixels(), np.float32)
        self.looks = int(looks)
        self.info = {}

    def close(self):
        if self._receiver:
            self._lib.v8_receiver_free(self._receiver)
            self._receiver = None

    __del__ = close

    def is_packet(self, audio, start, scale):
        """Do the details at a header hit pass their check? Cheaper than
        ``picture``, and as sure a sign as there is."""
        audio = np.ascontiguousarray(audio, np.float64)
        meta, info = np.zeros(META, np.uint8), np.zeros(8)
        return bool(self._lib.v8_receive(
            self._receiver, _address(audio), len(audio), float(start), float(scale),
            1, _address(meta), None, _address(info)))

    def find(self, audio, scale=1.0):
        """A packet in the last two packets' worth of ``audio`` whose header
        cannot be read, by the known tones in its body: (start, scale) or
        None. ``scale``: captured samples per nominal one, within 4 %."""
        audio = np.ascontiguousarray(audio, np.float64)
        found = np.zeros(2)
        if not self._lib.v8_find(self._receiver, _address(audio), len(audio),
                                 float(scale), _address(found)):
            return None
        return float(found[0]), float(found[1])

    def picture(self, audio, start, scale):
        """``start`` and ``scale``: the header hit in ``audio``, as
        transport3.measure_pulses gives it (template start, captured samples
        per nominal one). None when the first part cannot
        be read."""
        audio = np.ascontiguousarray(audio, np.float64)
        if audio.ndim == 2:
            audio = np.ascontiguousarray(audio[:, 0])
        meta, info = np.zeros(META, np.uint8), np.zeros(8)
        found = self._lib.v8_receive(self._receiver, _address(audio), len(audio),
                                     float(start), float(scale), self.looks,
                                     _address(meta), _address(self._planes),
                                     _address(info))
        self.info = {'start': float(info[4]), 'scale': float(info[5])}
        if not found:
            return None
        rows, cols = int(info[0]), int(info[1])
        return Picture(self._planes[:3*rows*cols].copy(), ((rows, cols),)*3,
                       int(info[3]),
                       float(-10*np.log10(max(info[2], 1e-9))),
                       unpack_details(bytes(meta)), self.info)


class AnyReceiver:
    """A Receiver for every picture size that is built here and has packets of
    ``frame`` samples. A packet says by its check which size it is. Builds nothing.

    Until a packet was read every size is tried. From then on a packet that is
    not of the last size is tried as one other, in turn: on a bad line a missed
    packet costs two tries and not four, and when the sender changes its size
    at most two pictures are missed."""

    def __init__(self, looks=3, frame=PULSE_FRAME):
        self._receivers, reason = [], None
        for size in sorted(SIZES, key=lambda size: size != SIZE):
            if FRAMES.get(size, PACKET) != frame:
                continue
            try:
                self._receivers.append(Receiver(looks, size, may_build=False))
            except (V8Unavailable, OSError) as exc:
                reason = reason or exc
        if not self._receivers:
            raise reason or V8Unavailable('No V8 library for these packets is built here')
        self._known = False
        self.info = {}

    @property
    def size(self):
        """That of the last packet read."""
        return self._receivers[0].size

    def _other(self, audio, start, scale):
        """The receiver of another size whose packet this is, now the first."""
        for _ in range(1 if self._known else len(self._receivers)-1):
            if len(self._receivers) < 2:
                break
            other = self._receivers.pop(1)
            if other.is_packet(audio, start, scale):
                self._receivers.insert(0, other)
                self._known = True
                return other
            self._receivers.append(other)
        return None

    def is_packet(self, audio, start, scale):
        if self._receivers[0].is_packet(audio, start, scale):
            self._known = True
            return True
        return self._other(audio, start, scale) is not None

    def find(self, audio, scale=1.0):
        return self._receivers[0].find(audio, scale)    # the same for all sizes

    def picture(self, audio, start, scale):
        receiver = self._receivers[0]
        picture, self.info = receiver.picture(audio, start, scale), receiver.info
        if picture is not None:
            self._known = True
            return picture
        receiver = self._other(audio, start, scale)
        if receiver is not None:
            picture, self.info = receiver.picture(audio, start, scale), receiver.info
        return picture
