"""Lazy runtime thumbnails for the unbaked scope image source.

The baked scope path stays entirely image-loader-free. This adapter is only
constructed for ``--scope-source images``; it decodes the current image pair
on a small worker pool and exposes the same ``thumb()`` interface as an
``XYLibrary``. Geometry remains an offline-bake feature.
"""
from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import threading
import time

from functools import lru_cache

import numpy as np
from numba import njit
from scope_numeric import image_bytes

# Alpha sources for the thumbnail kernels.
_ALPHA_OPAQUE, _ALPHA_CHANNEL, _ALPHA_RIGHT_HALF = 0, 1, 2

# Keep at least this many source pixels per thumbnail pixel before Lanczos.
# Measured: 4x is indistinguishable from a full-size Lanczos; 2x (JPEG 1/4 DCT
# or a 5x5 box from 1280 px) lets detail finer than the thumbnail alias back.
_MARGIN = 4
_LANCZOS_A = 3

_libwebp = None
_libwebp_tried = False
_libwebp_lock = threading.Lock()


def _webp_library():
    """libwebp via ctypes (as local mode uses), or None to fall back to Pillow."""
    global _libwebp, _libwebp_tried
    with _libwebp_lock:
        if not _libwebp_tried:
            _libwebp_tried = True
            try:
                from libwebp_loader import init_libwebp
                _libwebp = init_libwebp()
            except Exception:
                _libwebp = None
        return _libwebp


_turbojpeg = None
_turbojpeg_tried = False


def _jpeg_decoder():
    """The TurboJPEG decoder image_loader uses, or None to fall back to Pillow."""
    global _turbojpeg, _turbojpeg_tried
    with _libwebp_lock:
        if not _turbojpeg_tried:
            _turbojpeg_tried = True
            try:
                from turbojpeg_loader import get_turbojpeg
                _turbojpeg = get_turbojpeg()
            except Exception:
                _turbojpeg = None
        return _turbojpeg


def _decode_side_by_side_jpeg(encoded, picture_width, picture_height):
    """Decode a side-by-side JPEG to RGB, shrunk by DCT scaling where possible.

    Uses the smallest scale that divides the half width exactly and keeps each
    half at least _MARGIN times the requested picture size: smaller DCT scales
    fold fine detail into false patterns. Returns the pixels and the full-size
    (width, height) of one half, which the letterbox must be computed from:
    rounding a scaled size can shift it.
    """
    decoder = _jpeg_decoder()
    if decoder is not None:
        from turbojpeg import TJPF_RGB
        width, height, _, _ = decoder.decode_header(encoded)
        best = None
        for num, den in sorted(decoder.scaling_factors, key=lambda f: f[0] / f[1]):
            # The scale must divide the half width exactly, or the picture |
            # alpha boundary falls inside a scaled pixel and smears the mask.
            if (num <= den and width % 2 == 0 and ((width // 2) * num) % den == 0
                    and (width // 2) * num / den >= _MARGIN * picture_width
                    and height * num / den >= _MARGIN * picture_height):
                best = (num, den)
                break
        pixels = decoder.decode(encoded, pixel_format=TJPF_RGB,
                                scaling_factor=None if best == (1, 1) else best)
        return pixels, (width // 2, height)
    from PIL import Image
    with Image.open(BytesIO(encoded)) as image:
        width, height = image.size
        if width % 16 == 0:  # Pillow picks the scale itself; only when any divides
            image.draft('RGB', (2 * _MARGIN * picture_width, _MARGIN * picture_height))
        pixels = np.asarray(image if image.mode == 'RGB' else image.convert('RGB'))
    return pixels, (width // 2, height)


def _decode_webp_rgba(path):
    """Decode a WebP file straight to an RGBA array with libwebp, or None."""
    import ctypes
    lib = _webp_library()
    if lib is None:
        return None
    data = Path(path).read_bytes()
    width, height = ctypes.c_int(), ctypes.c_int()
    if not lib.WebPGetInfo(data, len(data), ctypes.byref(width), ctypes.byref(height)):
        raise ValueError(f"invalid WebP: {path}")
    rgba = np.empty((height.value, width.value, 4), dtype=np.uint8)
    if not lib.WebPDecodeRGBAInto(
            data, len(data), rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rgba.size, width.value * 4):
        raise RuntimeError(f"WebP decode failed: {path}")
    return rgba


@lru_cache(maxsize=32)
def _axis_weights(n_in, n_out):
    """Lanczos-3 taps for one axis, with Pillow's pixel-centre convention.

    Returns (first, count, weights, low, high): output pixel o is the weighted
    sum of inputs first[o] .. first[o]+count[o]-1, and is clamped to the
    min/max of inputs low[o] .. high[o]-1 (its own footprint, one output pixel
    either side) so edges keep Lanczos sharpness without ringing.
    """
    scale = n_in / n_out
    stretch = max(scale, 1.0)
    support = _LANCZOS_A * stretch
    first = np.empty(n_out, np.int64)
    count = np.empty(n_out, np.int64)
    low = np.empty(n_out, np.int64)
    high = np.empty(n_out, np.int64)
    rows = []
    for o in range(n_out):
        centre = (o + 0.5) * scale
        start = max(0, int(np.floor(centre - support)))
        stop = min(n_in, int(np.ceil(centre + support)))
        x = (np.arange(start, stop) + 0.5 - centre) / stretch
        taps = np.sinc(x) * np.sinc(x / _LANCZOS_A) * (np.abs(x) < _LANCZOS_A)
        rows.append(taps / taps.sum())
        first[o], count[o] = start, stop - start
        low[o] = min(n_in - 1, max(0, int(np.floor(centre - stretch))))
        high[o] = min(n_in, max(low[o] + 1, int(np.ceil(centre + stretch))))
    weights = np.zeros((n_out, int(count.max())), np.float32)
    for o, taps in enumerate(rows):
        weights[o, :len(taps)] = taps
    for array in (first, count, weights, low, high):
        array.setflags(write=False)
    return first, count, weights, low, high


# sRGB code value (in 1/16 steps) -> linear light, for SCOPE_LIVE_LINEAR_LIGHT.
_LINEAR_STEPS = 16
_SRGB_TO_LINEAR = np.empty(255 * _LINEAR_STEPS + 1, np.float32)
_codes = np.arange(_SRGB_TO_LINEAR.size) / (255.0 * _LINEAR_STEPS)
_SRGB_TO_LINEAR[:] = np.where(_codes <= 0.04045, _codes / 12.92,
                              ((_codes + 0.055) / 1.055) ** 2.4)
_SRGB_TO_LINEAR.setflags(write=False)
del _codes


@njit(cache=True, nogil=True)
def _reduce_planes(pixels, picture_width, box, alpha_source, linear, to_linear):
    """uint8 picture -> float32 luminance and coverage planes, box x box averaged.

    Luminance uses Pillow's "L" weights; with ``linear`` it is converted to
    linear light first so averaging adds light, not code values. Coverage is
    channel 3 (_ALPHA_CHANNEL), the same-sized right half's luminance
    (_ALPHA_RIGHT_HALF), or opaque.
    """
    height = pixels.shape[0] // box
    width = picture_width // box
    luminance = np.empty((height, width), np.float32)
    coverage = np.empty((height, width), np.float32)
    inverse = 1.0 / (box * box)
    for y in range(height):
        for x in range(width):
            lum = 0.0
            cov = 0.0
            for dy in range(box):
                row = y * box + dy
                for dx in range(box):
                    column = x * box + dx
                    p = pixels[row, column]
                    value = p[0] * 0.299 + p[1] * 0.587 + p[2] * 0.114
                    if linear:
                        value = to_linear[int(value * _LINEAR_STEPS + 0.5)]
                    lum += value
                    if alpha_source == _ALPHA_CHANNEL:
                        cov += p[3]
                    elif alpha_source == _ALPHA_RIGHT_HALF:
                        q = pixels[row, column + picture_width]
                        cov += q[0] * 0.299 + q[1] * 0.587 + q[2] * 0.114
                    else:
                        cov += 255.0
            luminance[y, x] = lum * inverse
            coverage[y, x] = cov * inverse
    return luminance, coverage


@njit(cache=True, nogil=True)
def _lanczos_plane(plane, x_first, x_count, x_weights, x_low, x_high,
                   y_first, y_count, y_weights, y_low, y_high):
    """Separable Lanczos resample with anti-ringing (see _axis_weights).

    The vertical pass runs first, a whole row at a time, so it vectorizes and
    the horizontal pass only sees the few output rows.
    """
    columns = plane.shape[1]
    out_columns = x_first.shape[0]
    out_rows = y_first.shape[0]
    tall = np.zeros((out_rows, columns), np.float32)
    tall_min = np.empty((out_rows, columns), np.float32)
    tall_max = np.empty((out_rows, columns), np.float32)
    for o in range(out_rows):
        acc = tall[o]
        start = y_first[o]
        for t in range(y_count[o]):
            weight = y_weights[o, t]
            row = plane[start + t]
            for x in range(columns):
                acc[x] += weight * row[x]
        low = tall_min[o]
        high = tall_max[o]
        row = plane[y_low[o]]
        for x in range(columns):
            low[x] = row[x]
            high[x] = row[x]
        for y in range(y_low[o] + 1, y_high[o]):
            row = plane[y]
            for x in range(columns):
                low[x] = min(low[x], row[x])
                high[x] = max(high[x], row[x])
    out = np.empty((out_rows, out_columns), np.float32)
    for y in range(out_rows):
        line = tall[y]
        line_min = tall_min[y]
        line_max = tall_max[y]
        for o in range(out_columns):
            acc = np.float32(0.0)
            start = x_first[o]
            for t in range(x_count[o]):
                acc += x_weights[o, t] * line[start + t]
            low = line_min[x_low[o]]
            high = line_max[x_low[o]]
            for x in range(x_low[o] + 1, x_high[o]):
                low = min(low, line_min[x])
                high = max(high, line_max[x])
            out[y, o] = min(max(acc, low), high)
    return out


def _to_srgb_codes(linear):
    linear = np.clip(linear, 0.0, 1.0)
    return 255.0 * np.where(linear <= 0.0031308, 12.92 * linear,
                            1.055 * np.power(linear, 1 / 2.4) - 0.055)


def _thumbnail(pixels, picture_width, out_width, out_height, fit_width,
               fit_height, alpha_source, linear=False):
    """Letterboxed uint8 [luminance, coverage] thumbnail of a decoded picture."""
    ratio = min(picture_width / fit_width, pixels.shape[0] / fit_height)
    box = max(1, int(ratio // _MARGIN))
    luminance, coverage = _reduce_planes(pixels, picture_width, box,
                                         alpha_source, linear, _SRGB_TO_LINEAR)
    weights = (_axis_weights(luminance.shape[1], fit_width)
               + _axis_weights(luminance.shape[0], fit_height))
    lum = _lanczos_plane(luminance, *weights)
    if linear:
        lum = _to_srgb_codes(lum)
    out = np.zeros((out_height, out_width, 2), np.uint8)
    top = (out_height - fit_height) // 2
    left = (out_width - fit_width) // 2
    area = (slice(top, top + fit_height), slice(left, left + fit_width))
    out[area + (0,)] = np.clip(np.floor(lum + 0.5), 0, 255)
    if alpha_source == _ALPHA_OPAQUE:
        out[area + (1,)] = 255
    else:
        cov = _lanczos_plane(coverage, *weights)
        out[area + (1,)] = np.clip(np.floor(cov + 0.5), 0, 255)
    return out


def warm_thumbnail_kernels():
    """Compile (or load from cache) the thumbnail kernels for every layout."""
    # Numba types read-only arrays (Pillow's np.asarray) apart from writable
    # ones (TurboJPEG, libwebp), so both need compiling before playback.
    for channels, alpha_source in ((3, _ALPHA_OPAQUE), (4, _ALPHA_CHANNEL),
                                   (3, _ALPHA_RIGHT_HALF)):
        for writeable in (True, False):
            pixels = np.zeros((8, 16, channels), np.uint8)
            pixels.setflags(write=writeable)
            for linear in (False, True):
                _thumbnail(pixels, 8, 4, 4, 4, 4, alpha_source, linear)


@dataclass(frozen=True)
class DecodedImagePair:
    """An immutable, atomically decoded main/float image pair."""

    main: np.ndarray
    floating: np.ndarray
    requested_at_ns: int
    decode_started_at_ns: int
    ready_at_ns: int


class _ThumbShape:
    """Array-like shape/length facade used by scope calibration and checks."""

    def __init__(self, library):
        self.library = library
        self.shape = (library.source.frames, library.source.height,
                      library.source.width, 2)
        self.ndim = 4

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        return self.library.thumb(index)


class RuntimeThumbnailLibrary:
    """One folder of source images presented as lazily decoded thumbnails."""

    def __init__(self, source, layer, folder):
        self.source = source
        self.layer = layer
        self.folder = int(folder)
        self.thumbs = _ThumbShape(self)
        self.stipple_xy = None
        self.stipple_lae = None
        self.stipple_mass = None
        self.verts = np.empty((0, 2), dtype=np.int16)
        self.flags = None
        self.format = {"thumbnail_channels": ["raw_luminance", "alpha"]}

    def __len__(self):
        return self.source.frames

    def thumb(self, index):
        return self.source.thumb(self.layer, self.folder, index)

    @property
    def raw_thumbnail(self):
        return True

    @property
    def raster_precondition(self):
        return 0.0

    def stipple(self, _index):
        return None


class RuntimeScopeImageSource:
    """Decode complete source pairs off-thread with bounded prefetch.

    ``main_paths`` and ``float_paths`` use make_file_lists' existing ordering,
    so the image-clock and folder-selector choices agree with the other modes.
    The fixed thumbnail canvas prevents a mixed source aspect ratio from
    changing the renderer's sample grid; each image is contained without
    stretching, with transparent padding.
    """

    def __init__(self, main_paths, float_paths, *, width=128, workers=2,
                 cache_size=16, max_pending_pairs=None, linear_light=False):
        warm_thumbnail_kernels()  # compile/load before the first frame needs it
        self.main_paths = self._normalize_paths(main_paths, "main")
        self.float_paths = self._normalize_paths(float_paths, "float")
        if not self.main_paths or not self.float_paths:
            raise ValueError("live scope needs both face and float image folders")
        if len(self.main_paths) != len(self.float_paths):
            raise ValueError("live scope face/float frame counts differ")
        if not self.main_paths[0] or not self.float_paths[0]:
            raise ValueError("live scope has an empty face or float folder list")

        self.frames = len(self.main_paths)
        self.width = max(16, int(width))
        self.linear_light = bool(linear_light)
        self.height = self._canvas_height(self.main_paths[0][0], self.width)
        self.main_libs = [RuntimeThumbnailLibrary(self, "main", i)
                          for i in range(len(self.main_paths[0]))]
        self.float_libs = [RuntimeThumbnailLibrary(self, "float", i)
                           for i in range(len(self.float_paths[0]))]
        self.cache_size = max(2, int(cache_size))
        self.cache_pair_limit = max(1, self.cache_size // 2)
        self.max_pending_pairs = max(
            max(1, int(workers)),
            int(max_pending_pairs if max_pending_pairs is not None
                else max(1, int(workers)) * 2))
        self._cache = OrderedDict()
        self._decoded_assets = OrderedDict()
        self._pending_pairs = OrderedDict()
        self._failed_pairs = OrderedDict()
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, int(workers)), thread_name_prefix="scope-images")
        self._stats = {
            "pair_requests": 0,
            "pair_ready": 0,
            "pair_misses": 0,
            "decode_failures": 0,
            "prefetch_evictions": 0,
            "queue_full": 0,
        }
        self._retry_failed_after_ns = 1_000_000_000
        self._deadline_preparation = None
        self._last_deadline_pair = None
        self._deadline_index = None
        self._deadline_period = None

    def configure_deadlines(self, index_at, period):
        """Application playback prepares clock-selected future thumbnail pairs.

        Standalone library/calibration callers retain the ordinary lazy cache.
        The owner's lock serializes UI planning and render-worker lookups.
        """
        from image_preparation import DeadlinePreparer
        self._deadline_index = index_at
        self._deadline_period = period
        def failed(key, exc):
            self._stats['decode_failures'] += 1
            self._failed_pairs[(key[0], *key[1])] = (
                f'{type(exc).__name__}: {exc}', time.monotonic_ns())
            while len(self._failed_pairs) > self.cache_pair_limit:
                self._failed_pairs.popitem(last=False)
        self._deadline_preparation = DeadlinePreparer(
            lambda index, folders, submitted: self._load_pair(
                (index, *folders), round(submitted*1e9)),
            workers=2, capacity=12, period=period(), on_error=failed,
            with_submission_time=True)

    @staticmethod
    def _normalize_paths(paths, layer):
        root = Path(__file__).resolve().parent
        normalized = []
        for frame in paths:
            row = []
            for path in frame:
                if path in (None, ""):
                    raise ValueError(f"live scope {layer} list contains an empty image path")
                path = Path(path)
                row.append(str(path if path.is_absolute() else (root / path).resolve()))
            normalized.append(row)
        if normalized and any(len(row) != len(normalized[0]) for row in normalized):
            raise ValueError(f"live scope {layer} image list is not rectangular")
        return normalized

    @staticmethod
    def _open_image(path):
        from PIL import Image

        suffix = Path(path).suffix.lower()
        if suffix in (".npy", ".spy", ".npz", ".spz"):
            if suffix in (".npy", ".spy"):
                array = np.load(path, mmap_mode="r")
            else:
                with np.load(path) as archive:
                    key = "image" if "image" in archive else "arr_0"
                    if key not in archive:
                        raise ValueError(f"no image array in {path}")
                    array = archive[key].copy()
            if array.ndim != 3 or array.shape[2] not in (3, 4):
                raise ValueError(f"unsupported live scope image array: {path} "
                                 f"({array.shape})")
            if array.dtype != np.uint8:
                array = image_bytes(np.ascontiguousarray(array))
            return Image.fromarray(np.asarray(array).copy())
        return Image.open(path)

    @classmethod
    def _canvas_height(cls, first_path, width):
        with cls._open_image(first_path) as image:
            source_width, source_height = image.size
            if image.mode not in ("RGBA", "LA") and "transparency" not in image.info:
                if Path(first_path).suffix.lower() in (".jpg", ".jpeg"):
                    source_width = max(1, source_width // 2)
        return max(1, int(round(source_height * width / max(source_width, 1))))

    def _path(self, layer, folder, index):
        paths = self.main_paths if layer == "main" else self.float_paths
        return paths[index % self.frames][folder]

    def _decode(self, path):
        """Decode one picture into an immutable [luminance, coverage] thumbnail.

        JPEGs are decoded with TurboJPEG (as image_loader does), shrunk by DCT
        scaling to no less than _MARGIN x the thumbnail; WebP with libwebp,
        then box-averaged to the same margin. Both fall back to Pillow if their
        library is missing. Numba kernels then convert to luminance and
        resample with Lanczos-3 (as Pillow did), clamped against ringing.
        """
        from PIL import Image

        suffix = Path(path).suffix.lower()
        encoded = None
        if suffix in ('.jpg', '.jpeg'):
            encoded = Path(path).read_bytes()
            with self._lock:
                cached = self._decoded_assets.get(encoded)
                if cached is not None:
                    self._decoded_assets.move_to_end(encoded)
                    return cached
            # JPEGs are side by side: picture | alpha.
            pixels, full_size = _decode_side_by_side_jpeg(
                encoded, self.width, self.height)
            picture_width = pixels.shape[1] // 2
            if picture_width < 1 or full_size[0] < 1:
                raise ValueError(f"invalid side-by-side JPEG: {path}")
            alpha_source = _ALPHA_RIGHT_HALF
        else:
            pixels = _decode_webp_rgba(path) if suffix == '.webp' else None
            if pixels is not None:
                alpha_source = _ALPHA_CHANNEL
            else:
                with self._open_image(path) as image:
                    has_alpha = image.mode in ("RGBA", "LA") or "transparency" in image.info
                    pixels = np.asarray(image.convert("RGBA" if has_alpha else "RGB"))
                alpha_source = _ALPHA_CHANNEL if has_alpha else _ALPHA_OPAQUE
            picture_width = pixels.shape[1]
            full_size = (picture_width, pixels.shape[0])

        # Letterbox from the full-size picture, exactly as before DCT scaling.
        scale = min(self.width / max(full_size[0], 1),
                    self.height / max(full_size[1], 1))
        fit_width = max(1, int(round(full_size[0] * scale)))
        fit_height = max(1, int(round(full_size[1] * scale)))
        thumb = _thumbnail(np.ascontiguousarray(pixels), picture_width,
                           self.width, self.height, fit_width, fit_height,
                           alpha_source, self.linear_light)
        thumb.setflags(write=False)
        if encoded is not None:
            with self._lock:
                self._decoded_assets[encoded] = thumb
                while len(self._decoded_assets) > 2:
                    self._decoded_assets.popitem(last=False)
        return thumb

    def _pair_key(self, index, main_folder, float_folder):
        return (int(index) % self.frames,
                int(main_folder) % len(self.main_paths[0]),
                int(float_folder) % len(self.float_paths[0]))

    def _load_pair(self, key, requested_at_ns):
        index, main_folder, float_folder = key
        started_ns = time.monotonic_ns()
        main = self._decode(self._path("main", main_folder, index))
        floating = self._decode(self._path("float", float_folder, index))
        return DecodedImagePair(
            main, floating, int(requested_at_ns), started_ns,
            time.monotonic_ns())

    def _request_pair(self, key, *, priority):
        """Submit one pair while keeping running plus queued work bounded."""
        with self._lock:
            if key in self._cache or key in self._pending_pairs:
                return True
            failed = self._failed_pairs.get(key)
            if failed is not None:
                if time.monotonic_ns() - failed[1] < self._retry_failed_after_ns:
                    return False
                self._failed_pairs.pop(key, None)

            if len(self._pending_pairs) >= self.max_pending_pairs:
                evicted = False
                if priority:
                    # Superseded queued lookahead is disposable; keep already
                    # running decodes bounded and let them finish harmlessly.
                    for old_key, old_future in tuple(self._pending_pairs.items()):
                        if old_future.running():
                            continue
                        if old_future.cancel():
                            self._pending_pairs.pop(old_key, None)
                            self._stats["prefetch_evictions"] += 1
                            evicted = True
                            break
                if not evicted:
                    self._stats["queue_full"] += 1
                    return False

            self._stats["pair_requests"] += 1
            requested_at_ns = time.monotonic_ns()
            future = self._pool.submit(self._load_pair, key, requested_at_ns)
            self._pending_pairs[key] = future

        def complete(done):
            try:
                pair = done.result()
            except CancelledError:
                return
            except Exception as exc:
                with self._lock:
                    if self._pending_pairs.get(key) is done:
                        self._pending_pairs.pop(key, None)
                    self._failed_pairs[key] = (
                        f"{type(exc).__name__}: {exc}", time.monotonic_ns())
                    self._failed_pairs.move_to_end(key)
                    while len(self._failed_pairs) > self.cache_pair_limit:
                        self._failed_pairs.popitem(last=False)
                    self._stats["decode_failures"] += 1
                return

            with self._lock:
                if self._pending_pairs.get(key) is done:
                    self._pending_pairs.pop(key, None)
                self._failed_pairs.pop(key, None)
                self._cache[key] = pair
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_pair_limit:
                    self._cache.popitem(last=False)

        future.add_done_callback(complete)
        return True

    def thumb(self, layer, folder, index):
        """Synchronous compatibility access for startup/calibration callers.

        Playback uses :meth:`ready_pair` and never calls this method on the
        render worker. A synchronous decode here preserves the array-like
        ``XYLibrary.thumb`` contract for calibration and external callers.
        """
        folder = int(folder) % (len(self.main_paths[0]) if layer == "main"
                                else len(self.float_paths[0]))
        index = int(index) % self.frames
        with self._lock:
            for key in reversed(self._cache):
                pair_index, main_folder, float_folder = key
                if pair_index != index:
                    continue
                if layer == "main" and main_folder == folder:
                    self._cache.move_to_end(key)
                    return self._cache[key].main
                if layer == "float" and float_folder == folder:
                    self._cache.move_to_end(key)
                    return self._cache[key].floating
        return self._decode(self._path(layer, folder, index))

    def ready_pair(self, index, main_folder, float_folder):
        """Return both cached thumbnails, or request them and return ``None``.

        A partially decoded pair is never exposed. The returned record also
        carries monotonic decode timestamps for presentation-age accounting.
        """
        key = self._pair_key(index, main_folder, float_folder)
        with self._lock:
            if self._deadline_preparation is not None:
                pair = self._deadline_preparation.get(key[0], key[1:])
                if pair is None and self._last_deadline_pair is not None:
                    pinned_key, pinned_pair = self._last_deadline_pair
                    if pinned_key == key:
                        pair = pinned_pair
                self._stats['pair_ready' if pair is not None else 'pair_misses'] += 1
                if pair is not None:
                    # A field group may still need this exact pair after the
                    # UI clock advances. Keep one until a new pair is actually
                    # requested by the trace worker, never a nearby substitute.
                    self._last_deadline_pair = (key, pair)
                    self._failed_pairs.pop(key, None)
                return pair
            pair = self._cache.get(key)
            if pair is not None:
                self._cache.move_to_end(key)
                self._stats["pair_ready"] += 1
                return pair
            self._stats["pair_misses"] += 1
        self._request_pair(key, priority=True)
        return None

    @staticmethod
    def _lookahead(index, direction, frames, count, *, pingpong=True):
        """Return distinct upcoming indices in the requested playback direction."""
        if frames <= 1 or count <= 0:
            return ()
        current = int(index) % frames
        step = -1 if int(direction) < 0 else 1
        result = []
        for _ in range(int(count)):
            following = current + step
            if pingpong:
                if following < 0:
                    step = 1
                    following = 1
                elif following >= frames:
                    step = -1
                    following = frames - 2
            else:
                following %= frames
            if following not in result and following != index:
                result.append(following)
            current = following
        return tuple(result)

    def prefetch(self, index, main_folder, float_folder, *, direction=1,
                 lookahead=2, pingpong=True):
        """Prioritize the current pair, then bounded directional lookahead."""
        index = int(index) % self.frames
        main_folder = int(main_folder) % len(self.main_paths[0])
        float_folder = int(float_folder) % len(self.float_paths[0])
        if self._deadline_preparation is not None:
            with self._lock:
                self._deadline_preparation.period = self._deadline_period()
                self._deadline_preparation.plan(
                    (main_folder, float_folder), index, self._deadline_index)
            return
        self._request_pair((index, main_folder, float_folder), priority=True)
        for frame in self._lookahead(index, direction, self.frames, lookahead,
                                     pingpong=pingpong):
            self._request_pair((frame, main_folder, float_folder), priority=False)

    def snapshot(self):
        """Return bounded decode/cache activity and queue state."""
        with self._lock:
            preparation = (self._deadline_preparation.snapshot()
                           if self._deadline_preparation else None)
            return {
                **self._stats,
                "pair_requests": (preparation['requested'] if preparation else
                                  self._stats['pair_requests']),
                "prefetch_evictions": (preparation['cancelled'] if preparation else
                                       self._stats['prefetch_evictions']),
                "queue_full": (preparation['capacity_skips'] if preparation else
                               self._stats['queue_full']),
                "cache_pairs": preparation['ready'] if preparation else len(self._cache),
                "cache_pair_limit": (self._deadline_preparation.capacity if preparation
                                     else self.cache_pair_limit),
                "pending_pairs": (preparation['pending'] if preparation else
                                  len(self._pending_pairs)),
                "pending_pair_limit": (self._deadline_preparation.workers if preparation
                                       else self.max_pending_pairs),
                "failed_pairs": len(self._failed_pairs),
                "pinned_pair": self._last_deadline_pair is not None,
                "deadline_preparation": preparation,
            }

    def close(self):
        if self._deadline_preparation is not None:
            self._deadline_preparation.close()
        self._last_deadline_pair = None
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
