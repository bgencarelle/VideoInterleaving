"""The picture folders as the source of modem mode.

This is deliberately only a source adapter.  It reuses the application's
folder lists, image loader, and sliding FIFO, while the modem keeps its own
timing and audio output path.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import numpy as np
from numba import njit
from PIL import Image


@njit(cache=True, nogil=True)
def _composite_rgb(main, front, main_sbs, front_sbs, background):
    """Opaque Pillow alpha-over rounding, fused without full RGBA layers."""
    height = main.shape[0]
    width = main.shape[1] // 2 if main_sbs else main.shape[1]
    front_width = front.shape[1] // 2 if front_sbs else front.shape[1]
    out = np.empty((height, width, 3), np.uint8)
    for y in range(height):
        for x in range(width):
            ma = (int(main[y, x + width, 0]) if main_sbs else
                  int(main[y, x, 3]) if main.shape[2] == 4 else 255)
            fa = 0
            if y < front.shape[0] and x < front_width:
                fa = (int(front[y, x + front_width, 0]) if front_sbs else
                      int(front[y, x, 3]) if front.shape[2] == 4 else 255)
            for c in range(3):
                mixed = int(main[y, x, c])*ma + int(background[c])*(255-ma) + 128
                value = (mixed + (mixed >> 8)) >> 8
                if fa:
                    mixed = int(front[y, x, c])*fa + value*(255-fa) + 128
                    value = (mixed + (mixed >> 8)) >> 8
                out[y, x, c] = value
    return out


def warmup_compositor():
    """Compile the layering before live audio scheduling begins."""
    image = np.zeros((2, 4, 3), np.uint8)
    _composite_rgb(image, image, True, True, (4, 4, 4))
    frozen = image.view()
    frozen.setflags(write=False)
    for main, front in ((frozen, frozen), (image, frozen), (frozen, image)):
        _composite_rgb(main, front, True, True, (4, 4, 4))


class RuntimeImageLibrary:
    """Load normal face/float images ahead of the modem's target index."""

    def __init__(self, *, rebuild=False, capacity=1):
        import settings
        from image_loader import FIFOImageBuffer, ImageLoader
        import make_file_lists

        self.root = Path(settings.IMAGES_DIR).resolve()
        if rebuild or not self._has_lists(settings.GENERATED_LISTS_DIR):
            make_file_lists.process_files()

        main_csv, float_csv = make_file_lists.select_image_list_files()
        self.main_paths, _ = make_file_lists.load_image_paths_from_csv(main_csv)
        self.float_paths, _ = make_file_lists.load_image_paths_from_csv(float_csv)
        repo = Path(__file__).resolve().parent
        self.main_paths = [[self._absolute(path, repo) for path in row]
                           for row in self.main_paths]
        self.float_paths = [[self._absolute(path, repo) for path in row]
                            for row in self.float_paths]
        if not self.main_paths or not self.float_paths:
            raise ValueError('Normal modem source has no face/float image frames')
        if len(self.main_paths) != len(self.float_paths):
            raise ValueError('Normal modem source face/float frame counts differ')
        if not self.main_paths[0] or not self.float_paths[0]:
            raise ValueError('Normal modem source has an empty folder list')

        self.frames = len(self.main_paths)
        self.mains = list(range(len(self.main_paths[0])))
        self.floats = list(range(len(self.float_paths[0])))
        self.loader = ImageLoader()
        self.loader.set_paths(self.main_paths, self.float_paths)

        self.capacity = max(1, int(capacity))
        self._buffers = {}
        self._pending = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1,
                                        thread_name_prefix='modem-images')
        self.prefetches = 0
        self.fifo_hits = 0
        self.index_misses = 0
        # Do JIT work before PacketOutput opens, never on the first live frame.
        warmup_compositor()

    @staticmethod
    def _has_lists(path):
        root = Path(path)
        return root.is_dir() and any(root.glob('*.csv'))

    @staticmethod
    def _absolute(path, repo):
        path = Path(path)
        return str(path if path.is_absolute() else (repo / path).resolve())

    def _buffer(self, folders):
        from image_loader import FIFOImageBuffer
        key = tuple(int(v) for v in folders)
        with self._lock:
            if key not in self._buffers:
                self._buffers.clear()
                self._buffers[key] = FIFOImageBuffer(max_size=self.capacity)
            return self._buffers[key]

    def _path(self, index, folder, layer):
        paths = self.main_paths if layer == 'main' else self.float_paths
        try:
            return paths[index][folder]
        except IndexError as exc:
            raise ValueError(
                f'Normal modem source index/folder is outside the lists: '
                f'{index},{folder}') from exc

    def _read(self, path):
        """Use the normal accelerated loader, with Pillow for PNG sources."""
        try:
            return self.loader.read_image(path)
        except ValueError as exc:
            if Path(path).suffix.lower() != '.png':
                raise
            with Image.open(path) as image:
                rgba = image.convert('RGBA')
                return np.asarray(rgba), False

    def _load(self, index, folders):
        main_folder, float_folder = folders
        main = self._read(self._path(index, main_folder, 'main'))
        front = self._read(self._path(index, float_folder, 'float'))
        return main[0], front[0], main[1], front[1]

    def prefetch(self, index, main_folder, float_folder):
        """Request one source index without making it timing-authoritative."""
        index = int(index) % self.frames
        folders = (int(main_folder), int(float_folder))
        fifo = self._buffer(folders)
        hit = fifo.get(index)
        if hit is not None and hit[0] == index:
            return
        key = (index, *folders)
        with self._lock:
            if key in self._pending:
                return
            future = self._pool.submit(self._load, index, folders)
            self._pending[key] = future
            self.prefetches += 1

        def complete(done):
            try:
                fifo.update(index, done.result())
            except Exception:
                # The foreground lookup will surface the real loading error.
                pass
            finally:
                with self._lock:
                    self._pending.pop(key, None)

        future.add_done_callback(complete)

    def _layers_for(self, index, folders):
        fifo = self._buffer(folders)
        hit = fifo.get(index)
        if hit is not None:
            if hit[0] == index:
                self.fifo_hits += 1
                return hit[1:]
            # FIFOImageBuffer is intentionally tolerant for display playback;
            # modem transmission is not. Never encode a nearby source index.
            self.index_misses += 1

        key = (int(index), *folders)
        with self._lock:
            future = self._pending.get(key)
        if future is not None:
            data = future.result()
        else:
            data = self._load(index, folders)
        return data

    @staticmethod
    def _rgba(image, sbs):
        if isinstance(image, dict):
            raise ValueError('ASCII pre-baked data cannot be a modem source')
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError(f'Unsupported modem source image shape: {array.shape}')
        if sbs:
            width = array.shape[1]
            if width % 2:
                raise ValueError('SBS image width must be even')
            half = width // 2
            rgb = array[:, :half, :3]
            alpha = array[:, half:, 0]
            return Image.fromarray(np.dstack((rgb, alpha)).astype(np.uint8), 'RGBA')
        if array.shape[2] == 4:
            return Image.fromarray(array.astype(np.uint8), 'RGBA')
        return Image.fromarray(array[:, :, :3].astype(np.uint8), 'RGB').convert('RGBA')

    def composite(self, index, main_folder, float_folder,
                  background=(4, 4, 4), rotation=0, mirror=False):
        layers = self._layers_for(int(index) % self.frames,
                                  (int(main_folder), int(float_folder)))
        main, front, main_sbs, front_sbs = layers
        if (isinstance(main, np.ndarray) and isinstance(front, np.ndarray) and
                main.dtype == np.uint8 and front.dtype == np.uint8 and
                main.flags.c_contiguous and front.flags.c_contiguous and
                main.ndim == 3 and front.ndim == 3 and
                main.shape[2] in (3, 4) and front.shape[2] in (3, 4)):
            self._layer_width(main, main_sbs)
            self._layer_width(front, front_sbs)
            image = Image.fromarray(_composite_rgb(
                main, front, main_sbs, front_sbs, tuple(background)), 'RGB')
            if rotation % 360:
                image = image.rotate(rotation % 360, expand=True)
            if mirror:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return image
        main = self._rgba(main, main_sbs)
        front = self._rgba(front, front_sbs)

        if main.size == front.size:
            size = main.size
        else:
            size = main.size
            front = front.crop((0, 0, min(size[0], front.width),
                                min(size[1], front.height)))
        image = Image.new('RGBA', size, tuple(background) + (255,))
        image.alpha_composite(main)
        image.alpha_composite(front)
        image = image.convert('RGB')
        if rotation % 360:
            image = image.rotate(rotation % 360, expand=True)
        if mirror:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image

    @staticmethod
    def _layer_width(array, sbs):
        if not sbs:
            return array.shape[1]
        if array.shape[1] % 2:
            raise ValueError('SBS image width must be even')
        return array.shape[1] // 2

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
