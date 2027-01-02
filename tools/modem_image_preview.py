"""Non-blocking source/resized-frame preview for the sender window."""
import errno
import json
import queue
import socket
import threading
import time
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

from tools.modem_load import LOAD
from tools.modem_preview_protocol import pack_preview_datagram, split_message


# Pictures up to this many pixels (the ones the wire carries) are shown as they
# are, without any loss: this is where to look for what the coder does.
_LOSSLESS_PIXELS = 640*480
# The source is larger than its preview needs to be.
_SOURCE_SIZE = (720, 720)
_EXACT_SIZE = (960, 960)       # the coder's pixels, where they are too many for that
_SOURCE_QUALITY = 92

# A socket holds about 200 KB on Linux, less than one 640 x 480 picture: so many
# pieces at a time.
_BURST = 8


def _preview_bytes(frame):
    if isinstance(frame, Image.Image):
        image = frame.convert('RGB')
    else:
        image = Image.fromarray(np.asarray(frame)).convert('RGB')
    output = BytesIO()
    if image.width*image.height <= _LOSSLESS_PIXELS:
        info = PngImagePlugin.PngInfo()
        if image.info.get('exact'):
            info.add_text('exact', '1')
        image.save(output, format='PNG', compress_level=1, pnginfo=info)
        return output.getvalue()
    most_shown = _EXACT_SIZE if image.info.get('exact') else _SOURCE_SIZE
    scale = min(1.0, *(most/side for most, side in zip(most_shown, image.size)))
    if scale < 1:
        image = image.resize(tuple(max(1, round(side*scale)) for side in image.size),
                             Image.Resampling.HAMMING)     # half LANCZOS's time
    image.save(output, format='JPEG', quality=_SOURCE_QUALITY, subsampling=0)
    return output.getvalue()


def fit_picture(image, size):
    """``image`` as large as fits in ``size``. One marked exact (the sender's
    pixels) keeps its pixels: squares of the same whole size, not smoothed."""
    if image.info.get('exact'):
        times = min(size[0]//image.width, size[1]//image.height)
        if times >= 1:
            return image.resize((times*image.width, times*image.height),
                                Image.Resampling.NEAREST)
    return ImageOps.contain(image, size, method=Image.Resampling.BICUBIC)


class ImagePreviewWorker:
    """Publish the stages of only the newest frame to loopback."""

    def __init__(self, port):
        self.destination = ('127.0.0.1', int(port))
        self.jobs = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.closed = False
        self.error_reported = False
        self.thread = threading.Thread(
            target=self._run, name='modem-image-preview', daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, counter, aspect, source, resized, handoff_ns=None,
               sent=None):
        """Queue the image stages after handoff without waiting for rendering."""
        try:
            item = (int(counter), int(aspect), source, resized, sent,
                    time.monotonic_ns() if handoff_ns is None else int(handoff_ns))
            with self.lock:
                if self.closed:
                    return
                try:
                    self.jobs.put_nowait(item)
                except queue.Full:
                    try:
                        self.jobs.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.jobs.put_nowait(item)
                    except queue.Full:
                        pass
        except Exception:
            return

    def _report_error(self, exc, context='preview worker'):
        if self.error_reported:
            return
        self.error_reported = True
        code = getattr(exc, 'errno', None)
        code_name = errno.errorcode.get(code, '') if code is not None else ''
        detail = f'{context}: {type(exc).__name__}: {exc}'
        if code is not None:
            detail += f' (errno {code}{": "+code_name if code_name else ""})'
        try:
            print(json.dumps({
                'status': 'image_preview_error',
                'message': detail,
            }), flush=True)
        except Exception:
            pass

    def _run(self):
        publisher = None
        try:
            publisher = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            publisher.settimeout(.2)
            while True:
                try:
                    item = self.jobs.get(timeout=.1)
                except queue.Empty:
                    if self.stop.is_set():
                        break
                    continue
                LOAD.mark('preview')
                try:
                    counter, aspect, source, resized, sent, handoff_ns = item
                    # A newer picture waits for all three: left for it, the last one
                    # would never be shown where three take longer than a packet.
                    for stage, frame in (('source', source),
                                         ('resized', resized), ('sent', sent)):
                        if frame is None:
                            continue
                        try:
                            encoded = _preview_bytes(frame)
                        except Exception as exc:
                            self._report_error(exc, f'rendering {stage} image')
                            continue
                        message = pack_preview_datagram(
                            counter, aspect, handoff_ns, stage, encoded)
                        try:
                            for number, datagram in enumerate(split_message(message)):
                                if number and number % _BURST == 0:
                                    time.sleep(.001)     # let the window read
                                publisher.sendto(datagram, self.destination)
                        except OSError as exc:
                            self._report_error(exc, f'sending {stage} datagram')
                except Exception as exc:
                    self._report_error(exc, 'building preview datagram')
                    continue
        except OSError as exc:
            self._report_error(exc, 'opening preview socket')
            return
        finally:
            if publisher is not None:
                publisher.close()

    def close(self, timeout=1.0):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=max(0.0, float(timeout)))
