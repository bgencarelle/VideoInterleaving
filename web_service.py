#!/usr/bin/env python3
import time
import threading
import json
import uuid
import socketserver
import http.server
from urllib.parse import urlparse, parse_qs, unquote
import mimetypes
import os
import socket
import sys
import settings
from shared_state import exchange_web
from lightweight_monitor import monitor_data, HTML_TEMPLATE
from server_config import get_config, MODE_SCOPE

MAX_VIEWERS = getattr(settings, 'MAX_VIEWERS', 20)
_hb_lock = threading.Lock()
_client_heartbeats = {}
_current_viewer_count = 0
_count_lock = threading.Lock()
_viewer_semaphore = threading.Semaphore(MAX_VIEWERS)

# Pre-calculated headers for efficiency
HEADER_BOUNDARY = b'--frame\r\n'
HEADER_NEWLINE = b'\r\n'
HEADER_CTYPE_JPEG = b'Content-Type: image/jpeg\r\n\r\n'
HEADER_CTYPE_WEBP = b'Content-Type: image/webp\r\n\r\n'


class _MjpegWriter:
    """Finish each multipart image now, not when the next picture arrives."""

    def __init__(self, stream):
        self.stream = stream
        self.started = False

    def write(self, payload, content_type=HEADER_CTYPE_JPEG):
        if not self.started:
            self.stream.write(HEADER_BOUNDARY)
            self.started = True
        self.stream.write(content_type.rstrip(b'\r\n') +
                          b'\r\nContent-Length: ' + str(len(payload)).encode('ascii') +
                          b'\r\n\r\n')
        self.stream.write(payload)
        # This delimiter ends the current part and opens the next. Its
        # headers can arrive later; a browser need not hold this picture for
        # another producer tick to discover where its JPEG/WebP ends.
        self.stream.write(HEADER_NEWLINE + HEADER_BOUNDARY)
        self.stream.flush()


def _set_heartbeat(cid):
    with _hb_lock:
        _client_heartbeats[cid] = time.monotonic()


def _clear_heartbeat(cid):
    with _hb_lock:
        if cid in _client_heartbeats:
            del _client_heartbeats[cid]


def get_real_ip(handler):
    """
    Extracts the real IP from Nginx headers (X-Real-IP / X-Forwarded-For)
    or falls back to the socket address if accessed directly.
    """
    real_ip = handler.headers.get('X-Real-IP')
    if not real_ip:
        forwarded = handler.headers.get('X-Forwarded-For')
        if forwarded:
            real_ip = forwarded.split(',')[0].strip()
    if not real_ip:
        real_ip = handler.client_address[0]
    return real_ip


def _serve_static_file(handler):
    """
    Serve static files safely (prevents traversal, supports query strings).
    Updated to decode URL entities before path validation.
    """
    try:
        raw_path = urlparse(handler.path).path
        decoded_path = unquote(raw_path)  # Decode %2e%2e -> ..
        if decoded_path.startswith('/ascii/static/'):
            decoded_path = decoded_path[len('/ascii'):]
        elif decoded_path.startswith('/asciistatic/'):
            # Existing nginx /ascii/ -> upstream /ascii concatenates suffixes.
            decoded_path = '/static/' + decoded_path[len('/asciistatic/'):]
        rel_path = decoded_path.lstrip('/')

        # Normalize path separators to forward slashes for consistency
        clean_path = os.path.normpath(rel_path).replace('\\', '/')

        # Security: Enforce static/ prefix after normalization
        if not clean_path.startswith("static/"):
            handler.send_error(403)
            return

        # Extra paranoia: reject any remaining traversal tokens
        if "/../" in f"/{clean_path}/" or clean_path.endswith("/.."):
            handler.send_error(403)
            return

        if not os.path.isfile(clean_path):
            handler.send_error(404)
            return

        with open(clean_path, "rb") as f:
            content = f.read()

        mime, _ = mimetypes.guess_type(clean_path)
        handler.send_response(200)

        if mime and (mime.startswith("text/") or mime == "application/javascript"):
            handler.send_header('Content-Type', f'{mime}; charset=utf-8')
        else:
            handler.send_header('Content-Type', mime or 'application/octet-stream')

        handler.send_header('Content-Length', str(len(content)))
        handler.end_headers()
        handler.wfile.write(content)

    except Exception:
        handler.send_error(404)


def _serve_dynamic_template(handler):
    """
    Tries to map /pagename to templates/pagename.html
    Returns True if successful, False if file not found.
    """
    try:
        # 1. Decode and clean the path
        raw_path = urlparse(handler.path).path
        decoded_path = unquote(raw_path)
        # Remove leading slash and normalize
        clean_path = os.path.normpath(decoded_path.lstrip('/')).replace('\\', '/')
        if clean_path in ('scope2', 'scope2.html', 'scope.html'):
            clean_path = 'scope'

        # 2. Security: Prevent Directory Traversal
        if "/../" in f"/{clean_path}/" or clean_path.startswith(".."):
            return False

        # 3. Construct target file path (e.g., /about -> templates/about.html)
        # Note: We enforce the .html extension so users can't read source code files
        target_file = os.path.join("templates", f"{clean_path}.html")

        # 4. If file exists, serve it
        if os.path.isfile(target_file):
            with open(target_file, "rb") as f:
                content = f.read()

            handler.send_response(200)
            handler.send_header('Content-Type', 'text/html; charset=utf-8')
            handler.send_header('Content-Length', str(len(content)))
            handler.end_headers()
            handler.wfile.write(content)
            return True

    except Exception as e:
        # Fail silently so the main handler can send 404
        pass

    return False


class ThreadedTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class RobustHandlerMixin:
    """
    Mixin to harden the server against bots and reduce log noise.
    Wraps request handling to catch network disconnects silently.
    """

    def address_string(self):
        # Disable reverse DNS lookups for speed
        return str(self.client_address[0])

    def log_request(self, code='-', size='-'):
        """
        Overrides the default request logger.
        Filters out 400/403/404/408 errors to suppress bot scan logs.
        """
        try:
            c = int(code)
        except Exception:
            c = None

        if c in (400, 403, 404, 408):
            return

        self.log_message('"%s" %s %s', self.requestline, str(code), str(size))

    def log_error(self, format, *args):
        # Suppress error logging for common HTTP error codes
        if args and isinstance(args[0], int) and args[0] in (400, 403, 404, 408):
            return

        ip = get_real_ip(self)
        sys.stderr.write("%s - - [%s] %s\n" %
                         (ip, self.log_date_time_string(), format % args))

    def log_message(self, format, *args):
        # Quiet Mode: Filter out internal stats polling and static files
        path = getattr(self, "path", "")
        if path in ['/stats', '/data'] or path.startswith(('/static/', '/ascii/static/', '/asciistatic/')):
            return

        ip = get_real_ip(self)
        sys.stderr.write("%s - - [%s] %s\n" %
                         (ip, self.log_date_time_string(), format % args))

    def handle(self):
        """
        Wraps the standard handle() to catch network disconnects silently.
        """
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, socket.timeout):
            # Normal network weather (client disconnected, timeout, etc.)
            pass
        except Exception as e:
            # Log unexpected server crashes
            print(f"⚠️ [Web Error] {e}", file=sys.stderr)


def _scope_opts(path):
    """(size, exposure) from the query string, clamped.

    Size is the resolution knob AND the cpu knob and there is no way to
    separate them: the scanlines are about 92 rows, so below ~400 px they
    merge and the picture turns into a blob. 512 is the smallest that still
    resolves features. Cost here is 2.4 / 4.4 / 8.0 / 13.7 ms at
    256 / 384 / 512 / 700; a Pi will be several times that.
    """
    size, exposure = 512, 1.0
    try:
        q = parse_qs(urlparse(path).query)
        size = max(128, min(768, int(q.get("size", [size])[0])))
        exposure = max(0.1, min(4.0, float(q.get("exposure", [exposure])[0])))
    except Exception:
        pass
    return size, exposure


def _scope_jpeg(size, pts=None, quality=82, exposure=1.0, workspace=None):
    """Render the parked trace to JPEG bytes, or None if there is nothing."""
    try:
        import cv2
        from scope_out import Scope
        from scope_bake import _warm_preview_kernels, preview_frame
        if pts is None:
            # A still may be what wakes a paused scope: allow it a moment.
            for _ in range(75):
                Scope.want_tap(3.0)
                _, pts = Scope.read_tap()
                if pts is not None:
                    break
                time.sleep(0.02)
        if pts is None:
            return None
        _warm_preview_kernels()
        kwargs = {"size": size, "exposure": exposure, "bgr": True}
        if workspace is not None:
            kwargs["workspace"] = workspace
        img = preview_frame(pts, **kwargs)
        ok, buf = cv2.imencode(".jpg", img,
                               [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _scope_pictures():
    """The display loop's picture source, or None (live images, other modes)."""
    module = sys.modules.get("scope_picture")
    return module.current if module is not None else None


def _scope_picture_mode(path):
    """The mode to draw for this request, or None to show the real trace.

    Without ?mode= a real output shows what it is playing, and a scope with
    no sound card draws the mode it was started in.
    """
    source = _scope_pictures()
    if source is None:
        return None
    asked = parse_qs(urlparse(path).query).get("mode", [""])[0]
    if asked in sys.modules["scope_picture"].MODES:
        return asked
    try:
        return monitor_data["scope_page_mode"] or None
    except KeyError:
        return None


class _TraceFeed:
    """The preview of the trace the scope output is playing."""

    def __init__(self, size, exposure, scope):
        self.size, self.exposure, self.scope = size, exposure, scope
        self.workspace = None
        try:
            from scope_bake import PreviewWorkspace, _warm_preview_kernels
            _warm_preview_kernels()
            self.workspace = PreviewWorkspace(size)
        except Exception:
            # Older render snapshots have no reusable workspace API. The
            # compatibility renderer still supplies the same JPEG stream.
            pass

    def want(self):
        self.scope.want_tap(3.0)          # holding the connection IS the ask

    def draw(self, last):
        """(what it shows, jpeg), or None if that is still ``last``."""
        seq, pts = self.scope.read_tap()
        if pts is None or seq == last:
            return None
        return seq, _scope_jpeg(self.size, pts, exposure=self.exposure,
                                workspace=self.workspace)


class _ModeFeed:
    """A whole picture in one mode, whatever the output is doing."""

    def __init__(self, size, exposure, mode, source):
        from scope_bake import PreviewWorkspace, _warm_preview_kernels
        _warm_preview_kernels()
        self.size, self.exposure = size, exposure
        self.mode, self.source = mode, source
        self.workspace = PreviewWorkspace(size)
        self.picture = None

    def want(self):
        self.source.want(3.0)

    def draw(self, last):
        import cv2
        from scope_bake import mode_frame
        frame = self.source.frame()
        # A held picture is still sent once a second, so the page can tell
        # a stopped clock from a lost connection.
        shows = frame and (frame.key, frame.tuning, int(time.monotonic()))
        if frame is None or shows == last:
            return None
        if self.picture is None or self.picture.tuning != frame.tuning:
            self.picture = self.source.picture(self.mode, frame.tuning)
        trace = self.picture.draw(frame)
        if trace is None:
            return shows, None
        image = mode_frame(trace, self.size, self.picture.beam, self.exposure,
                           self.workspace)
        ok, blob = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return shows, (blob.tobytes() if ok else None)


class _ScopePreviewChannel:
    """One drawing of the preview for everyone who asked for the same one.

    There is no thread of its own: whichever viewer asks first once a picture
    is due draws it, on its request thread, and the others are handed the
    same JPEG. A slow viewer simply misses pictures.
    """

    _open = {}
    _open_lock = threading.Lock()

    @classmethod
    def join(cls, key, make_feed):
        with cls._open_lock:
            channel = cls._open.get(key)
            if channel is None:
                channel = cls._open[key] = cls(key, make_feed())
            channel.viewers += 1
            return channel

    def leave(self):
        with self._open_lock:
            self.viewers -= 1
            if self.viewers <= 0:
                self._open.pop(self.key, None)

    def __init__(self, key, feed):
        self.key, self.feed = key, feed
        self.viewers = 0
        self.changed = threading.Condition()
        self.number = 0             # pictures drawn so far
        self.blob = None
        self.shows = None           # what the feed drew it from
        self.due = 0.0
        self.drawing = False

    def next(self, after, idle_limit=30.0):
        """(number, jpeg) newer than ``after``, or None if none is coming."""
        give_up = time.monotonic() + idle_limit
        period = 1.0 / max(getattr(settings, "SCOPE_PREVIEW_FPS", 12), 1)
        while True:
            self.feed.want()
            now = time.monotonic()
            with self.changed:
                if self.number > after:
                    return self.number, self.blob
                if now >= give_up:
                    return None
                if self.drawing or now < self.due:
                    self.changed.wait(0.25 if self.drawing
                                      else min(0.25, self.due - now))
                    continue
                self.drawing = True
            blob = None
            try:
                drawn = self.feed.draw(self.shows)
                if drawn is not None:
                    self.shows, blob = drawn
            finally:
                with self.changed:
                    self.drawing = False
                    if blob is not None:
                        self.number += 1
                        self.blob = blob
                        # Keep to the clock rather than adding the drawing
                        # time to every period; start afresh after a gap.
                        self.due = max(self.due + period, now)
                    self.changed.notify_all()
            if blob is None:
                time.sleep(0.005)        # nothing new selected yet


class MonitorHandler(RobustHandlerMixin, http.server.BaseHTTPRequestHandler):
    # Short timeout to prevent Slow Loris attacks on control pages
    timeout = 5

    def do_GET(self):
        if self.path.startswith(("/static/", "/ascii/static/", "/asciistatic/")):
            _serve_static_file(self)
            return

        if self.path == "/":
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            page = HTML_TEMPLATE
            try:
                if get_config().get_mode() == MODE_SCOPE:
                    with open("templates/scope.html", "r", encoding="utf-8") as f:
                        page = f.read()
            except (OSError, RuntimeError):
                pass
            self.wfile.write(page.encode('utf-8'))

        elif self.path == "/data":
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(monitor_data).encode('utf-8'))

        elif self.path.startswith("/scope/stream.mjpg"):
            self._scope_mjpeg()

        elif self.path.startswith("/scope/luma.mjpg"):
            # The LUMINANCE the trace was built from, as MJPEG. The browser
            # renders its own trace from this, at its own AudioContext rate,
            # and plays it on its own sound card -- which is the only place it
            # can reach the visitor's scope from.
            self._scope_luma_stream()

        elif self.path.startswith("/scope/frame.jpg"):
            # Single still, for anything that will not hold a connection open.
            _sz, _ex = _scope_opts(self.path)
            _mode = _scope_picture_mode(self.path)
            if _mode is None:
                blob = _scope_jpeg(_sz, exposure=_ex)
            else:
                channel = _ScopePreviewChannel.join(
                    (_mode, _sz, _ex),
                    lambda: _ModeFeed(_sz, _ex, _mode, _scope_pictures()))
                try:
                    blob = (channel.next(0, idle_limit=3.0) or (0, None))[1]
                finally:
                    channel.leave()
            if blob is None:
                self.send_response(204); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(blob)

        elif self.path == "/log":
            try:
                log_path = getattr(settings, 'LOG_FILE_PATH', 'runtime.log')
                if os.path.exists(log_path):
                    log_size = os.path.getsize(log_path)
                    read_size = 64 * 1024
                    with open(log_path, "rb") as f:
                        if log_size > read_size:
                            f.seek(-read_size, os.SEEK_END)
                        content = f.read()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/plain; charset=utf-8')
                    self.end_headers()
                    self.wfile.write(content)
                else:
                    self.send_error(404, "Log file not found")
            except Exception as e:
                print(f"[Web] Error serving log file: {e}", file=sys.stderr)
                self.send_error(500)

        elif self.path == "/ascii":
            try:
                with open("templates/ascii_viewer.html", "r", encoding="utf-8") as f:
                    content = f.read()

                cols = getattr(settings, 'ASCII_WIDTH', 120)
                rows = getattr(settings, 'ASCII_HEIGHT', 96)
                ratio = getattr(settings, 'ASCII_FONT_RATIO', 0.5)
                # Get WebSocket port from config (for asciiweb mode)
                try:
                    ws_port = get_config().get_ascii_websocket_port()
                    if ws_port is None:
                        ws_port = getattr(settings, 'WEBSOCKET_PORT', 2424)
                except RuntimeError:
                    # Config not initialized yet, use settings fallback
                    ws_port = getattr(settings, 'WEBSOCKET_PORT', 2424)

                content = content.replace("{{ASCII_WIDTH}}", str(cols))
                content = content.replace("{{ASCII_HEIGHT}}", str(rows))
                source_cols, source_rows = (getattr(settings, 'ASCII_WEB_SOURCE_SIZE', None)
                                             or (cols, rows))
                content = content.replace("{{ASCII_SOURCE_WIDTH}}", str(source_cols))
                content = content.replace("{{ASCII_SOURCE_HEIGHT}}", str(source_rows))
                content = content.replace("{{ASCII_FONT_RATIO}}", str(ratio))
                content = content.replace("{{WEBSOCKET_PORT}}", str(ws_port))

                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
                self.send_header('Pragma', 'no-cache')
                self.end_headers()
                self.wfile.write(content.encode('utf-8'))
            except Exception:
                self.send_error(404)

        # [NEW] Dynamic Template Fallback
        elif _serve_dynamic_template(self):
            return

        else:
            self.send_error(404)

    def _scope_luma_stream(self):
        """multipart JPEG of the source luminance, not the rendered trace."""
        _tight_stream_socket(self.connection)
        try:
            import cv2
            from scope_out import Scope
        except Exception:
            self.send_error(503); return
        try:
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
        except (OSError, AttributeError):
            return
        last, idle = -1, 0.0
        writer = _MjpegWriter(self.wfile)
        # q88: below about q80 the compression pushes cells across `trim`,
        # which flips them from drawn to undrawn and reroutes the serpentine.
        # Visually harmless but it is a cliff, not a slope, so stay above it.
        enc = [cv2.IMWRITE_JPEG_QUALITY, 88]
        source = _scope_pictures()
        yt = _scope_picture_mode(self.path) == "yt"

        def brightness():
            """(sequence, picture). From the bake when there is one, so that
            listening does not need a trace to be drawn."""
            if source is None:
                Scope.want_tap(3.0)
                return Scope.read_luma()
            source.want(3.0)
            frame = source.frame()
            if frame is None or (frame.key, frame.tuning) == last:
                return last, frame
            return (frame.key, frame.tuning), source.luma(frame, yt)

        try:
            while True:
                seq, lum = brightness()
                if lum is None or seq == last:
                    time.sleep(0.01); idle += 0.01
                    if idle > 30.0:
                        # Nothing is producing. Returning frees the thread and
                        # the client reconnects; holding the socket open would
                        # look healthy to the browser while delivering nothing,
                        # which is the failure that hides itself.
                        return
                    continue
                idle = 0.0; last = seq
                ok, buf = cv2.imencode(".jpg", lum, enc)
                if not ok:
                    continue
                try:
                    writer.write(buf.tobytes())
                except (BrokenPipeError, ConnectionResetError,
                        ConnectionAbortedError, OSError):
                    return
                time.sleep(1.0 / max(getattr(settings, "IPS", 30), 1))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                socket.timeout, OSError):
            return
        except Exception as e:
            print(f"[Scope luma] {e}", file=sys.stderr)

    def _scope_mjpeg(self):
        """multipart/x-mixed-replace, same shape as StreamHandler.

        Rendering runs on a request thread, not in the audio path, and once for
        all viewers with the same settings (_ScopePreviewChannel). A slow
        client or a heavy size setting therefore costs frames on the preview
        and nothing at all on the trace deadline.
        """
        _tight_stream_socket(self.connection)
        size, exposure = _scope_opts(self.path)
        try:
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control",
                             "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
        except (OSError, AttributeError):
            return

        try:
            from scope_out import Scope
        except Exception:
            return
        writer = _MjpegWriter(self.wfile)
        mode = _scope_picture_mode(self.path)
        try:
            channel = _ScopePreviewChannel.join(
                (mode, size, exposure),
                (lambda: _TraceFeed(size, exposure, Scope)) if mode is None else
                (lambda: _ModeFeed(size, exposure, mode, _scope_pictures())))
        except Exception as e:
            print(f"[Scope preview] {e}", file=sys.stderr)
            return
        sent = 0
        try:
            while True:
                picture = channel.next(sent)
                if picture is None:              # nothing is producing; let go
                    return
                sent, blob = picture
                writer.write(blob)
        except (BrokenPipeError, ConnectionResetError,
                ConnectionAbortedError, socket.timeout, OSError):
            return
        except Exception as e:
            print(f"[Scope preview] {e}", file=sys.stderr)
        finally:
            channel.leave()

    def do_POST(self):
        """Control endpoints (the scope page's device picker)."""
        if self.path == "/scope/device":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 4096:                      # nothing legitimate is
                    self.send_error(413)               # anywhere near this
                    return
                body = self.rfile.read(length) if length else b"{}"
                payload = json.loads(body.decode("utf-8") or "{}")
                # "" and null both mean the system default, which is what the
                # page sends for its first option.
                spec = payload.get("device")
                if isinstance(spec, str) and not spec.strip():
                    spec = None

                import scope_display
                scope_display.request_device(spec)
                result = {"ok": True, "requested": spec}
            except Exception as e:
                result = {"ok": False, "error": str(e)}
            blob = json.dumps(result).encode("utf-8")
            self.send_response(200 if result.get("ok") else 400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)
            return

        self.send_error(404)


def _tight_stream_socket(conn, sndbuf=32768):
    """Minimal buffering for MJPEG streams.

    The frame exchange (and the scope tap) only ever holds the LATEST frame,
    so the kernel send buffer is the only place stale frames can pile up: a
    client that reads slowly would otherwise sit on seconds of hidden backlog
    and fall behind the local display. Cap it to a couple of frames, disable
    Nagle, and bound the write: a client too slow for even that raises
    socket.timeout, the handler disconnects it, and the page rejoins on the
    current frame (index.html's watchdog, scope.html's drop-on-hide +
    reconnect).
    """
    try:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sndbuf)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        conn.settimeout(15)
    except (OSError, AttributeError):
        pass  # already closed or unsupported platform: non-critical


class StreamHandler(RobustHandlerMixin, http.server.BaseHTTPRequestHandler):
    # Timeout for streaming connections
    timeout = 15

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/video_feed":
            cid = query.get('id', [None])[0] or uuid.uuid4().hex
            self._handle_mjpeg_stream(cid)

        elif path == "/stats":
            with _count_lock:
                data = {"current": _current_viewer_count, "max": MAX_VIEWERS,
                        "full": _current_viewer_count >= MAX_VIEWERS}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode('utf-8'))

        elif path.startswith("/static/"):
            _serve_static_file(self)

        elif path == "/":
            try:
                with open("templates/index.html", "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(content)
            except (IOError, OSError) as e:
                print(f"[Web] Error serving index.html: {e}", file=sys.stderr)
                self.send_error(404)

        # [NEW] Dynamic Template Fallback
        elif _serve_dynamic_template(self):
            return

        else:
            self.send_error(404)

    def _handle_mjpeg_stream(self, cid):
        global _current_viewer_count

        if not _viewer_semaphore.acquire(blocking=False):
            self.send_error(503, "Server Full")
            return

        with _count_lock:
            _current_viewer_count += 1
        _set_heartbeat(cid)

        # Limit transport backlog. This is a byte budget, not a guaranteed
        # one-picture bound: encoded sizes and OS socket accounting vary.
        _tight_stream_socket(self.connection, sndbuf=8192)

        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        self.send_header('Pragma', 'no-cache')
        self.end_headers()

        # [NEW] Stall Timeout Logic
        # If the producer stops sending frames for >10s, we disconnect the client.
        stall_timeout = getattr(settings, "STREAM_STALL_TIMEOUT", 10.0)
        last_frame_time = time.monotonic()
        writer = _MjpegWriter(self.wfile)

        try:
            while True:
                # Poll every 1.0s to check for new frames OR stall conditions
                raw_payload = exchange_web.get_frame(timeout=1.0)

                if raw_payload is None:
                    # No frame arrived in the last second. Check if we have stalled.
                    elapsed = time.monotonic() - last_frame_time
                    if elapsed > stall_timeout:
                        # Producer is dead/stuck. Break loop to free the slot.
                        print(f"[Stream] Client {cid}: Stall timeout ({elapsed:.1f}s > {stall_timeout}s). Disconnecting.")
                        break
                    # Frames are coming slowly but not stalled - continue waiting
                    # Don't send anything, just wait for next frame
                    continue

                if not isinstance(raw_payload, bytes) or len(raw_payload) < 1:
                    print(f"[Stream] Client {cid}: Invalid frame payload (type={type(raw_payload)}, len={len(raw_payload) if hasattr(raw_payload, '__len__') else 'N/A'})")
                    continue

                # Valid frame received, update watchdog
                last_frame_time = time.monotonic()

                fmt_byte = raw_payload[0:1]
                frame_data = raw_payload[1:]

                # Validate frame data
                if len(frame_data) == 0:
                    print(f"[Stream] Client {cid}: Empty frame data, skipping")
                    continue

                # 2. Determine Header Type
                if fmt_byte == b'w':
                    ctype = HEADER_CTYPE_WEBP
                else:
                    ctype = HEADER_CTYPE_JPEG

                _set_heartbeat(cid)

                # 3. Send Frame
                try:
                    writer.write(frame_data, ctype)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as write_err:
                    # Connection closed during write - normal disconnect
                    print(f"[Stream] Client {cid}: Write error: {write_err}")
                    break

        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout, OSError):
            # Normal disconnect or network error
            pass
        except Exception as e:
            # Log unusual errors with traceback for debugging
            import traceback
            print(f"[Stream Error] {e}", file=sys.stderr)
            print(f"[Stream Error] Traceback:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
        finally:
            _viewer_semaphore.release()
            with _count_lock:
                _current_viewer_count -= 1
            _clear_heartbeat(cid)


def run_monitor_server():
    port = get_config().get_monitor_port()
    # Default to 127.0.0.1 (Localhost only) for security.
    host = getattr(settings, 'WEB_HOST', '127.0.0.1')
    try:
        httpd = ThreadedTCPServer((host, port), MonitorHandler)
        print(f">> Monitor running on {host}:{port}")
        httpd.serve_forever()
    except OSError as e:
        if e.errno == 98:  # Address already in use
            print(f"❌ ERROR: Port {port} is already in use")
            print(f"   -> Is another instance running?")
            print(f"   -> Try: sudo systemctl stop vi-web")
            print(f"   -> Or check: sudo lsof -i :{port}")
            raise
        raise


def run_stream_server():
    port = get_config().get_stream_port()
    if port is None:
        raise RuntimeError("Stream port not configured for current mode")
    # Default to 0.0.0.0 (Public) for the stream.
    host = getattr(settings, 'STREAM_HOST', '0.0.0.0')
    try:
        httpd = ThreadedTCPServer((host, port), StreamHandler)
        print(f">> Stream running on {host}:{port}")
        httpd.serve_forever()
    except OSError as e:
        if e.errno == 98:  # Address already in use
            print(f"❌ ERROR: Port {port} is already in use")
            print(f"   -> Is another instance running?")
            print(f"   -> Try: sudo systemctl stop vi-web")
            print(f"   -> Or check: sudo lsof -i :{port}")
            raise
        raise


def start_server(monitor=True, stream=True):
    if monitor: threading.Thread(target=run_monitor_server, daemon=True, name="MonitorServer").start()
    if stream: threading.Thread(target=run_stream_server, daemon=True, name="StreamServer").start()
