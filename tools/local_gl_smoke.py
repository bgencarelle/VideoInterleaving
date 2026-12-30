"""Bounded local-mode GL smoke runner for Xvfb/Mesa.

Example:
    xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 \
        .venv/bin/python tools/local_gl_smoke.py --dir images_sbs

By default it runs local mode as the modem sender's picture source and records
every frame the bridge delivers (``--frames`` saves them with their picture
numbers and arrival times). With ``--window`` it runs the ordinary window and
checks what GL drew in it.
It disables app listeners and the Wayland-only pointer helper so this
diagnostic has no network or desktop side effects.
"""
import argparse
import importlib
import io
import json
from pathlib import Path
import signal
import socket
import sys
import threading
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "main.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="images_sbs", help="image source tree")
    ap.add_argument("--seconds", type=float, default=5.0,
                    help="bounded local render duration")
    ap.add_argument("--logs-dir", default="tmp/local_gl_smoke/logs")
    ap.add_argument("--result", help="optional JSON result path")
    ap.add_argument("--window", action="store_true",
                    help="run the ordinary window, not the sender's picture source")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="rate asked of the sender's picture source")
    ap.add_argument("--frames", help="optional .npz of the delivered frames")
    args = ap.parse_args()

    source_root = Path(args.dir).resolve()
    logs_dir = Path(args.logs_dir).resolve()
    logs_dir.mkdir(parents=True, exist_ok=True)
    source_name = source_root.name.replace(" ", "_")
    log_path = logs_dir / f"runtime_{source_name}_local_None.log"
    result_path = Path(args.result).resolve() if args.result else None

    # Receive the frames through the same bridge the sender source uses,
    # while main.py runs its local loop.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    listener.settimeout(.2)
    bridge = {}
    delivered = []                      # (arrival time, picture number, frame)

    def receive_bridge_frame():
        try:
            from local_frame_bridge import read_frame_info
            deadline = time.monotonic()+args.seconds+10
            while True:
                try:
                    connection, _address = listener.accept()
                    break
                except socket.timeout:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('local display did not connect to bridge')
            with connection:
                connection.settimeout(3.0)
                while True:
                    received = read_frame_info(connection)
                    if received is None:
                        break
                    frame, info = received
                    delivered.append((time.monotonic(), info['index'], frame))
                    bridge['shape'] = tuple(frame.shape)
                    bridge['contrast'] = float(frame.std())
        except Exception as exc:
            bridge['error'] = str(exc)

    receiver = threading.Thread(target=receive_bridge_frame, daemon=True)
    if not args.window:
        receiver.start()

    # main.py parses argv at module execution and initializes its log stream
    # there. Redirect only its log directory in this in-memory copy, leaving
    # the application source untouched.
    sys.argv = [str(MAIN), "--mode", "local", "--dir", str(source_root)]
    if not args.window:
        sys.argv += ["--local-frame-port", str(listener.getsockname()[1]),
                     "--local-frame-fps", str(args.fps)]
    source = MAIN.read_text(encoding="utf-8")
    original_log_setting = 'LOGS_DIR = "logs"'
    if source.count(original_log_setting) != 1:
        raise RuntimeError("could not isolate the main.py log directory")
    source = source.replace(original_log_setting,
                            f"LOGS_DIR = {str(logs_dir)!r}", 1)

    # main's Tee still records the run to its per-run logfile, but its console
    # leg should not contend with the render loop during this smoke test.
    sys.stdout = io.StringIO()
    namespace = {"__file__": str(MAIN), "__name__": "_local_gl_smoke_main"}
    exec(compile(source, str(MAIN), "exec"), namespace)

    renderer = importlib.import_module("renderer")
    counts = {"gl_composite": 0, "cpu_composite": 0}
    gl_composite = renderer.overlay_images_single_pass
    cpu_composite = renderer.composite_cpu

    def counted_gl(*call_args, **call_kwargs):
        counts["gl_composite"] += 1
        result = gl_composite(*call_args, **call_kwargs)
        if counts["gl_composite"] == 5 and renderer.ctx is not None:
            pixels = renderer.ctx.screen.read(components=3, alignment=1)
            bridge['window_contrast'] = float(
                np.frombuffer(pixels, np.uint8).std())
        return result

    def counted_cpu(*call_args, **call_kwargs):
        counts["cpu_composite"] += 1
        return cpu_composite(*call_args, **call_kwargs)

    renderer.overlay_images_single_pass = counted_gl
    renderer.composite_cpu = counted_cpu

    # This is an X11 smoke run, so avoid the optional Wayland pointer utility.
    display_manager = importlib.import_module("display_manager")
    display_manager._move_wlrctl_offscreen_once = lambda _window: None
    display_init = display_manager.display_init

    def checked_display_init(state):
        target = display_init(state)
        bridge['offscreen_target'] = isinstance(
            target, (display_manager.HeadlessWindow,
                     display_manager.LegacyHeadlessFBO,
                     display_manager.LegacyHeadlessWindow))
        return target

    display_manager.display_init = checked_display_init

    # No viewer is needed to verify local GL compositing; keep the test from
    # opening any application listeners.
    lightweight_monitor = importlib.import_module("lightweight_monitor")
    lightweight_monitor.start_monitor = lambda *a, **k: None
    web_service = importlib.import_module("web_service")
    web_service.start_server = lambda *a, **k: None

    timer_expired = False

    def stop_run(_signum, _frame):
        nonlocal timer_expired
        timer_expired = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, stop_run)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    app_status = 0
    try:
        namespace["main"]()
    except SystemExit as exc:
        app_status = exc.code if isinstance(exc.code, int) else 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if not args.window:
            receiver.join(timeout=3.0)
        listener.close()

    log_text = log_path.read_text(encoding="utf-8", errors="replace") \
        if log_path.exists() else ""
    renderer_line = next((line for line in log_text.splitlines()
                          if ("[DISPLAY] GL_RENDERER:" in line or
                              "[DISPLAY] GL Context:" in line)), None)
    backend_ready = ("[DISPLAY] Renderer backend: moderngl" in log_text or
                     "[DISPLAY] Renderer backend: legacy (PyOpenGL)" in log_text or
                     "[DISPLAY] Headless GL ready:" in log_text or
                     "[DISPLAY] Headless legacy GL ready:" in log_text)
    gl_ready = backend_ready and renderer_line is not None
    report = {
        **counts,
        "gl_ready": gl_ready,
        "renderer": renderer_line,
        "timer_expired": timer_expired,
        "offscreen_target": bridge.get('offscreen_target', False),
        "bridge_frame_shape": bridge.get('shape'),
        "bridge_frame_contrast": bridge.get('contrast', 0.0),
        "bridge_frames": len(delivered),
        "window_contrast": bridge.get('window_contrast', 0.0),
        "bridge_error": bridge.get('error'),
        "app_status": app_status,
        "log_path": str(log_path),
    }
    if result_path:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(report, indent=2) + "\n",
                               encoding="utf-8")
    if args.frames and delivered:
        np.savez(args.frames,
                 times=np.asarray([item[0] for item in delivered]),
                 indices=np.asarray([item[1] for item in delivered]),
                 frames=np.stack([item[2] for item in delivered]))
    print(json.dumps(report, indent=2), file=sys.__stdout__)

    if args.window:
        right = (counts["gl_composite"] > 0 and
                 bridge.get('window_contrast', 0.0) > 1.0)
    else:
        right = (bridge.get('offscreen_target') and bridge.get('shape') and
                 bridge.get('contrast', 0.0) > 1.0 and
                 counts["cpu_composite"] > 0)
    return 0 if (app_status == 0 and gl_ready and timer_expired and
                  right) else 1


if __name__ == "__main__":
    raise SystemExit(main())
