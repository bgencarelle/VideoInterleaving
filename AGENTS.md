# AGENTS.md

## Project shape

- This is a flat Python application rooted at `main.py`; run commands from the
  repository root because imports, tests, and services assume that CWD.
- `main.py --mode` runs one standalone mode (`web`, `ascii`, `asciiweb`, `local`,
  `scope`, or `modem`). Keep mode-specific changes in that mode unless the task
  explicitly crosses boundaries.
- The modem sends pictures as sound, on one channel, in one format: V8, Rust and
  C in `native/v8/`, bound by `animation_modem/v8.py`. Read `docs/V8.md` (the
  sound) and `docs/MODEM_MODE.md` (using it). Rebuild with
  `./scripts/build_v8.sh --no-pull`; every packet is a complete picture.
  `main.py --mode modem` and the live sender (`tools/modem_live.py`,
  `vi.modem-*`) share one encoder, `tools/v8_sender.py`.
- V7, the format before it, was removed; the last version with it is tagged
  `v7-final`. Do not bring its code back. The sound guard still recognises it.
- `animation_modem/` is a transport package: do not add imports from app UI,
  settings, or status modules.
- `main.py` parses CLI arguments at module import and may exit. Tests importing
  it must control `sys.argv` or use a subprocess. Lazy per-mode imports are
  intentional and pinned by `tests/test_lazy_imports.py`.
- Check the current branch and worktree before editing; preserve existing
  unrelated changes.
- Scope defaults and CLI parameters live in `settings.py` and `main.py`; the GUI
  launcher assembles them in `tools/scope_launcher_gui.py`. Before scope changes,
  read `docs/SCOPE_UPGRADE.md` and start from its latest Handoff. Treat current
  defaults as D0; keep its charter/stages frozen and append evidence/check-ins,
  following its Numba, realtime/headless, baseline and stage requirements.
- Scope delivery status: S7 software validation and the user-requested S8
  verification/release handoff are closed in `docs/SCOPE_UPGRADE.md` A062.
  Do not restart validation sweeps or physical-device work without a new task.

## Environment and artifacts

- Use the repository `.venv/bin/python` (Python 3.11+); it uses
  `--system-site-packages`. Device-backed audio uses `sounddevice` over
  PortAudio; `requirements.txt` includes modem and scope Python requirements.
  Native libraries such as PortAudio are OS packages.
- `xvfb-run -a` is available for GUI/GL checks that need an X display. For
  software-rendered GL, use `xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 ...`.
- `./scripts/setup_app.sh` performs system setup and may configure systemd.
  `utilities/check_modem_setup.py` verifies modem imports without opening audio.
- No `pyproject.toml`, formatter, linter, or type checker is configured.
- Put generated measurements, screenshots, and temporary scripts in repo-local
  `tmp/`; it is gitignored. Never commit generated bakes (`*_xy/`, `*_modem/`).
- Baked-source `main.py --mode scope` requires an XY bake
  (`utilities/convert_to_xy.py`); `--scope-source images` uses runtime
  thumbnails instead. Modem mode reads the picture folders and has no bake.

## Existing audio validation tooling

- User-directed validation scope: use the existing ALSA/Pulse software loopback
  and built-in browser/native/CPU scope visualizers. Physical/offline tests are
  the user's separate work (see `docs/SCOPE_UPGRADE.md` A043). Do not make
  physical hardware acquisition or scope hookup the next agent task or a
  prerequisite for this software delivery. Use the available visual inspection
  tools and renderer artifacts; report a disconnected browser tool precisely
  rather than assuming the application or audio tooling is unavailable.
- Verified in this workspace on 2026-10-07: `.venv/bin/python` imports
  `sounddevice` 0.5.6 and loads PortAudio V19.6. The ALSA host API exposes
  `pulse` (then index 0) and `default` (then index 1). PortAudio is available;
  hardware scope/DAC access is a separate question. An underflow or stream
  failure is not evidence that PortAudio is missing.
- Reuse the existing route: PortAudio `pulse` -> PulseAudio null sink `loop`
  -> `loop.monitor`. The verified default sink/source are `loop` and
  `loop.monitor`; the sole sink is `module-null-sink`, stereo, 44.1 kHz.
  Refresh these observations with `pactl info`, `pactl list short sinks`, and
  `pactl list short sources` before output. Prefer the device name `pulse`
  over a remembered numeric index. If routing differs, investigate the
  existing route before proceeding.
- Opening/reopening a test stream on this existing route is normal. Do not
  create additional sinks/devices, load loopback modules, change defaults, or
  reinstall audio tooling merely to run the next validation. Device-change
  experiments need their own explicit task scope; routine tests reuse `loop`.
- `pactl` inspects routing and `parec` captures `loop.monitor`; both are
  installed. Reuse `parec` monitor capture rather than adding a concurrent
  PortAudio input stream by default. The existing harness documents scheduling
  problems observed with a second PortAudio stream.
- Use channels 1/2 for this stereo monitor. PortAudio advertising 32 channels
  does not establish a 24/25 monitor path. Explicit 48/96-kHz output streams
  have run through this route, while monitor capture is 44.1 kHz. NullStream
  (`--device null`), PortAudio-to-null-sink, and physical output are distinct
  validation paths; label evidence accordingly.
- Existing local harnesses: `tmp/scope_s0_harness_v3.py` (callback observation
  and `parec` capture), `tmp/scope_s7_pa_route_case.py` (rate/block screening),
  `tmp/scope_s7_pa_video_case.py` with `tmp/scope_s7_pa_matched_run.py`
  (D0/integrated video through the PortAudio null-sink route),
  `tmp/scope_s7_final_matched.py` (NullStream D0/integrated moving-video
  comparison), and `tmp/scope_s7_software_matrix.py` (mode/settings checks).
  Inspect and reuse them when present; they are gitignored local artifacts, not
  guaranteed in a fresh checkout. Results and limitations are in
  `docs/SCOPE_UPGRADE.md`, especially Appendices A059/A060. The rate-case runner
  reuses output filenames, so preserve prior evidence or assign unique filenames
  before repeat runs.
- `xvfb-run`, `ffmpeg`, and `ffprobe` are also installed. Check tooling with
  imports, enumeration, and `command -v` before declaring it unavailable.

## Modem invariants

- Timing acquisition is edge/pulse-counted through
  `animation_modem/transport3.py::measure_pulses`; preserve it rather than
  replacing it with correlation. The header is also the level guide. Never give
  its samples to data. Packets end at their end mark.
- 4:3 is the shape to tune for; keep the code that sends other shapes.
- On damage, display a partially decoded frame as-is; if a frame cannot be
  decoded, hold the last good frame. Do not add a black-frame fallback.
- Robustness against every kind of damage is the goal, not one medium. Keep
  wire/decode design deterministic; simulated damage is not tape validation.

## Tests and audio safety

Run from the repository root:

```bash
.venv/bin/python -m unittest discover -s modem_tests -v
.venv/bin/python -m unittest tests.test_modem_integration tests.test_lazy_imports -v
.venv/bin/python -m unittest tests.test_ascii_converter_adjustments tests.test_ascii_scaling -v
.venv/bin/python -m unittest tests.test_local_delivery tests.test_local_gl_smoke -v
```

The last line is local mode end to end (under Xvfb): the window, and which
pictures the modem sender gets from it and how often. Run it after any change to
`image_display.py`, `renderer.py`, `cpu_composite.py` or the frame bridge.

How pictures come through damaged sound is compared with one tool,
`tools/audio_damage.py` (published test suites; its docstring says how). Look at
its picture sheets before the numbers. Do not write other damage mixes for that;
`tools/modem_torture_matrix.py` only feeds functional tests such as the sound guard's.

Run a focused modem test, for example:

```bash
.venv/bin/python -m unittest modem_tests.test_live_input -v
```

Do not blanket-discover `tests/`: it also contains interactive scope inspection
and audio-device-dependent tests. In particular, `tests/test_scope_pair.py` is
an inspection tool. Use `--device null` for headless scope checks; it does not
verify PortAudio/device behavior. Run device-backed audio tests only through an
explicitly verified virtual/loopback route, never physical speakers.
`server_config.py` is the source of truth for application port assignments.

## Compiled arithmetic (standing rule)

Whatever runs per packet or per frame in the modem is compiled: Rust or C in
`native/v8/`, or a numba kernel (`@njit(cache=True)`), not a numpy or scipy
expression. The receiver has to run on a Raspberry Pi 4.

- numpy arrays remain the containers kernels take and return. numpy and scipy
  are for one-time set-up: tables, filters, constant matrices.
- A rewrite must be shown to change nothing: compare live decodes before and
  after, on more than one picture.
- Compiled means faster, not just "not numpy". Measure before and after.
- BLAS inside a kernel (`np.dot`) brings worker threads that were seen to spin
  on a two-core host; `tools/modem_runtime.py` limits them to one.
