# VideoInterleaving

VideoInterleaving plays a folder of pictures as moving images. It can show
them in a window, in a web browser, as text in a terminal, on an oscilloscope,
or send them as sound that another computer turns back into pictures (the
modem).

## Modes at a glance

| Mode | What you get | Where to look |
| --- | --- | --- |
| `local` | A full-screen window | On the screen; status page at `http://localhost:8888/` |
| `web` | Video in a web browser | `http://localhost:8080/` |
| `ascii` | Video made of text, over Telnet | `nc localhost 2323` |
| `asciiweb` | Video made of text, in a web browser | `http://localhost:1980/ascii` |
| `asciiconsole` | Video made of text, on this machine's own terminal or text console (kiosks, old machines) | The terminal it runs in; status page at `http://localhost:2326/`; kiosk setup: `sudo scripts/setup_vi_kiosk_console.sh` |
| `scope` | Pictures drawn on an oscilloscope | Your audio output, wired to the scope |
| `modem` | Pictures sent as sound | Your audio output, wired to a receiver |

If you leave out `--mode`, you get `local`.

## Bake once for any mode

The unified baker keeps face and float layers separate; playback still selects
and composites them live:

```bash
.venv/bin/python utilities/bake.py -i images_sbs --modes all --estimate
.venv/bin/python utilities/bake.py -i images_sbs -o images_bakes --modes all
.venv/bin/python main.py --mode web --bake-dir images_bakes
```

Choose a subset with `--modes scope modem`, or any of the six modes above.
Decoded display bakes trade substantially more disk space for less runtime decode
work. See [unified bakes](docs/UNIFIED_BAKES.md) for formats, costs and playback.

## Install

On Debian, Ubuntu or Raspberry Pi OS, one script installs everything:

```bash
git clone https://github.com/bgencarelle/VideoInterleaving.git
cd VideoInterleaving
sudo ./scripts/setup_app.sh
```

On a Mac, run `./scripts/setup_app.sh` (it uses Homebrew).

For just the modem (the sender and receiver below, without the scope, ASCII,
web server or services), run this as yourself, without `sudo`:

```bash
./scripts/setup_modem.sh
```

It asks for `sudo` only to install system packages, and works on Debian,
Ubuntu, Raspberry Pi OS, Fedora, Arch and macOS (Homebrew).

To set it up by hand instead, you need Python 3.11 or newer:

```bash
sudo apt update
sudo apt install $(grep -v '^#' system-requirements.txt | tr '\n' ' ')
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python utilities/check_modem_setup.py
```

The last line checks that sound input and output work.

## Your pictures

Put your pictures in a folder with two parts, `face` and `float`. Each holds
folders of numbered frames. A `float` picture is laid over a `face` picture.

```text
images/
├── face/
│   ├── 0_rest/
│   └── 1_subject/
└── float/
    └── 0_overlay/
```

Point the app at it with `--dir images`. Use WebP or JPEG pictures.

## Show pictures

Run these from the repository folder:

```bash
# A window on this screen
.venv/bin/python main.py --mode local --dir images

# A web browser (open http://localhost:8080/)
.venv/bin/python main.py --mode web --dir images

# Text video over Telnet (connect with: nc localhost 2323)
.venv/bin/python main.py --mode ascii --dir images

# Text video in a web browser (open http://localhost:1980/ascii)
.venv/bin/python main.py --mode asciiweb --dir images

# Text video right here in this terminal (keys 1-4 sizes, 0 fit, Ctrl-C quits)
.venv/bin/python main.py --mode asciiconsole --dir images
```

Useful options:

```text
--dir PATH                 where your pictures are
--rotation 0|90|180|270    turn the picture
--mirror                   flip the picture left to right
--help                     every option
```

For the text modes, you can change the look with `--ascii-contrast`,
`--ascii-brightness` and `--ascii-gamma` (1.0 means no change).

## Draw on an oscilloscope

The easiest way is the scope window:

```bash
./vi.scope-gui
```

On Windows, in PowerShell: `.\vi.scope-gui`

Pick your pictures or a video, pick the audio output wired to the scope, and
press Start. The left channel moves the dot sideways and the right channel
moves it up and down.

From the command line:

```bash
.venv/bin/python utilities/convert_to_xy.py -i images -o images_xy
.venv/bin/python main.py --mode scope --dir images --xy-dir images_xy \
  --device "Your audio output"
```

More in [`docs/SCOPE_UPGRADE.md`](docs/SCOPE_UPGRADE.md).

## Send pictures as sound (the modem)

The modem turns pictures into sound on two audio channels. Play that sound
into another computer's audio input (by cable, tape or recorder), and the
receiver turns it back into pictures.

On Windows, every `./vi.something` command below has a twin you run in
PowerShell as `.\vi.something`, with the same options, for example:

```powershell
.\vi.modem-receive-gui
.\vi.modem-send-gui
.\vi.modem-send --device 12 --source camera --ffmpeg-input "dshow:video=Camera Name"
```

You can also double-click them in Explorer. Cameras on Windows need FFmpeg
(`winget install Gyan.FFmpeg`); the sender window then lists them.

### 1. Start the receiver

On the computer that will show the pictures:

```bash
./vi.modem-receive-gui
```

Choose the audio input in Setup and press Start. The receiver works out on
its own how the sound was sent, so there is nothing else to set. It also
lines up the left and right channels if one arrives a little late.

Keys in the receiver window: `P` shows only the picture, `F` goes full
screen, `I` shows details, `Esc` goes back.

With a mono sender, one channel is the picture and the other is sound, which
the receiver plays. **Mono picture side** (Auto, Left or Right) says which
channel is the picture; Auto finds it. The sound is played 0.6 seconds late
on purpose: that is enough time to cut out any picture signal that turns up
on the sound channel (for example when the sender switches to stereo), so it
never reaches the speakers.

Without the window:

```bash
./vi.modem-receive --device "Your audio input"
```

### 2. Start a sender

There are three ways to send. With no extra options, all three send the same
way, using the best settings found so far.

**The sender window**, for a camera, the screen, a video file or a video stream:

```bash
./vi.modem-send-gui
```

Choose the audio output, the source and press Start. Drop a video file on the
window to send it; for a stream choose "Video stream (URL)" and paste its address.
Click the message at the bottom to copy it. The other sections are folded; click one to open it. A
folded section names what is not at its default.

**Profile** "Mono · V8" sends a sharper picture on one channel and leaves
the other for sound. It needs a small library built once on each computer
(`./scripts/build_v8.sh`, which also gets the newest version first;
`--no-pull` skips that); see [docs/V8.md](docs/V8.md).

**The sender from the command line:**

```bash
./vi.modem-send --device "Your audio output" --source screen
./vi.modem-send --device "Your audio output" --source video --video-source clip.mp4
./vi.modem-send --device "Your audio output" --source camera
```

**Your picture folder**, from the main app:

```bash
.venv/bin/python main.py --mode modem --modem-source images --dir images \
  --device "Your audio output"
```

Add `--modem-pair 0,0` to send one fixed face and float folder. Add
`--modem-wav out.wav --modem-frames 100` to save the sound to a file instead
of playing it.

To list your audio devices:

```bash
.venv/bin/python -m sounddevice
```

### Playback, recording and WAV files

In the sender window, **Output mode** chooses live sending, sending while
recording, or offline WAV export. The **Playback** section provides packet,
duration and video-pass limits, rotation and mirroring. Zero means unlimited
for live runs; one video pass plays once and stops. Existing pause, seek and
restart controls remain on the live page.

```bash
# Play a video once, then stop. --source-passes 3 sends three passes.
./vi.modem-send --device "Your audio output" --source video \
  --video-source clip.mp4 --no-loop

# Export exactly 100 modem packets without opening an audio device.
./vi.modem-send --source video --video-source clip.mp4 \
  --write out.wav --frames 100 --rate 48000

# Record the modem samples while sending a screen capture.
./vi.modem-send --device "Your audio output" --source screen --record capture.wav

# Decode a recording and save its pictures, without playing audio.
./vi.modem-receive --read capture.wav --headless --save-dir decoded
```

Both sender and receiver accept a 1-based `--channels 3,4` pair. Left/right in
a mono profile refers to the order within that pair. The sender GUI also offers
an optional requested sample rate; blank follows the device setting.

See [Playback and WAV workflows](docs/V7_PLAYBACK_FILE_IO.md) for limits,
file formats and source-time behavior.

Standalone V7 sessions use a one-worker BLAS budget to reduce CPU overhead in
small matrix operations. See [Runtime CPU measurements](docs/V7_RUNTIME_CPU.md)
for results and the `V7_BLAS_THREADS` override.

### Ways to send

You can pick a way with `--profile` (in the sender window, it is the Profile
setting):

- `v8-mono`: picture on one channel, sound on the other; the sharpest. The sender
  window starts on this one for now ([V8](docs/V8.md))
- `aspect-fold-500`: both channels, the command line's default
- `aspect-mono-500`: picture on one channel, sound on the other
- `stereo-nested`, `aspect-mono-nested`: more detail, still being tested
- `adaptive-stereo-nested`, `adaptive-mono-nested`: more detail, still being
  tested

**Pixel encode** sends hard square pixels instead of a smooth picture. It is
good for pixel art. Turn it on in the sender window, or add `--pixel-encode`.

### Where the default settings live

The best settings found so far are kept in one file,
`tools/v7_send_defaults.py`. The sender window, the command-line sender and
`main.py` all start from it, so a change there changes all three. The one
difference is the profile the sender window starts with, set in the same file.

### More reading

- [`docs/MODEM_MODE.md`](docs/MODEM_MODE.md): the modem in detail
- [`docs/transport_v7_spec.md`](docs/transport_v7_spec.md): how the sound is
  built
- [`docs/V7_FIXES.md`](docs/V7_FIXES.md): known problems and what is being
  worked on

## Tests

```bash
.venv/bin/python -m unittest discover -s modem_tests -p 'test_v7_*.py'
.venv/bin/python -m unittest discover -s tests
```

## What is where

| Path | What it is |
| --- | --- |
| `main.py` | Starts the app in the mode you choose |
| `vi.*` | Short commands for the modem and scope windows (`.cmd` on Windows) |
| `tools/` | The modem sender and receiver, and other tools |
| `animation_modem/` | How pictures become sound and back |
| `utilities/` | Picture converters and the setup check |
| `docs/` | Guides and details |
| `scripts/` | Install and start-up scripts |
| `modem_tests/`, `tests/` | Tests |
| `research_tests/` | Tests of the experiments in `tools/` |

Logs go to `logs/`.
