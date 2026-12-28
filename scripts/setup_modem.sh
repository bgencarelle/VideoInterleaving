#!/usr/bin/env bash
# Set up just the modem: what ./vi.modem-send-gui, ./vi.modem-receive-gui,
# ./vi.modem-send and ./vi.modem-receive need, and nothing else (no scope,
# ASCII, web server, nginx or systemd services; for those use setup_app.sh).
#
# Run it as yourself, not with sudo: it asks for sudo only to install system
# packages, so the .venv stays owned by you.
#
#   ./scripts/setup_modem.sh               install system packages, then the venv
#   ./scripts/setup_modem.sh --skip-system venv only (system packages already there)
#
# Safe to run again: it reuses an existing .venv (including one made by
# setup_app.sh) and only adds what is missing.
set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV_DIR="$PROJECT_DIR/.venv"
SKIP_SYSTEM=false

for arg in "$@"; do
    case "$arg" in
        --skip-system) SKIP_SYSTEM=true ;;
        -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done

if [ "$(id -u)" -eq 0 ]; then
    echo "Run this as your normal user, without sudo; it calls sudo itself for system packages." >&2
    exit 1
fi

step() { printf '\n==> %s\n' "$*"; }

# --- 1. System packages: Python 3.11+, Tk, PortAudio, libsndfile, GLFW/Mesa, FFmpeg,
#        and for V8 Rust and libaom ---
if [ "$SKIP_SYSTEM" = false ]; then
    step "Installing system packages"
    if [[ "$OSTYPE" == darwin* ]]; then
        brew_bin=$(command -v brew || true)
        [ -z "$brew_bin" ] && [ -x /opt/homebrew/bin/brew ] && brew_bin=/opt/homebrew/bin/brew
        [ -z "$brew_bin" ] && [ -x /usr/local/bin/brew ] && brew_bin=/usr/local/bin/brew
        if [ -z "$brew_bin" ]; then
            echo "Install Homebrew (https://brew.sh) and rerun." >&2
            exit 1
        fi
        "$brew_bin" install python@3.12 python-tk@3.12 portaudio libsndfile glfw ffmpeg \
            aom rust pkgconf
        export PATH="$("$brew_bin" --prefix)/opt/python@3.12/bin:$PATH"
    elif command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -qq
        sudo apt-get install -y python3 python3-venv python3-dev python3-pip python3-tk \
            build-essential libportaudio2 libsndfile1 libasound2-dev \
            libglfw3 libgl1-mesa-dri libegl1 ffmpeg \
            libaom-dev cargo rustc pkg-config
    elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y python3 python3-devel python3-pip python3-tkinter gcc gcc-c++ \
            portaudio libsndfile alsa-lib-devel glfw mesa-dri-drivers ffmpeg-free \
            libaom-devel cargo rust pkgconf
    elif command -v pacman >/dev/null 2>&1; then
        sudo pacman -S --needed --noconfirm python python-pip tk base-devel \
            portaudio libsndfile alsa-lib glfw mesa ffmpeg \
            aom rust pkgconf
    else
        echo "No supported package manager (apt, dnf, pacman, Homebrew) found." >&2
        echo "Install Python 3.11+, Tk, PortAudio, libsndfile and GLFW yourself, then rerun with --skip-system." >&2
        exit 1
    fi
fi

# --- 2. Pick a Python 3.11 or newer ---
step "Finding Python 3.11+"
PYTHON_BIN=""
for candidate in python3 python3.13 python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        PYTHON_BIN=$(command -v "$candidate")
        break
    fi
done
if [ -z "$PYTHON_BIN" ]; then
    echo "Python 3.11 or newer is required; found: $(python3 --version 2>&1 || echo none)" >&2
    exit 1
fi
echo "Using $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

# --- 3. Virtual environment (reused if it already works) ---
step "Setting up $VENV_DIR"
if [ -x "$VENV_DIR/bin/python" ] &&
   "$VENV_DIR/bin/python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    echo "Reusing existing venv ($("$VENV_DIR/bin/python" --version 2>&1))"
else
    [ -d "$VENV_DIR" ] && { echo "Existing venv is unusable; recreating it"; rm -rf "$VENV_DIR"; }
    # System site packages let Raspberry Pi OS reuse its prebuilt NumPy/SciPy.
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
fi
VPY="$VENV_DIR/bin/python"

# --- 4. Python packages: the modem set, plus the GUI windows and screen capture ---
step "Installing Python packages"
"$VPY" -m pip install --upgrade pip
"$VPY" -m pip install -r "$PROJECT_DIR/requirements-modem.txt" \
    glfw moderngl "mss>=9" psutil

# --- 5. The V8 library (Rust and libaom; V7 works without it) ---
step "Building the V8 library"
if ! "$PROJECT_DIR/scripts/build_v8.sh"; then
    echo "WARNING: V8 did not build; V7 is not affected. See docs/V8.md." >&2
fi

# --- 6. Check ---
step "Checking"
"$VPY" "$PROJECT_DIR/utilities/check_modem_setup.py"
if "$VPY" -c 'import glfw, moderngl, tkinter' 2>/dev/null; then
    echo "GUI libraries available (GLFW, ModernGL, Tk)."
else
    echo "WARNING: GLFW, ModernGL or Tk did not import; the GUIs may not open." >&2
    "$VPY" -c 'import glfw, moderngl, tkinter' || true
fi

cat <<EOF

Modem setup complete.
  Receiver:  ./vi.modem-receive-gui
  Sender:    ./vi.modem-send-gui
EOF
