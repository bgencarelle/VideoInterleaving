#!/usr/bin/env bash
# Set up just the modem: what ./vi.modem-send-gui, ./vi.modem-receive-gui,
# ./vi.modem-send and ./vi.modem-receive need, and nothing else (no scope,
# ASCII, web server, nginx or systemd services; for those use setup_app.sh).
#
# Run it as yourself, not with sudo: it asks for sudo only to install system
# packages, so the .venv stays owned by you.
#
#   ./scripts/setup_modem.sh               system packages, .venv, V8, check
#   ./scripts/setup_modem.sh --skip-system everything but the system packages
#
# Safe to run again: it reuses a working .venv (including one made by
# setup_app.sh) and only adds what is missing. A package that does not install
# is reported at the end; it does not stop the rest.
#
# Works with the bash 3.2 that macOS has: no "${empty[@]}", no declare -A.
set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV_DIR="$PROJECT_DIR/.venv"
SKIP_SYSTEM=false
PROBLEMS=""

for arg in "$@"; do
    case "$arg" in
        --skip-system) SKIP_SYSTEM=true ;;
        -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done

if [ "$(id -u)" -eq 0 ]; then
    echo "Run this as your normal user, without sudo; it calls sudo itself for system packages." >&2
    exit 1
fi

step() { printf '\n==> %s\n' "$*"; }
problem() { PROBLEMS="$PROBLEMS  - $*"$'\n'; echo "WARNING: $*" >&2; }

# Another virtual environment may be active in this terminal. Look past it, so
# that the project's .venv is made from the real Python.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    PATH=$(printf '%s' ":$PATH:" | sed "s#:$VIRTUAL_ENV/bin:#:#g; s#^:##; s#:\$##")
    export PATH
fi

IS_MAC=false
if [[ "$OSTYPE" == darwin* ]]; then
    IS_MAC=true
    brew_bin=$(command -v brew || true)
    [ -z "$brew_bin" ] && [ -x /opt/homebrew/bin/brew ] && brew_bin=/opt/homebrew/bin/brew
    [ -z "$brew_bin" ] && [ -x /usr/local/bin/brew ] && brew_bin=/usr/local/bin/brew
    if [ -n "$brew_bin" ]; then
        brew_prefix=$("$brew_bin" --prefix)
        export PATH="$brew_prefix/opt/python@3.12/bin:$brew_prefix/bin:$PATH"
    fi
fi

# --- 1. System packages ---
# The modem: Python 3.11+, PortAudio, libsndfile, GLFW/Mesa, FFmpeg, and on
# Linux Tk for the file picker (macOS has its own). V8: Rust, libaom,
# pkg-config; V7 works without those.
if [ "$SKIP_SYSTEM" = false ]; then
    step "Installing system packages"
    if [ "$IS_MAC" = true ]; then
        if [ -z "$brew_bin" ]; then
            echo "Install Homebrew (https://brew.sh) and rerun." >&2
            exit 1
        fi
        # One at a time: brew's answer for a list says "failed" when any one
        # of them had trouble, and does not say which.
        for package in python@3.12 portaudio libsndfile glfw ffmpeg aom rust pkgconf; do
            if "$brew_bin" list --versions "$package" >/dev/null 2>&1; then
                echo "$package is already installed"
            elif ! "$brew_bin" install "$package" &&
                 ! "$brew_bin" list --versions "$package" >/dev/null 2>&1; then
                problem "Homebrew did not install $package. Try: brew install $package"
            fi
        done
    elif command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -qq
        sudo apt-get install -y python3 python3-venv python3-dev python3-pip python3-tk \
            build-essential libportaudio2 libsndfile1 libasound2-dev \
            libglfw3 libgl1-mesa-dri libegl1 ffmpeg
        sudo apt-get install -y libaom-dev cargo rustc pkg-config ||
            problem "The packages for V8 did not install: libaom-dev cargo rustc pkg-config"
    elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y python3 python3-devel python3-pip python3-tkinter gcc gcc-c++ \
            portaudio libsndfile alsa-lib-devel glfw mesa-dri-drivers ffmpeg-free
        sudo dnf install -y libaom-devel cargo rust pkgconf ||
            problem "The packages for V8 did not install: libaom-devel cargo rust pkgconf"
    elif command -v pacman >/dev/null 2>&1; then
        sudo pacman -S --needed --noconfirm python python-pip tk base-devel \
            portaudio libsndfile alsa-lib glfw mesa ffmpeg
        sudo pacman -S --needed --noconfirm aom rust pkgconf ||
            problem "The packages for V8 did not install: aom rust pkgconf"
    else
        echo "No supported package manager (apt, dnf, pacman, Homebrew) found." >&2
        echo "Install Python 3.11+, Tk, PortAudio, libsndfile and GLFW yourself (and for V8" >&2
        echo "Rust, libaom and pkg-config), then rerun with --skip-system." >&2
        exit 1
    fi
fi

# --- 2. Virtual environment (reused if it already works) ---
recent() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; }

step "Setting up $VENV_DIR"
VPY="$VENV_DIR/bin/python"
if [ -x "$VPY" ] && recent "$VPY"; then
    echo "Reusing existing venv ($("$VPY" --version 2>&1))"
else
    PYTHON_BIN=""
    for candidate in python3 python3.14 python3.13 python3.12 python3.11; do
        if command -v "$candidate" >/dev/null 2>&1 && recent "$candidate"; then
            PYTHON_BIN=$(command -v "$candidate")
            break
        fi
    done
    if [ -z "$PYTHON_BIN" ]; then
        echo "Python 3.11 or newer is required; found: $(python3 --version 2>&1 || echo none)" >&2
        exit 1
    fi
    echo "Using $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
    if [ -d "$VENV_DIR" ]; then
        echo "Existing venv is unusable; recreating it"
        rm -rf "$VENV_DIR"
    fi
    # System site packages let Raspberry Pi OS reuse its prebuilt NumPy/SciPy.
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
fi

# --- 3. Python packages: the modem set, plus the GUI windows and screen capture ---
step "Installing Python packages (the first time can take some minutes)"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet -r "$PROJECT_DIR/requirements-modem.txt" \
    glfw moderngl "mss>=9" psutil

# --- 4. The V8 library ---
step "Building the V8 library"
V8="ready"
if ! "$PROJECT_DIR/scripts/build_v8.sh" --no-pull; then
    V8="not ready (V7 is not affected)"
    problem "V8 is not ready: see the messages under 'Building the V8 library', and docs/V8.md"
fi

# --- 5. Check ---
step "Checking"
MODEM="ready"
if ! "$VPY" "$PROJECT_DIR/utilities/check_modem_setup.py"; then
    MODEM="NOT ready"
    problem "The modem's own parts did not import: see the messages under 'Checking'"
fi
WINDOWS="ready"
for module in glfw moderngl; do
    if ! "$VPY" -c "import $module"; then
        WINDOWS="may not open"
        problem "$module did not import; the sender and receiver windows need it"
    fi
done
if [ "$IS_MAC" = false ] && ! "$VPY" -c 'import tkinter' 2>/dev/null; then
    problem "Tk is missing: the windows open, but their Browse buttons do not"
fi

step "Result"
echo "  Modem:    $MODEM"
echo "  Windows:  $WINDOWS"
echo "  V8:       $V8"
if [ -n "$PROBLEMS" ]; then
    printf '\nTo look at:\n%s' "$PROBLEMS"
fi
cat <<EOF

  Receiver:  ./vi.modem-receive-gui
  Sender:    ./vi.modem-send-gui
EOF
[ "$MODEM" = ready ]
