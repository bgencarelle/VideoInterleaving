#!/usr/bin/env bash
set -euo pipefail

# Console kiosk: the machine boots to its text console and shows the ASCII
# picture there (--mode asciiconsole). No desktop, no compositor, no X; meant
# for old machines. The picture is rendered off-screen (EGL, else OSMesa).
#
# A system service takes over tty1 instead of the login prompt, restarts the
# app if it ever exits, and the machine boots without a display manager.
# Kernel messages are kept off the screen; the app turns console blanking off.
# The web monitor runs on port 2326 (http://127.0.0.1:2326/).
#
#   sudo scripts/setup_vi_kiosk_console.sh            # set up (picture on tty1)
#   sudo scripts/setup_vi_kiosk_console.sh --tty 2    # use tty2, keep tty1's login
#   sudo scripts/setup_vi_kiosk_console.sh --revert   # undo, login prompt back
#
# Keys on the kiosk: 1-4 fixed picture sizes, 0 fits the screen again,
# Ctrl-C restarts the app. Alt+F2 etc. still reach the other consoles' logins.
# Picture size follows the console font: for bigger letters, pick a larger
# font with: sudo dpkg-reconfigure console-setup
#
# Needs the app installed first (scripts/setup_app.sh: .venv and packages).

die() { echo "ERROR: $*" >&2; exit 1; }
info() { echo "==> $*"; }
warn() { echo "WARNING: $*" >&2; }

usage() {
  sed -n '4,22p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

REVERT=false
FORCE=false
TTY_NUM=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --revert) REVERT=true ;;
    --force) FORCE=true ;;
    --tty) shift; TTY_NUM="${1:-}" ;;
    --tty=*) TTY_NUM="${1#--tty=}" ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 1 ;;
  esac
  shift
done
[[ "$TTY_NUM" =~ ^[1-9]$|^1[0-2]$ ]] || die "--tty takes a console number, 1-12."

[[ "${EUID:-$(id -u)}" -eq 0 ]] || die "Run with sudo: sudo $0"

# Same user detection as the other kiosk scripts: the user who ran sudo.
detect_user() {
  if [[ -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
    echo "$SUDO_USER"; return
  fi
  local ln
  ln="$(logname 2>/dev/null || true)"
  if [[ -n "$ln" && "$ln" != "root" ]]; then
    echo "$ln"; return
  fi
  id -un
}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
VENV_DIR="$PROJECT_DIR/.venv"
UNIT="vi-asciiconsole"
UNIT_FILE="/etc/systemd/system/$UNIT.service"
SYSCTL_FILE="/etc/sysctl.d/20-videointerleaving-console.conf"
# Remembers which display manager we switched off so --revert can restore it.
STATE_FILE="/etc/videointerleaving-console-kiosk.state"
# Written by setup_vi_kiosk_debian.sh: autologin + labwc on tty1.
DESKTOP_KIOSK_GETTY="/etc/systemd/system/getty@tty1.service.d/zz-videointerleaving-autologin.conf"

state_get() { [[ -f "$STATE_FILE" ]] && sed -n "s/^$1=//p" "$STATE_FILE" | head -n1; return 0; }
state_set_once() {
  grep -q "^$1=" "$STATE_FILE" 2>/dev/null || echo "$1=$2" >>"$STATE_FILE"
}

# The display manager behind display-manager.service (sddm, lightdm, gdm3...),
# or nothing when the machine already boots to a console.
current_dm() {
  local link
  link="$(readlink -f /etc/systemd/system/display-manager.service 2>/dev/null || true)"
  [[ -n "$link" && -e "$link" ]] && basename "$link" .service
  return 0
}

# --------------------------------------------------------------------------
# Revert
# --------------------------------------------------------------------------
if $REVERT; then
  info "Removing $UNIT.service..."
  systemctl disable "$UNIT.service" >/dev/null 2>&1 || true
  rm -f "$UNIT_FILE"
  rm -f "$SYSCTL_FILE"
  prev_dm="$(state_get previous_dm)"
  if [[ -n "$prev_dm" ]]; then
    info "Re-enabling $prev_dm..."
    systemctl enable "$prev_dm.service" >/dev/null 2>&1 || warn "Could not enable $prev_dm.service"
    systemctl set-default graphical.target >/dev/null
  fi
  rm -f "$STATE_FILE"
  systemctl daemon-reload
  info "Reverted. Reboot to get the login prompt back: sudo reboot"
  exit 0
fi

# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
TARGET_USER="$(detect_user)"
[[ "$TARGET_USER" != "root" ]] || die "Run this with sudo from the kiosk user's account, not as root directly."
[[ -x "$VENV_DIR/bin/python" ]] || die "No $VENV_DIR. Install the app first: sudo scripts/setup_app.sh"

if [[ "$TTY_NUM" == 1 && -f "$DESKTOP_KIOSK_GETTY" ]] && ! $FORCE; then
  die "The desktop kiosk (setup_vi_kiosk_debian.sh) uses tty1. Run it with --revert first, use --tty 2, or pass --force."
fi

# 1) Boot to the console.
DM="$(current_dm)"
if [[ -n "$DM" ]]; then
  info "Disabling display manager $DM (boot to the console instead)..."
  state_set_once previous_dm "$DM"
  systemctl disable "$DM.service" >/dev/null 2>&1 || true
fi
systemctl set-default multi-user.target >/dev/null

# 2) Keep kernel messages off the picture (errors still reach the journal).
info "Keeping kernel messages off the console..."
cat >"$SYSCTL_FILE" <<'EOF'
# VideoInterleaving console kiosk: only emergencies on the console.
kernel.printk = 3 3 3 3
EOF
sysctl -q -p "$SYSCTL_FILE" || warn "Could not apply $SYSCTL_FILE now; it applies at next boot."

# 3) The service: takes the console instead of its login prompt. A failed
#    start or a crash restarts it; the app hands the console back on exit.
CHVT="$(command -v chvt || true)"
info "Writing $UNIT_FILE (user $TARGET_USER, tty$TTY_NUM)..."
cat >"$UNIT_FILE" <<EOF
[Unit]
Description=VideoInterleaving (ASCII on the console, tty$TTY_NUM)
After=systemd-user-sessions.service plymouth-quit-wait.service getty@tty$TTY_NUM.service
Conflicts=getty@tty$TTY_NUM.service
StartLimitIntervalSec=0

[Service]
User=$TARGET_USER
WorkingDirectory=$PROJECT_DIR
Environment=PYTHONUNBUFFERED=1
Environment=TERM=linux
${CHVT:+ExecStartPre=-+$CHVT $TTY_NUM}
ExecStart=$VENV_DIR/bin/python -O main.py --mode asciiconsole
StandardInput=tty
StandardOutput=tty
StandardError=journal
TTYPath=/dev/tty$TTY_NUM
TTYReset=yes
TTYVHangup=yes
TTYVTDisallocate=yes
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "$UNIT.service" >/dev/null
info "Enabled $UNIT.service."

echo
echo "Done. Reboot to start the console kiosk: sudo reboot"
echo "  (or from another console or SSH: sudo systemctl start $UNIT)"
echo "Logs: $PROJECT_DIR/logs/runtime_*_ascii_console.log, and: journalctl -u $UNIT"
echo "Undo: sudo $0 --revert"
