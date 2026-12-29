#!/usr/bin/env bash
# Get the newest version of this branch, compile the V8 library (native/v8) for
# this machine and check it. --no-pull builds what is here.
# Needs Rust, a C compiler, pkg-config and libaom: ./scripts/setup_modem.sh
# installs them. The senders and receivers also build it on first use.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-}" in
    '')
        # Only ever moves forward: never merges, never touches your own changes.
        git pull --ff-only ||
            echo 'Could not update (see above); building the version that is here.' >&2
        exec ./scripts/build_v8.sh --no-pull    # this script may be newer now
        ;;
    --no-pull) ;;
    *) echo "usage: $0 [--no-pull]" >&2; exit 2 ;;
esac
.venv/bin/python -c 'from animation_modem import v8; print("built", v8.build(quiet=False))'
.venv/bin/python native/v8/make_tables.py --check
