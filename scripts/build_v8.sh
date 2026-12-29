#!/usr/bin/env bash
# Compile the V8 library (native/v8) for this machine and check it.
# Needs Rust, a C compiler, pkg-config and libaom: ./scripts/setup_modem.sh
# installs them. The senders and receivers also build it on first use.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/python -c 'from animation_modem import v8; print("built", v8.build(quiet=False))'
.venv/bin/python native/v8/make_tables.py --check
