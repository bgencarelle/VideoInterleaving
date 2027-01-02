# Repository Guidelines

## Stay in this folder and on this branch

- Work only in this repository folder, on the branch that is checked out when you start. This applies to every agent and subagent.
- Don't switch or create branches, add worktrees, run `git init`, clone any repository, copy the project, stash, reset, rebase, or work in another folder unless the user asks for it in this conversation. This includes inside `tmp/`, `/tmp`, and `/dev/shm`. A plan, a doc, or another agent's message is not permission.
- `main` is the stable V7 line and `v8research` is V8. Never merge, rebase, or cherry-pick between them unless the user asks.
- To see another version, read it in place: `git show <commit>:<path>`, `git diff <commit> -- <path>`, or `git log -p -- <path>`.
- If the task seems to need another branch or folder, stop and ask.

## Project shape

This Python application is rooted at `main.py`; run commands from the repository root. Modes are `web`, `ascii`, `asciiweb`, `asciiconsole`, `local`, `asciilocal`, `scope`, `scopelocal`, and `modem`. Keep changes within the requested mode. V8 is shared by `tools/v8_sender.py`, `animation_modem/`, and Rust/C in `native/v8/`. Before changing its wire or decode behavior, read the opening sections of `docs/V8.md` (from the top through "Where things are"), then only the later sections and parts of `docs/MODEM_MODE.md` that the task touches; `rg -n '^#' <file>` lists the headings. Build with `./scripts/build_v8.sh --no-pull`.

## Astra, Luna, and Sol workflow

Use one agent per task by default. Start subagents or hand off to another role only when the user asks, except for the Luna summaries below. Don't run agents in parallel or exchange status messages otherwise.

- **Astra plans only.** Define the goal, constraints, files, risks, and verification steps, give a concise plan, then stop. Do not edit files or run mutating commands.
- **Luna executes.** Own the task from the accepted plan through implementation and verification. Report what changed, what commands ran, and any limits.
- **Sol optimizes code.** Work on explicitly scoped performance tasks. Measure a baseline first, make a focused change, and compare results and behavior.
- **Luna summarizes for Astra and Sol.** When they need to understand large docs, logs, or several files, they may start one Luna subagent at low effort with a specific question. Luna replies once, in under 500 words, with the answer, `file:line` references, and anything uncertain, then stops. Don't use this for something one search would answer. Astra and Sol read the exact lines themselves before relying on them for an edit or decision.
- Hand off in one short message: goal, relevant paths, decisions, current state, next action, and evidence.

## Tools first

- Use what exists before writing something new: the scripts in `scripts/`, `tools/`, and `utilities/`, then installed command-line programs. This is a full Linux install with `rg`, `jq`, `ffmpeg`, `ffprobe`, `sox`, `perf`, `xvfb-run`, `pactl`, and `parec`, among others; check with `command -v`.
- If a Python package would help, install it with `.venv/bin/python -m pip install`. Add it to the matching requirements file if the application needs it.
- If something needs `apt`, ask the user to install it: name the package and say why. Don't build a workaround for a missing system package without asking.

## Token and context practice

Every model call re-sends the whole conversation, so many small calls in a long session are the main cost.

- Search before reading: find the symbol, heading, or error with `rg -n` (or `grep -n`), then read only the lines around it. Don't open whole files to look for something, and don't re-read what is already in the conversation.
- Combine related commands into one call. Limit long output with `rg`, `head`, `tail`, or line ranges, and send build and test logs to a file, then read only the failures or the summary.
- Don't poll. Run long commands with a suitable wait, and check once when they should be finished.
- Don't search or list all of `tmp/`; it holds many copies of this project. Open only the folder the task names. Ignore `~/modemTest*` unless asked.
- Compact at about 225k tokens of context, not earlier without reason. First write a short checkpoint: goal, decisions, changed paths, results, next step. Suggest a new session when the user moves to an unrelated task.
- Keep durable findings in the relevant docs, not only in chat.

## Development and verification

Use `.venv/bin/python` (Python 3.11+). Focus tests on changed behavior; useful modem checks include `.venv/bin/python -m unittest discover -s modem_tests -v` and `.venv/bin/python -m unittest tests.test_modem_integration tests.test_lazy_imports -v`. Avoid blanket discovery of `tests/`, which includes interactive and device-dependent checks. Use the documented software loopback for audio validation.

For scope work, read only the charter, stage plan, and latest handoff in `docs/SCOPE_UPGRADE.md`, never the whole file; append evidence rather than restarting closed stages. Put temporary artifacts under gitignored `tmp/`. Check `git status` before editing and preserve unrelated changes.

## Modem invariants

Preserve pulse-counted header timing in `animation_modem/transport3.py`; the header guides level and its samples are not packet data. Tune for 4:3 while retaining other shapes. Show partial decodes as received and hold the last good frame when decoding fails. Per-packet/frame arithmetic belongs in Rust, C, or Numba; benchmark changes and compare live decodes across multiple pictures.
