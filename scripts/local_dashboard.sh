#!/usr/bin/env bash
# One command on your laptop: pull the dashboard data from the cluster (only the files that are
# missing or changed) and serve the CPU dashboard locally. No model, GPU, cluster modules, or
# memory cap — browse every tab freely.
#
#   REMOTE=<ssh-host> bash scripts/local_dashboard.sh
#       <ssh-host> is the alias in your ~/.ssh/config that reaches the cluster — the SAME one VS
#       Code uses (check "Remote-SSH: Open SSH Configuration File"). Not the bare "login2ng"
#       unless that is the configured alias, or it will hang on connect.
#
#   SKIP_SYNC=1 bash scripts/local_dashboard.sh          # serve already-synced data (no REMOTE needed)
#   PORT=8060 REMOTE=... bash scripts/local_dashboard.sh # pin a port (default 8050; if it is busy,
#                                                        # e.g. VS Code forwarding it, the next free one)
#   REMOTE_REPO=/path ... REMOTE=... bash ...            # override the cluster repo path
#
# First run creates .venv-dashboard from requirements-dashboard.txt; later runs reuse it. The data
# sync is incremental: rsync skips files already present with a matching size/mtime, so re-running
# only fetches new or changed exports.
set -uo pipefail
cd "$(dirname "$0")/.."

REMOTE="${REMOTE:-}"
REMOTE_REPO="${REMOTE_REPO:-/exa/projects/TasCN/nnets-transformer}"
[[ -n "${PORT:-}" ]] && PORT_EXPLICIT=1
PORT="${PORT:-8050}"

# 1. Dashboard-only virtualenv (bootstrapped once; no torch/transformers).
if [[ ! -x .venv-dashboard/bin/python ]]; then
  echo "Creating .venv-dashboard and installing dashboard dependencies (first run only)…"
  if command -v python3.11 >/dev/null 2>&1; then python3.11 -m venv .venv-dashboard
  else python3 -m venv .venv-dashboard; fi
  .venv-dashboard/bin/python -m pip install -q --upgrade pip
  .venv-dashboard/bin/python -m pip install -r requirements-dashboard.txt
fi
export PATH="$PWD/.venv-dashboard/bin:$PATH"

# 2. Pull only the missing/changed export data (resumable, shows progress).
if [[ -z "${SKIP_SYNC:-}" ]]; then
  if [[ -z "$REMOTE" ]]; then
    echo "error: set REMOTE to the SSH host alias that reaches the cluster (see your ~/.ssh/config)." >&2
    echo "       e.g.  REMOTE=login2ng bash scripts/local_dashboard.sh" >&2
    echo "       (or SKIP_SYNC=1 to serve data you have already synced)" >&2
    exit 2
  fi
  echo "Syncing exports from ${REMOTE}:${REMOTE_REPO}/exports/full/  (only missing/changed files)…"
  mkdir -p exports/full
  # report.html is kept on purpose: the export manifests list it and the loader checks it exists.
  # .dashboard-* are the dashboard's own plot cache: regenerable, environment-specific (so the hashes
  # never match across machines) and ~3.6 GB. Excluding them avoids pulling cache you don't need and
  # keeps `rsync --checksum` verification clean (otherwise the server's cache reads as "missing locally").
  rsync -avzP --exclude='.dashboard-*' "${REMOTE}:${REMOTE_REPO}/exports/full/" exports/full/
fi

# 3. Pick a free port. A busy 8050 is usually VS Code Remote-SSH still forwarding the cluster's
#    dashboard port to this laptop. An explicit PORT=... is honoured as given (and fails loudly).
port_free() { python -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1])))' "$1" 2>/dev/null; }
if [[ -z "${PORT_EXPLICIT:-}" ]] && ! port_free "$PORT"; then
  holder="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | awk 'NR==2{print $1" (pid "$2")"}')"
  for candidate in $(seq $((PORT + 1)) $((PORT + 20))); do
    if port_free "$candidate"; then
      echo "Port ${PORT} is in use${holder:+ by ${holder}}; using ${candidate} instead."
      PORT="$candidate"; break
    fi
  done
fi

# 4. Serve locally. run_dashboard.sh is portable: off-cluster it runs the active interpreter
#    against src/, and NO_SHIELD keeps it from trying the Linux-only systemd memory scope.
echo "Starting dashboard on http://127.0.0.1:${PORT}/ …"
PORT="$PORT" NO_SHIELD=1 exec bash scripts/run_dashboard.sh
