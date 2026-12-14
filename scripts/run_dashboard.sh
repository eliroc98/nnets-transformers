#!/usr/bin/env bash
# Load the cluster environment and serve the CPU-only dashboard from a remote session.
#
#   scripts/run_dashboard.sh                 # serve exports/ on 127.0.0.1:8050
#   PORT=8060 scripts/run_dashboard.sh       # override the port
#   HOST=127.0.0.1 scripts/run_dashboard.sh  # override the bind host (keep loopback)
#   scripts/run_dashboard.sh --config configs/dashboard.yaml --port 8051   # pass flags straight through
#
# The dashboard is CPU-only: it reads the normalized exports under exports/ and never loads a model,
# GPU, or raw run shards. It is safe to run while the full sweep is still writing new checkpoints —
# click "Refresh artifacts" in the UI to pick up newly exported cells.
#
# Remote access from VSCode: this binds to loopback (127.0.0.1). VSCode Remote auto-forwards the port
# to your laptop as soon as the server starts — Cmd/Ctrl-click the printed URL, or use the Ports panel.
# No manual SSH tunnel is needed. Do not set HOST=0.0.0.0; keep it on loopback and let VSCode forward it.
set -uo pipefail
cd "$(dirname "$0")/.."

source scripts/cluster_env.sh || { echo "error: could not load cluster environment (is 'module' available?)" >&2; exit 1; }

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8050}"

echo "Serving dashboard on http://${HOST}:${PORT}/  (Ctrl+C to stop)"
echo "VSCode Remote will auto-forward port ${PORT}; open the URL above on your laptop."

exec poetry run -- python -u -m nnets_transformer.dashboard serve --host "$HOST" --port "$PORT" "$@"
