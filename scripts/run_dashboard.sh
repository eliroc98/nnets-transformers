#!/usr/bin/env bash
# Load the cluster environment and serve the CPU-only dashboard from a remote session.
#
#   scripts/run_dashboard.sh                 # serve exports/ on 127.0.0.1:8050 (shielded)
#   PORT=8060 scripts/run_dashboard.sh       # override the port
#   HOST=127.0.0.1 scripts/run_dashboard.sh  # override the bind host (keep loopback)
#   MEM_MAX=768M scripts/run_dashboard.sh    # raise/lower the memory cap (default 512M)
#   NO_SHIELD=1 scripts/run_dashboard.sh     # skip the memory cap (e.g. on a compute node)
#   scripts/run_dashboard.sh --config configs/dashboard.yaml --port 8051  # flags pass through
#
# Stop it:  systemctl --user stop rq-dashboard.scope
#
# The dashboard is CPU-only: it reads the normalized exports under exports/ and never loads a model,
# GPU, or raw run shards. It is safe to run while the full sweep is still writing new checkpoints —
# click "Refresh artifacts" in the UI to pick up newly exported cells.
#
# MEMORY SAFETY: on login2ng the ~2 GiB user cap is SHARED with the VS Code server, so an unshielded
# dashboard can OOM-kill VS Code. This script therefore RE-EXECS itself inside a memory-capped systemd
# user scope by default, so plain `bash scripts/run_dashboard.sh` is always safe. If less than the cap
# is actually free, the dashboard (not VS Code) is the one killed. Free memory first if it dies.
#
# Remote access from VSCode: this binds to loopback (127.0.0.1). VSCode Remote auto-forwards the port
# to your laptop as soon as the server starts — Cmd/Ctrl-click the printed URL, or use the Ports panel.
# No manual SSH tunnel is needed. Do not set HOST=0.0.0.0; keep it on loopback and let VSCode forward it.
set -uo pipefail
cd "$(dirname "$0")/.."

# Keep `module load` (in cluster_env.sh) from piping through a pager when launched in an
# interactive TTY such as a tmux pane — otherwise it blocks at a `:` prompt and never serves.
export MODULES_PAGER="${MODULES_PAGER:-cat}" PAGER="${PAGER:-cat}"

# Re-exec inside a bounded systemd user scope unless already shielded or explicitly opted out.
if [[ -z "${RQ_DASHBOARD_SHIELDED:-}" && -z "${NO_SHIELD:-}" ]]; then
  if command -v systemd-run >/dev/null 2>&1; then
    MEM_MAX="${MEM_MAX:-512M}"
    # Clear any previous instance so the fixed unit name and port are free.
    systemctl --user stop rq-dashboard.scope >/dev/null 2>&1 || true
    systemctl --user reset-failed rq-dashboard.scope >/dev/null 2>&1 || true
    echo "Launching shielded: systemd --user scope, MemoryMax=${MEM_MAX} (NO_SHIELD=1 to skip)."
    exec env MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_IO_THREADS=2 \
      RQ_DASHBOARD_SHIELDED=1 \
      systemd-run --user --scope --unit=rq-dashboard \
        -p MemoryMax="${MEM_MAX}" -p MemorySwapMax=0 \
        bash "$0" "$@"
  else
    echo "warning: systemd-run not found; running UNSHIELDED (do not do this on login2ng)." >&2
  fi
fi

source scripts/cluster_env.sh || { echo "error: could not load cluster environment (is 'module' available?)" >&2; exit 1; }

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8050}"

echo "Serving dashboard on http://${HOST}:${PORT}/  (Ctrl+C to stop; or: systemctl --user stop rq-dashboard.scope)"
echo "VSCode Remote will auto-forward port ${PORT}; open the URL above on your laptop."

exec poetry run -- python -u -m nnets_transformer.dashboard serve --host "$HOST" --port "$PORT" "$@"
