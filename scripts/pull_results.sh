#!/usr/bin/env bash
#
# pull_results.sh — Pull uncommitted data (especially result data) from the
# source cluster to this (remote) machine over SSH+rsync.
#
# RUN THIS ON THE *DESTINATION* MACHINE. It opens an SSH connection back to the
# source host and rsyncs the data down. You need SSH access from here to the
# source host. The source uses password + OTP (2FA): the script opens ONE shared
# SSH connection up front (you enter password + OTP once) and routes every
# transfer/resume through it, so you are never re-prompted mid-run. See the
# ControlMaster block below.
#
# What it transfers (result/working data that is NOT in git):
#   runs/       primary result data (parquet/csv/json aggregates + per-example
#               cosine zips/shards + resolved configs)
#   exports/    final aggregated result tables (parquet/json/html)
#   artifacts/  staged result snapshots & fixtures (minus redundant archive dumps)
#   plus the tracked source tree (src/, configs/, scripts/, docs/, pyproject, ...)
#   so the checkout is runnable on arrival.
#
# What it deliberately SKIPS (regenerable / re-downloadable / junk):
#   .git/            -> get committed history via `git clone`/`git pull` instead
#   models/          -> 72G of HF weights, re-downloadable from the Hub
#   .cache/ .venv/   -> pip/poetry/HF/matplotlib caches and the virtualenv
#   logs/            -> cluster bootstrap/doc logs (not results); --with-logs to include
#   paper-JAIR2026/  -> separate git repo with its own remote
#   *.writer.lock    -> ~40k stale writer locks
#   __pycache__ *.pyc
#   artifacts/*.{zip,tar.gz,tgz,sha256} -> redundant re-packagings of folders present alongside
#
# Usage:
#   ./pull_results.sh [--dry-run] [--lite] [--with-logs] [--with-models]
#                     [--dest DIR] [--host HOST] [--user USER] [-- RSYNC_OPTS...]
#
#   --dry-run       show what would transfer, move nothing (rsync -n)
#   --lite          skip the heavy per-example data (per_example_cosine.zip,
#                   shards/, dataset.json.gz) — transfers only the aggregated
#                   results. ~47G smaller.
#   --with-logs     also pull logs/
#   --with-models   also pull models/ (72G of HF weights — usually not wanted)
#   --dest DIR      destination directory (default: ./nnets-transformer)
#   --host HOST     source host   (default: login1ng.indaco.unimi.it)
#   --user USER     source user   (default: elisabetta.rocchetti)
#   -- RSYNC_OPTS   everything after `--` is passed straight to rsync
#
# Examples:
#   ./pull_results.sh --dry-run                 # preview full transfer
#   ./pull_results.sh                           # full pull (~74G)
#   ./pull_results.sh --lite                    # aggregates only (~27G)
#   ./pull_results.sh --with-logs --dest /data/tascn
#
set -euo pipefail

# --- source defaults (the machine this script was generated on) ---------------
SRC_USER="elisabetta.rocchetti"
SRC_HOST="login.indaco.unimi.it"
SRC_PATH="/exa/projects/TasCN/nnets-transformer"

# --- destination / flags ------------------------------------------------------
DEST="./nnets-transformer"
DRY_RUN=0
LITE=0
WITH_LOGS=0
WITH_MODELS=0
EXTRA_RSYNC=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)      DRY_RUN=1; shift ;;
    --lite)         LITE=1; shift ;;
    --with-logs)    WITH_LOGS=1; shift ;;
    --with-models)  WITH_MODELS=1; shift ;;
    --dest)         DEST="$2"; shift 2 ;;
    --host)         SRC_HOST="$2"; shift 2 ;;
    --user)         SRC_USER="$2"; shift 2 ;;
    --)             shift; EXTRA_RSYNC=("$@"); break ;;
    -h|--help)      sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

command -v rsync >/dev/null || { echo "rsync not found on this machine" >&2; exit 1; }

SRC="${SRC_USER}@${SRC_HOST}:${SRC_PATH}/"
mkdir -p "$DEST"

# --- exclude rules (anchored '/' = relative to the transfer root) -------------
EXCLUDES=(
  # committed history — fetch separately with git
  "--exclude=/.git/"
  # environments & caches (regenerable)
  "--exclude=/.venv/"
  "--exclude=/.cache/"
  "--exclude=__pycache__/"
  "--exclude=*.pyc"
  # re-downloadable model weights
  "--exclude=/models/"
  # separate git repo
  "--exclude=/paper-JAIR2026/"
  # stale writer locks
  "--exclude=.writer.lock"
  # redundant top-level archive dumps in artifacts/ (folders present alongside).
  # Note: these are anchored to artifacts/ TOP level, so per_example_cosine.zip
  # and shards/*.zip deeper in the tree are NOT matched.
  "--exclude=/artifacts/*.zip"
  "--exclude=/artifacts/*.tar.gz"
  "--exclude=/artifacts/*.tgz"
  "--exclude=/artifacts/*.sha256"
)

(( WITH_LOGS )) || EXCLUDES+=( "--exclude=/logs/" )
if (( WITH_MODELS )); then
  # re-include model weights: drop the /models/ exclude (rebuild without it)
  KEEP=(); for e in "${EXCLUDES[@]}"; do [[ "$e" == "--exclude=/models/" ]] || KEEP+=( "$e" ); done
  EXCLUDES=( "${KEEP[@]}" )
fi

if (( LITE )); then
  # drop the heavy per-example granular data; keep aggregated results
  EXCLUDES+=(
    "--exclude=per_example_cosine.zip"
    "--exclude=shards/"
    "--exclude=dataset.json.gz"
  )
fi

# --- SSH connection sharing (so password + OTP are entered ONCE) --------------
# The source host needs password + one-time-password (2FA). An OTP can't be
# cached and a key won't bypass it, so the ONLY way to avoid re-authenticating
# on every resume is to keep a single authenticated SSH connection alive and
# route all rsync traffic through it. ControlMaster does exactly that:
#   - the first connection prompts for password + OTP (once),
#   - it stays alive (ControlPersist) and every later rsync/resume reuses it
#     through the shared socket with NO further prompts.
CM_PERSIST="${CM_PERSIST:-2h}"                 # keep the shared conn this long while idle
# %C = hash of (local host, remote host, port, user): keeps the socket path
# under the 104-byte Unix-socket limit (macOS $TMPDIR alone is ~50 bytes).
CM_SOCK="/tmp/pull_results-cm-%C"
SSH_CMD="ssh -o Compression=no -o ControlMaster=auto -o ControlPath=${CM_SOCK} -o ControlPersist=${CM_PERSIST}"

# Pre-open the shared master connection up front: you authenticate once here,
# interactively, then the big transfer runs unattended over the live socket.
echo "Opening shared SSH connection to ${SRC_HOST} (enter password + OTP once)..."
$SSH_CMD -fN "${SRC_USER}@${SRC_HOST}"
echo "Authenticated — connection cached for ${CM_PERSIST}; transfers reuse it with no further prompts."
echo

# --- rsync options ------------------------------------------------------------
# -a archive, -h human sizes, --info=progress2 overall progress bar,
# --partial resume interrupted files, -z compress but skip already-compressed
# payloads (zip/gz/parquet/images) so we only spend CPU on text (json/csv/yaml).
# macOS ships openrsync (2.6.9-compatible) at /usr/bin/rsync, which lacks
# --info and --skip-compress. Prefer a modern rsync 3.x (e.g. `brew install
# rsync`) if one is on PATH or given via RSYNC=..., else fall back.
RSYNC_BIN="${RSYNC:-}"
if [[ -z "${RSYNC_BIN}" ]]; then
  for c in /opt/homebrew/bin/rsync /usr/local/bin/rsync rsync; do
    command -v "$c" >/dev/null 2>&1 || continue
    # Capture first, then match: piping into `head` SIGPIPEs rsync (exit 141),
    # which `set -o pipefail` would treat as a failed check.
    ver="$("$c" --version 2>/dev/null || true)"
    if [[ "${ver%%$'\n'*}" == *"version 3"* ]]; then
      RSYNC_BIN="$c"; break
    fi
  done
fi
if [[ -n "${RSYNC_BIN}" ]]; then
  RSYNC_OPTS=(
    -a -h
    --info=progress2
    --partial
    --stats
    -z --skip-compress=zip/gz/tgz/tar/parquet/png/jpg/jpeg/pdf/webp
    -e "${SSH_CMD}"
  )
else
  RSYNC_BIN=rsync
  echo "NOTE: no rsync 3.x found (macOS openrsync in use): no overall progress bar."
  echo "      For progress + resumable transfers: brew install rsync"
  echo
  RSYNC_OPTS=(
    -a -h
    --partial
    --stats
    -z
    -e "${SSH_CMD}"
  )
fi
(( DRY_RUN )) && RSYNC_OPTS+=( -n )

echo "Source : ${SRC}"
echo "Dest   : ${DEST}"
echo "Mode   : $( ((DRY_RUN)) && echo 'DRY-RUN ' )$( ((LITE)) && echo 'lite ' )$( ((WITH_LOGS)) && echo '+logs ' )$( ((WITH_MODELS)) && echo '+models ' )"
echo

"${RSYNC_BIN}" "${RSYNC_OPTS[@]}" "${EXCLUDES[@]}" ${EXTRA_RSYNC[@]+"${EXTRA_RSYNC[@]}"} "${SRC}" "${DEST}/"

echo
echo "Done. Data landed in: ${DEST}"
if (( ! DRY_RUN )); then
  echo "Tip: re-run the same command to resume/sync incrementally — it reuses the"
  echo "     cached connection (no new OTP) as long as it's within ${CM_PERSIST} of the last transfer."
  echo "     To close the shared connection now: ssh -O exit -o ControlPath=${CM_SOCK} ${SRC_USER}@${SRC_HOST}"
fi
