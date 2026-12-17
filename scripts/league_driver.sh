#!/usr/bin/env bash
# Supervise an open-ended experiment (e.g. the league): start it, and after a
# crash restart it with experiment.py --resume, so the trainer picks up its
# latest state. Exits when <run_dir>/league/STOP exists and the run has ended,
# when the run exits cleanly, or after 5 quick crashes in a row.
#
#   setsid nohup scripts/league_driver.sh configs/experiments/league_ba_v0.1.0.yaml RUNS_ROOT [RUN_DIR] &
#
# Stop:   touch RUN_DIR/league/STOP        (saves state, exits within ~1 game)
# Resume: rm RUN_DIR/league/STOP; setsid nohup scripts/league_driver.sh CONFIG RUNS_ROOT RUN_DIR &
#
# Automatic stops (plateau, collapse, health, NaN, repeated game errors) write
# RUN_DIR/league/STOPPED_REASON and exit 0; the driver treats that file as
# terminal and does not restart. To resume after an automatic stop:
#   rm RUN_DIR/league/STOPPED_REASON   (the trainer also clears it on start)
# and relaunch as above. The best eval checkpoint is kept at RUN_DIR/league/best.pt.
#
# Load: --workers-active games run at once while the desktop is unlocked,
# --workers-idle while it is locked (Cinnamon screensaver GetActive over D-Bus,
# then logind LockedHint; polled every --lock-poll-sec). Running games are never
# killed. Force a state with: echo locked|unlocked > RUN_DIR/league/LOCK_OVERRIDE
# (rm it to go back to auto-detection).
set -u
cd "$(dirname "$0")/.."
CONFIG=$1
RUNS_ROOT=$2
RUN_DIR=${3:-}
PY=${PY:-python}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
NAME=$($PY -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CONFIG")
mkdir -p "$RUNS_ROOT/$NAME"
DLOG="$RUNS_ROOT/$NAME/driver.log"
log() { echo "[driver $(date '+%F %T %Z')] $*" >> "$DLOG"; }
fails=0
while true; do
  if [ -n "$RUN_DIR" ] && [ -e "$RUN_DIR/league/STOP" ]; then
    log "STOP present in $RUN_DIR; not (re)starting"
    exit 0
  fi
  if [ -n "$RUN_DIR" ] && [ -e "$RUN_DIR/league/STOPPED_REASON" ]; then
    log "STOPPED_REASON present in $RUN_DIR (automatic stop); not (re)starting. Remove it to resume."
    exit 0
  fi
  start=$(date +%s)
  if [ -z "$RUN_DIR" ]; then
    log "starting new run of $CONFIG"
    nice -n 19 "$PY" scripts/experiment.py "$CONFIG" --runs-root "$RUNS_ROOT" >> "$DLOG" 2>&1 &
    pid=$!
    for _ in $(seq 1 120); do
      RUN_DIR=$(grep -o 'run dir: .*' "$DLOG" | tail -1 | cut -d' ' -f3-)
      [ -n "$RUN_DIR" ] && break
      sleep 1
    done
    log "run dir $RUN_DIR (pid $pid)"
  else
    log "resuming $RUN_DIR"
    nice -n 19 "$PY" scripts/experiment.py "$CONFIG" --runs-root "$RUNS_ROOT" --resume "$RUN_DIR" >> "$DLOG" 2>&1 &
    pid=$!
  fi
  echo "$pid" > "$RUNS_ROOT/$NAME/driver_child.pid"
  wait "$pid"
  rc=$?
  log "experiment exited rc=$rc after $(( $(date +%s) - start ))s"
  if [ -n "$RUN_DIR" ] && [ -e "$RUN_DIR/league/STOP" ]; then log "stopped by STOP file"; exit 0; fi
  if [ -n "$RUN_DIR" ] && [ -e "$RUN_DIR/league/STOPPED_REASON" ]; then
    log "automatic stop: $(tr -d '\n' < "$RUN_DIR/league/STOPPED_REASON" | cut -c1-300)"; exit 0
  fi
  if [ "$rc" -eq 0 ]; then log "clean exit"; exit 0; fi
  if [ $(( $(date +%s) - start )) -gt 600 ]; then fails=0; fi
  fails=$((fails + 1))
  if [ "$fails" -ge 5 ]; then log "5 quick failures in a row; giving up"; exit 1; fi
  sleep 60
done
