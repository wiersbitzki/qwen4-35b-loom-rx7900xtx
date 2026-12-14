#!/bin/bash
# Stop the loom-serve started by start.sh (uses PID_FILE from server.conf).
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
PID_FILE=./loom-serve.pid
conf=${CONFIG:-$here/server.conf}
# shellcheck disable=SC1090
[ -f "$conf" ] && eval "$(grep -E '^PID_FILE=' "$conf")"
# the watchdog first (not when the watchdog itself restarts loom-serve)
if [ -z "${WATCHDOG_CHILD:-}" ] && [ -f ./watchdog.pid ]; then
  kill "$(cat ./watchdog.pid)" 2>/dev/null && echo "stopped watchdog"; rm -f ./watchdog.pid
fi
[ -f "$PID_FILE" ] || { echo "no $PID_FILE: nothing started by start.sh (foreground/systemd: stop it there)"; exit 0; }
pid=$(cat "$PID_FILE")
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  for i in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
  echo "stopped $pid"
else
  echo "pid $pid not running"
fi
rm -f "$PID_FILE"
