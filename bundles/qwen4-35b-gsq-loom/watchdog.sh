#!/bin/bash
# watchdog.sh: restarts loom-serve when its queue is stuck (Loom 0.3.0 scheduler bug: with a long chat, an image and
# another chat sent at about the same time, the image and the chat behind it can wait forever while the GPU idles).
# Stuck = requests queued, none active, the oldest queued for more than WATCHDOG_STUCK seconds (default 120).
# Started by start.sh when WATCHDOG=1 (the default); stopped by stop.sh. Log: watchdog.log next to this script.
here=$(cd "$(dirname "$0")" && pwd)
conf=${CONFIG:-$here/server.conf}
# shellcheck disable=SC1090
[ -f "$conf" ] && source "$conf"
: "${HOST:=127.0.0.1}" "${PORT:=8160}" "${WATCHDOG_STUCK:=120}" "${WATCHDOG_INTERVAL:=30}"
[ "$HOST" = 0.0.0.0 ] && HOST=127.0.0.1
url=http://$HOST:$PORT/v1/status
log=$here/watchdog.log
echo "$(date '+%F %T') watchdog started (stuck after ${WATCHDOG_STUCK}s, check every ${WATCHDOG_INTERVAL}s)" >> "$log"
while sleep "$WATCHDOG_INTERVAL"; do
  s=$(curl -s -m 10 "$url") || continue
  verdict=$(python3 -c '
import json, sys
try:
    st = json.loads(sys.argv[1])["data"][0]["loom"]["status"]
except Exception:
    print("skip"); sys.exit()
q, a, age = st.get("queued_requests", 0), st.get("active_requests", 0), st.get("oldest_queued_age_seconds", 0)
print("stuck %d %.0f" % (q, age) if q > 0 and a == 0 and age > float(sys.argv[2]) else "ok")' "$s" "$WATCHDOG_STUCK")
  case "$verdict" in
    stuck*)
      # a second look 10 s later, so a request that is just being admitted is not mistaken for a hang
      sleep 10
      s2=$(curl -s -m 10 "$url")
      v2=$(python3 -c '
import json, sys
try:
    st = json.loads(sys.argv[1])["data"][0]["loom"]["status"]
except Exception:
    print("skip"); sys.exit()
print("stuck" if st.get("queued_requests", 0) > 0 and st.get("active_requests", 0) == 0 else "ok")' "$s2")
      [ "$v2" = stuck ] || continue
      echo "$(date '+%F %T') queue stuck (${verdict#stuck }: queued, oldest age s): restarting loom-serve" >> "$log"
      if [ "${WATCHDOG_MODE:-bg}" = fg ]; then
        # systemd (FOREGROUND=1): end loom-serve; the unit's Restart=always starts it again (and this watchdog with it)
        pid=$(cat "$here/${PID_FILE:-./loom-serve.pid}" 2>/dev/null) && kill "$pid"
        exit 0
      fi
      WATCHDOG_CHILD=1 "$here/stop.sh" >> "$log" 2>&1
      WATCHDOG=0 "$here/start.sh" >> "$log" 2>&1
      echo "$(date '+%F %T') restarted" >> "$log"
      ;;
  esac
done
