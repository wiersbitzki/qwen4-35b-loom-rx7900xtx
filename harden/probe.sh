#!/bin/bash
# probe.sh NAME SIZES... : start $B (text), then one request per size; health, VRAM and pool peak after each
H=$(cd "$(dirname "$0")" && pwd); U=http://127.0.0.1:8160; cd $H
stopwait(){ $B/stop.sh >/dev/null; for i in $(seq 60); do [ $(cat /sys/class/drm/card1/device/mem_info_vram_used) -lt 300000000 ] && break; sleep 1; done; }
name=$1; shift; stopwait; echo "===== $name: $(date +%T)"; $B/start.sh | grep -E "^vision|exited|capped|max"
cal=$(WPT=0.5 timeout 600 python3 fill.py $U 20000 1 1 | grep -o "prompt [0-9]*" | grep -o "[0-9]*"); export WPT=$(python3 -c "print(0.5*20000/$cal)")
peak(){ curl -s -m 10 $U/v1/status | python3 -c 'import json,sys; m=json.load(sys.stdin)["server"]["resources"]["pools"][0]["memory"]; r=m["retained"]; print("pool committed %.2f peak %.2f GB, workspace %.2f" % (r["committed_bytes"]/1e9, r["peak_bytes"]/1e9, m.get("workspace",{}).get("committed_bytes",0)/1e9))' 2>/dev/null; }
for n in "$@"; do
  echo " request $n"; timeout 2400 python3 fill.py $U $n 1 | sed 's/^/   /'
  echo "   $(timeout 150 $H/health.sh | tr '\n' ' ') | $(peak)"
done
stopwait; echo "done $(date +%T)"
