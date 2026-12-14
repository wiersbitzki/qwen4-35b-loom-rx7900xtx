#!/bin/bash
# dirty.sh NAME : text-only bundle with the env given; normal chats first, then requests at the context limit
H=$(cd "$(dirname "$0")" && pwd); B=${B:-$H/../bundles/qwen4-35b-loom}; U=http://127.0.0.1:8160; cd $H
stopwait(){ $B/stop.sh >/dev/null; for i in $(seq 60); do [ $(cat /sys/class/drm/card1/device/mem_info_vram_used) -lt 300000000 ] && break; sleep 1; done; }
stopwait; echo "===== $1: $(date +%T)"; VISION=0 $B/start.sh | grep -E "^vision|exited|capped"
CTX=$(python3 -c "import json;print(json.load(open('$B/package-${QUANT:-gsq}-text/model.json'))['presets']['chat']['execution']['context_capacity'])")
cal=$(WPT=0.5 timeout 600 python3 fill.py $U 20000 1 1 | grep -o "prompt [0-9]*" | grep -o "[0-9]*"); export WPT=$(python3 -c "print(0.5*20000/$cal)")
fail=0
chk(){ h=$(timeout 150 $H/health.sh | tr '\n' ' '); echo "   -> ${h:-HEALTH BROKEN (no answer)}"; grep -q "HEALTH ok" <<<"$h" || { fail=1; stopwait; VISION=0 $B/start.sh >/dev/null; }; }
for round in 1 2; do
  echo " round $round: three normal chats (30k, 30k, 30k)"; for s in 1 2 3; do timeout 1200 python3 fill.py $U 30000 1 $RANDOM | sed 's/^/   /'; done; chk
  echo " round $round: one chat at the limit ($((CTX-3000)))"; timeout 1500 python3 fill.py $U $((CTX-3000)) 1 | sed 's/^/   /'; chk
  echo " round $round: two chats at the limit sent at once"; timeout 2400 python3 fill.py $U $((CTX-6000)) 2 | sed 's/^/   /'; chk
done
echo " switching chats (A 60k, B 60k, back to A)"; timeout 1500 python3 resume.py $U 60000 | sed 's/^/   /'; chk
[ $fail = 0 ] && echo "RESULT $1: PASS" || echo "RESULT $1: FAIL"
stopwait
