#!/bin/bash
# vtest.sh: MTP 256k with images (VISION=1, MAX_SESSIONS=1)
H=$(cd "$(dirname "$0")" && pwd); B=${B:-$H/../bundles/qwen4-35b-loom}; U=http://127.0.0.1:8160; cd $H
stopwait(){ $B/stop.sh >/dev/null; for i in $(seq 60); do [ $(cat /sys/class/drm/card1/device/mem_info_vram_used) -lt 300000000 ] && break; sleep 1; done; }
start(){ VISION=1 DRAFT_DEPTH=3 MAX_SESSIONS=1 $B/start.sh 2>&1 | grep -E "^vision|exited"; }
stopwait; echo "===== MTP 256k + Bilder: $(date +%T)"; start
CTX=262144
cal=$(WPT=0.5 timeout 600 python3 fill.py $U 20000 1 1 | grep -o "prompt [0-9]*" | grep -o "[0-9]*"); export WPT=$(python3 -c "print(0.5*20000/$cal)")
img(){ (cd ..; timeout 300 python3 img/ask.py img/$1 "$2" 2>&1 | grep -vE "^\s|Traceback|^[a-z]+\.|^requests" | head -2 | cut -c1-70 | tr '\n' ' '); echo; }
fail=0
chk(){ h=$(timeout 150 $H/health.sh | tr '\n' ' '); echo "   -> ${h:-HEALTH BROKEN (no answer, server hangs)}"; grep -q "HEALTH ok" <<<"$h" || { fail=1; echo "   !! FAIL: $(grep -o 'message="[^"]\{0,120\}' $B/loom-serve.log | head -1)"; stopwait; start >/dev/null; }; }
for round in 1 2; do
  echo " round $round, 1) normal use: image, text chat 30k, image, text chat 30k"
  echo "   image: $(img test.png 'What text is shown?')"; timeout 900 python3 fill.py $U 30000 1 $RANDOM | sed 's/^/   /'
  echo "   image: $(img tall.png 'Which colors?')"; timeout 900 python3 fill.py $U 30000 1 $RANDOM | sed 's/^/   /'; chk
  echo " round $round, 2) long chat at the limit ($((CTX-3000))), then an image right after"
  timeout 1500 python3 fill.py $U $((CTX-3000)) 1 $RANDOM | sed 's/^/   /'; echo "   image: $(img test.png 'What text is shown?')"; chk
done
echo " 3) long chat (~200k) and an image sent while it is being read"
(timeout 1500 python3 fill.py $U 200000 1 $RANDOM | sed 's/^/   long: /' & (sleep 15; echo "   image: $(img test.png 'What text is shown?')") & wait); chk
[ $fail = 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"
stopwait
