#!/bin/bash
# run.sh NAME : start the bundle with the env given (CONTEXT, MEMORY_BYTES, DRAFT_DEPTH, MAX_SESSIONS, ...) and run the worst cases
H=$(cd "$(dirname "$0")" && pwd); B=${B:-$H/../bundles/qwen4-35b-loom}; U=http://127.0.0.1:8160; cd $H
stopwait(){ $B/stop.sh >/dev/null; for i in $(seq 60); do [ $(cat /sys/class/drm/card1/device/mem_info_vram_used) -lt 300000000 ] && break; sleep 1; done; }
stopwait; echo "===== $1: $(date +%T)"; $B/start.sh | grep -E "^vision|ready|exited|capped"
C=$(grep -o 'context [0-9]*' $B/loom-serve.log 2>/dev/null; true)
CTX=$(python3 -c "import json;print(json.load(open('$B/package-${QUANT:-gsq}$([ "${VISION:-1}" = 0 ] && echo -text)/model.json'))['presets']['chat']['execution']['context_capacity'])")
python3 adm.py $U $CTX
cal=$(WPT=0.5 timeout 1200 python3 fill.py $U 20000 1 1 | grep -o "prompt [0-9]*" | grep -o "[0-9]*"); export WPT=$(python3 -c "print(0.5*20000/$cal)"); echo "calibration: $cal tokens for 20000 asked -> WPT $WPT"
sz(){ echo $1; }
fail=0
chk(){ h=$($H/health.sh | tr '\n' ' '); echo "   -> $h"; grep -q "HEALTH ok" <<<"$h" || { fail=1; echo "   !! FAIL; log: $(grep -o 'message="[^"]\{0,160\}' $B/loom-serve.log | head -1)"; stopwait; $B/start.sh >/dev/null; }; }
echo " 1) two near-full chats sent at the same time ($((CTX-8000)) each)"; timeout 1200 python3 fill.py $U $(sz $((CTX-8000))) 2 | sed 's/^/   /'; chk
echo " 2) single at the limit ($((CTX-3000)))"; timeout 1200 python3 fill.py $U $(sz $((CTX-3000))) 1 | sed 's/^/   /'; chk
[ "${VISION:-1}" = 0 ] || { echo " 3) two images right after it"; (cd ..; timeout 1200 python3 img/ask.py img/tall.png "Which colors?" | head -2 | cut -c1-90; timeout 1200 python3 img/ask.py img/test.png "What text is shown?" | head -2 | cut -c1-90) | sed 's/^/   /'; chk; }
echo " 4) too long ($((CTX+20000)))"; timeout 1200 python3 fill.py $U $(sz $((CTX+20000))) 1 | sed 's/^/   /'; chk
echo " 5) mix at once: near-full chat + image + small chat"; (timeout 1200 python3 fill.py $U $(sz $((CTX-8000))) 1 | sed 's/^/   big: /' & ([ "${VISION:-1}" = 0 ] || (cd ..; sleep 6; timeout 1200 python3 img/ask.py img/test.png "What text is shown?" | head -1 | cut -c1-80 | sed 's/^/   image: /')) & (sleep 2; timeout 1200 python3 fill.py $U 2000 1 | sed 's/^/   small: /') & wait); chk
echo " 6) switching chats (A 60k, B 60k, back to A)"; timeout 1200 python3 resume.py $U $(sz 60000) | sed 's/^/   /'; chk
echo " 7) two near-full chats again"; timeout 1200 python3 fill.py $U $(sz $((CTX-8000))) 2 | sed 's/^/   /'; chk
[ $fail = 0 ] && echo "RESULT $1: PASS" || echo "RESULT $1: FAIL"
