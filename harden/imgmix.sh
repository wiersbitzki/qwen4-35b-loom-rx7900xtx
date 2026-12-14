#!/bin/bash
# imgmix.sh NAME BIG... : start the bundle (env: CONTEXT etc.), then for each BIG (tokens): a BIG-token chat, an image 2 s later,
# a small chat 4 s later, all at once; HEALTH after each (restart when broken). Shows whether an image hangs during a long chat.
H=$(cd "$(dirname "$0")" && pwd); B=${B:-$H/../bundles/qwen4-35b-gsq-loom}; U=http://127.0.0.1:8160; cd $H
export WPT=${WPT:-0.4402}
stopwait(){ $B/stop.sh >/dev/null; for i in $(seq 60); do [ $(cat /sys/class/drm/card1/device/mem_info_vram_used) -lt 300000000 ] && break; sleep 1; done; }
name=$1; shift
stopwait; echo "===== $name: $(date +%T) CONTEXT=${CONTEXT:-default}"; $B/start.sh | grep -E "^vision|exited|capped"
fail=0
for big in "$@"; do
  echo " big $big + image + small"; t0=$(date +%s)
  (timeout 900 python3 fill.py $U $big 1 | sed 's/^/   big: /' & (cd ..; sleep ${IMGDELAY:-2}; timeout 900 python3 img/ask.py img/test.png "What text is shown?" 2>&1 | tail -1 | cut -c1-80 | sed 's/^/   image: /') & ([ -n "$NOSMALL" ] || (sleep ${SMALLDELAY:-4}; timeout 900 python3 fill.py $U 2000 1 | sed 's/^/   small: /')) & wait)
  h=$(timeout 150 $H/health.sh | tr '\n' ' '); echo "   -> ${h:-HEALTH BROKEN} ($(( $(date +%s)-t0 ))s)"
  grep -q "HEALTH ok" <<<"$h" || { fail=1; stopwait; $B/start.sh >/dev/null; }
done
$B/stop.sh >/dev/null
[ $fail = 0 ] && echo "RESULT $name: PASS" || echo "RESULT $name: FAIL"
