#!/bin/bash
# Start loom-serve for Qwen4-35B-A3B GSQ-RCO IQ3_S (512k context, MTP) on one RX 7900 XTX.
#
#   ./start.sh                    background; logs to LOG_FILE, PID to PID_FILE
#   FOREGROUND=1 ./start.sh       foreground (systemd, debugging)
#   CONFIG=/path/other.conf ./start.sh
#
# All settings live in server.conf; any of them can be overridden from the environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

# Config: environment overrides beat the file.
conf=${CONFIG:-$here/server.conf}
[ -f "$conf" ] || { echo "config $conf not found"; exit 1; }
keys="WATCHDOG WATCHDOG_STUCK VISION MMPROJ GSQ_DIR GGUF_DIR LOOM_VENV LOG_FILE PID_FILE HOST PORT CONTEXT MAX_TOKENS MAX_SESSIONS PENDING_REQUESTS SESSION_CACHE DRAFT_DEPTH MEMORY_BYTES STATE_SLAB WEIGHT_SLAB VRAM_BUSY_LIMIT WORKERS EXTRA_ARGS"
declare -A override
for k in $keys; do [ -n "${!k+x}" ] && override[$k]=${!k}; done
# shellcheck disable=SC1090
source "$conf"
for k in "${!override[@]}"; do printf -v "$k" '%s' "${override[$k]}"; done

: "${LOOM_VENV:=$HOME/loom/.venv}" "${HOST:=127.0.0.1}" "${PORT:=8160}" "${CONTEXT:=524288}"
: "${SESSION_CACHE:=4}" "${DRAFT_DEPTH:=3}" "${MAX_TOKENS:=4096}" "${MAX_SESSIONS:=1}" "${PENDING_REQUESTS:=64}" "${MEMORY_BYTES:=24500000000}"
: "${STATE_SLAB:=8mib}" "${WEIGHT_SLAB:=64mib}" "${VRAM_BUSY_LIMIT:=600000000}" "${WORKERS:=8}"
: "${WATCHDOG:=1}" "${VISION:=1}" "${MMPROJ:=}" "${EXTRA_ARGS:=}" "${LOG_FILE:=./loom-serve.log}" "${PID_FILE:=./loom-serve.pid}"

serve=$LOOM_VENV/bin/loom-serve
[ -x "$serve" ] || { echo "loom-serve not found in $LOOM_VENV (README.md step 2)"; exit 1; }

case "$VISION" in 1) pkg=$here/package ;; 0) pkg=$here/package-text ;; *) echo "VISION must be 0 or 1"; exit 1 ;; esac
mkdir -p "$pkg/parameter"

# Validate the model settings.
int() { [[ $2 =~ ^[0-9]+$ ]] || { echo "$1 must be a positive integer (got '$2')"; exit 1; }; }
for k in CONTEXT MAX_TOKENS MAX_SESSIONS PENDING_REQUESTS MEMORY_BYTES WORKERS PORT; do int $k "${!k}"; done
[ "$CONTEXT" -le 524288 ] || { echo "CONTEXT max is 524288 (the kernels are built for it)"; exit 1; }
[ "$CONTEXT" -ge 4096 ] && [ $((CONTEXT % 16)) -eq 0 ] || { echo "CONTEXT must be >= 4096 and a multiple of 16"; exit 1; }
[[ $DRAFT_DEPTH =~ ^[0-3]$ ]] || { echo "DRAFT_DEPTH must be 0-3"; exit 1; }
# Crash-tested limits (Loom 0.3.0 can admit a request near the memory limit and then lose the model
# until restart). Tested with MAX_SESSIONS=1, text only: normal chats, then requests at the limit, twice.
# GSQ IQ3_S is 3 GB smaller than UD-IQ4_XS: MTP and 512k context fit together.
[ "$MEMORY_BYTES" -le 24500000000 ] || { echo "MEMORY_BYTES capped at 24500000000 (tested)"; MEMORY_BYTES=24500000000; }
[ "$MAX_SESSIONS" -le 1 ] || echo "WARNING: MAX_SESSIONS=$MAX_SESSIONS: long parallel requests can crash the model (tested safe: 1)"
[ "$VISION" = 0 ] || [ "$DRAFT_DEPTH" -gt 0 ] || echo "WARNING: VISION=1 without MTP: an image during or right after a very long request can crash the model (only tested with DRAFT_DEPTH=3)"
[ "$SESSION_CACHE" = auto ] || int SESSION_CACHE "$SESSION_CACHE"
[ "$MAX_TOKENS" -lt "$CONTEXT" ] || { echo "MAX_TOKENS must be below CONTEXT"; exit 1; }

# Weights: part 1 from ISTA-DASLab's GSQ-RCO IQ3_S (GSQ_DIR); part 2 (the n-gram table) is unsloth's
# IQ4_NL part 2 (GGUF_DIR, 11.5 GB instead of GSQ's 41 GB BF16 table), linked under the GSQ name.
src1=Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf; src2=Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
for part in 00001 00002; do
  f=Qwen4-35B-A3B-GSQ-RCO-IQ3_S-$part-of-00002.gguf
  if [ $part = 00001 ]; then d=${GSQ_DIR:-}; g=$src1; else d=${GGUF_DIR:-}; g=$src2; fi
  if [ -n "$d" ]; then
    [ -f "$d/$g" ] || { echo "missing $d/$g (set GSQ_DIR / GGUF_DIR in $conf)"; exit 1; }
    ln -sfn "$(cd "$d" && pwd)/$g" "$pkg/parameter/$f"
  fi
  [ -e "$pkg/parameter/$f" ] || { echo "weights not found: set GSQ_DIR and GGUF_DIR in $conf"; exit 1; }
done

# Vision projector: link it into the vision package.
if [ "$VISION" = 1 ]; then
  if [ -n "$MMPROJ" ]; then
    [ -f "$MMPROJ" ] || { echo "missing projector $MMPROJ (set MMPROJ, or VISION=0 for text only)"; exit 1; }
    ln -sfn "$(cd "$(dirname "$MMPROJ")" && pwd)/$(basename "$MMPROJ")" "$pkg/parameter/mmproj-BF16.gguf"
  fi
  [ -e "$pkg/parameter/mmproj-BF16.gguf" ] || { echo "projector not found: set MMPROJ in $conf (or VISION=0)"; exit 1; }
fi

# Write the request settings into the card's preset.
"$LOOM_VENV/bin/python" - "$pkg/model.json" "$CONTEXT" "$MAX_TOKENS" "$MAX_SESSIONS" "$PENDING_REQUESTS" "$SESSION_CACHE" "$DRAFT_DEPTH" <<'PY'
import json, sys
p, sc = sys.argv[1], sys.argv[6]
ctx, mt, ms, pr = map(int, sys.argv[2:6])
d = json.load(open(p))
e = d["presets"]["chat"]["execution"]
e.update(rows=1, draft_depth=int(sys.argv[7]), context_capacity=ctx, max_tokens=mt, max_sessions=ms, pending_requests=pr)
e.pop("prefix_cache_capacity", None)
if sc == "auto": e.pop("session_cache_capacity", None)
else: e["session_cache_capacity"] = int(sc)
json.dump(d, open(p, "w"), indent=1)
PY

# The model needs nearly the whole GPU: refuse if other programs hold VRAM (e.g. llama-server).
used=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1 || true)
if [ -n "$used" ] && [ "$used" -gt "$VRAM_BUSY_LIMIT" ]; then
  echo "GPU already has $((used/1000000)) MB VRAM in use; stop other GPU programs first (or raise VRAM_BUSY_LIMIT)."
  exit 1
fi
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PID_FILE")); ./stop.sh first"; exit 1
fi

# shellcheck disable=SC2206
args=(--device=amdgpu --listen=$HOST:$PORT --model=$pkg/model.json --workers=$WORKERS
      --memory_bytes=$MEMORY_BYTES --pool_backing=elastic
      --state_slab_bytes=$STATE_SLAB --weight_slab_bytes=$WEIGHT_SLAB $EXTRA_ARGS)
echo "loom-serve ${args[*]}"
echo "vision $VISION, context $CONTEXT, max_tokens $MAX_TOKENS, sessions $MAX_SESSIONS, pending $PENDING_REQUESTS, saved chats $SESSION_CACHE, draft $DRAFT_DEPTH"

# Watchdog (WATCHDOG=1): restarts loom-serve when its queue is stuck (watchdog.sh; log watchdog.log).
watchdog(){
  [ "$WATCHDOG" = 1 ] || return 0
  [ -f ./watchdog.pid ] && kill -0 "$(cat ./watchdog.pid)" 2>/dev/null && return 0
  WATCHDOG_MODE=$1 nohup "$here/watchdog.sh" > /dev/null 2>&1 &
  echo $! > ./watchdog.pid
}

if [ -n "${FOREGROUND:-}" ]; then echo $$ > "$PID_FILE"; watchdog fg; exec "$serve" "${args[@]}"; fi
watchdog bg

nohup "$serve" "${args[@]}" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "started pid $(cat "$PID_FILE"); log $LOG_FILE; waiting for ready..."
for i in $(seq 600); do
  grep -q '"event":"ready"' "$LOG_FILE" 2>/dev/null && { echo "ready: http://$HOST:$PORT/v1/chat/completions (model qwen4-35b)"; exit 0; }
  kill -0 "$(cat "$PID_FILE")" 2>/dev/null || { echo "loom-serve exited:"; tail -5 "$LOG_FILE"; rm -f "$PID_FILE"; exit 1; }
  sleep 1
done
echo "not ready after 10 min; see $LOG_FILE"; exit 1
