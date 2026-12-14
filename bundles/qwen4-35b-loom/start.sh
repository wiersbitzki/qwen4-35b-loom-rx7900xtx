#!/bin/bash
# Start loom-serve for Qwen4-35B-A3B on one RX 7900 XTX.
# QUANT=gsq: ISTA-DASLab GSQ-RCO IQ3_S (MTP + 700k). QUANT=iq4xs: unsloth UD-IQ4_XS (MTP + 256k, or 512k text-only without MTP).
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
keys="QUANT WATCHDOG WATCHDOG_STUCK VISION MMPROJ GSQ_DIR GGUF_DIR LOOM_VENV LOG_FILE PID_FILE HOST PORT CONTEXT MAX_TOKENS MAX_SESSIONS PENDING_REQUESTS SESSION_CACHE DRAFT_DEPTH MEMORY_BYTES STATE_SLAB WEIGHT_SLAB VRAM_BUSY_LIMIT WORKERS REQUEST_BODY_BYTES EXTRA_ARGS"
declare -A override
for k in $keys; do [ -n "${!k+x}" ] && override[$k]=${!k}; done
# shellcheck disable=SC1090
source "$conf"
for k in "${!override[@]}"; do printf -v "$k" '%s' "${override[$k]}"; done

: "${LOOM_VENV:=$HOME/loom/.venv}" "${HOST:=127.0.0.1}" "${PORT:=8160}" "${CONTEXT:=max}" "${QUANT:=gsq}"
: "${SESSION_CACHE:=4}" "${DRAFT_DEPTH:=3}" "${MAX_TOKENS:=4096}" "${MAX_SESSIONS:=1}" "${PENDING_REQUESTS:=64}" "${MEMORY_BYTES:=auto}"
: "${STATE_SLAB:=8mib}" "${WEIGHT_SLAB:=64mib}" "${VRAM_BUSY_LIMIT:=600000000}" "${WORKERS:=8}" "${REQUEST_BODY_BYTES:=268435456}"
: "${WATCHDOG:=1}" "${VISION:=1}" "${MMPROJ:=}" "${EXTRA_ARGS:=}" "${LOG_FILE:=./loom-serve.log}" "${PID_FILE:=./loom-serve.pid}"

serve=$LOOM_VENV/bin/loom-serve
[ -x "$serve" ] || { echo "loom-serve not found in $LOOM_VENV (see README.md, step 2: Install Loom)"; exit 1; }

case "$QUANT" in gsq|iq4xs) ;; *) echo "QUANT must be gsq or iq4xs"; exit 1 ;; esac
[[ $DRAFT_DEPTH =~ ^[0-3]$ ]] || { echo "DRAFT_DEPTH must be 0-3"; exit 1; }
case "$VISION" in 1) pkg=$here/package-$QUANT ;; 0) pkg=$here/package-$QUANT-text ;; *) echo "VISION must be 0 or 1"; exit 1 ;; esac
# Crash-tested limits per quant (Loom 0.3.0 can admit a request near the memory limit and then lose the model
# until restart; tested with MAX_SESSIONS=1). GSQ is 3.9 GB smaller, so MTP and 512k fit together.
if [ "$QUANT" = gsq ]; then CONTEXT_MAX=700000; MEM_MAX=24500000000        # kernels allow 786432; 734k measured
elif [ "$DRAFT_DEPTH" -gt 0 ]; then CONTEXT_MAX=262144; MEM_MAX=24500000000   # MTP needs ~2.5 GB more (weights + workspace)
elif [ "$VISION" = 0 ] && [[ $SESSION_CACHE =~ ^[01]$ ]]; then CONTEXT_MAX=524288; MEM_MAX=25100000000   # crash-tested
else CONTEXT_MAX=483328; MEM_MAX=25100000000; fi   # 512k with more saved chats crashed after other chats
[ "$CONTEXT" = max ] && CONTEXT=$CONTEXT_MAX
[ "$MEMORY_BYTES" = auto ] && MEMORY_BYTES=$MEM_MAX
mkdir -p "$pkg/parameter"

# Validate the model settings.
int() { [[ $2 =~ ^[0-9]+$ ]] || { echo "$1 must be a positive integer (got '$2')"; exit 1; }; }
for k in CONTEXT MAX_TOKENS MAX_SESSIONS PENDING_REQUESTS MEMORY_BYTES WORKERS REQUEST_BODY_BYTES PORT; do int $k "${!k}"; done
[ "$CONTEXT" -le "$CONTEXT_MAX" ] || { echo "CONTEXT capped at $CONTEXT_MAX (tested limit for QUANT=$QUANT, DRAFT_DEPTH=$DRAFT_DEPTH)"; CONTEXT=$CONTEXT_MAX; }
[ "$CONTEXT" -ge 4096 ] && [ $((CONTEXT % 16)) -eq 0 ] || { echo "CONTEXT must be >= 4096 and a multiple of 16"; exit 1; }
[ "$MEMORY_BYTES" -le "$MEM_MAX" ] || { echo "MEMORY_BYTES capped at $MEM_MAX (tested)"; MEMORY_BYTES=$MEM_MAX; }
[ "$MAX_SESSIONS" -le 1 ] || echo "WARNING: MAX_SESSIONS=$MAX_SESSIONS: long parallel requests can crash the model (tested safe: 1)"
[ "$VISION" = 0 ] || [ "$DRAFT_DEPTH" -gt 0 ] || echo "WARNING: VISION=1 without MTP: an image during or right after a very long request can crash the model (only tested with DRAFT_DEPTH=3)"
[ "$SESSION_CACHE" = auto ] || int SESSION_CACHE "$SESSION_CACHE"
[ "$MAX_TOKENS" -lt "$CONTEXT" ] || { echo "MAX_TOKENS must be below CONTEXT"; exit 1; }

# Weights. Part 2 (the n-gram table) always comes from unsloth's UD-IQ4_XS repo (GGUF_DIR; IQ4_NL, 11.5 GB
# instead of GSQ's 41 GB BF16 table). Part 1 is GSQ's (GSQ_DIR) or unsloth's (GGUF_DIR).
src2=Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
if [ "$QUANT" = gsq ]; then src1=Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf; name=Qwen4-35B-A3B-GSQ-RCO-IQ3_S
else src1=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf; name=Qwen4-35B-A3B-UD-IQ4_XS; fi
for part in 00001 00002; do
  f=$name-$part-of-00002.gguf
  if [ $part = 00001 ] && [ "$QUANT" = gsq ]; then d=${GSQ_DIR:-}; g=$src1
  elif [ $part = 00001 ]; then d=${GGUF_DIR:-}; g=$src1; else d=${GGUF_DIR:-}; g=$src2; fi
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
args=(--device=amdgpu --listen=$HOST:$PORT --model=$pkg/model.json --workers=$WORKERS --request_body_bytes=$REQUEST_BODY_BYTES
      --memory_bytes=$MEMORY_BYTES --pool_backing=elastic
      --state_slab_bytes=$STATE_SLAB --weight_slab_bytes=$WEIGHT_SLAB $EXTRA_ARGS)
echo "loom-serve ${args[*]}"
echo "quant $QUANT, vision $VISION, context $CONTEXT, max_tokens $MAX_TOKENS, sessions $MAX_SESSIONS, pending $PENDING_REQUESTS, saved chats $SESSION_CACHE, draft $DRAFT_DEPTH"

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
