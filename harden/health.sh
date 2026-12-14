#!/bin/bash
# health.sh [URL]: one tiny request; prints HEALTH ok/BROKEN, model phase, VRAM
U=${1:-http://127.0.0.1:8160}
r=$(curl -s -m 120 $U/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4-35b","max_tokens":8,"temperature":0,"reasoning_effort":"none","messages":[{"role":"user","content":"Say OK."}]}')
if grep -q '"choices"' <<<"$r"; then echo "HEALTH ok"; else echo "HEALTH BROKEN: ${r:0:200}"; fi
curl -s -m 10 $U/v1/status | grep -o '"primary":{"phase":"[a-z_]*"' | head -1
echo "VRAM $(( $(cat /sys/class/drm/card1/device/mem_info_vram_used)/1000000 )) MB"
