"""adm.py URL [HI]: largest max_tokens the server admits for a tiny prompt (binary search, cancels after the first token)."""
import sys, requests
U = sys.argv[1] + "/v1/chat/completions"; hi = int(sys.argv[2]) if len(sys.argv) > 2 else 524288
def ok(n):
    try:
        r = requests.post(U, stream=True, timeout=120, json={"model": "qwen4-35b", "max_tokens": n, "reasoning_effort": "none",
            "stream": True, "messages": [{"role": "user", "content": "hi"}]})
        if r.status_code != 200: return False
        for l in r.iter_lines():
            if l.startswith(b"data: {"): r.close(); return b'"error"' not in l
    except Exception: return False
    return False
lo = 1000
while hi - lo > 2048:
    mid = (lo + hi) // 2
    lo, hi = (mid, hi) if ok(mid) else (lo, mid)
print(f"largest admitted max_tokens ~ {lo}")
