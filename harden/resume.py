"""resume.py URL TOKENS: chat A (~TOKENS), chat B (~TOKENS), then a follow-up in chat A. Reports time to first token."""
import os, sys, json, time, glob, random, requests
url, n = sys.argv[1], int(sys.argv[2]); CPT = 3.3
src = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.environ.get('TEXT_GLOB', 'hrx-system/**/*.md'), recursive=True))[:4000])
while len(src) < 4_000_000: src += src
s = random.randint(0, 10**9)
def doc(k): off = (s + k * 977_000) % (len(src) - int(n * CPT)); return f"[doc {s}-{k}]\n" + src[off: off + int(n * CPT)]
def ask(msgs):
    t = time.time(); first = None; out = ""; u = None
    r = requests.post(url + "/v1/chat/completions", stream=True, timeout=3600, json={"model": "qwen4-35b", "max_tokens": 40,
        "temperature": 0, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}, "messages": msgs})
    if r.status_code != 200: return f"HTTP {r.status_code} {r.text[:150]}", "", None
    for l in r.iter_lines():
        if not l.startswith(b"data: {"): continue
        d = json.loads(l[6:]); u = d.get("usage") or u
        for ch in d.get("choices", []):
            c = ch["delta"].get("content") or ""
            if c and first is None: first = time.time()
            out += c
    return f"prompt {u and u['prompt_tokens']}, time to first token {first - t:.1f}s" if first else "no output", out, u
A = [{"role": "user", "content": doc(1) + "\n\nIn one sentence: what is this text about?"}]
B = [{"role": "user", "content": doc(2) + "\n\nIn one sentence: what is this text about?"}]
m, a1, _ = ask(A); print("chat A, first question:   ", m)
m, _, _ = ask(B);  print("chat B, first question:   ", m)
A += [{"role": "assistant", "content": a1}, {"role": "user", "content": "Now name one technical term from the text."}]
m, _, u = ask(A);  print("chat A, follow-up:        ", m, "| cached:", (u or {}).get("prompt_tokens_details"))
