"""fill.py URL TOKENS [N] [SEED]: N parallel streaming chats of ~TOKENS unique prompt tokens (max_tokens 64)."""
import os, sys, json, time, glob, random, requests, concurrent.futures as cf
url, n_tok = sys.argv[1], int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 1
seed = int(sys.argv[4]) if len(sys.argv) > 4 else random.randint(0, 10**9)
WPT = float(__import__("os").environ.get("WPT", "0.5"))   # words per token; run.sh calibrates it
src = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.environ.get('TEXT_GLOB', 'hrx-system/**/*.md'), recursive=True))[:4000])
words = src.split()   # random words from this vocabulary: uniform tokens per char, so lengths come out as asked
def one(i):
    r0 = random.Random(seed * 100 + i)
    p = f"[conversation {seed}-{i}-{r0.random()}]\n" + " ".join(r0.choices(words, k=int(n_tok * WPT))) + "\n\nSummarize the text above in one sentence."
    body = {"model": "qwen4-35b", "max_tokens": 64, "temperature": 0, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": p}]}
    t = time.time(); u = None
    try:
        r = requests.post(url + "/v1/chat/completions", json=body, stream=True, timeout=3600)
        if r.status_code != 200: return f"req{i}: HTTP {r.status_code} {r.text[:160]} ({time.time()-t:.0f}s)"
        for l in r.iter_lines():
            if l.startswith(b"data: {"):
                d = json.loads(l[6:]); u = d.get("usage") or u
                if "error" in d: return f"req{i}: stream error {str(d['error'])[:160]}"
    except Exception as e: return f"req{i}: exception {str(e)[:160]} ({time.time()-t:.0f}s)"
    return f"req{i}: ok prompt {u['prompt_tokens']} ({time.time()-t:.0f}s)" if u else f"req{i}: ended without usage ({time.time()-t:.0f}s)"
with cf.ThreadPoolExecutor(N) as ex:
    for s in ex.map(one, range(N)): print(s, flush=True)
