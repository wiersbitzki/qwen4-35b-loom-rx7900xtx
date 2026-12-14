"""humaneval.py URL LABEL think|nothink [STEP]: HumanEval pass@1 (greedy). Every STEP-th problem (default 1 = all 164).
Generated code runs in a throwaway directory, isolated Python (-I), no environment, 20 s and 2 GB limits."""
import json, gzip, re, sys, time, os, tempfile, subprocess, resource, urllib.request
url, label, mode = sys.argv[1], sys.argv[2], sys.argv[3]; step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
HERE = os.path.dirname(os.path.abspath(__file__))
probs = [json.loads(l) for l in gzip.open(os.path.join(HERE, 'HumanEval.jsonl.gz'), 'rt')][::step]
def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (20, 20)); os.setsid()
ok = 0; out = open(os.path.join(HERE, f'{label}.jsonl'), 'w'); t0 = time.time(); toks = 0
for p in probs:
    msg = "Complete the following Python function. Reply with the complete function (including imports it needs) in one ```python code block.\n\n```python\n" + p['prompt'] + "```"
    body = {"model": "qwen4-35b", "messages": [{"role": "user", "content": msg}], "temperature": 0, "max_tokens": int(os.environ.get("MAXT", 12288)) if mode == "think" else 2048}
    if mode != "think": body.update(reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    txt = r['choices'][0]['message'].get('content') or ''; toks += r.get('usage', {}).get('completion_tokens', 0)
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", txt, re.S); code = max(blocks, key=len) if blocks else txt
    if f"def {p['entry_point']}" not in code: code = p['prompt'] + code
    header = "\n".join(l for l in p['prompt'].splitlines() if l.startswith(("import ", "from ")))
    prog = header + "\n" + code + "\n\n" + p['test'] + f"\ncheck({p['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.py", "w").write(prog)
        try: res = subprocess.run([sys.executable, "-I", "t.py"], cwd=d, env={}, capture_output=True, timeout=30, preexec_fn=limits); good = res.returncode == 0
        except subprocess.TimeoutExpired: good = False
    ok += good; out.write(json.dumps({"task": p['task_id'], "ok": good, "text": txt}) + "\n"); out.flush()
print(f"{label}: HumanEval {mode} {ok}/{len(probs)} = {100*ok/len(probs):.1f}%  ({time.time()-t0:.0f}s, {toks} output tokens)")
