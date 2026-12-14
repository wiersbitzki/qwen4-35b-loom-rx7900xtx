import base64,json,sys,time,requests
img=base64.b64encode(open(sys.argv[1],'rb').read()).decode()
q=sys.argv[2] if len(sys.argv)>2 else "Describe this image precisely: shapes, colors, positions and any text."
t=time.time()
r=requests.post('http://127.0.0.1:8160/v1/chat/completions',headers={"Content-Type":"application/json"},json={"model":"qwen4-35b","max_tokens":200,"temperature":0,"reasoning_effort":"none","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"+img}},{"type":"text","text":q}]}]},timeout=600)
d=r.json(); print(f"{time.time()-t:.1f}s HTTP {r.status_code}")
print(d['choices'][0]['message']['content'] if 'choices' in d else json.dumps(d)[:400]); print(d.get('usage'))
