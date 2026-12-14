import json
c=json.load(open('cfg.json')); c['ple_ngram']={'stream':True}
c['mtp']={'gguf':c['gguf'],'layers':[40]}
json.dump(c,open('cfg_xtx.json','w'),indent=1); print(c['gguf'],[t for t in c['tensors'] if t.startswith('blk.40')])
