"""Unit test for iq_values.loom: dequantize NB real superblocks of each new format from the GSQ GGUF on the GPU and
compare with gguf-py's reference dequantizer (= ggml). Writes $OUT/{test.loom,*.npy} (env OUT)."""
import os
import numpy as np
import gguf
import gguf.quants as q

G = os.environ["GSQ_GGUF"]  # path to Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
NB = 4096
D = os.environ.get("OUT", "t4")
os.makedirs(D, exist_ok=True)
FMTS = {"IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ3_XXS": 98, "IQ1_M": 56, "IQ3_S": 110}
TWO = {"iq2_xs", "iq2_s", "iq1_m"}
r = gguf.GGUFReader(G)
kern, cases = [], []
for name, bb in FMTS.items():
    t = next(t for t in r.tensors if t.tensor_type.name == name)
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)[: NB * bb].copy()
    rng = np.random.default_rng(1)
    pick = np.sort(rng.choice(raw.size // bb, NB, replace=False)) if raw.size // bb > NB else np.arange(NB)
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)
    blocks = raw.reshape(-1, bb)[pick] if raw.size >= bb * NB else raw.reshape(-1, bb)
    blocks = np.ascontiguousarray(blocks)
    getattr(q, name).init_grid()
    ref = getattr(q, name).dequantize_blocks(blocks.copy()).astype(np.float32).reshape(-1)
    f = name.lower()
    np.save(f"{D}/{f}_w.npy", blocks.reshape(-1).view(np.int8))
    np.save(f"{D}/{f}_y.npy", ref)
    print(name, t.name, blocks.shape, "ref absmax", float(np.abs(ref).max()))
    kern.append(f"""kernel.def export("t_{f}") @t_{f}(%blocks: index) {{
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  kernel.launch.config workgroups(%blocks, %c1, %c1) workgroup_size(%c8, %c1, %c1) : index
}} launch(%blocks_arg: index, %w: buffer, %y: buffer) {{
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, {NB})] : index
  %bid = kernel.workgroup.id<x> : index
  %b = index.assume %bid [lt(%bid, %blocks)] : index
  %lane = kernel.workitem.id<x> : index
  %grp = index.assume %lane [range(%lane, 0, 7)] : index
  %bbytes = index.constant {bb} : offset
  %origin = index.scale %b, %bbytes : index, offset -> offset
""" + (f"""  %cq, %s0, %s1 = func.call @g_{f}_icodes(%w, %origin, %grp) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)
""" if f in TWO else f"""  %cq, %s0 = func.call @g_{f}_icodes(%w, %origin, %grp) : (buffer, offset, index) -> (vector<32xi8>, f32)
  %s1 = scalar.addf %s0, %s0 : f32
  %s1h = scalar.constant 0.5 : f32
""") + f"""  %cf = vector.sitofp %cq : vector<32xi8> to vector<32xf32>
  %sa = vector.splat %s0 : vector<16xf32>
  %sb = vector.splat {'%s1' if f in TWO else '%s0'} : vector<16xf32>
  %sv = vector.concat<0> %sa, %sb : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  %v = vector.mulf %cf, %sv : vector<32xf32>
"""+f"""  %zero = index.constant 0 : offset
  %out = buffer.view %y[%zero] : buffer -> view<[%blocks]x8x32xf32>
  %c0 = index.constant 0 : index
  vector.store %v, %out[%b, %grp, %c0] : vector<32xf32>, view<[%blocks]x8x32xf32>
  kernel.return
}}
""")
    cases.append(f"""check.case public @{f} {{
  %n = check.literal value({NB}) : index
  %w = check.file.read.npy path("{f}_w.npy") : tensor<{NB * bb}xi8>
  %e = check.file.read.npy path("{f}_y.npy") : tensor<{NB * 256}xf32>
  %y = check.generate.fill value(0.0) : tensor<{NB * 256}xf32>
  kernel.launch @t_{f}[%n](%n, %w, %y) : [index](index, tensor<{NB * bb}xi8>, tensor<{NB * 256}xf32>)
  check.expect.approximate actual(%y) expected(%e) atol(1.0e-7) rtol(1.0e-6) nan(different) : tensor<{NB * 256}xf32>, tensor<{NB * 256}xf32>
  check.return
}}
""")
lib = open(os.environ["QUANT_VALUES"]).read()  # the patched starter/quant_values.loom
open(f"{D}/test.loom", "w").write(lib + "\n" + "\n".join(kern) + "\n" + "\n".join(cases))
