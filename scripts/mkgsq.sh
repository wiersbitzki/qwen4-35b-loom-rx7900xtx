#!/bin/bash
# mkgsq.sh OUT [CFG]: GSQ IQ3_S package with the optimized IQ paths (int8 decode, dedup down, native IQ3_S GEMM), MTP depth 3, 768k kernels (served at 700k)
cd "${WORK:?set WORK to your work directory, see README}"
X="IQLOW_Q8=1 GEMM_IQ3S_NATIVE=1 MOE_DD=gu:q4_k,dn:q6_k,dn:q4_k,dn:iq3_s,dn:iq3_xxs,dn:iq2_s MOE_DD_HALF=q6_k,iq3_s,iq3_xxs,iq2_s KERNEL_CONTEXT=786432" CTX=786432 POOL=790528 CFG=${2:-cfg_gsq_nl.json} D=3 ./mk.sh $1 && cp tok/tokenizer.json $1/tokenizer.json
