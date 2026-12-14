#!/bin/bash
# build.sh OUT [extra build.py args]; kernel choices come from the environment (E="K=V ...")
cd "${WORK:?set WORK to your work directory, see README}"; export PYTHONDONTWRITEBYTECODE=1 LOOM_KB_ROOT=$PWD/skills/loom-kb
out=$1; shift
env IQ4_Q8=1 GEMM_IQ4_NATIVE=1 GEMM_IQ4_F16LUT=1 $E ${LOOM_PY:-$HOME/loom/.tools/bin/python} skills/loom-port-llm/starter/build.py ${CFG:-cfg_xtx.json} $out --tokenizer ${TOK:-tok/tokenizer.json} --model-id qwen4-35b --devices radeon-rx7900xtx --context ${CTX:-32768} --pool ${POOL:-40960} --prefill ${PF:-1024} --rows ${ROWS:-2} --draft ${DR:-mtp} --draft-depth ${DD:-2} --memory-gib 60 "$@" > $out.log 2>&1; rc=$?; tail -${TAIL:-25} $out.log | cut -c1-500; exit $rc
