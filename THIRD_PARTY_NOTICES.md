# Third-party notices

This repository's own code is MIT-licensed (`LICENSE`). It contains or is derived from the following
third-party material:

| What | Where | Source | License |
|---|---|---|---|
| loom-port-llm starter kit (the patch modifies it; the generated `.loom` programs come from it) | `kit/loom-port-llm-starter.patch`, `bundles/*/package-*/program/` | [loom-fun/loom-skills](https://github.com/loom-fun/loom-skills), Copyright (c) 2026 Loom Fun contributors | MIT, see `LICENSE.loom-skills` |
| IQ quantization grid tables (IQ1/IQ2/IQ3 lookup values), read from gguf-py by `kit/gen_iq.py` and embedded in the generated programs | `bundles/*/package-gsq*/program/llm.loom`, generated `quant_values.loom` | [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), Copyright (c) 2023-2026 The ggml authors | MIT |
| Tokenizer (`tokenizer.json`, with `<think>`/`<tool_call>` marked non-special) | `bundles/*/package-*/tokenizer.json` | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Qwen Team, Copyright 2026 Alibaba Cloud, via the GGUF files | Apache-2.0. Modified: four tokens marked non-special. Origin, changes and full license: `bundles/qwen4-35b-loom/TOKENIZER_LICENSE.md` |

Not included and not redistributed here: the model weights (ISTA-DASLab GSQ-RCO and unsloth GGUFs, Apache-2.0 per their
metadata; see their model pages), the hrx-loom SDK (installed from PyPI under its own license) and the HumanEval data set
(downloaded by the user).
