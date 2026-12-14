# Notice: modified tokenizer files

The files `package-gsq/tokenizer.json`, `package-gsq-text/tokenizer.json`, `package-iq4xs/tokenizer.json` and
`package-iq4xs-text/tokenizer.json` are derived from the tokenizer of **Qwen4-35B-A3B** (Qwen team, Alibaba Cloud),
licensed under the Apache License, Version 2.0 (`LICENSE-APACHE-2.0` in the repository root;
https://www.apache.org/licenses/LICENSE-2.0). They were exported from the tokenizer data in the model's GGUF files
by the loom-port-llm starter kit.

**Changes** (made by Matti Wiersbitzki, 2026): in `added_tokens`, the `"special"` flag of four tokens was changed
from `true` to `false`, so that the server sees them as text and can parse reasoning and tool calls:

| id | token |
|---|---|
| 248058 | `<tool_call>` |
| 248059 | `</tool_call>` |
| 248068 | `<think>` |
| 248069 | `</think>` |

Nothing else was changed (vocabulary, merges, normalizer and all other tokens are as exported).
These modified files are distributed under the Apache License, Version 2.0, like the original.
