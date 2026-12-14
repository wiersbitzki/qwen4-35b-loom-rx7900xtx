# Qwen4-35B-A3B GSQ-RCO IQ3_S on loom-serve: MTP + 512k context (crash-tested), RX 7900 XTX

OpenAI-compatible chat server for one 24 GB RX 7900 XTX (gfx1100), with optional image input. The model
weights are ISTA-DASLab's GSQ-RCO IQ3_S quant (16.6 GB, about 3.5 bits per weight). Thanks to the smaller weights, MTP speculative
decoding and the full 512k context fit together, with image input on top. A 4-bit KV cache (~8 KB per
token) and 8-bit sparse-attention keys make that possible.

Defaults: image input, MTP depth 3, 524,288-token context, one request at a time. All crash-tested.

## Results (RX 7900 XTX, hrx-loom 0.3.0)

Speed (Loom, MTP 3, interleaved A/B runs; single runs vary by about ±15 %):

| | GSQ IQ3_S (this bundle) | unsloth UD-IQ4_XS bundle |
|---|---|---|
| Decode, two prompts | 230 / 290 tok/s | 213 / 263 tok/s |
| Prefill, two prompts | 4,160 / 4,500 tok/s | 4,450 / 4,820 tok/s |
| ~234k-token prompt | prefill 1,982 tok/s, decode 163 tok/s, recall 6/6 | (256k max with MTP) |
| ~502k-token prompt | prefill 2,537 tok/s, decode 116 tok/s, recall 6/6 | not possible with MTP |
| Max context with MTP | **512k** | 256k |

Quality:

| | GSQ IQ3_S | unsloth UD-IQ4_XS |
|---|---|---|
| HumanEval (no thinking), llama.cpp | 152/164 (92.7 %) | 150/164 (91.5 %) |
| HumanEval (no thinking), this Loom bundle | 154/164 (93.9 %) | |
| HumanEval (thinking, every 4th task), llama.cpp / Loom | 39/41 / 39/41 | 38/41 / – |
| GSM8K (100 tasks), llama.cpp | 97/100 | 99/100 |
| Perplexity, English prose (llama.cpp) | 2.94 ± 0.02 | 2.54 ± 0.02 |
| Perplexity, Python / C code (llama.cpp) | 2.214 / 1.647 | 2.206 / 1.645 |

GSQ is as good as the 4-bit quant on code and slightly worse on general prose. Golden-reference check of the Loom
port against llama.cpp with the same GGUF: 3 of the prompts differ (moon landing, haiku, Fahrenheit), all at
near-ties. The unsloth bundle had 4 such prompts.

## Contents

```
start.sh      start the server (reads server.conf)
stop.sh       stop it
watchdog.sh   restarts loom-serve if its queue hangs (started by start.sh, see "Limits and notes")
server.conf   all settings
package/      the Loom model package with image input (VISION=1, the default); start.sh links the weights in
package-text/ the same model without image input (VISION=0)
qwen4-loom.service   example systemd unit
```

## 1. System requirements

- Linux x86-64 with glibc 2.39 or newer (tested: Ubuntu 26.04, kernel 7.0).
- AMD RX 7900 XTX (gfx1100) with the in-kernel `amdgpu` driver. No ROCm install is needed:
  Loom brings its own GPU runtime.
- Your user can open the GPU: `/dev/kfd` and `/dev/dri/renderD*` are group `render`, so:
  `sudo usermod -aG render,video $USER`, then log out and back in.
- Python 3.12 or newer with `venv` (`sudo apt install python3-venv`).
- About 28 GB of disk for the weights and 16 GB or more of RAM.
- Nothing else may use the GPU while it runs: the model takes about 24.7 of the card's 25.75 GB.

## 2. Install Loom (hrx-loom 0.3.0)

```bash
python3 -m venv ~/loom/.venv
~/loom/.venv/bin/pip install --upgrade pip
~/loom/.venv/bin/pip install hrx-loom==0.3.0
~/loom/.venv/bin/loom-serve --help | head -3     # check
```

Use exactly 0.3.0: the package was built and tested against it.
Wheel sha256: `6252bb0df262351175bdb2c4aaca22ffa63d80d791659aa4d2fa5c92a0af426f`.
If the venv lives somewhere else, set `LOOM_VENV` in `server.conf`.

## 3. Weights

The package takes the model (including the MTP head) from the GSQ repo and only the n-gram table from unsloth's repo
(GSQ's own part 2 is a 41 GB table in BF16, which doesn't fit; unsloth's is the same table in IQ4_NL):

| File | Directory setting | Bytes |
|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (ISTA-DASLab) | `GSQ_DIR` | 16,613,949,728 |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (unsloth) | `GGUF_DIR` | 11,520,258,240 |
| `mmproj-BF16.gguf` (unsloth, only for VISION=1) | `MMPROJ` (file) | 902,822,144 |

`start.sh` symlinks them into the package under the names the package expects. GSQ's part 2 is not needed.

## 4. Configure

Edit `server.conf`. Every setting is commented there. The common ones:

| Setting | Default | Meaning |
|---|---|---|
| `GSQ_DIR` / `GGUF_DIR` / `MMPROJ` | see server.conf | weights (see 3.) |
| `LOOM_VENV` | ~/loom/.venv | venv with hrx-loom |
| `VISION` | 1 | image input on/off (both crash-tested at 512k with MTP) |
| `HOST` / `PORT` | 127.0.0.1 / 8160 | listen address (`0.0.0.0` = LAN, no authentication) |
| `CONTEXT` | 524288 | context window, multiple of 16, max 524288 |
| `MAX_TOKENS` | 4096 | default output limit when a request sets none |
| `MAX_SESSIONS` / `PENDING_REQUESTS` | 1 / 64 | requests running at once (others queue) / queue length; >1 is not crash-safe |
| `MEMORY_BYTES` | 24500000000 | GPU memory budget; tested value, capped there |
| `SESSION_CACHE` | 4 | idle chats that keep their processed context (`auto` = Loom default) |
| `DRAFT_DEPTH` | 3 | MTP speculative decoding (1–3); 0 = off |
| `WATCHDOG` / `WATCHDOG_STUCK` | 1 / 120 | restart loom-serve when the queue hangs for this many seconds |
| `WORKERS` | 8 | CPU worker threads |
| `EXTRA_ARGS` | empty | any other `loom-serve` flags, passed through |

Any setting can also be set for one run from the environment, e.g. `PORT=9000 VISION=0 ./start.sh`,
or from another file: `CONFIG=/etc/qwen4.conf ./start.sh`.
`CONTEXT`, `MAX_TOKENS`, `MAX_SESSIONS` and `PENDING_REQUESTS` are written into `package/model.json`
at every start. Don't edit them there.

## 5. Start, test, stop

```bash
./start.sh            # background; log in loom-serve.log; prints "ready: ..." when up
curl -s http://127.0.0.1:8160/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b","max_tokens":100,"messages":[{"role":"user","content":"Hello!"}]}'
./stop.sh
```

- The first request after a start loads the weights. Expect 10–60 s. Later requests are fast.
- On a new machine the first start also compiles the GPU kernels, which can take a few minutes.
- Model name in requests: `qwen4-35b`. Endpoint: `/v1/chat/completions`, streaming supported.
- Thinking is on by default. The reasoning arrives in `reasoning_content`.
  Send `"reasoning_effort":"none"` to turn it off for a request.
- Images (only with `VISION=1`): OpenAI format, one or more per message (tested with 2; `image_url` with a `data:` URL; PNG/JPEG).
  From the shell:
  ```bash
  { printf '{"model":"qwen4-35b","max_tokens":300,"reasoning_effort":"none","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'
    base64 -w0 photo.jpg
    printf '"}},{"type":"text","text":"What is in this picture?"}]}]}'
  } | curl -s http://127.0.0.1:8160/v1/chat/completions -H 'Content-Type: application/json' -d @-
  ```
  For a PNG write `data:image/png` (the type must match the file). Chat front ends that speak the OpenAI API (e.g. Open WebUI) send pasted pictures this way.
- `start.sh` refuses to start if another program already uses the GPU (e.g. `llama-server`).
  Stop that first: both models can't fit at once.

## 6. Run as a service (optional)

Edit the paths and user in `qwen4-loom.service`, then:

```bash
sudo cp qwen4-loom.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qwen4-loom
journalctl -u qwen4-loom -f
```

## 6. Run as a service (optional)

Edit the paths and user in `qwen4-loom.service`, then:

```bash
sudo cp qwen4-loom.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qwen4-loom
journalctl -u qwen4-loom -f
```

Under systemd the watchdog runs in the foreground mode: on a hang it ends loom-serve and systemd
(`Restart=always`) starts it again.

## Limits and notes

- **Crash tests (Loom 0.3.0, `MAX_SESSIONS=1`, 512k, MTP 3), all passed:**

  | Test | Vision build | Text build |
  |---|---|---|
  | two ~508k–517k requests back to back | passed | passed |
  | 518k–520k request after other chats | passed | passed |
  | two images right after a 512k request | passed (VRAM 23.8 → 24.7 GB) | – |
  | request longer than the context | HTTP 400, server stays up | HTTP 400 |
  | 505k chat + small chat + image at once | passed (the others wait, then answer) | – |
  | switching between two 40k–70k chats | passed | passed |
  | 3 × 30k chats, then 2 × 510k | passed (VRAM max 25.15 GB) | passed |

- **Known Loom 0.3.0 bug: the queue can hang.** While a long request runs, if an image request is queued
  *before* a text request, both wait forever (status: 0 active, 2 queued, GPU idle). It does not depend on
  context size or memory: it also happens at 256k and with the unsloth bundle. Image alone, or text first
  and then the image, works. The **watchdog** (`WATCHDOG=1`, default) detects this (requests waiting over
  120 s with nothing running) and restarts loom-serve. The waiting requests then fail and must be resent;
  saved chats are lost, so the next message re-reads its history. In the test, the restart happened about
  25 s after the long request finished. Log: `watchdog.log`.
- **Context limits don't avoid it.** It's the order of requests, not their size, that triggers it. A lower
  context limit in the client (e.g. Open WebUI auto-compact) changes nothing about the bug; the full 512k
  can be used with or without images.
- **Memory:** at 512k the vision build uses 23.8 GB before the first image and 24.7 GB after (projector about
  0.9 GB, of the card's 25.75 GB). The text build doesn't get more context; the 0.9 GB only go to saved chats.
  Saved chats (`SESSION_CACHE`) and the prefix cache are evicted when a long request needs the memory;
  that only costs a re-read of the history, never lost content.
- **Images in long chats:** same Loom bug as in the unsloth bundle: an image added to a conversation that is
  resumed from a saved snapshot re-reads the whole conversation (about 3–4 minutes at 500k). Send images in a
  separate short chat if that matters.
- **Video is not supported** by Loom 0.3.0 (images only).
- **Kit changes:** the package needed changes to the loom-port-llm kit: IQ-format integer dot kernels
  (IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S), a native IQ3_S prefill decoder, and a tokenizer fix that keeps
  `<think>` and `<tool_call>` as text tokens (otherwise `reasoning_content` and `tool_calls` stay empty).
  The `package/tokenizer.json` here already contains that fix.
