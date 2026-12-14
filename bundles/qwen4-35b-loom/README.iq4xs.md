# Qwen4-35B-A3B (UD-IQ4_XS) on loom-serve, MTP + 256k context (crash-tested), RX 7900 XTX

> **Note:** this is the README of the former stand-alone unsloth bundle, kept for its test results and notes.
> In this combined bundle set `QUANT=iq4xs` in `server.conf`; its packages are `package-iq4xs/` and
> `package-iq4xs-text/`, and `CONTEXT=max` / `MEMORY_BYTES=auto` pick the limits below. Install, start and
> settings: `README.md`. Newer result: without MTP, 512k (524288) passed the crash suite text-only (`VISION=0`)
> with `SESSION_CACHE` 0 or 1; `CONTEXT=max` uses it then. The 472k/483328 limits below apply to other settings.


OpenAI-compatible chat server for one 24 GB RX 7900 XTX (gfx1100), with optional image input. It uses a 4-bit KV
cache and 8-bit sparse-attention keys, so a ~500k-token context fits next to the weights. The defaults are the
crash-tested setup: image input, MTP speculative decoding with 256k context (192–268 tok/s), one request at a
time (see "Limits and notes"). `DRAFT_DEPTH=0` trades MTP for 472k context (69–161 tok/s).

Measured on the RX 7900 XTX (Loom vs llama.cpp ROCm b13034 at 512k context):

| | Loom | llama.cpp |
|---|---|---|
| Decode, short / 2k / 32k context | 166 / 151 / 139 tok/s | 57 / 56 / 52 |
| Prefill 1k / 8k / 32k | 4,576 / 4,685 / 4,348 tok/s | 941 / 1,373 / 1,033 |
| 518k-token prompt | prefill 2,707 tok/s, decode 69 tok/s, needle recall 6/6 | not measured |

## Contents

```
start.sh      start the server (reads server.conf)
stop.sh       stop it
watchdog.sh   restarts loom-serve if its queue hangs (see "Limits and notes")
server.conf   all settings
package/      the Loom model package with image input (VISION=1, the default) (programs, tokenizer, card); start.sh links the weights in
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
- About 32 GB of disk for the weights and 16 GB or more of RAM.
- Nothing else may use the GPU while it runs: the model takes about 25 of the card's 25.75 GB.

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

You need both parts of the GGUF in one directory (31.9 GB):

| File | Bytes |
|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 |

For images (VISION=1) you also need the vision projector `mmproj-BF16.gguf` (902,822,144 bytes, from the same unsloth repo).

Copy them from the old machine (`/srv/models/qwen4-35b/UD-IQ4_XS/` and `/srv/models/qwen4-35b/mmproj-BF16.gguf`)
and set `GGUF_DIR` and `MMPROJ` in `server.conf`. `start.sh` symlinks them into the package.

## 4. Configure

Edit `server.conf`. Every setting is commented there. The common ones:

| Setting | Default | Meaning |
|---|---|---|
| `GGUF_DIR` | /srv/models/qwen4-35b/UD-IQ4_XS | weights directory |
| `LOOM_VENV` | ~/loom/.venv | venv with hrx-loom |
| `VISION` / `MMPROJ` | 1 / /srv/models/qwen4-35b/mmproj-BF16.gguf | image input on/off (tested with MTP; not crash-safe at 472k without MTP), projector file |
| `HOST` / `PORT` | 127.0.0.1 / 8160 | listen address (`0.0.0.0` = LAN, no authentication) |
| `CONTEXT` | 483328 | context window, multiple of 16; capped at 483328 (crash-tested), 262144 with MTP |
| `MAX_TOKENS` | 4096 | default output limit when a request sets none |
| `MAX_SESSIONS` / `PENDING_REQUESTS` | 1 / 64 | requests running at once (others queue) / queue length; >1 is not crash-safe |
| `MEMORY_BYTES` | 25100000000 | GPU memory budget; tested value, don't raise |
| `SESSION_CACHE` | 4 | idle chats that keep their processed context (`auto` = Loom default) |
| `DRAFT_DEPTH` | 3 | MTP speculative decoding (1–3): ~1.8× faster decode, 256k context max; 0 = off, 472k context |
| `WORKERS` | 8 | CPU worker threads |
| `EXTRA_ARGS` | empty | any other `loom-serve` flags, passed through |

Any setting can also be set for one run from the environment, e.g. `PORT=9000 CONTEXT=131072 ./start.sh`,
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

## Limits and notes

- **Crash safety (Loom 0.3.0).** Loom can admit a request near the memory limit and then lose the model
  weights: from then on every request gets HTTP 503 "model residency is waiting for capacity" until a
  restart (`./stop.sh && ./start.sh`). Tested on the RX 7900 XTX:

  | Setup | Result |
  |---|---|
  | text, 472k–480k cap, `MAX_SESSIONS=1` | passed: 3 normal chats, then one at the limit (~485k), then two at the limit sent at once, twice |
  | text, MTP 256k, `MAX_SESSIONS=1` | passed, same test (~258k) |
  | text, 512k cap | crashed: a ~509k request after other chats (a 514k request on a fresh server passed) |
  | several long requests running at once (`MAX_SESSIONS` 32) | crashed when together near the limit (e.g. 2 × 232k) |
  | images with MTP 256k, `MAX_SESSIONS=1` | passed: images between 30k chats, an image right after a 257k/261k chat, an image sent during a 195k prefill (it waits, then answers) |
  | images without MTP (`VISION=1`, 466k–512k) | an image during or right after a ~450k+ request crashed or hung the server |
  | memory budget 24.0–24.6 GB | crashed near the admitted limit; 25.1 GB is the only safe value |

  So the defaults are images on, MTP with 256k context and one request at a time (`DRAFT_DEPTH=0`: 472k, then
  better `VISION=0`); `start.sh` caps the
  context and warns when `MAX_SESSIONS` > 1, or `VISION=1` without MTP. One earlier MTP run with three
  requests at once (long chat + image + small chat) hung the server, so this is tested, not guaranteed. Requests longer than the context are refused
  with HTTP 400 "input exceeds the available context size". With `MAX_SESSIONS=1` other requests wait in
  the queue, so a short chat sent during a long prefill starts only after it.
- **Known Loom 0.3.0 bug: the queue can hang.** While a long request runs, if an image request is queued
  *before* a text request, both wait forever (0 active, 2 queued, GPU idle). It depends on the order, not on
  context size or memory (reproduced at 150k with 256k context). Image alone, or text first, works. The
  **watchdog** (`WATCHDOG=1` in server.conf, default) restarts loom-serve when requests have waited over
  `WATCHDOG_STUCK` (120) s with nothing running; the waiting requests fail and must be resent, saved chats
  are lost. Log: `watchdog.log`. Under systemd it ends loom-serve and `Restart=always` brings it back.
- **Memory headroom is small.** A 518k-token prompt peaked at 25.66 of 25.75 GB VRAM.
- **Images (`VISION=1`) are loaded on demand.** The projector and image encoder stay out of VRAM until the first
  image request (that request takes a few seconds longer). Then they hold about 1.9 GB. When a long text request
  needs that memory, the server evicts them, and the next image request loads them again (about 8 s).
  Images in normal chats work, but see "Crash safety": not with very long requests around them.
- **Image size:** large pictures are scaled down. A 3000×2000 photo becomes about 4,000 prompt tokens,
  and small ones a few hundred. An image request sent during a long prefill waits until the prefill is done.
- **Speculative decoding (MTP), `DRAFT_DEPTH=3` recommended:** with the updated MTP weights (unsloth, Dec 7;
  sha256 of part 1 `9ac1d6d2…`), decode is 1.8× faster at 2k context (268 vs 150 tok/s) and 2× faster at 255k
  (192 vs 98 tok/s). Depth 1: 218 tok/s, depth 2: 238 tok/s at 2k. The output is the same (golden, consistency
  and image checks give the same results as without MTP). The drafter needs about 2.5 GB more VRAM, so `start.sh` caps the context at 256k
  (262,144) and the memory budget at 24.5 GB. Those are the tested limits: a ~270k request at that budget crashed
  the model until restart; up to 258k passed the crash test above. With the older part 1 (before Dec 7) depth 1 is best (≈220 tok/s).
- **DFlash2 drafter: doesn't work yet.** The DFlash2 drafter from the same repo builds, but drafting with it
  changes the output into nonsense in Loom 0.3.0 with this model, so it isn't included.
- **Known Loom 0.3.0 bug: images in long chats.** If a conversation is resumed from a saved snapshot (another
  chat was used in between, or the client dropped the reasoning text), a request that adds an image re-reads
  the whole conversation (about 3 minutes at 500k). Text follow-ups aren't affected. Workaround: send images
  in a separate short chat. (Loom bug in its prefix cache.)
- **Image correctness:** 6 test images (shapes, chart, text, photo, tall, wide) were compared token by token
  with llama.cpp using the same projector. 5 match up to near-ties. In the tall image, the 4-bit KV cache changes
  the phrasing at token 5, though the answer is still correct. With a 16-bit KV cache all 6 match.
  llama.cpp's own 4-bit KV (`-ctk q4_0`) changes that answer already at the first word.
- **Correctness:** checked against llama.cpp. The golden-reference check passes, outputs are
  identical for repeated, concurrent and cached-prefix requests, and the 518k needle recall is 6/6.
  The 4 prompts where Loom differs from llama.cpp's stored reference are ones where llama.cpp's
  own re-run also differs from that reference.
