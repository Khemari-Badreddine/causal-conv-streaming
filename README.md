# causal-conv-streaming

How a streaming speech encoder runs convolutions chunk by chunk and still gets
exactly the same output as processing the whole clip at once.

The case study is the conv stem of **Voxtral Realtime**
([mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)),
an open-weights streaming ASR model.

## The question

A causal convolution only looks at the past, so it can run on live audio.
But when audio arrives in chunks, the first frames of each chunk need frames
from the *previous* chunk. What does the model keep between chunks, and what
breaks if it doesn't?

## Step 1: what Voxtral's conv stem looks like

`inspect_voxtral.py` builds the encoder from its default config (random
weights, nothing downloaded), lists its conv layers, and prints the source of
the causal conv, its padding cache and the embedder.

| Layer | In → out channels | Kernel | Stride | Left pad (= frames cached) | Frame rate |
|---|---|---|---|---|---|
| `embedder.conv1` | 128 → 1280 | 3 | 1 | 2 | 10 ms → 10 ms |
| `embedder.conv2` | 1280 → 1280 | 3 | 2 | 1 | 10 ms → 20 ms |

What the source shows:
- **Padding is left-only and done by hand.** The convs are created with
  `padding=0`; `forward` pads `kernel - stride` frames on the left, either
  with zeros (offline) or with real frames from a padding cache (streaming).
- **Each conv caches its own input.** conv1 keeps 2 mel frames, conv2 keeps
  1 frame of conv1's output. The cache returns the previous frames, then
  stores the last `left_pad` frames of the current chunk (read first, then write).
- **Embedder:** conv1 → GELU → conv2 → GELU, then time and channels are swapped.
- **Downsampling:** 100 mel frames (1 s) in → 50 rows out, 20 ms per row.

## Step 2: my own conv stem with a padding cache

`causal_conv.py` rebuilds the same stem from scratch (small channel count,
random weights; the mechanism doesn't depend on width):

- `PaddingCache`: one slot per conv, starts at zeros, read first then write,
  handles chunks shorter than the padding.
- `SwitchableConv1d`, two modes:
  - `causal`: all `kernel - stride` padding on the left (past only)
  - `lookahead`: part of the padding on the right, so outputs read one
    frame of future. In streaming, the left side still comes from the cache;
    only the future side is zero-filled, so any error comes purely from the
    missing future.
- `ConvStem`: conv1 (k3, s1) → GELU → conv2 (k3, s2) → GELU, like Voxtral.

**Sanity check:** a 64-frame input run offline vs in chunks of 8 frames with
the cache gives `torch.allclose(offline, streamed) == True` for the causal stem.

Chunk sizes must be a multiple of the total stride (2 here). With an odd
chunk, conv2 can't finish its last stride-2 pair, a window is lost, and every
later output shifts. The cache doesn't fix that; chunk sizing does.

## Run it
```bash
python inspect_voxtral.py   # step 1
python causal_conv.py       # step 2 sanity check
```

## Roadmap
- [x] Inspect Voxtral's conv stem and padding cache
- [x] Minimal causal / lookahead conv stem with my own padding cache
- [ ] Experiment: offline vs chunked (no cache / cache / lookahead), per-frame error
- [ ] Plot the error at chunk boundaries
- [ ] Check against the real Voxtral conv weights