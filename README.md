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

## Step 1: what the encoder's conv stem looks like

`inspect_voxtral.py` builds the encoder from its default config (random
weights, nothing downloaded), lists its conv layers, and prints the source of
the causal conv and its padding cache.

| Layer | In → out channels | Kernel | Stride | Left pad (= frames cached) | Frame rate |
|---|---|---|---|---|---|
| `embedder.conv1` | 128 → 1280 | 3 | 1 | 2 | 10 ms → 10 ms |
| `embedder.conv2` | 1280 → 1280 | 3 | 2 | 1 | 10 ms → 20 ms |

What the source shows:
- **Padding is left-only and done by hand.** The convs are created with
  `padding=0`; `forward` pads `kernel - stride` frames on the left, either
  with zeros (offline) or with real frames from a padding cache (streaming).
- **Each conv caches its own input.** The cache returns the previous frames,
  then stores the last `left_pad` frames of the current chunk for the next one
  (read first, then write).
- **Downsampling:** 100 mel frames (1 s) in → 50 rows out, 20 ms per row.

Run it:
```bash
python inspect_voxtral.py
```

## Roadmap
- [x] Inspect the conv stem and padding cache
- [ ] Minimal causal / symmetric conv stem with my own padding cache
- [ ] Experiment: offline vs chunked (no cache / cache / symmetric), per-frame error
- [ ] Plot the error at chunk boundaries
- [ ] Check against the real Voxtral conv weights