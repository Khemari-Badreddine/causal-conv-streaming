# causal-conv-streaming

How a streaming speech encoder runs convolutions chunk by chunk and still gets
**exactly** the same output as processing the whole clip at once, and what
breaks when it doesn't.

The case study is the conv stem of **Voxtral Realtime**
([mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)),
an open-weights streaming ASR model.

## The question

A causal convolution only looks at the past, so it can run on live audio.
But when audio arrives in chunks, the first frames of each chunk need frames
from the *previous* chunk. What does the model keep between chunks, and what
breaks if it doesn't?

## Result

![Per-row error of three streaming runs vs offline, first 10 chunks](errors_plot.png)

On a real clip (`jfk.wav`, 1096 mel frames → 137 chunks of 8 frames → 548
output rows, 4 per chunk), every run is compared row by row with the matching
offline (whole-clip) output.

- **Absolute error:** the largest difference across a row's channels.
- **Relative error:** that, divided by the mean absolute value of the offline
  output (~0.5). A relative error of 1 means "off by as much as a typical
  output value".

| Run | Compared with | Abs mean | Abs max | Rel mean | Rel max | Which rows break |
|---|---|---|---|---|---|---|
| (a) causal + padding cache | causal offline | 7.1e-07 | 1.7e-06 | 1.4e-06 | 3.4e-06 | None: float32 rounding, no drift across chunks |
| (b) causal, no cache | causal offline | 0.87 | 3.10 | 1.75 | 6.23 | First 2 rows of every chunk after the first (rows 4–5, 8–9, …) |
| (d) lookahead + cache | lookahead offline | 0.39 | 2.41 | 0.78 | 4.85 | Last row of every chunk (rows 3, 7, 11, …) |

The broken rows aren't slightly off: they're wrong by up to ~6× a typical
output value. The averages fit the patterns: (b) breaks 2 of every 4 rows,
(d) 1 of every 4.

Why those rows:
- **(b)** Without the cache, each chunk starts with zeros instead of history.
  conv1's first 2 outputs are wrong, and conv2's first 2 rows read them. The
  first chunk is fine because offline also pads the start with zeros.
- **(d)** The cache supplies the past, but the frame after each chunk doesn't
  exist yet, so the last row of every chunk sees zeros instead of the future.
  (The very last chunk is fine: offline also pads the end of the clip.)
- **(a)** The ~1e-6 differences come from float32 summation order (each
  output sums hundreds of products), not from missing data. They don't grow
  from chunk to chunk.

**Takeaway:** causal convs are necessary but not sufficient. You also need
to carry `kernel - stride` input frames per conv across chunk boundaries, and
to size chunks as a multiple of the total stride.

## Step 1: what Voxtral's conv stem looks like

`inspect_voxtral.py` builds the encoder from its default config (random
weights, nothing downloaded), lists its conv layers, and prints the source of
the causal conv and its padding cache.

| Layer | In → out channels | Kernel | Stride | Left pad (= frames cached) | Frame rate |
|---|---|---|---|---|---|
| `embedder.conv1` | 128 → 1280 | 3 | 1 | 2 | 10 ms → 10 ms |
| `embedder.conv2` | 1280 → 1280 | 3 | 2 | 1 | 10 ms → 20 ms |

- **Padding is left-only and done by hand:** `left_pad = (kernel - 1) * dilation + 1 - stride`.
  The convs are created with `padding=0`; `forward` pads with zeros
  (offline) or real frames from a padding cache (streaming).
- **Each conv caches its own input:** conv1 keeps 2 mel frames, conv2 keeps
  1 frame of conv1's output. The cache returns the old frames, then stores
  the last `left_pad` frames of the current chunk (read first, then write).
- **Each output of the stride-2 conv stands for a pair of frames**, plus one
  older frame. It's ready when the second frame of its pair arrives.
- **Downsampling:** 100 mel frames (1 s) → 50 rows, 20 ms per row. GELU after
  each conv.

## Step 2: my own conv stem

`causal_conv.py` reimplements the stem (smaller channels: 128 → 64 → 64):

- `SwitchableConv1d`: kernel 3, `mode="causal"` (all padding on the left) or
  `mode="lookahead"` (padding split left/right, so at stride 2 the extra
  frame comes from the future).
- `PaddingCache`: one slot per conv, starts at zeros, read first then write,
  handles chunks shorter than `left_pad`. In lookahead mode the cache still
  supplies the left side; only the missing future is zero-padded.
- Sanity test: random input, offline vs chunks of 8 with the cache →
  `torch.allclose` is `True`.

**Why chunks of 8:** with a stride-2 conv, an odd-length chunk leaves its last
frame without a partner. That output is skipped and every later window is
shifted by one frame. The cache can't fix this; chunk sizing can.

## Step 3: the experiment

`experiment.py` loads a clip, computes a 128-bin log-mel spectrogram (10 ms
hop), trims it to a multiple of 8 frames, and runs the cases above with
**the same weights** (the lookahead stem loads the causal stem's
`state_dict`). Absolute and relative per-row errors are saved to `errors.pt`;
`plot_errors.py` draws the figure.

Note: lookahead offline vs causal offline (rel mean 1.60) isn't a streaming
error. It's two different functions with the same weights, which is why (d)
is compared with lookahead offline instead.

## Run it

```bash
python inspect_voxtral.py   # step 1
python causal_conv.py       # step 2 sanity test
python experiment.py        # step 3 (needs jfk.wav in the repo root)
python plot_errors.py       # step 4
```

## Roadmap
- [x] Inspect Voxtral's conv stem and padding cache
- [x] Causal / lookahead conv stem with my own padding cache
- [x] Experiment: offline vs chunked, per-row errors
- [x] Plot per-row error with chunk boundaries (log scale)
- [x] Report relative error
- [ ] Check against the real Voxtral conv weights

## License

MIT, see [LICENSE](LICENSE).