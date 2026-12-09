import matplotlib.pyplot as plt
import torch

data = torch.load("errors.pt", weights_only=True)
errors = data["errors"]
chunk_rows = data["chunk_rows"]  # 4
n_rows = 40  # first 10 chunks

rows = range(n_rows)

plt.figure(figsize=(10, 5))


plt.plot(rows, errors["a_causal_cache"][:n_rows].clamp(min=1e-8), label="(a) causal + cache", marker="o", markersize=3)
#causal no cache means the first chunk is all correct, other chunks will have only the last 2 rows correct
plt.plot(rows, errors["b_causal_nocache"][:n_rows].clamp(min=1e-8), label="(b) causal, no cache", marker="s", markersize=3)
#lookahead with cache means only the last row is wrong(since the future frame is just zeroes)
plt.plot(rows, errors["d_lookahead_cache"][:n_rows].clamp(min=1e-8), label="(d) lookahead + cache", marker="^", markersize=3)

# Chunk boundaries every 4 rows
for boundary in range(0, n_rows + 1, chunk_rows):
    plt.axvline(boundary, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

plt.yscale("log")
plt.xlabel("Output frame (row)")
plt.ylabel("Max absolute error (log scale)")
plt.title("Streaming ConvStem Error vs. Offline Reference (First 10 Chunks)")
plt.legend()
plt.grid(True, which="both", linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig("errors_plot.png", dpi=150)
plt.show()