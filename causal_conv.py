import torch
import torch.nn as nn
import torch.nn.functional as F


class PaddingCache:
    def __init__(self):
        self.slots: dict[str, torch.Tensor] = {}

    def update(self, x: torch.Tensor, cache_key: str, left_pad: int) -> torch.Tensor:
        if left_pad == 0:
            return x

        # 1. Start at zeros on first call
        if cache_key not in self.slots:
            self.slots[cache_key] = torch.zeros(
                x.shape[0], x.shape[1], left_pad, dtype=x.dtype, device=x.device
            )

        # 2. Read first
        old_cache = self.slots[cache_key].clone()

        # 3. Write new cache (always keeping `left_pad` frames)
        shortfall = max(
            0, left_pad - x.shape[-1]
        )  # shortfall = leftpad-number of frames
        if shortfall > 0:
            new_cache = torch.cat([old_cache[:, :, -shortfall:], x], dim=-1)
        else:
            new_cache = x[:, :, -left_pad:]

        self.slots[cache_key].copy_(new_cache)

        # 4. Prepend old frames to the left of the current chunk
        return torch.cat([old_cache, x], dim=-1)


class SwitchableConv1d(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        cache_key: str | None = None,
        mode: str = "causal",
        bias: bool = True,
    ):
        super().__init__(
            in_channels, out_channels, kernel_size, stride=stride, bias=bias
        )
        if mode not in ("causal", "lookahead"):
            raise ValueError(f"mode must be 'causal' or 'lookahead', got {mode!r}")

        self.cache_key = cache_key or str(id(self))
        self.mode = mode
        self.total_pad = kernel_size - stride  # supposing dilation is 1

    def forward(
        self, x: torch.Tensor, cache: PaddingCache | None = None
    ) -> torch.Tensor:

        if self.mode == "causal":
            pad_left, pad_right = self.total_pad, 0
        else:  # "symmetric" better term:"lookahead"
            pad_left = self.total_pad // 2
            pad_right = self.total_pad - pad_left

        if cache is not None:
            x = cache.update(x, self.cache_key, pad_left)
            if pad_right > 0:
                x = F.pad(x, (0, pad_right))
        else:
            x = F.pad(x, (pad_left, pad_right))
        return super().forward(x)



    

class ConvStem(nn.Module):
    def __init__(self, in_channels: int = 128, hidden_channels: int = 64, mode: str = "causal"):
        super().__init__()
        self.conv1 = SwitchableConv1d(in_channels, hidden_channels, kernel_size=3, stride=1, cache_key="conv1", mode=mode)
        self.conv2 = SwitchableConv1d(hidden_channels, hidden_channels, kernel_size=3, stride=2, cache_key="conv2", mode=mode)

    def forward(self, x: torch.Tensor, cache: PaddingCache | None = None) -> torch.Tensor:
        x = F.gelu(self.conv1(x, cache=cache))
        x = F.gelu(self.conv2(x, cache=cache))
        return x.permute(0, 2, 1)

if __name__ == "__main__":
    
    # Quick shape check for stride=1 and stride=2
    x = torch.randn(1, 128, 100)

    for stride in (1, 2):
        causal = SwitchableConv1d(128, 1280, kernel_size=3, stride=stride, mode="causal")
        sym = SwitchableConv1d(128, 1280, kernel_size=3, stride=stride, mode="lookahead")

        print(f"\nstride={stride} | causal: {causal(x).shape} | lookahead: {sym(x).shape} \n")
    
    
    torch.manual_seed(0)
    
    stem = ConvStem(128, 64, mode="causal")
    stem.eval()
    x = torch.randn(1, 128, 64)

    with torch.no_grad():
        offline = stem(x)

        cache = PaddingCache()
        chunks = [stem(chunk, cache=cache) for chunk in x.split(8, dim=-1)]
        streamed = torch.cat(chunks, dim=1)  # dim=1 because of permute(0, 2, 1)

    match = torch.allclose(offline, streamed, atol=1e-6)
    print(f"Offline shape:  {offline.shape}")
    print(f"Streamed shape: {streamed.shape}")
    print(f"Match (causal): {match}")

    if not match:
        per_frame_diff = (offline - streamed).abs().max(dim=-1).values
        print("Per-frame max diff:", per_frame_diff)
