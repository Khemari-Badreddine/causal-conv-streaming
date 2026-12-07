from transformers import VoxtralRealtimeEncoderConfig, VoxtralRealtimeEncoder
from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
    VoxtralRealtimeConv1dPaddingCache,
    VoxtralRealtimeConv1dCacheLayer,
    VoxtralRealtimeEmbedder
)

import torch
from torch import nn
import inspect

encoder_config = VoxtralRealtimeEncoderConfig()
encoder = VoxtralRealtimeEncoder(encoder_config)

print(encoder_config)

print("\n Voxtral encoder: ", encoder)
print("\n Voxtral encoder number of params: ", encoder.num_parameters())

for name, module in encoder.named_modules():
    if isinstance(module, (nn.Conv1d, nn.Conv2d)):
        print(f"\nName: {name}")
        print(f"Kernel size: {module.kernel_size}")
        print(f"Stride: {module.stride}")
        print(f"Padding: {module.padding}")
        print(f"Dilation: {module.dilation}")
        print(f"Groups: {module.groups}")
        
        if type(module).__name__ == "VoxtralRealtimeCausalConv1d":
            print(inspect.getsource(type(module)))
            
print("\n--- VoxtralRealtimeConv1dPaddingCache.update ---")
print(inspect.getsource(VoxtralRealtimeConv1dPaddingCache.update))
print("\n--- VoxtralRealtimeConv1dCacheLayer.update ---")
print(inspect.getsource(VoxtralRealtimeConv1dCacheLayer.update))
print("--- VoxtralRealtimeEmbedder.forward ---")
print(inspect.getsource(VoxtralRealtimeEmbedder.forward))

encoder.eval()

x = torch.randn(1, 128, 100)  # [batch, mel_bins, frames]

with torch.no_grad():
    out = encoder.embedder(x)

print("Input shape:", x.shape)
print("Output shape:", out.shape)