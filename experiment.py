import soundfile as sf
import torch
import torchaudio
from causal_conv import ConvStem, PaddingCache


def load_mel(path: str, n_mels: int = 128, chunk_frames: int = 8) -> torch.Tensor:
    wav, sr = sf.read(path, dtype="float32")
    wav = torch.from_numpy(wav)
    if wav.ndim > 1:
        wav = wav.mean(dim=-1)
    wav = wav.unsqueeze(0)  # [1, samples]

    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=400, hop_length=160, n_mels=n_mels
    )
    mel = torch.log(mel_transform(wav).clamp(min=1e-5))  # [1, 128, T]

    usable_frames = (mel.shape[-1] // chunk_frames) * chunk_frames
    return mel[:, :, :usable_frames]


def run_chunked(
    stem: ConvStem, x: torch.Tensor, use_cache: bool, chunk_frames: int = 8
) -> torch.Tensor:
    cache = PaddingCache() if use_cache else None
    chunks = [stem(chunk, cache=cache) for chunk in x.split(chunk_frames, dim=-1)]
    return torch.cat(chunks, dim=1)


def per_row_max_error(out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # out, ref shape: [1, T_out, C] -> returns [T_out]
    return (out - ref).abs().max(dim=-1).values.squeeze(0)

def compute_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    abs_err = (out - ref).abs().max(dim=-1).values.squeeze(0)
    scale = ref.abs().mean()
    rel_err = abs_err / scale
    return abs_err, rel_err

if __name__ == "__main__":
    torch.manual_seed(0)
    x = load_mel("jfk.wav", n_mels=128, chunk_frames=8)
    print(f"Input mel shape: {x.shape} ({x.shape[-1] // 8} chunks of 8 frames)")

    causal_stem = ConvStem(128, 64, mode="causal").eval()
    lookahead_stem = ConvStem(128, 64, mode="lookahead").eval()
    lookahead_stem.load_state_dict(causal_stem.state_dict())

    with torch.no_grad():
        causal_offline = causal_stem(x)
        lookahead_offline = lookahead_stem(x)

        run_a = run_chunked(causal_stem, x, use_cache=True)     # (a) causal + cache
        run_b = run_chunked(causal_stem, x, use_cache=False)    # (b) causal, no cache
        run_c = lookahead_offline                               # (c) lookahead offline
        run_d = run_chunked(lookahead_stem, x, use_cache=True)  # (d) lookahead + cache
        
    print("number of frames//2: ", per_row_max_error(run_a, causal_offline).shape)
    
    errors = {
        # (a) Sanity check: causal streaming with cache should match causal offline (~0 error)
        "a_causal_cache": per_row_max_error(run_a, causal_offline),
        # (b) Missing past: causal streaming without cache zeros out every chunk start
        "b_causal_nocache": per_row_max_error(run_b, causal_offline),
        # (c) Mode baseline: measures how much lookahead differs from causal on the same weights
        "c_lookahead_offline": per_row_max_error(run_c, causal_offline),
        # (d) Missing future: isolates the error from missing future frames at chunk ends
        "d_lookahead_cache": per_row_max_error(run_d, lookahead_offline),
    }

    causal_scale = causal_offline.abs().mean()
    lookahead_scale = lookahead_offline.abs().mean()
    rel_errors = {
        "a_causal_cache": errors["a_causal_cache"] / causal_scale,
        "b_causal_nocache": errors["b_causal_nocache"] / causal_scale,
        "c_lookahead_offline": errors["c_lookahead_offline"] / causal_scale,
        "d_lookahead_cache": errors["d_lookahead_cache"] / lookahead_scale,
    }
    
    for name, err in errors.items():
        rel = rel_errors[name]
        print(
            f"{name:22s} | abs mean: {err.mean():.2e} max: {err.max():.2e} "
            f"| rel mean: {rel.mean():.2e} max: {rel.max():.2e}"
        )

    torch.save({"errors": errors, "rel_errors": rel_errors, "chunk_rows": 4}, "errors.pt")
    print("Saved per-row errors to errors.pt")