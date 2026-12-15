
import torch

# Example weight tensor
W = torch.randn(4, 5)

def quantize_tensor(W, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = W.abs().max() / qmax

    if scale == 0:
        scale = torch.tensor(1.0)

    W_quantized = torch.round(W / scale).clamp(-qmax, qmax)
    W_reconstructed = W_quantized * scale

    mse = torch.mean((W - W_reconstructed) ** 2).item()

    return W_quantized, W_reconstructed, mse


for bits in [8, 4, 2]:
    q, reconstructed, mse = quantize_tensor(W, bits)

    print(f"\n{bits}-bit quantization")
    print("Quantized tensor:")
    print(q)
    print("Reconstructed tensor:")
    print(reconstructed)
    print("MSE:", mse)


# Per-channel quantization
def per_channel_quantization(W, bits):
    qmax = 2 ** (bits - 1) - 1

    # Scale each output channel separately
    scales = W.abs().amax(dim=1, keepdim=True) / qmax
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)

    q = torch.round(W / scales).clamp(-qmax, qmax)
    reconstructed = q * scales

    mse = torch.mean((W - reconstructed) ** 2).item()

    return reconstructed, mse


print("\nPer-channel quantization:")

for bits in [8, 4, 2]:
    reconstructed, mse = per_channel_quantization(W, bits)
    print(f"{bits}-bit per-channel MSE:", mse)
