
import torch
import torch.nn as nn
import copy
import time
import os

# Import your existing model here
# from your_model_file import YourModel

# Load your trained model
# model = YourModel()
# model.load_state_dict(torch.load("path_to_model.pth", map_location="cpu"))

model.eval()
model = model.cpu()

# Dynamic quantization
quantized_model = torch.quantization.quantize_dynamic(
    copy.deepcopy(model),
    {nn.Linear},
    dtype=torch.qint8
)

# Save quantized model
os.makedirs("lab08/models", exist_ok=True)

torch.save(
    quantized_model.state_dict(),
    "lab08/models/dynamic_quantized.pth"
)

# Measure model size
def get_size(model, filename):
    torch.save(model.state_dict(), filename)
    return os.path.getsize(filename) / (1024 * 1024)

print("Original size (MB):", get_size(model, "lab08/models/original_temp.pth"))
print("Quantized size (MB):", get_size(quantized_model, "lab08/models/dynamic_temp.pth"))

print("Dynamic quantization completed!")
