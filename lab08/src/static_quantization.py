
import torch

# Set backend
torch.backends.quantized.engine = "fbgemm"

# Load your existing model here
# model = YourModel()
# model.load_state_dict(torch.load("path_to_model.pth", map_location="cpu"))

model.eval()
model.cpu()

# Configure quantization
model.qconfig = torch.quantization.get_default_qconfig("fbgemm")

# Prepare the model
prepared_model = torch.quantization.prepare(model, inplace=False)

# Calibration using 500 training images
# Replace train_loader with your existing training DataLoader

with torch.no_grad():
    count = 0

    for images, labels in train_loader:
        prepared_model(images.cpu())
        count += images.size(0)

        if count >= 500:
            break

# Convert to quantized model
quantized_model = torch.quantization.convert(
    prepared_model,
    inplace=False
)

torch.save(
    quantized_model.state_dict(),
    "lab08/models/static_quantized.pth"
)

print("Static quantization completed!")
