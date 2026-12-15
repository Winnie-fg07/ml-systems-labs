
import torch
import onnx
import onnxruntime as ort
import numpy as np

# Load your original trained model here
# model = YourModel()
# model.load_state_dict(torch.load("path_to_model.pth", map_location="cpu"))

model.eval()
model.cpu()

# Use the correct input dimensions for your model
dummy_input = torch.randn(1, 3, 32, 32)

# Export
torch.onnx.export(
    model,
    dummy_input,
    "lab08/models/model.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamo=False
)

# Check ONNX model
onnx_model = onnx.load("lab08/models/model.onnx")
onnx.checker.check_model(onnx_model)

print("ONNX model exported successfully!")

# Compare PyTorch and ONNX outputs
with torch.no_grad():
    pytorch_output = model(dummy_input).numpy()

session = ort.InferenceSession(
    "lab08/models/model.onnx",
    providers=["CPUExecutionProvider"]
)

onnx_output = session.run(
    ["output"],
    {"input": dummy_input.numpy()}
)[0]

difference = np.max(
    np.abs(pytorch_output - onnx_output)
)

print("Maximum difference:", difference)
print("Outputs match:", difference < 1e-4)

# Measure ONNX Runtime latency
import time

for _ in range(10):
    session.run(["output"], {"input": dummy_input.numpy()})

start = time.perf_counter()

for _ in range(100):
    session.run(["output"], {"input": dummy_input.numpy()})

end = time.perf_counter()

latency = (end - start) / 100 * 1000

print("ONNX Runtime latency (ms):", latency)
