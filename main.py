import numpy as np
from quantization import compute_scale, quantize, dequantize, mse

# Generate weights
weights = np.random.normal(0, 1, 100)

# Quantization pipeline
scale = compute_scale(weights)
q_weights = quantize(weights, scale)
dq_weights = dequantize(q_weights, scale)

# Input
x = np.random.normal(0, 1, 100)

# Outputs
y_float = np.dot(weights, x)
y_quant = np.dot(dq_weights, x)

# Metrics
print("MSE (weights):", mse(weights, dq_weights))
print("Output difference:", abs(y_float - y_quant))

# Memory comparison
float_memory = weights.nbytes
int_memory = q_weights.nbytes

print("\nMemory (float32):", float_memory, "bytes")
print("Memory (int8):", int_memory, "bytes")
print("Compression ratio:", float_memory / int_memory)