import numpy as np

def compute_scale(weights):
    return max(abs(weights.min()), abs(weights.max())) / 127

def quantize(weights, scale):
    return np.round(weights / scale).astype(np.int8)

def dequantize(q_weights, scale):
    return scale * q_weights

def mse(original, reconstructed):
    return np.mean((original - reconstructed) ** 2)