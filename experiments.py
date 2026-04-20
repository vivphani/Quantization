import numpy as np
from quantization import compute_scale, quantize, dequantize, mse

def run_experiment(size):
    weights = np.random.normal(0, 1, size)
    scale = compute_scale(weights)

    q_weights = quantize(weights, scale)
    dq_weights = dequantize(q_weights, scale)

    x = np.random.normal(0, 1, size)

    y_float = np.dot(weights, x)
    y_quant = np.dot(dq_weights, x)

    return {
        "size": size,
        "mse": mse(weights, dq_weights),
        "output_diff": abs(y_float - y_quant)
    }

sizes = [10, 100, 1000, 10000]

with open("results.txt", "w") as f:
    for s in sizes:
        result = run_experiment(s)

        line = (
            f"Size: {result['size']}, "
            f"MSE: {result['mse']:.6f}, "
            f"Output Diff: {result['output_diff']:.6f}\n"
        )

        print(line)
        f.write(line) 