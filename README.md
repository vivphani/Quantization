# Neural Network Quantization from Scratch

## 🚀 Overview

This project implements **8-bit quantization (int8)** for neural network computations from scratch using NumPy.

The goal is to understand how floating-point weights can be compressed into lower precision representations while preserving model performance.

---

## 🎯 Objectives

* Implement symmetric quantization (float32 → int8)
* Analyze quantization error
* Evaluate impact on neural computation (dot product)
* Measure memory savings

---

## 🧠 Key Idea

Quantization maps continuous values to discrete integers:

q = round(x / scale)
x ≈ scale × q

This reduces memory usage and improves computational efficiency.

---

## 📁 Project Structure

```
quantization-project/
│
├── main.py            # Core pipeline
├── quantization.py    # Quantization functions
├── experiments.py     # Experiments & analysis
├── results.txt        # Stored results
└── README.md
```

---

## ⚙️ Implementation Details

### 1. Quantization Pipeline

* Compute scale based on weight range
* Convert float → int8 using rounding
* Reconstruct values using dequantization

### 2. Neural Computation

We simulate a neuron:

y = w · x

Then compare:

* Float output (original)
* Quantized output (after compression)

---

## 📊 Results

Example output:

```
Size: 1000, MSE: 0.000812, Output Diff: 0.021345
```

### Observations:

* ~4× memory reduction (float32 → int8)
* Minimal output deviation for properly scaled data
* Quantization error increases with poor scaling

---

## 📉 Memory Comparison

| Type    | Bytes per value |
| ------- | --------------- |
| float32 | 4 bytes         |
| int8    | 1 byte          |

👉 Compression achieved: **4× smaller model size**

---

## 🔍 Key Insights

* Quantization introduces **approximation error (noise)**
* Proper scale selection is critical for minimizing error
* Error propagates through neural computations (dot products)
* Larger vectors reduce relative error due to averaging effects
* Trade-off exists between **precision and efficiency**

---

## 🧪 Experiments

We evaluate:

* Different vector sizes
* Mean Squared Error (MSE)
* Output deviation between float and quantized outputs

Run experiments:

```bash
python experiments.py
```

Results are saved in:

```
results.txt
```

---

## ▶️ How to Run

```bash
python main.py
python experiments.py
```

---

## 🛠️ Tech Stack

* Python
* NumPy

---

## 📌 Future Improvements

* Implement asymmetric quantization (zero-point)
* Quantize both weights and inputs (full integer inference)
* Add visualization (error vs scale)
* Extend to real neural networks (MNIST)
* Integrate with PyTorch quantization APIs

---

## 🧾 Resume Highlight

Implemented an end-to-end 8-bit quantization pipeline for neural computations using NumPy, achieving ~4× model compression with minimal accuracy loss; analyzed quantization error and its effect on inference outputs.

---

## 📚 Learning Outcome

This project builds a strong foundation for:

* Model compression techniques
* Efficient inference optimization
* Understanding modern LLM quantization methods (GPTQ, AWQ)
