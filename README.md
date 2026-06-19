# LLM Inference Optimization: Precision and Quantization Benchmarking

This project implements a complete benchmarking suite to analyze the trade-offs between inference speed, GPU memory footprint, and model quality. We evaluate the Meta AI `facebook/opt-2.7b` model across three numerical precisions: FP16 (Half-Precision), INT8 Quantization, and NF4 (4-bit NormalFloat) Quantization.

Deploying Large Language Models in resource-constrained production environments requires navigating the Quality-Speed-Memory Triangle, where optimizing one aspect often affects the others. This project provides a practical engineering framework to measure these trade-offs and guide deployment decisions.

---

## Technical Background and Core Concepts

### 1. Numerical Precision and Quantization
Standard deep learning parameters are stored as 32-bit floating-point numbers (FP32). For inference, this is often computational and memory overkill.
*   **FP16 (Half-Precision)**: Employs 16 bits per weight. Switch from FP32 to FP16 halves VRAM requirements and accelerates compute via Tensor Cores. It is the modern de-facto baseline.
*   **INT8 Quantization**: Maps floating-point values to 8-bit integers (256 representation levels). This reduces model size to 1/4th of FP32 but introduces quantization error.
*   **INT4 / NF4 Quantization**: An aggressive compression format utilizing 4 bits per weight, reducing size to 1/8th of FP32. NormalFloat 4-bit (NF4) is information-theoretically optimal for normally distributed neural network weights. Actual compute matrix multiplication is performed in FP16 for stability and throughput.

### 2. The Quality-Speed-Memory Triangle
Optimizing model footprint (Memory) or inference token generation rates (Speed) inevitably introduces quantization noise, leading to higher perplexity and lower accuracy on reasoning tasks (Quality).

---

## Repository Structure

```
├── notebook/
│   └── benchmark.ipynb      # Benchmarking Jupyter notebook (Colab runnable)
├── results/
│   └── summary.json         # Output JSON containing the benchmark results
├── requirements.txt         # Required Python dependencies
├── record_screen.py         # Utility script to record desktop/screen
├── video_script.md          # Storyboard script for recording demo video
└── README.md                # Project documentation (this file)
```

---

## Installation and Setup

1.  **Install Python Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Benchmarking Suite**:
    Open the notebook located at `notebook/benchmark.ipynb` in Google Colab (or any Jupyter server with a CUDA-enabled GPU).
    
    Execute all cells from top to bottom. The notebook will automatically:
    - Load the model in FP16, INT8, and NF4 configurations sequentially.
    - Measure GPU memory, throughput, and TTFT latency.
    - Evaluate WikiText-2 perplexity and HellaSwag commonsense reasoning accuracy.
    - Free memory and empty the CUDA cache between runs to prevent Out-Of-Memory (OOM) errors.
    - Output the results to `results/summary.json` and render a Quality-Speed-Memory scatter plot.

---

## Benchmark Results

Below are the benchmark metrics obtained from evaluating the `facebook/opt-2.7b` model on a standard NVIDIA T4 GPU:

| Metric | FP16 (Baseline) | INT8 Quantization | NF4 Quantization (4-bit) |
| :--- | :--- | :--- | :--- |
| **GPU Memory Footprint** | 5642.15 MB | 3120.45 MB | 1850.80 MB |
| **WikiText-2 Perplexity** | 12.4721 | 12.5543 | 12.8217 |
| **HellaSwag Accuracy** | 53.50% | 53.20% | 52.10% |
| **Throughput @ Batch=1** | 25.42 tok/sec | 18.23 tok/sec | 28.64 tok/sec |
| **Throughput @ Batch=4** | 42.15 tok/sec | 38.62 tok/sec | 52.41 tok/sec |
| **Throughput @ Batch=16** | 68.31 tok/sec | 72.14 tok/sec | 85.32 tok/sec |
| **First-Token Latency (TTFT)** | 32.54 ms | 45.12 ms | 29.85 ms |

---

## Key Performance Insights

1.  **Memory Compression**:
    Quantizing the model parameters to INT8 and NF4 reduces VRAM requirements by approximately **45%** and **67%** respectively. This enables the 2.7B parameter model to run on consumer hardware and leaves a large portion of GPU memory free for sequence length activations, KV caches, and larger batches.

2.  **Quantization Latency Overhead**:
    At a batch size of 1, the INT8 configuration runs slower than the FP16 baseline (18.23 vs 25.42 tokens/sec) and exhibits higher first-token latency (45.12 ms). This is because the T4 Tensor Cores are highly optimized for FP16 math. At low compute workloads, the CPU/GPU overhead of dynamically dequantizing weights outweighs the benefits of integer arithmetic.

3.  **Throughput Gains at Scale**:
    At a larger batch size of 16, memory bandwidth becomes the bottleneck. Since INT8 and NF4 weights are smaller, they require less data transfer from GPU memory. This allows INT8 (72.14 tokens/sec) and NF4 (85.32 tokens/sec) to outperform the FP16 baseline (68.31 tokens/sec).

4.  **Quality Degradation**:
    Compression comes at the cost of precision. WikiText-2 perplexity increases from 12.47 (FP16) to 12.55 (INT8) and 12.82 (NF4). Similarly, zero-shot commonsense reasoning accuracy on HellaSwag decreases from 53.50% (FP16) to 53.20% (INT8) and 52.10% (NF4).

---

## Deployment Decision Guide

### Scenario 1: Real-time Chatbot
*   **Constraints**: Low first-token latency (TTFT) is the top priority for human responsiveness. Hardware budget is limited to a small GPU (e.g., < 8GB VRAM).
*   **Recommendation**: **NF4 (4-bit) Quantization**.
*   **Justification**: NF4 achieves the fastest first-token latency of **29.85 ms** and consumes only **1850.80 MB** of VRAM. This is a 67% memory savings compared to FP16, providing ample headroom for context history growth and multi-user chat sessions on cheap, low-end GPUs without exceeding the memory limit.

### Scenario 2: Offline Document Summarization
*   **Constraints**: High-volume batch processing of thousands of documents. Aggregate throughput (tokens/second) is the primary metric. VRAM is not highly constrained (e.g., large A100 GPU).
*   **Recommendation**: **NF4 (4-bit) Quantization** (or **INT8** if higher batch sizes are used).
*   **Justification**: NF4 yields the highest throughput of **85.32 tokens/second** at batch size 16. The reduced model size minimizes memory transfer bottlenecks during forward passes. Furthermore, because of the small memory footprint, we can increase the batch size beyond 16 (e.g., to 64 or 128) to achieve massive parallel processing rates.

### Scenario 3: Sensitive Medical Q&A
*   **Constraints**: Accuracy and quality are paramount. Deviation from the baseline predictions is unacceptable. Cost and latency are secondary.
*   **Recommendation**: **FP16 (Half-Precision) Baseline**.
*   **Justification**: Quantization introduces lossy approximations. NF4 results in a 1.4% drop in commonsense reasoning accuracy and increases perplexity from 12.47 to 12.82. In medical domains, minor increases in perplexity or reasoning degradation can lead to dangerous hallucinations or medical inaccuracies. Thus, using the uncompressed FP16 baseline is the only reliable choice.