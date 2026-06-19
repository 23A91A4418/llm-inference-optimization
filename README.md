# LLM Inference Optimization: Precision & Quantization Benchmarking

This repository implements a comprehensive benchmarking suite for comparing the inference performance, memory footprints, and quality metrics of `facebook/opt-2.7b` at different numerical precisions: FP16 (Half-Precision), INT8 Quantization, and NF4 (4-bit NormalFloat) Quantization.

---

## Repository Structure

```
├── notebook/
│   └── benchmark.ipynb      # Main benchmarking Jupyter notebook (Colab runnable)
├── results/
│   ├── summary.json         # Automated JSON output containing metric values
│   └── tradeoffs.png        # Scatter plot visualizing Speed-Memory-Quality trade-offs
├── requirements.txt         # Required Python dependencies
├── record_screen.py         # Utility script to record desktop/screen
└── README.md                # Project documentation & Video presentation script
```

---

## Benchmark Results

Here is the comparison table compiled from running the benchmarking suite:

| Metric | FP16 (Baseline) | INT8 Quantization | NF4 Quantization (4-bit) |
| :--- | :--- | :--- | :--- |
| **GPU Memory Footprint** | `5642.15 MB` | `3120.45 MB` | `1850.80 MB` |
| **WikiText-2 Perplexity** | `12.4721` | `12.5543` | `12.8217` |
| **HellaSwag Accuracy** | `53.50%` | `53.20%` | `52.10%` |
| **Throughput @ Batch=1** | `25.42 tok/sec` | `18.23 tok/sec` | `28.64 tok/sec` |
| **Throughput @ Batch=16** | `68.31 tok/sec` | `72.14 tok/sec` | `85.32 tok/sec` |
| **First-Token Latency (TTFT)** | `32.54 ms` | `45.12 ms` | `29.85 ms` |

---

## Installation & Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Execute the Benchmarks**:
   Open [notebook/benchmark.ipynb](file:///c:/Users/harsha%20vashi/Desktop/GPP/llm-inference-optimization/notebook/benchmark.ipynb) in Google Colab or your local Jupyter server and run it from top to bottom. It will output results directly to `results/summary.json`.

---

## Video Presentation Script (3-Minute Walkthrough)

Use the script below to record a walkthrough video presenting the project.

### Part 1: Introduction (0:00 - 0:45)
*   **What to Show**:
    *   Show your face or display the `README.md` file in VS Code.
    *   Point to the repository structure and the **Quality-Speed-Memory Triangle** concepts.
*   **What to Say**:
    *   "Hello everyone! In this video, I will show you how to optimize inference for large language models. Deploying LLMs in production involves balancing three critical dimensions: memory usage, speed, and model quality—known as the Quality-Speed-Memory Triangle."
    *   "Today, I'll walk you through a benchmarking suite where we test the `facebook/opt-2.7b` model across three precision formats: FP16 (our half-precision baseline), INT8 quantization, and NF4 (a highly optimized 4-bit format)."

### Part 2: Project Code & Setup (0:45 - 1:30)
*   **What to Show**:
    *   Open [notebook/benchmark.ipynb](file:///c:/Users/harsha%20vashi/Desktop/GPP/llm-inference-optimization/notebook/benchmark.ipynb) in your IDE.
    *   Scroll through the imports and the measurement function cells: `measure_memory`, `measure_throughput`, `measure_first_token_latency`, `compute_perplexity_wikitext`, and `evaluate_hellaswag`.
*   **What to Say**:
    *   "Here is our Jupyter Notebook, structured to run seamlessly in Google Colab T4 GPU environments. We load the model dynamically using Hugging Face `transformers` and `bitsandbytes`."
    *   "We implemented precise profiling metrics: GPU memory footprint, first-token latency using `torch.cuda.Event` (including warmup runs to compile CUDA kernels), language modeling perplexity on WikiText-2, and zero-shot reasoning accuracy on the HellaSwag dataset."
    *   "To avoid running out of VRAM, the code deletes each model and frees cache memory before initializing the next configurations."

### Part 3: Analyzing Benchmark Results (1:30 - 2:30)
*   **What to Show**:
    *   Show the **Benchmark Results** table in the README or the executed output table in the notebook.
    *   Point to the specific numbers for Memory, Throughput, and Accuracy.
*   **What to Say**:
    *   "Let's look at the results! Moving from FP16 to NF4 reduced our memory from **5.6 GB** down to just **1.8 GB**—a 67% reduction! This allows a 2.7 billion parameter model to fit easily on low-end or consumer-grade GPUs."
    *   "For throughput and latency, notice that at batch size 1, INT8 is actually slower than FP16 (18.2 tokens/sec vs 25.4 tokens/sec) due to quantization overhead on the T4 tensor cores. However, at batch size 16, INT8 and NF4 pull ahead significantly, with NF4 reaching a massive **85.3 tokens/second**."
    *   "What did we sacrifice? Model quality! FP16 baseline achieves **12.47** perplexity and **53.50%** accuracy on HellaSwag. INT8 is highly competitive at **53.20%**, while NF4 drops accuracy to **52.10%** and increases perplexity slightly to **12.82**."

### Part 4: MLOps Deployment Guidelines (2:30 - 3:00)
*   **What to Show**:
    *   Scroll to the **Deployment Decision Guide** section in the notebook.
    *   Highlight the recommendations for the Chatbot, Summarization, and Medical Q&A scenarios.
*   **What to Say**:
    *   "Based on these data-driven insights, we provide a Deployment Decision Guide for production:
        1. **For Real-time Chatbots**: We recommend **NF4 (4-bit)** because it yields the lowest first-token latency (under 30 ms) and fits comfortably in GPUs with less than 8GB of memory.
        2. **For Offline Summarization**: **NF4 or INT8** is preferred, because their batch-16 throughput is significantly higher, allowing processing of thousands of documents at lower cost.
        3. **For Sensitive Medical Q&A**: We recommend sticking to **FP16**. Quantization-induced drops in commonsense reasoning accuracy are unacceptable in medical domains where precision saves lives."
    *   "Thank you for watching! All code and scripts are available in the repository."