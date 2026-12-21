# qwen4.cu

C++/CUDA inference engine for **Qwen4-35B-A3B (+ 20B Engram)** running on an **8 GB RTX 4060 Laptop GPU**.

## Overview

- **Hot VRAM slab (2.86 GiB):** embeddings, LM head, Hyper-Connection weights, 30 Gated DeltaNet layers, 10 Gated Attention layers, MoE routers, shared experts, and Layer-1 Engram projections.
- **Dynamic VRAM expert cache (1,300 slots):** LRU cache holding active routed MoE experts in a single contiguous VRAM slab.
- **NVMe streaming (`io_uring` + `O_DIRECT`):** cold routed experts and the 10.7 GB Engram/PLE N-gram table stream directly from the 34.7 GB GGUF file into 4 KB-aligned pinned staging buffers, bypassing the Linux page cache.
- **Custom CUDA kernels:** quantized warp-shuffle GEMV (`Q8_0`, `IQ4_NL`, `Q6_K`, `Q4_0`, `BF16`, `F32`), Gated DeltaNet recurrence, Gated GQA with QK-norm + RoPE, 4-lane Hyper-Connections, causal/dilated Conv1D, and top-8 MoE routing.

## Numbers

- **Cold load:** ~3.8 s
- **Decode:** ~9.6 tok/s (~69% expert cache hit rate on cold cache)

