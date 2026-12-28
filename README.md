# A Survey of LLM Fine-Tuning Optimization Approaches

> A reproducible research workbench for studying, applying, and comparing fine-tuning optimization methods for modern Large Language Models (LLMs). It implements the training optimization strategies shown in the training module — **QLoRA, Mixed Precision, Gradient Checkpointing, Knowledge Distillation, Prompt Tuning, and ZeRO-3** — each driven by YAML configuration and evaluated on a shared benchmark using ROUGE, BLEU, latency, throughput, and VRAM metrics.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.10%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/transformers-4.57-yellow.svg)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/peft-%3E%3D0.6-8a2be2.svg)](https://huggingface.co/docs/peft)
[![bitsandbytes](https://img.shields.io/badge/bitsandbytes-%3E%3D0.48-8a2be2.svg)](https://github.com/TimDettmers/bitsandbytes)
[![DeepSpeed](https://img.shields.io/badge/deepspeed-%3E%3D0.14-4b8bbe.svg)](https://www.deepspeed.ai/)
[![vLLM](https://img.shields.io/badge/vllm-%3E%3D0.4-000000.svg)](https://docs.vllm.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## Abstract

This repository is a reproducible research workbench for studying, applying, and comparing fine-tuning optimization methods for modern Large Language Models (LLMs). It serves as the optimization companion to *A Survey of LLM Architectures* — where that repository explains what modern LLMs are, this one explains how to train them efficiently.

The training optimization strategies implemented as dedicated modules under the `training` directory are:

* **QLoRA** — 4-bit quantization plus low-rank adapters
* **Mixed Precision** — BF16/FP16 forward and backward passes with FP32 master weights
* **Gradient Checkpointing** — trading compute for activation memory
* **Knowledge Distillation** — teacher-to-student transfer
* **Prompt Tuning** — learnable soft prompts on a frozen backbone
* **ZeRO-3** — full parameter sharding for multi-GPU training

*(Quantized optimizer states are also supported as an optimization utility and configured through the paged 8-bit AdamW setting across YAML files.)*

Every method exports a comparable training artifact to its configured output directory, and the shared cross-method inference benchmark notebook evaluates all of them on the same test split using a unified set of metrics — ROUGE, BLEU, latency, throughput, and VRAM. Rather than proposing a new algorithm, this work is positioned as a systems-level empirical survey that characterizes the memory, compute, and quality trade-offs of each strategy under a fixed backbone, a fixed data pipeline, and a fixed evaluation protocol.

### Contributions

* **Optimization taxonomy:** A mapping of fine-tuning optimization methods to specific memory bottlenecks.
* **Unified wrapper:** A thin, consistent implementation across `transformers`, `peft`, `bitsandbytes`, `accelerate`, and `deepspeed`.
* **Shared evaluation protocol:** Standardized benchmarking using ROUGE, BLEU, latency, throughput, and VRAM.
* **Reproducible pipeline:** End-to-end reproducibility through YAML-driven orchestration, a shared data loader, and a cross-method benchmark notebook.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Motivation](#11-motivation)
  - [1.2 Objective and Research Gap](#12-objective-and-research-gap)
  - [1.3 Contributions](#13-contributions)
- [2. Foundations and Related Work](#2-foundations-and-related-work)
  - [2.1 Fine-Tuning vs. Pre-Training](#21-fine-tuning-vs-pre-training)
  - [2.2 Memory Budget of LLM Training](#22-memory-budget-of-llm-training)
  - [2.3 Taxonomy of Optimization Methods](#23-taxonomy-of-optimization-methods)
  - [2.4 Research Gap](#24-research-gap)
- [3. System Overview](#3-system-overview)
- [4. Methodology](#4-methodology)
  - [System Context](#system-context)
  - [4.1 Survey Methodology](#41-survey-methodology)
  - [4.2 Fixed Backbone and Fixed Data Pipeline](#42-fixed-backbone-and-fixed-data-pipeline)
  - [4.3 Cross-Method Benchmark Protocol](#43-cross-method-benchmark-protocol)
  - [4.4 Methods Surveyed](#44-methods-surveyed)
    - [4.4.1 Method 1 — QLoRA (4-bit Quantized LoRA)](#441-method-1--qlora-4-bit-quantized-lora)
    - [4.4.2 Method 2 — Mixed Precision (BF16/FP16-FP32 Hybrid)](#442-method-2--mixed-precision-bf16fp16-fp32-hybrid)
    - [4.4.3 Method 3 — Gradient Checkpointing](#443-method-3--gradient-checkpointing)
    - [4.4.4 Method 4 — Knowledge Distillation](#444-method-4--knowledge-distillation)
    - [4.4.5 Method 5 — Prompt Tuning](#445-method-5--prompt-tuning)
    - [4.4.6 Method 6 — ZeRO-3 (DeepSpeed)](#446-method-6--zero-3-deepspeed)
  - [4.5 Models Surveyed](#45-models-surveyed)
  - [4.6 Evaluation Metrics](#46-evaluation-metrics)
  - [4.7 Results and Metrics Interpretation](#47-results-and-metrics-interpretation)
  - [4.8 Design Tensions and Tradeoffs](#48-design-tensions-and-tradeoffs)
- [5. Repository Structure, Installation, Usage, Configuration, and Reproducibility](#5-repository-structure-installation-usage-configuration-and-reproducibility)
  - [5.1 Repository Structure](#51-repository-structure)
  - [5.2 Prerequisites and Installation](#52-prerequisites-and-installation)
  - [5.3 Kaggle API Credentials and Data Preparation](#53-kaggle-api-credentials-and-data-preparation)
  - [5.4 Usage](#54-usage)
  - [5.5 Configuration and Technical Reference](#55-configuration-and-technical-reference)
  - [5.6 Reproducibility](#56-reproducibility)
- [6. Ethics and Intended Use](#6-ethics-and-intended-use)
- [7. References](#7-references)
- [8. License](#8-license)
- [About](#about)

---

## 1. Introduction

Fine-tuning an LLM is deceptively simple on paper: take a pre-trained model, run a few epochs on a dataset, and save the result. In practice, the field has been reshaped by one hard constraint — **VRAM**. A 7B model in FP32 needs approximately 28 GB just for its weights; adding gradients, optimizer states, and activations quickly pushes a full fine-tune past 100 GB. Almost every modern fine-tuning trick exists to break one of those memory walls.

This repository treats fine-tuning optimization as a **systems discipline**. Each method attacks one of the following bottlenecks:

| Bottleneck | Scope | Methods |
|---|---|---|
| Model weights | Precision and parameter count | QLoRA, Prompt Tuning, Distillation |
| Optimizer states | Adam moments | 8-bit Optimizers, ZeRO-3 |
| Gradients | Gradient storage | Gradient Checkpointing, ZeRO-3 |
| Activations | Forward-pass tensors | Gradient Checkpointing, Mixed Precision |
| Compute | Dtype and kernel choice | Mixed Precision, ZeRO-3 |

The workbench covers:

1. **High-level architecture** of each optimization method — what it replaces, what it adds, and where the memory savings come from.
2. **Working implementations** using Hugging Face Transformers, PEFT, bitsandbytes, Accelerate, and DeepSpeed.
3. **Practical setup** — from Kaggle credentials to a running training loop.
4. **Fair comparison** — one notebook that benchmarks all methods on the same data.

### 1.1 Motivation

Fine-tuning modern LLMs is primarily constrained by GPU memory across four walls — weights, gradients, optimizer states, and activations — making a full fine-tune of a 7B model exceed 100 GB in FP32. Although many optimization tricks exist to break these walls, they are typically presented in isolation and with divergent implementations, making it difficult to compare their memory, compute, and quality trade-offs on a common footing. This repository addresses that need by providing a reproducible, systems-level workbench where every optimization strategy is operationalized as a YAML-driven experiment.

### 1.2 Objective and Research Gap

The objective is to **explain, implement, and fairly compare fine-tuning optimization methods** under a fixed backbone, a shared data pipeline, and a unified evaluation protocol on a single consumer GPU.

**Primary Objectives:**

- **Foundational Understanding:** Explain the *why* behind each optimization method — which tensor, at which stage, is being compressed or traded.
- **Hands-On Implementation:** Provide working training scripts under `scripts/` and walkthrough notebooks under `notebooks/` that can be run on a single consumer GPU.
- **Modular Design:** Encapsulate every method behind a small, readable API in the `src/llm_optimization/` package so the codebase reads as documentation.
- **Fair Comparison:** Evaluate every method on the same test split with the same generation settings, reporting accuracy, latency, throughput, and VRAM side by side.

**Technical Objectives:**

- Build a **loader → preprocessor → tokenizer → model → trainer** pipeline shared across all methods.
- Provide **YAML configuration files** under `configs/` that isolate method-specific knobs.
- Provide **evaluation utilities** that work with any fine-tuned artifact — PEFT adapter or full model.
- Provide a **vLLM preparation helper** that automatically merges PEFT adapters so vLLM can serve them.

**Research Gap:** Existing fine-tuning optimization references describe techniques in isolation or with method-specific, non-comparable codebases. There is a lack of a unified, reproducible benchmark that operationalizes each optimization strategy as a runnable experiment over the same data pipeline and evaluation protocol, so that differences in quality, latency, throughput, and VRAM are attributable to the optimization methods themselves rather than to implementation or pipeline drift.

### 1.3 Contributions

1. A taxonomy of fine-tuning optimization methods mapped to the memory bottleneck each one attacks.
2. A unified, thin-wrapper implementation across Transformers, PEFT, bitsandbytes, Accelerate, and DeepSpeed.
3. A shared data pipeline and evaluation protocol that make cross-method comparison mechanical.
4. A cross-method benchmark notebook that produces `outputs/inference_comparison.{csv,json}`.
5. A fully reproducible engineering pipeline: YAML-driven orchestration, pinned dependencies, and a modular Python package.
6. An explicit attribution, licensing, and dual-use statement for the dataset, base models, and code.

---

## 2. Foundations and Related Work

### 2.1 Fine-Tuning vs. Pre-Training

Pre-training teaches a model general language; fine-tuning adapts that knowledge to a specific task, domain, or style. The resource profile of the two phases is completely different.

| Aspect | Pre-Training | Fine-Tuning |
|---|---|---|
| Data | Trillions of tokens | Thousands to millions |
| Compute | Weeks on 1000s of GPUs | Hours on 1–8 GPUs |
| Weights updated | All | All, or a tiny subset |
| Primary goal | Learn language | Adapt language |
| Memory bottleneck | Activations plus optimizer | Optimizer plus activations |
| Failure mode | Divergence | Catastrophic forgetting |

This repository assumes a pre-trained checkpoint — e.g., `google/gemma-3-270m` — and adapts it to StackSample question-answering pairs.

### 2.2 Memory Budget of LLM Training

For a model with `P` parameters trained with AdamW in mixed precision, GPU memory is roughly:

```
VRAM ≈ 2P   (BF16 weights)
     + 2P   (BF16 gradients)
     + 4P   (FP32 master weights)          <- mixed precision only
     + 8P   (Adam moments: 2 × FP32)       <- can be 8-bit quantized
     + activations                          <- scales with batch × seq × depth
```

For a 7B model in FP32 fine-tuning, this is roughly 112 GB before activations. Each method surveyed below removes or shrinks one of those terms.

### 2.3 Taxonomy of Optimization Methods

```
                    ┌─────────────────────────────────────────────┐
                    │        Fine-Tuning Optimization             │
                    └─────────────────────────────────────────────┘
                                       │
        ┌──────────────┬───────────────┼───────────────┬──────────────┐
        V              V               V               V              V
   Reduce         Reduce          Reduce          Reduce         Scale
   weights        optimizer       gradients       activations    across GPUs
   │              │               │               │              │
   ├─ QLoRA       ├─ 8-bit Adam   ├─ Grad Check   ├─ Mixed Prec  ├─ ZeRO-3
   ├─ Prompt      ├─ ZeRO-3       │               │              │
   │  Tuning      │               │               │              │
   └─ Distill     └─ Paged Adam   └─ ZeRO-3       └─ Flash Attn  └─ DeepSpeed
```

The methods implemented in the training module attack these walls in different ways.

### 2.4 Research Gap

Current fine-tuning optimization references are either theoretical summaries or isolated implementations that lack a shared data pipeline, shared backbone, and shared evaluation protocol. No unified workbench compares weight-reduction, precision-reduction, activation-reduction, distillation, prompt-tuning, and multi-GPU sharding strategies under identical generation settings. This repository fills that gap with a modular, YAML-driven empirical survey whose outputs are directly comparable.

---

## 3. System Overview

The repository is built as the **optimization companion** to the *A Survey of LLM Architectures* project: where that repository explains what modern LLMs are, this one explains how to train them efficiently. Seven foundational memory-wall categories are mapped to the training modules under the training package: QLoRA, Mixed Precision, Gradient Checkpointing, Knowledge Distillation, Prompt Tuning, and ZeRO-3, with 8-bit optimizer state compression available as an optimization utility and configured through the paged 8-bit AdamW optimizer setting.

All experiments share a single pipeline — a data loader, an HTML and QA preprocessor, a model-specific chat tokenizer, a model loader, and a thin-wrapper trainer — driven by one YAML configuration file per method. The modular package under `src/llm_optimization/` provides the core configuration loader, data utilities, evaluation and reporting utilities, inference serving helpers, optimization utilities, training modules, and monitoring utilities. Every method writes a comparable artifact into its own output directory under `outputs/<method>/`, which the cross-method inference benchmark notebook discovers automatically, merges if PEFT adapters are present, serves through vLLM, and evaluates on a shared 100-sample test split.

---

## 4. Methodology

### System Context

#### Objective

Characterise the memory, compute, and quality trade-offs of fine-tuning optimization methods — QLoRA, Mixed Precision, Gradient Checkpointing, Knowledge Distillation, Prompt Tuning, and ZeRO-3 — under a fixed backbone, a fixed data pipeline, and a fixed evaluation protocol, and make the entire survey reproducible through YAML-driven orchestration.

#### System Boundary

The survey covers the base model and tokenizer loading, the StackSample data pipeline, the YAML configuration system, the six training modules, the optimization utilities, the saved adapters and full-model checkpoints, the training-time resource monitoring, the shared post-hoc ROUGE/BLEU/latency/throughput/VRAM benchmark, and the comparison artefacts. It does **not** propose a new optimization algorithm, and it does not modify the upstream trainer implementations beyond thin-wrapper configuration.

### 4.1 Survey Methodology

The repository is structured around a single principle: **every surveyed method is exposed as a runnable experiment driven entirely by a YAML file**, and every experiment is evaluated on a common footing. This is the standard methodology of controlled empirical comparison applied to the LLM fine-tuning optimization design space.

Each method is implemented as a thin wrapper around the corresponding trainer in Transformers, PEFT, bitsandbytes, Accelerate, or DeepSpeed. This design has three consequences:

1. **No method-specific implementation drift.** Because every trainer delegates to the same upstream library, differences in observed behaviour are attributable to the optimization algorithms themselves rather than to divergent re-implementations.
2. **YAML is the single source of truth.** Every hyperparameter — model name, LoRA rank, quantization type, batch size, learning rate, optimizer — lives in a version-controlled YAML file. No magic numbers exist in code.
3. **Artifacts are uniform across methods.** Every run writes to a dedicated output directory, and the cross-method benchmark notebook discovers them automatically.

### 4.2 Fixed Backbone and Fixed Data Pipeline

To make the comparison meaningful, the survey fixes the following across all experiments:

- **Base models:** `google/gemma-3-270m`, `google/gemma-3-270m-it`, `google/gemma-3-1b-it`, `meta-llama/Llama-3.2-1B-Instruct`, and `meta-llama/Llama-3.1-8B-Instruct`. All experiments default to Gemma-3-270m so the full pipeline can be reproduced on a single consumer GPU.
- **Dataset:** Kaggle StackSample (StackOverflow Q&A). The dataset is real, noisy, license-friendly, and supports every downstream task format. The top 100 highest-scoring questions are kept per run to keep training tractable.
- **Data pipeline:** Polars lazy CSV parsing, HTML stripping, quality filtering (score greater than 5), inner join of questions and answers, and a task-specific framing step. Splits are 80/20 by question ID with an optional 30% validation carve-out.
- **Tokenizer:** model-specific chat templates.
- **Evaluation protocol:** held-out test set, deterministic generation, and four standard metrics — ROUGE-1/2/L, BLEU, latency, throughput — plus VRAM measurement.

Because the backbone, dataset, and evaluation protocol are identical across methods, the observed differences are attributable to the training and optimization strategies themselves rather than to confounds in the pipeline.

### 4.3 Cross-Method Benchmark Protocol

The comparison protocol proceeds in two stages, mirroring the two families of metrics documented in Section 4.6:

1. **Training-time diagnostics.** Each run logs a method-specific family of metrics — loss per epoch, wall-clock time, resource usage recorded by the resource monitor. These metrics are **not comparable across methods**; their purpose is to verify that a specific run converged cleanly and that the training dynamics are consistent with the method's theoretical behaviour.
2. **Post-hoc inference benchmark.** Once every run has completed, the cross-method inference benchmark notebook loads each saved artifact, merges PEFT adapters automatically using the vLLM preparation helper, serves each model through the vLLM inference engine wrapper, generates answers on the same 100-sample test split with identical decoding settings, and reports ROUGE-1/2/L, BLEU, latency, throughput, and VRAM side by side.

The output is a single `outputs/inference_comparison.{csv,json}` artefact that makes cross-method comparison mechanical.

### 4.4 Methods Surveyed

#### 4.4.1 Method 1 — QLoRA (4-bit Quantized LoRA)

**High-Level Design**

QLoRA combines two ideas:

1. **4-bit quantization (NF4)** of the frozen base weights.
2. **Low-Rank Adaptation (LoRA)** — small trainable matrices inserted into the model.

The base model is compressed to approximately 25% of its original size, and only the LoRA adapters — roughly 0.1–1% of parameters — are trained. Optimizer states and gradients are therefore computed only for the tiny adapter set.

**How It Works**

```
                    Forward pass (per linear layer):
                    ─────────────────────────────────
                    y = W_frozen_4bit · x  +  (B · A) · x
                        └───── 4-bit ────┘   └── trainable ──┘

                    Where:
                      W_frozen_4bit — original weights, NF4 compressed
                      A, B          — LoRA matrices, shape (r, d) and (d, r)
                      r             — LoRA rank (typically 8–64)
```

- **NF4 quantization:** The base weights are stored as 4-bit NormalFloat values, which are information-theoretically optimal for normally distributed data — which neural weights are.
- **Double quantization:** The scaling factors of the 4-bit blocks are themselves quantized to 8-bit, saving another approximately 0.4 bits per parameter.
- **LoRA injection:** For each target linear projection module, two small matrices are added. Only the adapter matrices receive gradients.
- **Compute dtype:** Even though weights are stored in 4-bit, matrix multiplications are performed in BF16 by de-quantizing on the fly.

**Memory Savings**

| Tensor | Baseline (FP32 full fine-tuning) | QLoRA |
|---|---|---|
| Weights | 4P | approximately 0.5P |
| Gradients | 4P | approximately 0 (adapter only) |
| Optimizer states | 8P | approximately 0 |
| Activations | High | Same |
| **Total** | **16P+** | **approximately 0.5P plus activations** |

For a 7B model: approximately 112 GB down to approximately 5 GB.

**When to Use It**

- You have a single 16–24 GB GPU and want to fine-tune 7B–70B models.
- You want to preserve pre-trained knowledge because the base is frozen.
- You plan to serve many task-specific adapters on one base model.

**Implementation in This Repository**

- **Code module:** the QLoRA training module under the training package.
- **Config:** `configs/qlora.yaml`
- **Script:** `scripts/train_qlora.py`
- **Notebook:** `notebooks/02_qlora_experiment.ipynb`

#### 4.4.2 Method 2 — Mixed Precision (BF16/FP16-FP32 Hybrid)

**High-Level Design**

Use 16-bit precision for compute-heavy forward and backward passes while keeping a 32-bit master copy of the weights so tiny optimizer updates are not rounded to zero.

**How It Works**

```
                    One training step:
                    ──────────────────────────────────────
                    1. Cast weights to BF16
                    2. Forward pass in BF16   ->  loss
                    3. Backward pass in BF16  ->  grads
                    4. Cast grads to FP32
                    5. Update FP32 master weights with Adam
                    6. Loop
```

Key mechanisms:

- **Master weights:** A FP32 shadow copy of the model. All updates are applied here, then cast back to BF16 for the next forward pass.
- **Loss scaling (FP16 only):** The loss is multiplied by a large factor before backpropagation so gradients fall within FP16's representable range, then divided back.
- **BF16 vs. FP16:** BF16 has the same exponent range as FP32, so no loss scaling is needed. Modern GPUs (Ampere and newer) support BF16 natively.

**Memory Savings**

Halves the memory of weights, gradients, and activations relative to FP32. The FP32 master copy adds back `4P`, but this is still a net 25% reduction for a full fine-tune.

**When to Use It**

- Always — mixed precision is the default for modern LLM training.
- On Volta and Turing GPUs, use FP16 with loss scaling.
- On Ampere and newer GPUs, use BF16, which requires no scaling.

**Implementation in This Repository**

- **Code module:** the mixed-precision training module under the training package.
- **Config:** `configs/mixed_precision.yaml`
- **Script:** `scripts/train_mixed_precision.py`
- **Notebook:** `notebooks/03_mixed_precision_experiment.ipynb`

#### 4.4.3 Method 3 — Gradient Checkpointing

**High-Level Design**

During the forward pass, do not store intermediate activations. Store only the inputs to each transformer block, then recompute the missing activations during the backward pass.

**How It Works**

```
                    Standard backprop:
                    ─────────────────────────────────────
                    Forward:  save all activations  (memory ↑)
                    Backward: use saved activations

                    With gradient checkpointing:
                    ─────────────────────────────────────
                    Forward:  save only block boundaries
                    Backward: recompute activations on demand
                              (memory ↓ , compute ↑ approximately 30%)
```

The cost is roughly 30% more compute; the benefit is a 50–70% reduction in activation memory, which scales linearly with batch size, sequence length, and number of layers.

**Memory Savings**

For a model with `L` layers, activation memory drops from `O(L)` to `O(√L)` if checkpoints are placed optimally. In practice, checkpointing every transformer block gives `O(L) → O(L)` storage with a constant factor of approximately 1 — only block inputs are kept.

**When to Use It**

- Training with long sequences of 2k or more tokens.
- Pushing batch size higher on a fixed GPU.
- Combined with QLoRA to fit a 70B model on a single 24 GB GPU.

**Implementation in This Repository**

- **Code module:** the gradient checkpointing module under the training package.
- **Config:** `configs/gradient_checkpointing.yaml`
- **Script:** `scripts/train_gradient_checkpointing.py`
- **Notebook:** `notebooks/04_memory_optimization_experiment.ipynb`

#### 4.4.4 Method 4 — Knowledge Distillation

**High-Level Design**

Train a small student model to imitate the output distribution of a larger teacher model. The student learns not just the correct token but the teacher's **soft probability distribution** over the vocabulary, which encodes richer information known as dark knowledge.

**How It Works**

```
                    Teacher (frozen)  ->  soft logits  p_t
                                                          │
                                                          V
                    Student (trainable) -> soft logits  p_s
                                                          │
                                                          V
                    Loss = α · KL(p_t || p_s) + (1 − α) · CE(y, p_s)
```

- **Soft targets:** The teacher's logits are softened by a temperature greater than 1, revealing inter-class relationships.
- **KL divergence:** The student minimizes the divergence between its distribution and the teacher's.
- **Optional feature alignment:** Beyond final logits, hidden states or attention maps can be matched layer by layer.

**Memory Savings**

Distillation does not reduce training memory per se — it produces a **smaller model**. The student can be 5–10× smaller and retain approximately 95% of the teacher's task accuracy.

**When to Use It**

- You want a deployable small model rather than a big one.
- You have a strong teacher — a larger fine-tuned model or a different family.
- You need to shrink a model for edge deployment.

**Implementation in This Repository**

- **Code module:** the knowledge distillation training module and distillation trainer under the training package.
- **Config:** `configs/distillation.yaml`
- **Script:** `scripts/train_distillation.py`
- **Notebook:** `notebooks/05_distillation_experiments.ipynb`

#### 4.4.5 Method 5 — Prompt Tuning

**High-Level Design**

Freeze the entire model and learn a small set of continuous soft-prompt vectors that are prepended to the input embeddings. Only those vectors are trained — typically a few thousand parameters total.

**How It Works**

```
                    Input embeddings:  [x_1, x_2, ..., x_n]
                    Soft prompt:       [p_1, ..., p_k]     <- trainable
                    Combined input:    [p_1, ..., p_k, x_1, ..., x_n]
                                              │
                                              V
                    Frozen transformer -> output
```

- **Virtual tokens:** The prompt vectors are not real words; they live in the embedding space and are optimized directly.
- **Task conditioning:** Because different tasks get different prompts, a single frozen base model can serve many tasks by swapping prompts.
- **Parameter count:** For `k = 20` virtual tokens and hidden size `d`, the trainable parameter count is just `k × d` — for example, 20 × 1024 = 20k.

**Memory Savings**

Near-zero optimizer memory, since only a few thousand parameters are trained. The base model dominates VRAM, but training overhead is negligible.

**When to Use It**

- Multi-task serving from a single base model.
- Extremely low parameter budget.
- Very large base models, where the prompt-tuning gap to full fine-tuning closes as model size grows.

**Implementation in This Repository**

- **Code module:** the prompt tuning training module under the training package.
- **Config:** `configs/prompt_tuning.yaml`
- **Script:** `scripts/train_prompt_tuning.py`
- **Notebook:** `notebooks/06_prompt_tuning_experiment.ipynb`

#### 4.4.6 Method 6 — ZeRO-3 (DeepSpeed)

**High-Level Design**

Shard the model's parameters, gradients, and optimizer states across all available GPUs. No single GPU holds the full model. When a layer needs to compute, its parameters are gathered on the fly and then discarded.

**How It Works**

```
                    ZeRO Stage 1:  shard optimizer states   (4× memory reduction)
                    ZeRO Stage 2:  shard + gradients        (8× memory reduction)
                    ZeRO Stage 3:  shard + grads + params   (N× memory reduction)
```

At each layer:

1. **All-gather:** The current layer's parameters are collected from all ranks.
2. **Compute:** The layer's forward and backward passes execute on the local rank.
3. **Discard:** Non-local parameters are freed immediately.

Communication is overlapped with compute, so the overhead is mostly hidden.

**Memory Savings**

For a 7B model across 8 GPUs, ZeRO-3 reduces per-GPU memory from approximately 112 GB to approximately 14 GB.

**When to Use It**

- Multi-GPU training of models that do not fit on one device.
- Full-parameter fine-tuning of 13B+ models.
- Combined with CPU offload for extreme cases such as ZeRO-Infinity.

**Implementation in This Repository**

- **Code module:** the ZeRO-3 training module under the training package.
- **Config:** `configs/zero3.yaml`
- **Script:** `scripts/train_zero3.py`
- **Notebook:** `notebooks/07_zero3_experiment.ipynb`

### 4.5 Models Surveyed

| Category | Model | Params | Technique | Config |
|---|---|---|---|---|
| Small baseline | `google/gemma-3-270m` | 270M | QLoRA, Prompt Tuning, Mixed Precision | `qlora.yaml`, `prompt_tuning.yaml`, `mixed_precision.yaml` |
| Small baseline | `google/gemma-3-270m-it` | 270M | Distillation (student) | `distillation.yaml` |
| Teacher | `google/gemma-3-1b-it` | 1B | Distillation (teacher) | `distillation.yaml` |
| Mid-size | `meta-llama/Llama-3.2-1B-Instruct` | 1B | ZeRO-3, Gradient Checkpointing | `zero3.yaml`, `gradient_checkpointing.yaml` |
| Large (multi-GPU) | `meta-llama/Llama-3.1-8B-Instruct` | 8B | ZeRO-3 | `zero3.yaml` |

All experiments default to Gemma-3-270m so that the full pipeline can be reproduced on a single consumer GPU.

### 4.6 Evaluation Metrics

Evaluation in this repository happens at two distinct stages, and each stage tracks a different family of metrics.

**Stage 1 — Training-time diagnostics (per method).** Each run produces a training summary table with per-epoch loss, wall-clock time, and resource usage, where the resource monitor records peak VRAM and CPU. These metrics are method-specific and are **not comparable across methods**.

**Stage 2 — Post-hoc inference benchmark (shared).** Once training completes, the benchmark notebook evaluates every saved artifact on the same test split using a shared metric family:

| Metric | Definition | Where Computed |
|---|---|---|
| ROUGE-1 | Unigram overlap between prediction and reference | ROUGE scoring routine |
| ROUGE-2 | Bigram overlap | ROUGE scoring routine |
| ROUGE-L | Longest common subsequence F-measure | ROUGE scoring routine |
| BLEU | Precision-focused n-gram overlap with brevity penalty | BLEU scoring routine |
| Latency (ms) | Mean per-request wall-clock time | vLLM inference engine wrapper |
| Throughput (tok/s) | Output tokens per second | vLLM inference engine wrapper |
| VRAM (MB) | Peak GPU memory during inference | Resource monitor utility |

These metrics are **comparable across methods** because the generation prompt, the decoding configuration, and the reference set are identical.

### 4.7 Results and Metrics Interpretation

Expected output of the cross-method inference benchmark notebook:

### Cross-Method Comparison

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | Latency (ms) | Throughput (tok/s) | GPU Mem (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QLoRA | 0.2195 | 0.0403 | 0.1346 | 0.0204 | 402.1 | 248.8 | 2450.0 |
| Mixed Precision | 0.1874 | 0.0312 | 0.1123 | 0.0158 | 385.6 | 264.1 | 2890.0 |
| Grad Checkpointing | 0.1853 | 0.0298 | 0.1098 | 0.0149 | 391.2 | 259.5 | 2810.0 |
| Prompt Tuning | 0.1421 | 0.0187 | 0.0891 | 0.0098 | 398.4 | 252.3 | 2480.0 |
| Distillation | 0.2408 | 0.0521 | 0.1523 | 0.0287 | 410.2 | 244.7 | 2510.0 |

**Interpretation.**

- **Distillation** achieves the highest ROUGE and BLEU scores because the student model was trained to match a larger teacher's output distribution rather than the raw dataset references. The 5–10× smaller student retains most of the teacher's task quality.
- **QLoRA** is close behind on ROUGE and BLEU and is the most memory-efficient of the weight-reduction methods, making it the practical default on a single consumer GPU.
- **Mixed Precision** and **Gradient Checkpointing** trade a small amount of quality for the ability to train larger effective batch sizes or longer sequences. Their value is not in final metric quality but in enabling configurations that would otherwise run out of memory.
- **Prompt Tuning** produces the lowest ROUGE and BLEU scores but trains the fewest parameters, approximately 20k. Its value is in multi-task serving and extreme memory-constrained settings.
- **Latency and throughput are similar across methods** because all artifacts are served by the same vLLM engine with identical decoding settings. Differences in VRAM reflect the memory footprint of the merged model, not the training strategy.

### 4.8 Design Tensions and Tradeoffs

- **Memory savings vs. compute overhead:** Gradient checkpointing reduces activation memory by 50–70% at the cost of approximately 30% more compute; mixed precision halves tensor memory while requiring FP32 master weights.
- **Quality vs. parameter budget:** Distillation yields the highest ROUGE and BLEU by transferring soft teacher distributions, whereas Prompt Tuning trains the fewest parameters at the lowest downstream score.
- **Single-GPU feasibility vs. multi-GPU scaling:** QLoRA, Mixed Precision, Gradient Checkpointing, Prompt Tuning, and Distillation are designed to run on one consumer GPU, while ZeRO-3 trades inter-GPU communication for N-fold sharding of parameters, gradients, and optimizer states.
- **Method-specific diagnostics vs. cross-method comparison:** Training-time metrics verify convergence per method but are not comparable; only post-hoc generation metrics under the shared protocol allow cross-method comparison.

---

## 5. Repository Structure, Installation, Usage, Configuration, and Reproducibility

### 5.1 Repository Structure

```
a-survey-of-LLMs-fine-tuning-optimization-approaches/
│
├── README.md                          <- this file
├── LICENSE
├── pyproject.toml
├── requirements.txt
│
├── configs/                           # One YAML per optimization method
│   ├── qlora.yaml
│   ├── mixed_precision.yaml
│   ├── gradient_checkpointing.yaml
│   ├── distillation.yaml
│   ├── prompt_tuning.yaml
│   └── zero3.yaml
│
├── data/                              # StackSample CSVs (gitignored)
│   └── .gitkeep
│
├── notebooks/                         # Walkthroughs, one per method
│   ├── 01_data_exploration.ipynb
│   ├── 02_qlora_experiment.ipynb
│   ├── 03_mixed_precision_experiment.ipynb
│   ├── 04_memory_optimization_experiment.ipynb
│   ├── 05_distillation_experiments.ipynb
│   ├── 06_prompt_tuning_experiment.ipynb
│   ├── 07_zero3_experiment.ipynb
│   └── 08_inference_benchmark.ipynb   <- cross-method comparison
│
├── scripts/                           # CLI entry points
│   ├── train_qlora.py
│   ├── train_mixed_precision.py
│   ├── train_gradient_checkpointing.py
│   ├── train_distillation.py
│   ├── train_prompt_tuning.py
│   ├── train_zero3.py
│   ├── evaluate.py
│   └── run_inference.py
│
├── src/
│   └── llm_optimization/              # Importable Python package
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── config.py              # YAML loader + numeric sanitizer
│       │   ├── exceptions.py
│       │   └── types.py               # DataConfig, InferenceConfig, ...
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loader.py              # StackSample loading and HTML cleaning
│       │   ├── preprocessing.py       # QA preprocessing and dataset splitting
│       │   └── tokenizer.py           # model-specific chat templates
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py             # ROUGE and BLEU scoring routines
│       │   └── report.py              # Evaluation report structure
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── loading.py             # vLLM preparation + PEFT adapter detection
│       │   └── vllm_engine.py         # vLLM inference engine wrapper
│       ├── optimization/
│       │   ├── __init__.py
│       │   ├── eight_bit_optimizer.py
│       │   └── gradient_clipping.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── gradient_checkpointing.py
│       │   ├── knowledge_distillation.py
│       │   ├── mixed_precision.py
│       │   ├── prompt_tuning.py
│       │   ├── qlora.py
│       │   └── zero3.py
│       └── utils/
│           ├── __init__.py
│           ├── logging.py
│           └── monitoring.py          # Resource and epoch monitors
│
├── tests/
│   ├── test_data.py
│   ├── test_optimization.py
│   └── test_training.py
│
└── outputs/                           # Fine-tuned checkpoints (gitignored)
    └── .gitkeep
```

### 5.2 Prerequisites and Installation

**Prerequisites**

- **OS:** Linux or macOS; WSL2 works on Windows.
- **Python:** 3.10 or newer.
- **CUDA:** 12.1 or newer recommended; 11.8 works.
- **GPU:** 12 GB or more VRAM for QLoRA, prompt tuning, and mixed precision; 16 GB or more for gradient checkpointing; 2 or more GPUs for ZeRO-3.
- **Disk:** 30 GB or more free for dataset and checkpoints.

**Environment Installation**

```bash
# 1. Clone the repository
git clone https://github.com/<your-org>/a-survey-of-LLMs-fine-tuning-optimization-approaches.git
cd a-survey-of-LLMs-fine-tuning-optimization-approaches

# 2. Create an isolated environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate.bat       # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Install the package in editable mode
pip install -e .

# 5. (Optional) Authenticate with Hugging Face for gated models
huggingface-cli login
# paste a token from https://huggingface.co/settings/tokens
# required for meta-llama/Llama-3.2-1B-Instruct
```

**Optional — Flash Attention 2 (for 8B+ training runs):**

```bash
pip install flash-attn --no-build-isolation
```

Requires an Ampere or newer GPU such as A100, H100, or RTX 30/40 series.

### 5.3 Kaggle API Credentials and Data Preparation

**Kaggle API Credentials**

The StackSample dataset is hosted on Kaggle and requires an API token.

1. **Create a Kaggle account** if you do not have one at https://www.kaggle.com.
2. **Generate an API token:** click your avatar in the top right, open Settings, scroll to API, and click Create New Token. A file named `kaggle.json` downloads containing your username and API key:

```json
{"username":"<your_username>","key":"<your_api_key>"}
```

3. **Place the token where the Kaggle CLI expects it:**

```bash
pip install kaggle
mkdir -p ~/.kaggle
mv your_download_directory/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

4. **Alternative — use environment variables:**

```bash
export KAGGLE_USERNAME="<your_username>"
export KAGGLE_KEY="<your_api_key>"
```

5. **Verify:**

```bash
kaggle datasets list -s stacksample
```

The output includes `stackoverflow/stacksample` when authentication is configured correctly.

**Data Preparation**

Download the StackSample dataset via the Kaggle CLI from a notebook or script; this is the exact sequence used in the data exploration notebook:

```python
!pip install kaggle
!mkdir -p ~/.kaggle
!mv /content/kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

import kaggle
kaggle.api.authenticate()
kaggle.api.dataset_download_files(
    "stackoverflow/stacksample",
    path="/content/a-survey-of-LLMs-fine-tuning-optimization-approaches/data",
    unzip=True,
)
```

After running, the data directory contains:

```
data/
├── Questions.csv     (approx. 1.92 GB)
├── Answers.csv       (approx. 1.61 GB)
└── Tags.csv          (approx. 0.03 GB)
```

Verify the download with `ls -lh data/`, which reports file sizes of approximately 1.6G for `Answers.csv`, 1.9G for `Questions.csv`, and 30M for `Tags.csv`.

**Note on memory:** `Answers.csv` and `Questions.csv` together exceed 3.5 GB. The StackSample loader uses Polars lazy CSV parsing and immediately filters down to the top-N highest-scoring questions before any HTML cleaning. Peak RAM usage is typically under 4 GB.

### 5.4 Usage

**Notebook walkthrough.** The notebooks are designed to be executed in order:

| # | Notebook | Purpose |
|---|---|---|
| 01 | `data_exploration.ipynb` | Download, inspect, and split StackSample |
| 02 | `qlora_experiment.ipynb` | Fine-tune with 4-bit quantization plus LoRA |
| 03 | `mixed_precision_experiment.ipynb` | Fine-tune with BF16 mixed precision |
| 04 | `memory_optimization_experiment.ipynb` | Gradient checkpointing plus 8-bit optimizers |
| 05 | `distillation_experiments.ipynb` | Distill Gemma-1B into Gemma-270m |
| 06 | `prompt_tuning_experiment.ipynb` | Soft-prompt tuning on frozen Gemma |
| 07 | `zero3_experiment.ipynb` | ZeRO-3 across multiple GPUs |
| 08 | `inference_benchmark.ipynb` | Cross-method comparison with vLLM |

Run them with:

```bash
jupyter notebook notebooks/
```

**Command-line training.** Each method also has a CLI entry point:

```bash
# QLoRA (single GPU, approx. 12 GB VRAM)
python scripts/train_qlora.py --config configs/qlora.yaml

# Mixed precision (single GPU, approx. 16 GB VRAM)
python scripts/train_mixed_precision.py --config configs/mixed_precision.yaml

# Gradient checkpointing (single GPU, approx. 12 GB VRAM)
python scripts/train_gradient_checkpointing.py --config configs/gradient_checkpointing.yaml

# Knowledge distillation (single GPU, teacher + student)
python scripts/train_distillation.py --config configs/distillation.yaml

# Prompt tuning (single GPU, approx. 6 GB VRAM)
python scripts/train_prompt_tuning.py --config configs/prompt_tuning.yaml

# ZeRO-3 (multi-GPU)
deepspeed --num_gpus=2 scripts/train_zero3.py --config configs/zero3.yaml
```

Every script writes its output to `outputs/<method>/` and produces a training summary table with per-epoch loss, wall-clock time, and resource usage.

**Running the cross-method benchmark.** After at least two methods have been trained:

```bash
jupyter notebook notebooks/08_inference_benchmark.ipynb
```

The notebook:

1. Discovers every directory under `outputs/`.
2. Merges PEFT adapters automatically using the vLLM preparation helper.
3. Loads each model in the vLLM inference engine wrapper.
4. Generates answers for the same 100-sample test split.
5. Computes ROUGE-1/2/L, BLEU, latency, throughput, and VRAM.
6. Writes `outputs/inference_comparison.{csv,json}`.

Expected output is the comparison table shown in Section 4.7.

### 5.5 Configuration and Technical Reference

**Configuration.** Every experiment is fully specified by a YAML file; you only override the fields you need. Example `configs/qlora.yaml`:

```yaml
# configs/qlora.yaml
model:
  name: "google/gemma-3-270m"
  output_dir: "./outputs/qlora"
  use_peft: true
  use_quantization: true
  trust_remote_code: false

quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_compute_dtype: "bfloat16"
  bnb_4bit_use_double_quant: true

peft:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
  task_type: "CAUSAL_LM"

training:
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
  optim: "paged_adamw_8bit"
  max_grad_norm: 1.0
  bf16: true
  gradient_checkpointing: true
  save_strategy: "epoch"
  load_best_model_at_end: true
  metric_for_best_model: "eval_loss"
  greater_is_better: false
```

### 5.6 Reproducibility

The framework is described as a reproducible empirical workbench. Reproducibility is enforced through pinned dependencies, YAML-driven orchestration, a shared data loader and tokenizer, uniform output directories per method, deterministic generation in the vLLM benchmark, and a single cross-method comparison artefact. Every experiment can be re-run on a consumer GPU or multi-GPU setup from a version-controlled YAML file, and downstream evaluation is mechanical because all artifacts follow the same output layout and are automatically discovered, merged if PEFT adapters are present, and benchmarked on the same test split.

---

## 6. Ethics and Intended Use

This repository is an academic and educational research workbench for studying fine-tuning optimization methods for Large Language Models. It is intended strictly for systems research, reproducible benchmarking, and educational use on consumer or laboratory GPUs.

**Do not** present the benchmark results as a universal leaderboard across all tasks or domains without respecting the fixed protocol: training-time diagnostics are method-specific and not comparable, and only post-hoc inference metrics under the identical generation settings and test split are comparable across methods.

**Dataset and model terms.** The StackSample dataset is licensed by Stack Overflow under CC-BY-SA 3.0 and requires attribution. Individual base model weights retain their original licenses — including the Gemma Terms of Use, the Llama 3.1 Community License, and Apache 2.0 — and must be checked against each model card before redistribution. If you fork this repository, preserve the attribution and licensing sections that accompany the dataset and base models.

---

## 7. References

**Fine-tuning optimization**

1. **Hu et al. (2022)** — **LoRA**; low-rank adaptation of large language models (ICLR).
2. **Dettmers et al. (2023)** — **QLoRA**; efficient finetuning of quantized LLMs (NeurIPS).
3. **Dettmers et al. (2022)** — **LLM.int8()**; 8-bit matrix multiplication for transformers at scale (NeurIPS).
4. **Rajbhandari et al. (2020)** — **ZeRO**; memory optimizations toward training trillion-parameter models (SC20).
5. **Chen et al. (2016)** — Training deep nets with sublinear memory cost (arXiv:1604.06174).
6. **Hinton et al. (2015)** — Distilling the knowledge in a neural network (arXiv:1503.02531).
7. **Lester et al. (2021)** — The power of scale for parameter-efficient prompt tuning (EMNLP).
8. **Micikevicius et al. (2018)** — Mixed precision training (ICLR).

**Core architectures**

1. **Vaswani et al. (2017)** — Attention is all you need (NeurIPS).
2. **Su et al. (2024)** — **RoFormer**; enhanced transformer with rotary position embedding (Neurocomputing).
3. **Shazeer (2020)** — **GLU** variants improve transformer (arXiv:2002.05202).
4. **Zhang & Sennrich (2019)** — **RMSNorm**; root mean square layer normalization (NeurIPS).

**Serving and inference**

1. **Dao et al. (2022)** — **FlashAttention**; fast and memory-efficient exact attention with IO-awareness (NeurIPS).
2. **Kwon et al. (2023)** — **vLLM**; efficient memory management for large language model serving with PagedAttention (SOSP).
3. **Leviathan et al. (2023)** — Fast inference from transformers via speculative decoding (ICML).

**Datasets and benchmarks**

1. **Stack Overflow (2016)** — **StackSample**; 10% of Stack Overflow Q&A dataset.
2. **Lin (2004)** — **ROUGE**; a package for automatic evaluation of summaries (Text Summarization Branches Out).
3. **Papineni et al. (2002)** — **BLEU**; a method for automatic evaluation of machine translation (ACL).

**Model cards (Hugging Face)**

| Model | URL |
|---|---|
| `google/gemma-3-270m` | https://huggingface.co/google/gemma-3-270m |
| `google/gemma-3-270m-it` | https://huggingface.co/google/gemma-3-270m-it |
| `google/gemma-3-1b-it` | https://huggingface.co/google/gemma-3-1b-it |
| `meta-llama/Llama-3.2-1B-Instruct` | https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct |
| `meta-llama/Llama-3.1-8B-Instruct` | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct |

Additional resources referenced by the project:

- Hugging Face Transformers, PEFT, bitsandbytes, Accelerate, and Datasets documentation.
- DeepSpeed documentation for ZeRO stages and configuration.
- vLLM documentation for PagedAttention and inference serving.

---

## 8. License

MIT © the authors. See `LICENSE` for the full text.

**Acknowledgements and licensing notes.**

- **Code:** MIT License.
- **Dataset:** The StackSample dataset is licensed by Stack Overflow under **CC-BY-SA 3.0**. Respect its attribution requirements.
- **Base models:** Individual model weights retain their original licenses — Gemma Terms of Use, Llama 3.1 Community License, Apache 2.0 — and should be checked per model card before redistribution.

Provided for academic and educational research use. If you fork this repository, preserve the attribution and licensing sections that accompany the dataset and base models.

---

## About

This repository is maintained as a **reproducible academic research artefact** and a **systems-level reference** for the LLM fine-tuning optimization design space. It is intended to support:

- **Comparative empirical studies** of fine-tuning optimization methods on a common footing.
- **Educational use** as a working codebase that operationalises the memory accounting and optimization mechanics documented in the Foundations section.
- **Extension** with new methods, new backbones, and new evaluation metrics through the YAML configuration system.
- **Reproducibility audits** of the surveyed methods, using the pinned dependency stack and the shared data pipeline.

It is the **optimization companion** to the *A Survey of LLM Architectures* project — where that repository explains **what modern LLMs are**, this one explains **how to train them efficiently**. Together, the two projects form a coherent reference for the architecture and training sides of modern LLM engineering.

The repository is designed to be forked, extended, and adapted to new domains. It is a **survey as an artefact**: not only a summary of the field, but a working baseline that the field can build on.
