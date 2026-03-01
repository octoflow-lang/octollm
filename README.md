# OctoLLM

Large Language Model inference library for [OctoFlow](https://github.com/octoflow-lang/octoflow) — tokenization, GGUF loading, transformer inference, and GPU kernels in pure `.flow`.

## Modules

### Core Pipeline
| Module | Description |
|--------|-------------|
| `tokenizer.flow` | BPE tokenizer — encode/decode, special tokens, vocab |
| `embed.flow` | Token embedding lookup |
| `transformer.flow` | Transformer forward pass — attention, FFN, layer norm |
| `ops.flow` | Tensor operations — matmul, softmax, RMSNorm, RoPE, SiLU |
| `inference.flow` | End-to-end inference orchestrator |
| `generate.flow` | Text generation with sampling and stopping |
| `sampling.flow` | Sampling strategies — temperature, top-k, top-p, repetition penalty |
| `logits_processor.flow` | Logits processing pipeline — bias, suppress, grammar |
| `stream.flow` | Streaming token output |
| `prompt_builder.flow` | Chat template formatting — system/user/assistant roles |
| `chat.flow` | Interactive chat interface |

### Model Loading
| Module | Description |
|--------|-------------|
| `gguf.flow` | GGUF format parser — headers, metadata, tensor descriptors |
| `weight_loader.flow` | Weight loading and dequantization (Q4_K, Q6_K, F16, F32) |

### GPU Acceleration
| Module | Description |
|--------|-------------|
| `generate_gpu.flow` | GPU-accelerated generation via Loom |
| `gpu_infer_layer.flow` | Per-layer GPU inference — upload weights, dispatch, read back |
| `generate_streaming.flow` | Streaming GPU generation |
| `generate_decomposed.flow` | Decomposed weight generation (per-tensor loading) |
| `generate_ocp.flow` | OctoPress-compressed model inference |

### OctoPress Integration
| Module | Description |
|--------|-------------|
| `decompose_gguf.flow` | GGUF to per-tensor OctoPress (.ocp) files |
| `decompose_ocp.flow` | OctoPress tensor decompression pipeline |
| `ocp_layer_loader.flow` | Streaming layer loader from .ocp files |

### GPU Kernels (`kernels/`)
Self-hosted SPIR-V kernel emitters for transformer operations:

| Kernel | Description |
|--------|-------------|
| `emit_matvec.flow` | Matrix-vector multiply |
| `emit_gemm.flow` | General matrix multiply |
| `emit_attention_score.flow` | Attention score computation |
| `emit_softmax.flow` | Softmax normalization |
| `emit_rmsnorm.flow` | RMS layer normalization |
| `emit_rope.flow` | Rotary position embeddings |
| `emit_silu.flow` | SiLU/Swish activation |
| `emit_embed.flow` | Token embedding lookup |
| `emit_kv_write.flow` | KV-cache write |
| `emit_dequant_q4k.flow` | Q4_K dequantization |
| `emit_dequant_q6k.flow` | Q6_K dequantization |
| `build_kernels.flow` | Builds all LLM SPIR-V kernels |

### Runners
| File | Description |
|------|-------------|
| `run_generate.flow` | Basic text generation |
| `run_generate_gpu.flow` | GPU-accelerated generation |
| `run_generate_streaming.flow` | Streaming output generation |
| `run_generate_decomposed.flow` | Generation with decomposed weights |
| `run_generate_decomposed_3b.flow` | 3B parameter model runner |
| `run_generate_decomposed_7b.flow` | 7B parameter model runner |
| `run_decompose.flow` | GGUF decomposition tool |
| `run_decompose_3b.flow` | 3B model decomposition |
| `run_decompose_7b.flow` | 7B model decomposition |
| `run_inference.flow` | Direct inference runner |
| `genetic.flow` | Genetic search over model configurations |

## Tests

15 test files covering tokenizer, embedding, sampling, inference, and GPU operations.

## Usage

```flow
use "tokenizer"
use "generate"
use "gguf"

// Load a GGUF model
let model = gguf_load("model.gguf")

// Generate text
let result = generate("Once upon a time", model, 100.0)
print(result)
```

## Target

Run 70B parameter models on 6GB GPU via OctoPress compression and streaming layer loading.

## License

MIT — Part of the [OctoFlow](https://github.com/octoflow-lang/octoflow) ecosystem.
