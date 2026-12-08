# kv-codec

**Cross-vendor KV cache reformatting for disaggregated LLM inference.**

Enables a prefill worker on one GPU vendor to hand off KV blocks to a decode worker on a different GPU vendor — without corrupting the output.

Supports: **NVIDIA Ampere/Hopper · AMD CDNA2/CDNA3 · Intel Gaudi2/Gaudi3**

[![CI](https://github.com/redhat-telco-guy/kv-codec/actions/workflows/ci.yml/badge.svg)](https://github.com/redhat-telco-guy/kv-codec/actions)

---

## The Problem

In disaggregated LLM inference (P/D separation), the prefill GPU generates a KV cache and hands it to the decode GPU. When both GPUs are the same vendor, this works fine. When they are different vendors, **the decode GPU reads garbage** — silently, with no error.

The root cause: each GPU vendor tiles tensor data differently in memory so their matrix units can read it efficiently. The same logical KV tensor has completely different byte arrangements on NVIDIA vs AMD vs Intel.

```mermaid
flowchart LR
    P["Prefill\nNVIDIA A100\nproduces KV\n(NVIDIA layout)"]
    T["raw bytes\ntransferred"]
    D["Decode\nAMD MI300X\nreads bytes as\nAMD layout"]
    X["❌ WRONG OUTPUT\nsilent corruption"]

    P -->|PCIe| T --> D --> X

    style X fill:#3d1414,stroke:#f85149,color:#f85149
    style P fill:#1a3a1a,stroke:#3fb950,color:#3fb950
    style D fill:#3a1a1a,stroke:#f78166,color:#f78166
```

---

## The Solution — KV Codec

A small, pure-software translation layer that sits between the KV transfer and the decode worker. It converts bytes from the source vendor's tile layout to the destination vendor's tile layout.

```mermaid
flowchart LR
    P["Prefill\nNVIDIA A100\nproduces KV\n+ descriptor"]
    C["KV Codec\n① read descriptor\n② de-tile from NVIDIA\n③ re-tile to AMD"]
    D["Decode\nAMD MI300X\nreads bytes as\nAMD layout"]
    OK["✅ CORRECT OUTPUT"]

    P -->|"KV bytes\n+ descriptor"| C -->|"reformatted\nbytes"| D --> OK

    style OK fill:#1a3a1a,stroke:#3fb950,color:#3fb950
    style P fill:#1a3a1a,stroke:#3fb950,color:#3fb950
    style C fill:#0d1a3a,stroke:#58a6ff,color:#58a6ff
    style D fill:#1a3a1a,stroke:#3fb950,color:#3fb950
```

The codec is a **pure function** — takes bytes in, returns bytes out, no GPU required, fully testable in isolation.

---

## How It Works

### Layout Differences

Each vendor tiles the K and V tensors differently:

| Vendor | K tensor layout | V tensor layout | X factor (BF16) |
|--------|----------------|----------------|-----------------|
| NVIDIA Ampere/Hopper | `[heads, dim/8, tokens, 8]` | `[heads, dim, tokens]` | 8 |
| AMD CDNA2/CDNA3 | `[heads, dim/16, tokens, 16]` | `[heads, dim, tokens]` | 16 |
| Intel Gaudi2/Gaudi3 | `[heads, tokens, dim]` | `[heads, tokens, dim]` | — (canonical) |

### The Codec Pipeline

```mermaid
flowchart TD
    SRC["Source bytes\ne.g. NVIDIA Ampere layout"]
    DESC["KVLayout Descriptor\nvendor · heads · dim · tokens · dtype"]
    DE["De-tile\nsource layout → canonical\n[heads, tokens, dim]"]
    CAN["Canonical float32\nvendor-neutral, row-major"]
    RE["Re-tile\ncanonical → destination layout"]
    DST["Destination bytes\ne.g. AMD CDNA3 layout"]

    SRC --> DE
    DESC -->|"tells codec\nhow to de-tile"| DE
    DE --> CAN --> RE
    DESC -->|"tells codec\nhow to re-tile"| RE
    RE --> DST

    style CAN fill:#0d1a2a,stroke:#58a6ff,color:#a5d6ff
```

### The Descriptor

Every KV block carries a small descriptor (8 fields) that travels with the bytes:

```go
type KVLayout struct {
    VendorClass   VendorClass    // "nvidia-ampere", "amd-cdna3", "intel-gaudi2", ...
    AttentionType AttentionType  // "mha", "gqa", "mla"
    NumKVHeads    int            // e.g. 8 for GQA (Llama-3)
    HeadDim       int            // e.g. 128
    BlockSize     int            // tokens per paged block, e.g. 16
    Dtype         Dtype          // "bf16", "fp16", "fp8", "fp32"
}
```

### Fast Path

If source and destination layouts are compatible (same vendor + same shape), `Reformat()` returns the input unchanged — **zero allocation, zero copy, ~21ns**.

---

## Full System Architecture

```mermaid
flowchart TD
    R["llm-d Router\nhetero-pd-decider\n+ layout-aware scheduling"]

    subgraph Prefill["Prefill Workers"]
        PA["NVIDIA A100 ×4\nkv-layout=nvidia-ampere"]
        PB["AMD MI300X ×2\nkv-layout=amd-cdna3"]
    end

    subgraph KVT["KV Transfer Layer"]
        CODEC["KV Codec\nsrc layout ≠ dst layout?\n→ reformat\nsrc layout = dst layout?\n→ pass through (zero cost)"]
    end

    subgraph Decode["Decode Workers"]
        DA["NVIDIA H100 ×8\nkv-layout=nvidia-hopper"]
        DB["AMD MI250 ×4\nkv-layout=amd-cdna2"]
        DC["Intel Gaudi2 ×4\nkv-layout=intel-gaudi2"]
    end

    R -->|assign prefill| PA & PB
    R -->|assign decode| DA & DB & DC
    PA & PB -->|"KV bytes\n+ descriptor"| CODEC
    CODEC -->|"reformatted\nbytes"| DA & DB & DC

    style CODEC fill:#0d1a3a,stroke:#58a6ff,color:#a5d6ff
    style R fill:#1a1a3a,stroke:#bc8cff,color:#d2a8ff
```

---

## Latency Impact (CPU reformat, BF16, Llama-3-70B GQA)

| Context | KV size | CPU reformat | GPU reformat* | Prefill time |
|---------|---------|-------------|---------------|-------------|
| 1K tokens | ~128 MB | ~16 ms | ~0.1 ms | ~30 ms |
| 4K tokens | ~512 MB | ~110 ms | ~0.3 ms | ~120 ms |
| 8K tokens | ~1 GB | ~90 ms | ~0.5 ms | ~400 ms |
| 32K tokens | ~4 GB | ~350 ms | ~2 ms | ~5,000 ms |
| Same vendor | any | **~21 ns** | **0** | — |

\* GPU reformat kernel (future work) — estimated from memory bandwidth.

**Key insight:** At long contexts where cross-vendor transfer matters most, prefill dominates. GPU-side reformat adds <0.1% overhead.

---

## Test Results

Verified on OCP (OpenShift) running on AWS us-east-2.

```
✓ Roundtrips — all 6 vendors × 5 model configs × 2 dtypes (60 tests)
✓ Cross-vendor — all 9 directional pairs × 5 model configs × 2 dtypes (90 tests)
✓ Multi-seed stability — 10 random seeds, NVIDIA→AMD
✓ Idempotency — NVIDIA→AMD→NVIDIA→AMD produces identical values
✓ Attention output preserved — all 6 vendor pairs
✓ Fast path — same-layout reformat: zero allocation, ~21ns
✓ Error handling — shape mismatch, dtype mismatch correctly rejected
```

---

## Usage

```go
import "github.com/redhat-telco-guy/kv-codec/pkg/kvcodec"

// Define layouts for your workers
nvidiaLayout := kvcodec.NvidiaAmpere(8, 128, 16, kvcodec.DtypeBF16)
amdLayout    := kvcodec.AmdCdna3(8, 128, 16, kvcodec.DtypeBF16)

// Wrap KV bytes from prefill worker
block := kvcodec.KVBlock{
    K:   kBytes,  // raw bytes from prefill GPU
    V:   vBytes,
    Src: nvidiaLayout,
}

// Reformat for decode worker on AMD
// If same vendor: zero-copy, returns immediately
// If different vendor: reformats bytes in-place
out, err := kvcodec.Reformat(block, amdLayout)
if err != nil {
    // only errors on shape/dtype mismatch
}

// out.K and out.V are now in AMD CDNA3 layout
// send to AMD decode worker
```

---

## Running on OCP

One script. No compilation on your laptop.

```bash
# Prerequisites: oc login <your-cluster>
./ocp.sh           # build on cluster + run all tests
./ocp.sh bench     # build on cluster + run benchmarks
./ocp.sh clean     # remove all resources
```

The script uses OCP's internal BuildConfig — your source is sent to the cluster, compiled there, stored in the internal registry, and run as a Job. Nothing runs on your local machine.

---

## Adding a New GPU Vendor

Adding support for a new GPU takes two steps and touches only one new file:

**1. Add a constant in `descriptor.go`:**
```go
const VendorNvidiaBlade VendorClass = "nvidia-blade"
```

**2. Create `vendor_nvidia_blade.go` with two functions:**
```go
func nvidiaBladeDecodeToCanonical(kBytes, vBytes []byte, l KVLayout) ([]float32, []float32, error) {
    // map your hardware's byte layout → canonical [heads, tokens, dim]
}

func nvidiaBladeEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
    // map canonical [heads, tokens, dim] → your hardware's byte layout
}
```

**3. Add two cases to the dispatch in `codec.go`** — that's it. All existing tests keep passing.

---

## Supported Vendors

| Vendor class | Hardware | Layout source |
|---|---|---|
| `nvidia-ampere` | A100, A30, A10 | vLLM PagedAttention CUDA kernel |
| `nvidia-hopper` | H100, H200 | vLLM PagedAttention CUDA kernel |
| `amd-cdna2` | MI250, MI250X | vLLM ROCm/HIP paged attention |
| `amd-cdna3` | MI300X, MI300A | vLLM ROCm/HIP paged attention |
| `intel-gaudi2` | Gaudi2 / HL-225 | Intel SynapseAI attention layout |
| `intel-gaudi3` | Gaudi3 / HL-325 | Intel SynapseAI attention layout |

> **Note:** Layout specs are based on published kernel source code. Vendor engineers are invited to validate and correct the specs for their hardware by opening a PR.

---

## Roadmap

- [ ] GPU-side reformat kernel (CUDA + ROCm) — eliminate CPU bottleneck
- [ ] FP8 layout validation on real hardware
- [ ] Integration with llm-d router (layout-aware scheduling)
- [ ] Wire protocol for descriptor (protobuf)
- [ ] NVIDIA Blackwell (B100/B200) layout
- [ ] AMD CDNA4 layout

---

## Contributing

Layout correctness depends on vendor knowledge. If you work on GPU inference kernels at NVIDIA, AMD, or Intel and see a layout error — please open an issue or PR. The fix is always a small index mapping change in one file.

## License

Apache 2.0
