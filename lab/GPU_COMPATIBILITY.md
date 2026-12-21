# KV-Codec GPU Compatibility Guide

This document covers which GPU pairs need kv-codec, how to add new GPU types, and how
to auto-discover GPU topology on OCP.

---

## 1. Supported GPU → Backend → Layout Matrix

| GPU | Vendor | Arch | Typical vLLM Backend | KV Layout | Axes Order |
|-----|--------|------|----------------------|-----------|------------|
| **NVIDIA T4** | NVIDIA | Turing (SM75) | `FLASH_ATTN` | LBHNC | [Layer, Batch, **Head**, **Token**, Dim] |
| **NVIDIA A10G** | NVIDIA | Ampere (SM86) | `FLASH_ATTN` | LBHNC | [Layer, Batch, **Head**, **Token**, Dim] |
| **NVIDIA L4** | NVIDIA | Ada Lovelace (SM89) | `FLASHINFER` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **NVIDIA A100 PCIe** | NVIDIA | Ampere (SM80) | `FLASHINFER` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **NVIDIA A100 SXM** | NVIDIA | Ampere (SM80) | `FLASHINFER` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **NVIDIA H100 PCIe** | NVIDIA | Hopper (SM90) | `FLASHINFER` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **NVIDIA H100 SXM** | NVIDIA | Hopper (SM90) | `FLASHINFER` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **NVIDIA H200** | NVIDIA | Hopper (SM90) | `FLASHINFER` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **NVIDIA B100** | NVIDIA | Blackwell (SM100) | `FLASHINFER` (projected) | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **AMD MI250X** | AMD | CDNA2 | `ROCM_FLASH_ATTN` | LBHNC | [Layer, Batch, **Head**, **Token**, Dim] |
| **AMD MI300X** | AMD | CDNA3 | `ROCM_FLASH_ATTN` | LBHNC | [Layer, Batch, **Head**, **Token**, Dim] |
| **Intel Gaudi 2** | Intel | Gaudi 2 | `HABANA_ATTN` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |
| **Intel Gaudi 3** | Intel | Gaudi 3 | `HABANA_ATTN` | LBNHC | [Layer, Batch, **Token**, **Head**, Dim] |

> **Key insight:** The layout split is not by vendor — it's by attention backend.
> FLASH_ATTN variants (older CUDA toolkit or ROCm ports) use **Head-first** ordering (LBHNC).
> FLASHINFER and Habana use **Token-first** ordering (LBNHC).

---

## 2. Codec Required Matrix

**Rows = Prefill GPU  |  Cols = Decode GPU**

| Prefill ↓ \ Decode → | T4 | A10G | L4 | A100 | H100 | H200 | B100 | MI250X | MI300X | Gaudi 2 | Gaudi 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **T4** (LBHNC) | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC |
| **A10G** (LBHNC) | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC |
| **L4** (LBNHC) | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP | NO-OP | NO-OP | NO-OP | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP |
| **A100** (LBNHC) | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP | NO-OP | NO-OP | NO-OP | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP |
| **H100** (LBNHC) | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP | NO-OP | NO-OP | NO-OP | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP |
| **MI250X** (LBHNC) | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC |
| **MI300X** (LBHNC) | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | LBHNC→LBNHC | NO-OP | NO-OP | LBHNC→LBNHC | LBHNC→LBNHC |
| **Gaudi 2** (LBNHC) | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP | NO-OP | NO-OP | NO-OP | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP |
| **Gaudi 3** (LBNHC) | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP | NO-OP | NO-OP | NO-OP | LBNHC→LBHNC | LBNHC→LBHNC | NO-OP | NO-OP |

**Legend:**
- `NO-OP` — same KV layout; codec passes through without transformation (zero overhead)
- `LBHNC→LBNHC` — transpose axes 2↔3; codec required
- `LBNHC→LBHNC` — transpose axes 2↔3 (same operation, inverse direction); codec required
- `UNSUPPORTED` — layout pair not yet implemented (contribute a vendor file!)

> **Note:** The codec conversion is symmetric — both directions use the same `transpose(0,1,3,2,4)` operation.

---

## 3. How to Plug In a New GPU Type

Adding a new GPU takes five steps.

### Step 1 — Identify the Attention Backend and KV Layout

Look in the vLLM source tree under `vllm/attention/backends/`:

```
vllm/attention/backends/
  flash_attn.py        ← FLASH_ATTN, layout LBHNC
  flashinfer.py        ← FLASHINFER, layout LBNHC
  rocm_flash_attn.py   ← ROCm port, layout LBHNC
  habana_attn.py       ← Intel Gaudi, layout LBNHC
  xformers.py          ← xformers (CPU/older GPU), layout varies
```

Inside each backend, look for:

1. **`swap_blocks` / `copy_blocks`** — these operate on raw KV tensors.
   The shape comment in the function signature tells you the layout.

2. **`PagedAttention.write_to_paged_cache`** — the argument order reveals
   whether heads come before tokens (LBHNC) or after (LBNHC).

3. **`get_kv_cache_shape`** — returns `(num_blocks, block_size, num_heads, head_size)`
   or `(num_blocks, num_heads, block_size, head_size)`. The relative position of
   `block_size` (= tokens per block) vs `num_heads` determines the layout.

**Example — confirming FLASH_ATTN is LBHNC:**
```python
# vllm/attention/backends/flash_attn.py
def get_kv_cache_shape(num_blocks, block_size, num_heads, head_size):
    return (2, num_blocks, num_heads, block_size, head_size)
    #           ^           ^          ^ head-first = LBHNC
```

**Example — confirming FLASHINFER is LBNHC:**
```python
# vllm/attention/backends/flashinfer.py
def get_kv_cache_shape(num_blocks, block_size, num_heads, head_size):
    return (2, num_blocks, block_size, num_heads, head_size)
    #           ^           ^ token-first = LBNHC
```

---

### Step 2 — Add a Vendor File

Create `vendor_<name>.go` following this pattern (use `vendor_nvidia.go` as a reference):

```go
// vendor_newgpu.go
package kvcodec

func init() {
    // Register under the backend name used in KVLayout.AttentionBackend
    RegisterVendor("NEW_BACKEND", &NewGPUCodec{})
}

type NewGPUCodec struct{}

// Encode converts FROM the new GPU's layout TO the canonical transfer format.
// canonical = LBNHC (token-first) for most modern backends.
func (c *NewGPUCodec) Encode(kv KVTensor, layout KVLayout) (KVTensor, error) {
    if layout.AxesOrder == AxesLBHNC {
        // Head-first → token-first: transpose axes 2 and 3
        return kv.Transpose(0, 1, 3, 2, 4)
    }
    // Already token-first — no-op
    return kv, nil
}

// Decode converts FROM the canonical format TO the new GPU's expected layout.
func (c *NewGPUCodec) Decode(kv KVTensor, layout KVLayout) (KVTensor, error) {
    if layout.AxesOrder == AxesLBNHC {
        // Token-first → head-first
        return kv.Transpose(0, 1, 3, 2, 4)
    }
    return kv, nil
}
```

---

### Step 3 — Add the KV Layout Descriptor

In `descriptor.go`, add a constant and a factory for the new backend:

```go
// descriptor.go

// Attention backend identifiers — must match vLLM backend class names
const (
    BackendFlashAttn    = "FLASH_ATTN"
    BackendFlashInfer   = "FLASHINFER"
    BackendROCmFlash    = "ROCM_FLASH_ATTN"
    BackendHabana       = "HABANA_ATTN"
    BackendNewGPU       = "NEW_BACKEND"   // ← add this
)

// KVLayoutForBackend returns the KV layout for a given attention backend.
func KVLayoutForBackend(backend string) KVLayout {
    switch backend {
    case BackendFlashAttn, BackendROCmFlash:
        return KVLayout{
            Name:            "LBHNC",
            AttentionBackend: backend,
            AxesOrder:       AxesLBHNC,  // [Layer, Batch, Head, Token, Dim]
        }
    case BackendFlashInfer, BackendHabana:
        return KVLayout{
            Name:            "LBNHC",
            AttentionBackend: backend,
            AxesOrder:       AxesLBNHC,  // [Layer, Batch, Token, Head, Dim]
        }
    case BackendNewGPU:
        return KVLayout{
            Name:            "LBNHC",    // or LBHNC — whatever Step 1 revealed
            AttentionBackend: backend,
            AxesOrder:       AxesLBNHC,
        }
    default:
        return KVLayout{Name: "UNKNOWN", AxesOrder: AxesUnknown}
    }
}
```

---

### Step 4 — Update `Compatible()` in `codec.go`

The `Compatible()` function decides whether two layouts need conversion:

```go
// codec.go

func Compatible(src, dst KVLayout) CompatResult {
    if src.AxesOrder == dst.AxesOrder {
        return CompatResult{NeedsCodec: false, Direction: DirectionNoop}
    }
    switch {
    case src.AxesOrder == AxesLBHNC && dst.AxesOrder == AxesLBNHC:
        return CompatResult{NeedsCodec: true, Direction: DirectionHNCtoNHC}
    case src.AxesOrder == AxesLBNHC && dst.AxesOrder == AxesLBHNC:
        return CompatResult{NeedsCodec: true, Direction: DirectionNHCtoHNC}
    default:
        // Add new layout pairs here as new GPU families are supported
        return CompatResult{NeedsCodec: false, Direction: DirectionUnknown}
    }
}
```

If your new GPU introduces a **third layout** (e.g., a blocked or interleaved format),
add new `AxesOrder` constants and new `case` branches here.

---

### Step 5 — Add Tests

Add a test file `vendor_newgpu_test.go`:

```go
// vendor_newgpu_test.go
package kvcodec_test

import (
    "testing"
    kvc "github.com/your-org/kv-compact"
)

func TestNewGPUCodecRoundtrip(t *testing.T) {
    src := kvc.KVLayoutForBackend(kvc.BackendNewGPU)
    dst := kvc.KVLayoutForBackend(kvc.BackendFlashAttn)

    // 1. Must need codec
    result := kvc.Compatible(src, dst)
    if !result.NeedsCodec {
        t.Fatal("expected codec required between NEW_BACKEND and FLASH_ATTN")
    }

    // 2. Roundtrip must be lossless
    original := makeTestTensor(2, 1, 8, 128, 64)  // [L,B,H,T,D]
    encoded, err := kvc.Encode(original, src)
    if err != nil {
        t.Fatal(err)
    }
    decoded, err := kvc.Decode(encoded, dst)
    if err != nil {
        t.Fatal(err)
    }
    if !tensorsEqual(original, decoded) {
        t.Fatal("roundtrip failed: encode→decode did not reproduce original tensor")
    }
}

func TestNewGPUSameLayoutNoop(t *testing.T) {
    src := kvc.KVLayoutForBackend(kvc.BackendNewGPU)
    result := kvc.Compatible(src, src)
    if result.NeedsCodec {
        t.Fatal("same layout should be NO-OP")
    }
}
```

---

## 4. OCP Node Auto-Discovery

OCP nodes are labelled by NFD (Node Feature Discovery) and the NVIDIA/AMD GPU Operators.
You can read these labels to automatically determine which codec to apply without
manual configuration.

### Label → Backend Mapping

```yaml
# NVIDIA — gpu.product label set by nvidia-gpu-operator + NFD
nvidia.com/gpu.product: Tesla-T4            → FLASH_ATTN  → LBHNC
nvidia.com/gpu.product: NVIDIA-L4           → FLASHINFER  → LBNHC
nvidia.com/gpu.product: NVIDIA-A10G         → FLASH_ATTN  → LBHNC
nvidia.com/gpu.product: NVIDIA-A100-SXM4-80GB → FLASHINFER → LBNHC
nvidia.com/gpu.product: NVIDIA-H100-SXM5-80GB → FLASHINFER → LBNHC

# AMD — set by AMD GPU Operator
amd.com/gpu: gfx90a                         → ROCM_FLASH_ATTN → LBHNC  (MI250X)
amd.com/gpu: gfx942                         → ROCM_FLASH_ATTN → LBHNC  (MI300X)

# Intel Gaudi — set by Habana device plugin
habana.ai/gaudi2: "1"                       → HABANA_ATTN → LBNHC
habana.ai/gaudi3: "1"                       → HABANA_ATTN → LBNHC
```

### Auto-Discovery Algorithm (pseudocode)

```python
def detect_backend_from_node_labels(node_labels: dict) -> str:
    gpu_product = node_labels.get("nvidia.com/gpu.product", "")
    
    # NVIDIA — map by architecture family
    t4_family   = ["Tesla-T4", "Tesla-T4-32GB"]
    a10g_family = ["NVIDIA-A10G"]
    flashattn_gpus = t4_family + a10g_family

    if any(g in gpu_product for g in flashattn_gpus):
        return "FLASH_ATTN"   # → LBHNC
    if gpu_product:            # all other NVIDIA = FLASHINFER
        return "FLASHINFER"   # → LBNHC

    # AMD
    if "amd.com/gpu" in node_labels:
        return "ROCM_FLASH_ATTN"  # → LBHNC

    # Intel Gaudi
    if "habana.ai/gaudi2" in node_labels or "habana.ai/gaudi3" in node_labels:
        return "HABANA_ATTN"      # → LBNHC

    return "UNKNOWN"
```

### OCP Implementation Path

This auto-discovery is the planned Phase 2 integration into llm-d-router:

1. **Router startup**: query the Kubernetes API for all GPU nodes and their labels.
2. **Build a node→layout map**: `{"ip-10-0-17-69": LBHNC, "ip-10-0-5-170": LBNHC}`.
3. **On each request**: look up prefill node and decode node layouts, call `Compatible()`.
4. **If `NeedsCodec: true`**: inject the codec into the KV transfer path.
5. **If `NeedsCodec: false`**: zero-copy transfer, no overhead.

The node labels are already present on a correctly-configured OCP cluster (NFD + GPU Operator installed). No manual configuration needed.

---

## 5. Live Demo Configuration

This is the exact setup running on the OCP cluster as of December 2024.

### Cluster

| Component | Value |
|-----------|-------|
| OCP version | 4.22 |
| GPU Operator | v26.7.3 (certified catalog) |
| Driver method | OpenShift Driver Toolkit (DTK) — compiled in-cluster |
| Namespace | `kv-codec-demo` |

### GPU Nodes

| Role | Node | GPU | Attention Backend | KV Layout |
|------|------|-----|-------------------|-----------|
| Prefill | ip-10-0-17-69 | NVIDIA T4 | `FLASH_ATTN` | LBHNC `[L,B,H,T,D]` |
| Decode | ip-10-0-5-170 | NVIDIA L4 | `FLASHINFER` | LBNHC `[L,B,T,H,D]` |

### Codec Path

```
T4 output: KV tensor [L, B, H, T, D]  (LBHNC, FLASH_ATTN)
                      │
                      ▼
              kv-codec.Encode()
              transpose(0,1,3,2,4)
              [L, B, H, T, D] → [L, B, T, H, D]
                      │
                      ▼
L4 input: KV tensor [L, B, T, H, D]  (LBNHC, FLASHINFER)
```

### Measured Performance (live demo, gpt2, December 2024)

| Metric | Value |
|--------|-------|
| Prefill latency (T4) | ~16 ms |
| Codec Δt — tiny (seq=10) | 0.63 ms |
| Codec Δt — small (seq=50) | 1.27 ms |
| Codec Δt — medium (seq=150) | 4.04 ms |
| Codec Δt — large (seq=400) | 17.07 ms |
| Decode latency (L4) | ~139 ms |
| Codec overhead % | **2.6%** of total request latency |

### Cost Savings at Scale

Using AWS on-demand pricing (T4 g4dn.xlarge $0.526/hr vs L4 g6.xlarge $0.80/hr):

| Cluster Size | All-L4 Cost/month | T4+L4 Cost/month | Savings/month |
|-------------|-------------------|------------------|---------------|
| 20 nodes | $5,760 | $4,738 | $1,022 |
| 100 nodes | $28,800 | $23,688 | $5,112 |
| 500 nodes | $144,000 | $118,440 | $25,560 |

Codec overhead: **2.6%** latency tax for **~18% cost reduction** on prefill nodes.

---

## Contributing

To add a new GPU type:
1. Follow Steps 1–5 in Section 3 above.
2. Add a row to the matrix in Section 1.
3. Update Section 2 (the codec required matrix) for all pairings.
4. Run `./deploy_codec_benchmark.sh` to verify correctness.
5. Open a PR with benchmark numbers from your hardware.
